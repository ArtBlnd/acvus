//! Contracting: saying what an open variable becomes, once what it reads
//! has all arrived.
//!
//! # Terms
//!
//! - A *variable* stands for one type that is not yet known. It is *open*
//!   until it is *settled*: it *becomes a whole*, or it is *refused*.
//! - A *level* is a number below the number of levels there are: those at
//!   which the domain declares a kind to be read, and one after them, the
//!   *last*. An open variable is *at* a level, and *reads* at
//!   it some of the bonds it is an end of.
//! - What a variable reads *has arrived* at a level when nothing more that
//!   it would read at that level or a lower one can be brought to it, and
//!   every bond it reads there has a settled variable at its other end.
//! - A refusal is *met* when it is put, with the origins that led to it,
//!   among the refusals that are kept until they are taken.
//!
//! # Operations
//!
//! - `decide` says what an open variable becomes, where what it reads has
//!   arrived. It settles nothing.
//! - `settle` settles an open variable as `decide` said.
//! - `attempt` does the one and then the other.
//!
//! # What holds
//!
//! 1. `decide` answers what the variable becomes only at a level at which
//!    what it reads has arrived, and answers nothing otherwise.
//! 2. Where something the variable reads at that level failed, the answer is
//!    that the variable is refused with no refusal to be met, and the
//!    domain is not asked.
//! 3. Otherwise the domain is asked what the variable becomes at that level
//!    from its contents and from what it reads there. If it answers a
//!    whole, that is the answer. If it answers a refusal, the answer is that
//!    the variable is refused, with that refusal to be met with the origins
//!    of the bonds that were read. If it answers that the next level is to
//!    be asked, the variable is put at the next level and the same is tried
//!    there.
//! 4. The domain is asked about a variable at a level at most once while
//!    the variable stays at that level, and at the last level it is asked
//!    the question that has no "next level" for an answer.
//! 5. `decide` changes nothing but the level the variable is at, which it
//!    only raises.
//! 6. What `decide` answered for a variable stays what it would answer for
//!    as long as the variable is open: nothing it read can change, and
//!    nothing more that it reads can be brought to it.
//! 7. `settle` makes the variable the whole, or refuses it and meets the
//!    refusal there is to be met, once. `attempt` answers whether it
//!    settled the variable.
//!
//! # Panics
//!
//! The variable is settled.

use crate::declared::levels as level_count;
use crate::domain::{Domain, Last, Verdict};
use crate::graph::store::{Cause, Store, Var};
use crate::solve::ready::{Levels, Ready, ready};
use crate::structure::states::State;

/// What an open variable becomes.
pub enum Decision<D>
where
    D: Domain,
{
    Whole(D::Whole),
    /// It is refused; with the refusal to be met and its origins, where
    /// there is one.
    Refused(Option<(Vec<D::Origin>, D::Refusal)>),
}

/// What the open variable `variable` becomes, where what it reads has
/// arrived.
///
/// # Panics
/// `variable` is settled.
pub fn decide<D>(
    store: &Store<D>,
    domain: &D,
    levels: &mut Levels,
    variable: Var,
) -> Option<Decision<D>>
where
    D: Domain,
{
    let variable = store.named(variable);
    loop {
        let level = levels.at(variable);
        match ready(store, variable, level) {
            Ready::NotYet => return None,
            Ready::Absorbed => return Some(Decision::Refused(None)),
            Ready::Inputs { inputs, origins } => {
                let State::Open(contents) = store.state(variable) else {
                    panic!("a variable that is contracted is open");
                };
                let verdict = if level + 1 == level_count::<D>() {
                    match domain.contract_last(contents, &inputs) {
                        Last::Whole(whole) => Verdict::Whole(whole),
                        Last::Refused(refusal) => Verdict::Refused(refusal),
                    }
                } else {
                    domain.contract(level, contents, &inputs)
                };
                match verdict {
                    Verdict::Whole(whole) => return Some(Decision::Whole(whole)),
                    Verdict::Refused(refusal) => {
                        return Some(Decision::Refused(Some((origins, refusal))));
                    }
                    Verdict::Next => {}
                }
            }
        }
        levels.set(variable, level + 1);
    }
}

/// Settles the open variable `variable` as `decision` says.
///
/// # Panics
/// `variable` is settled.
pub fn settle<D>(store: &mut Store<D>, domain: &D, variable: Var, decision: Decision<D>)
where
    D: Domain,
{
    match decision {
        Decision::Whole(whole) => {
            store.become_whole(domain, variable, whole);
        }
        Decision::Refused(met) => {
            if let Some((origins, refusal)) = met {
                store.refused(origins, Cause::Domain(refusal));
            }
            store.refuse(variable);
        }
    }
}

/// Tries to settle the open variable `variable`, and says whether it did.
///
/// # Panics
/// `variable` is settled.
pub fn attempt<D>(store: &mut Store<D>, domain: &D, levels: &mut Levels, variable: Var) -> bool
where
    D: Domain,
{
    let Some(decision) = decide(store, domain, levels, variable) else {
        return false;
    };
    settle(store, domain, variable, decision);
    true
}

#[cfg(test)]
mod tests {
    use super::attempt;
    use crate::graph::store::{Outcome, Store, Var};
    use crate::graph::toy::{Flow, Idle, LOWER, Mode, Toy, UPPER, Whole};
    use crate::solve::ready::Levels;

    /// A store, an open variable in it, and the level every variable is at.
    fn one_open() -> (Toy, Store<Toy>, Levels, Var) {
        let mut store = Store::<Toy>::new();
        let open = store.open(0);
        (Toy, store, Levels::new(), open)
    }

    /// The whole `variable` has become, when it has.
    fn became(store: &Store<Toy>, variable: Var) -> Option<Whole> {
        match store.outcome(variable)? {
            Outcome::Whole(entry) => Some(*store.whole(entry)),
            Outcome::Refused => None,
        }
    }

    #[test]
    fn a_variable_becomes_the_join_of_what_goes_into_it() {
        let (toy, mut store, mut levels, open) = one_open();
        let exclusive = store.born(&toy, Whole::Reference(Mode::Exclusive), Vec::new());
        let shared = store.born(&toy, Whole::Reference(Mode::Shared), Vec::new());
        store.relate(&toy, exclusive, Flow, open, 0);
        store.relate(&toy, shared, Flow, open, 1);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(became(&store, open), Some(Whole::Reference(Mode::Shared)));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_variable_with_nothing_going_into_it_becomes_where_it_goes() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.born(&toy, Whole::Number, Vec::new());
        store.relate(&toy, open, Flow, number, 0);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(became(&store, open), Some(Whole::Number));
    }

    #[test]
    fn a_variable_nothing_is_recorded_at_becomes_what_the_last_level_says() {
        let (toy, mut store, mut levels, open) = one_open();
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(became(&store, open), Some(Whole::Unit));
    }

    #[test]
    fn a_variable_the_same_as_a_whole_becomes_that_whole() {
        let (toy, mut store, mut levels, open) = one_open();
        let pair = store.born(&toy, Whole::Pair, Vec::new());
        store.same(&toy, open, pair, 0);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(became(&store, open), Some(Whole::Pair));
    }

    #[test]
    fn two_different_wholes_to_go_to_are_refused_with_both_origins() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        // Two open variables that are the same, each going to a whole of
        // another mode: their categories agree, their wholes do not.
        let (left, right) = (store.open(0), store.open(0));
        let exclusive = store.born(&toy, Whole::Reference(Mode::Exclusive), Vec::new());
        let shared = store.born(&toy, Whole::Reference(Mode::Shared), Vec::new());
        store.relate(&toy, left, Flow, exclusive, 3);
        store.relate(&toy, right, Flow, shared, 4);
        store.same(&toy, left, right, 5);
        let one = store.join(left, right).expect("the two were two");
        assert!(attempt(&mut store, &toy, &mut levels, one));
        assert_eq!(store.outcome(one), Some(Outcome::Refused));
        let met = store.take_refusals();
        let [refused] = met.as_slice() else {
            panic!("one refusal is met");
        };
        let mut origins = refused.origins.clone();
        origins.sort_unstable();
        assert_eq!(origins, [3, 4]);
    }

    #[test]
    fn a_refused_variable_going_in_is_absorbed_without_a_refusal() {
        let (toy, mut store, mut levels, open) = one_open();
        let refused = store.open(0);
        store.refuse(refused);
        store.relate(&toy, refused, Flow, open, 0);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(store.outcome(open), Some(Outcome::Refused));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_relation_whose_ends_clashed_is_absorbed_without_a_second_refusal() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.born(&toy, Whole::Number, Vec::new());
        let pair = store.born(&toy, Whole::Pair, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        store.relate(&toy, pair, Flow, open, 1);
        assert_eq!(store.take_refusals().len(), 1);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(store.outcome(open), Some(Outcome::Refused));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_variable_does_not_wait_for_a_rule_that_can_only_bring_what_it_will_not_read() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.born(&toy, Whole::Number, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        // The rule may still bring where the variable goes; what goes into it
        // has arrived, and that is read first.
        store.defer(Idle(1), vec![(open, UPPER)]);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(became(&store, open), Some(Whole::Number));
    }

    #[test]
    fn a_variable_waits_for_a_rule_that_can_bring_what_it_reads() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.born(&toy, Whole::Number, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        let rule = store.defer(Idle(1), vec![(open, LOWER)]);
        assert!(!attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(levels.at(open), 0);
        // A rule that fails would have brought what the variable reads.
        store.fail(rule);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(store.outcome(open), Some(Outcome::Refused));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_variable_with_nothing_going_in_waits_at_the_next_level_for_where_it_goes() {
        let (toy, mut store, mut levels, open) = one_open();
        let rule = store.defer(Idle(1), vec![(open, UPPER)]);
        assert!(!attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(levels.at(open), 1);
        store.begin(rule);
        let number = store.born(&toy, Whole::Number, Vec::new());
        store.relate(&toy, open, Flow, number, 0);
        store.end();
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(became(&store, open), Some(Whole::Number));
    }

    #[test]
    fn a_failed_rule_that_would_have_brought_what_is_not_read_changes_nothing() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.born(&toy, Whole::Number, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        let rule = store.defer(Idle(1), vec![(open, UPPER)]);
        store.fail(rule);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(became(&store, open), Some(Whole::Number));
    }

    #[test]
    fn a_variable_waits_for_an_open_variable_that_goes_into_it() {
        let (toy, mut store, mut levels, open) = one_open();
        let lower = store.open(0);
        store.relate(&toy, lower, Flow, open, 0);
        assert!(!attempt(&mut store, &toy, &mut levels, open));
        let number = store.born(&toy, Whole::Number, Vec::new());
        store.relate(&toy, number, Flow, lower, 1);
        assert!(attempt(&mut store, &toy, &mut levels, lower));
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(became(&store, open), Some(Whole::Number));
    }

    #[test]
    fn a_relation_from_a_variable_to_itself_is_not_read() {
        let (toy, mut store, mut levels, open) = one_open();
        store.relate(&toy, open, Flow, open, 0);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(became(&store, open), Some(Whole::Unit));
        // Such a relation asks nothing of the variable.
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_relation_that_asks_something_of_the_variable_at_both_its_ends_keeps_it_waiting() {
        use crate::graph::toy::Cast;
        let (toy, mut store, mut levels, open) = one_open();
        store.relate(&toy, open, Cast, open, 0);
        assert!(!attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(levels.at(open), 0);
        assert_eq!(store.outcome(open), None);
        assert!(store.take_refusals().is_empty());
    }
}

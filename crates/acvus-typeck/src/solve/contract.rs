//! Contracting: saying what an open vertex becomes, once what it reads
//! has all arrived.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *open*
//!   until it is *settled*: it *takes a value*, or it is *refused*.
//! - A *level* is a number below the number of levels there are: those at
//!   which the domain declares a kind to be read, and one after them, the
//!   *last*. An open vertex is *at* a level, and *reads* at
//!   it some of the bonds it is an end of.
//! - What a vertex reads *has arrived* at a level when nothing more that
//!   it would read at that level or a lower one can be brought to it, and
//!   every bond it reads there has a settled vertex at its other end.
//! - A refusal is *met* when it is put, with the origins that led to it,
//!   among the refusals that are kept until they are taken.
//!
//! # Operations
//!
//! - `decide` says what an open vertex becomes, where what it reads has
//!   arrived. It settles nothing.
//! - `settle` settles an open vertex as `decide` said.
//! - `attempt` does the one and then the other.
//!
//! # What holds
//!
//! 1. `decide` answers what the vertex becomes only at a level at which
//!    what it reads has arrived, and answers nothing otherwise.
//! 2. Where something the vertex reads at that level failed, the answer is
//!    that the vertex is refused with no refusal to be met, and the
//!    domain is not asked.
//! 3. Otherwise the domain is asked what the vertex becomes at that level
//!    from its contents and from what it reads there. If it answers a
//!    value, that is the answer. If it answers a refusal, the answer is that
//!    the vertex is refused, with that refusal to be met with the origins
//!    of the bonds that were read. If it answers that the next level is to
//!    be asked, the vertex is put at the next level and the same is tried
//!    there.
//! 4. The domain is asked about a vertex at a level at most once while
//!    the vertex stays at that level, and at the last level it is asked
//!    the question that has no "next level" for an answer.
//! 5. `decide` changes nothing but the level the vertex is at, which it
//!    only raises.
//! 6. What `decide` answered for a vertex stays what it would answer for
//!    as long as the vertex is open: nothing it read can change, and
//!    nothing more that it reads can be brought to it.
//! 7. `settle` makes the vertex the value, or refuses it and meets the
//!    refusal there is to be met, once. `attempt` answers whether it
//!    settled the vertex.
//!
//! # Panics
//!
//! The vertex is settled.

use crate::declared::levels as level_count;
use crate::domain::{Domain, Last, Verdict};
use crate::graph::store::{Cause, Store, Vertex};
use crate::solve::ready::{Levels, Ready, ready};
use crate::structure::states::State;

/// What an open vertex becomes.
pub enum Decision<D>
where
    D: Domain,
{
    Value(D::Value),
    /// It is refused; with the refusal to be met and its origins, where
    /// there is one.
    Refused(Option<(Vec<D::Origin>, D::Refusal)>),
}

/// What the open vertex `vertex` becomes, where what it reads has
/// arrived.
///
/// # Panics
/// `vertex` is settled.
pub fn decide<D>(
    store: &Store<D>,
    domain: &D,
    levels: &mut Levels,
    vertex: Vertex,
) -> Option<Decision<D>>
where
    D: Domain,
{
    let vertex = store.named(vertex);
    loop {
        let level = levels.at(vertex);
        match ready(store, vertex, level) {
            Ready::NotYet => return None,
            Ready::Absorbed => return Some(Decision::Refused(None)),
            Ready::Inputs { inputs, origins } => {
                let State::Open(contents) = store.state(vertex) else {
                    panic!("a vertex that is contracted is open");
                };
                let verdict = if level + 1 == level_count::<D>() {
                    match domain.contract_last(contents, &inputs) {
                        Last::Value(value) => Verdict::Value(value),
                        Last::Refused(refusal) => Verdict::Refused(refusal),
                    }
                } else {
                    domain.contract(level, contents, &inputs)
                };
                match verdict {
                    Verdict::Value(value) => return Some(Decision::Value(value)),
                    Verdict::Refused(refusal) => {
                        return Some(Decision::Refused(Some((origins, refusal))));
                    }
                    Verdict::Next => {}
                }
            }
        }
        levels.set(vertex, level + 1);
    }
}

/// Settles the open vertex `vertex` as `decision` says.
///
/// # Panics
/// `vertex` is settled.
pub fn settle<D>(store: &mut Store<D>, domain: &D, vertex: Vertex, decision: Decision<D>)
where
    D: Domain,
{
    match decision {
        Decision::Value(value) => {
            store.give_value(domain, vertex, value);
        }
        Decision::Refused(met) => {
            if let Some((origins, refusal)) = met {
                store.refused(origins, Cause::Domain(refusal));
            }
            store.refuse(vertex);
        }
    }
}

/// Tries to settle the open vertex `vertex`, and says whether it did.
///
/// # Panics
/// `vertex` is settled.
pub fn attempt<D>(store: &mut Store<D>, domain: &D, levels: &mut Levels, vertex: Vertex) -> bool
where
    D: Domain,
{
    let Some(decision) = decide(store, domain, levels, vertex) else {
        return false;
    };
    settle(store, domain, vertex, decision);
    true
}

#[cfg(test)]
mod tests {
    use super::attempt;
    use crate::graph::store::{Outcome, Store, Vertex};
    use crate::graph::toy::{Flow, Idle, LOWER, Mode, Toy, UPPER, Value};
    use crate::solve::ready::Levels;

    /// A store, an open vertex in it, and the level every vertex is at.
    fn one_open() -> (Toy, Store<Toy>, Levels, Vertex) {
        let mut store = Store::<Toy>::new();
        let open = store.open(0);
        (Toy, store, Levels::new(), open)
    }

    /// The value `vertex` has taken, when it has.
    fn taken(store: &Store<Toy>, vertex: Vertex) -> Option<Value> {
        match store.outcome(vertex)? {
            Outcome::Value(entry) => Some(*store.value(entry)),
            Outcome::Refused => None,
        }
    }

    #[test]
    fn a_vertex_becomes_the_join_of_what_goes_into_it() {
        let (toy, mut store, mut levels, open) = one_open();
        let exclusive = store.born(&toy, Value::Reference(Mode::Exclusive), Vec::new());
        let shared = store.born(&toy, Value::Reference(Mode::Shared), Vec::new());
        store.relate(&toy, exclusive, Flow, open, 0);
        store.relate(&toy, shared, Flow, open, 1);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Reference(Mode::Shared)));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_vertex_with_nothing_going_into_it_becomes_where_it_goes() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.born(&toy, Value::Number, Vec::new());
        store.relate(&toy, open, Flow, number, 0);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_vertex_nothing_is_recorded_at_becomes_what_the_last_level_says() {
        let (toy, mut store, mut levels, open) = one_open();
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Unit));
    }

    #[test]
    fn a_vertex_the_same_as_a_value_takes_that_value() {
        let (toy, mut store, mut levels, open) = one_open();
        let pair = store.born(&toy, Value::Pair, Vec::new());
        store.same(&toy, open, pair, 0);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Pair));
    }

    #[test]
    fn two_different_values_to_go_to_are_refused_with_both_origins() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        // Two open vertices that are the same, each going to a value of
        // another mode: their constructors agree, their values do not.
        let (left, right) = (store.open(0), store.open(0));
        let exclusive = store.born(&toy, Value::Reference(Mode::Exclusive), Vec::new());
        let shared = store.born(&toy, Value::Reference(Mode::Shared), Vec::new());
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
    fn a_refused_vertex_going_in_is_absorbed_without_a_refusal() {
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
        let number = store.born(&toy, Value::Number, Vec::new());
        let pair = store.born(&toy, Value::Pair, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        store.relate(&toy, pair, Flow, open, 1);
        assert_eq!(store.take_refusals().len(), 1);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(store.outcome(open), Some(Outcome::Refused));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_vertex_does_not_wait_for_a_rule_that_can_only_bring_what_it_will_not_read() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.born(&toy, Value::Number, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        // The rule may still bring where the vertex goes; what goes into it
        // has arrived, and that is read first.
        store.defer(Idle(1), vec![(open, UPPER)]);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_vertex_waits_for_a_rule_that_can_bring_what_it_reads() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.born(&toy, Value::Number, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        let rule = store.defer(Idle(1), vec![(open, LOWER)]);
        assert!(!attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(levels.at(open), 0);
        // A rule that fails would have brought what the vertex reads.
        store.fail(rule);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(store.outcome(open), Some(Outcome::Refused));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_vertex_with_nothing_going_in_waits_at_the_next_level_for_where_it_goes() {
        let (toy, mut store, mut levels, open) = one_open();
        let rule = store.defer(Idle(1), vec![(open, UPPER)]);
        assert!(!attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(levels.at(open), 1);
        store.begin(rule);
        let number = store.born(&toy, Value::Number, Vec::new());
        store.relate(&toy, open, Flow, number, 0);
        store.end();
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_failed_rule_that_would_have_brought_what_is_not_read_changes_nothing() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.born(&toy, Value::Number, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        let rule = store.defer(Idle(1), vec![(open, UPPER)]);
        store.fail(rule);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_vertex_waits_for_an_open_vertex_that_goes_into_it() {
        let (toy, mut store, mut levels, open) = one_open();
        let lower = store.open(0);
        store.relate(&toy, lower, Flow, open, 0);
        assert!(!attempt(&mut store, &toy, &mut levels, open));
        let number = store.born(&toy, Value::Number, Vec::new());
        store.relate(&toy, number, Flow, lower, 1);
        assert!(attempt(&mut store, &toy, &mut levels, lower));
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_relation_from_a_vertex_to_itself_is_not_read() {
        let (toy, mut store, mut levels, open) = one_open();
        store.relate(&toy, open, Flow, open, 0);
        assert!(attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Unit));
        // Such a relation asks nothing of the vertex.
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_relation_that_asks_something_of_the_vertex_at_both_its_ends_keeps_it_waiting() {
        use crate::graph::toy::Cast;
        let (toy, mut store, mut levels, open) = one_open();
        store.relate(&toy, open, Cast, open, 0);
        assert!(!attempt(&mut store, &toy, &mut levels, open));
        assert_eq!(levels.at(open), 0);
        assert_eq!(store.outcome(open), None);
        assert!(store.take_refusals().is_empty());
    }
}

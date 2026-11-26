//! Judging a vertex: saying what the decision of an undecided vertex is,
//! once what it reads has all arrived.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided* until it is
//!   *decided*; its *decision* is that it *takes a value*, or that it is
//!   *refused*.
//! - A *level* is a number below the number of levels there are: those at
//!   which the domain declares a kind to be read, and one after them, the
//!   *last*. An undecided vertex is *at* a level, and *reads* at it some of
//!   the relations it is an end of.
//! - What a vertex reads *has arrived* at a level when nothing more that
//!   it would read at that level or a lower one can be brought to it, and
//!   every relation it reads there has a decided vertex at its other end.
//! - A refusal is *met* when it is put, with the origins that led to it,
//!   among the refusals that are kept until they are taken.
//!
//! # Operations
//!
//! - `judge_vertex` says what the decision of an undecided vertex is, where
//!   what it reads has arrived. It records nothing.
//! - `record_judged` records, for an undecided vertex, the decision
//!   `judge_vertex` said.
//! - `judge_and_record_vertex` does the one and then the other.
//!
//! # What holds
//!
//! 1. `judge_vertex` answers a decision only at a level at which what the
//!    vertex reads has arrived, and answers nothing otherwise.
//! 2. Where something the vertex reads at that level failed, the answer is
//!    that the vertex is refused with no refusal to be met, and the
//!    domain is not asked.
//! 3. Otherwise the domain is asked to decide the vertex at that level
//!    from its contents and from what it reads there. If it answers a
//!    value, that is the answer. If it answers a refusal, the answer is that
//!    the vertex is refused, with that refusal to be met with the origins
//!    of the relations that were read. If it answers that the next level is to
//!    be asked, the vertex is put at the next level and the same is tried
//!    there.
//! 4. The domain is asked about a vertex at a level at most once while
//!    the vertex stays at that level, and at the last level it is asked
//!    the question that has no "next level" for an answer.
//! 5. `judge_vertex` changes nothing but the level the vertex is at, which
//!    it only raises.
//! 6. What `judge_vertex` answered for a vertex stays what it would answer
//!    for as long as the vertex is undecided: nothing it read can change,
//!    and nothing more that it reads can be brought to it.
//! 7. `record_judged` records that the vertex takes the value, or that it
//!    is refused, and then meets the refusal there is to be met, once.
//!    `judge_and_record_vertex` answers whether it recorded a decision.
//!
//! # Panics
//!
//! The vertex is decided.

use crate::declared::levels as level_count;
use crate::domain::{Domain, Last, Verdict};
use crate::graph::store::{Cause, Store, Vertex};
use crate::solve::ready::{Levels, Ready, readiness};
use crate::structure::states::State;

/// The decision judged for an undecided vertex, before it is recorded.
pub enum Judged<D>
where
    D: Domain,
{
    Value(D::Value),
    /// It is refused; with the refusal to be met and its origins, where
    /// there is one.
    Refused(Option<(Vec<D::Origin>, D::Refusal)>),
}

/// The decision of the undecided vertex `vertex`, where what it reads has
/// arrived.
///
/// # Panics
/// `vertex` is decided.
pub fn judge_vertex<D>(
    store: &Store<D>,
    domain: &D,
    levels: &mut Levels,
    vertex: Vertex,
) -> Option<Judged<D>>
where
    D: Domain,
{
    let vertex = store.named(vertex);
    loop {
        let level = levels.at(vertex);
        match readiness(store, vertex, level) {
            Ready::NotYet => return None,
            Ready::Absorbed => return Some(Judged::Refused(None)),
            Ready::Inputs { inputs, origins } => {
                let State::Open(contents) = store.state(vertex) else {
                    panic!("a vertex that is judged is undecided");
                };
                let verdict = if level + 1 == level_count::<D>() {
                    match domain.decide_vertex_at_last(contents, &inputs) {
                        Last::Value(value) => Verdict::Value(value),
                        Last::Refused(refusal) => Verdict::Refused(refusal),
                    }
                } else {
                    domain.decide_vertex(level, contents, &inputs)
                };
                match verdict {
                    Verdict::Value(value) => return Some(Judged::Value(value)),
                    Verdict::Refused(refusal) => {
                        return Some(Judged::Refused(Some((origins, refusal))));
                    }
                    Verdict::Next => {}
                }
            }
        }
        levels.set(vertex, level + 1);
    }
}

/// Records, for the undecided vertex `vertex`, the decision `judged`.
///
/// # Panics
/// `vertex` is decided.
pub fn record_judged<D>(store: &mut Store<D>, domain: &D, vertex: Vertex, judged: Judged<D>)
where
    D: Domain,
{
    match judged {
        Judged::Value(value) => {
            store.record_value(domain, vertex, value);
        }
        Judged::Refused(met) => {
            if let Some((origins, refusal)) = met {
                store.meet_refusal(origins, Cause::Domain(refusal));
            }
            store.record_refused(vertex);
        }
    }
}

/// Judges the undecided vertex `vertex` and, where there is a decision,
/// records it. Says whether it did.
///
/// # Panics
/// `vertex` is decided.
pub fn judge_and_record_vertex<D>(
    store: &mut Store<D>,
    domain: &D,
    levels: &mut Levels,
    vertex: Vertex,
) -> bool
where
    D: Domain,
{
    let Some(judged) = judge_vertex(store, domain, levels, vertex) else {
        return false;
    };
    record_judged(store, domain, vertex, judged);
    true
}

#[cfg(test)]
mod tests {
    use super::judge_and_record_vertex;
    use crate::graph::store::{Decision, Store, Vertex};
    use crate::graph::toy::{Flow, Idle, LOWER, Mode, Toy, UPPER, Value};
    use crate::solve::ready::Levels;

    /// A store, an undecided vertex in it, and the level every vertex is at.
    fn one_open() -> (Toy, Store<Toy>, Levels, Vertex) {
        let mut store = Store::<Toy>::new();
        let open = store.add_vertex(0);
        (Toy, store, Levels::new(), open)
    }

    /// The value `vertex` has taken, when it has.
    fn taken(store: &Store<Toy>, vertex: Vertex) -> Option<Value> {
        match store.decision(vertex)? {
            Decision::Value(entry) => Some(*store.value(entry)),
            Decision::Refused => None,
        }
    }

    #[test]
    fn a_vertex_becomes_the_join_of_what_goes_into_it() {
        let (toy, mut store, mut levels, open) = one_open();
        let exclusive =
            store.add_valued_vertex(&toy, Value::Reference(Mode::Exclusive), Vec::new());
        let shared = store.add_valued_vertex(&toy, Value::Reference(Mode::Shared), Vec::new());
        store.relate(&toy, exclusive, Flow, open, 0);
        store.relate(&toy, shared, Flow, open, 1);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Reference(Mode::Shared)));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_vertex_with_nothing_going_into_it_becomes_where_it_goes() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        store.relate(&toy, open, Flow, number, 0);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_vertex_nothing_is_recorded_at_becomes_what_the_last_level_says() {
        let (toy, mut store, mut levels, open) = one_open();
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Unit));
    }

    #[test]
    fn a_vertex_the_same_as_a_value_takes_that_value() {
        let (toy, mut store, mut levels, open) = one_open();
        let pair = store.add_valued_vertex(&toy, Value::Pair, Vec::new());
        store.relate_same(&toy, open, pair, 0);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Pair));
    }

    #[test]
    fn two_different_values_to_go_to_are_refused_with_both_origins() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        // Two undecided vertices that are the same, each going to a value of
        // another mode: their constructors agree, their values do not.
        let (left, right) = (store.add_vertex(0), store.add_vertex(0));
        let exclusive =
            store.add_valued_vertex(&toy, Value::Reference(Mode::Exclusive), Vec::new());
        let shared = store.add_valued_vertex(&toy, Value::Reference(Mode::Shared), Vec::new());
        store.relate(&toy, left, Flow, exclusive, 3);
        store.relate(&toy, right, Flow, shared, 4);
        store.relate_same(&toy, left, right, 5);
        let one = store.merge_vertices(left, right).expect("the two were two");
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, one));
        assert_eq!(store.decision(one), Some(Decision::Refused));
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
        let refused = store.add_vertex(0);
        store.record_refused(refused);
        store.relate(&toy, refused, Flow, open, 0);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(store.decision(open), Some(Decision::Refused));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_relation_whose_ends_clashed_is_absorbed_without_a_second_refusal() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        let pair = store.add_valued_vertex(&toy, Value::Pair, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        store.relate(&toy, pair, Flow, open, 1);
        assert_eq!(store.take_refusals().len(), 1);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(store.decision(open), Some(Decision::Refused));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_vertex_does_not_wait_for_a_rule_that_can_only_bring_what_it_will_not_read() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        // The rule may still bring where the vertex goes; what goes into it
        // has arrived, and that is read first.
        store.defer_rule(Idle(1), vec![(open, UPPER)]);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_vertex_waits_for_a_rule_that_can_bring_what_it_reads() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        let rule = store.defer_rule(Idle(1), vec![(open, LOWER)]);
        assert!(!judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            open
        ));
        assert_eq!(levels.at(open), 0);
        // A rule that fails would have brought what the vertex reads.
        store.fail_rule(rule);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(store.decision(open), Some(Decision::Refused));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_vertex_with_nothing_going_in_waits_at_the_next_level_for_where_it_goes() {
        let (toy, mut store, mut levels, open) = one_open();
        let rule = store.defer_rule(Idle(1), vec![(open, UPPER)]);
        assert!(!judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            open
        ));
        assert_eq!(levels.at(open), 1);
        store.begin_firing(rule);
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        store.relate(&toy, open, Flow, number, 0);
        store.end_firing();
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_failed_rule_that_would_have_brought_what_is_not_read_changes_nothing() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        store.relate(&toy, number, Flow, open, 0);
        let rule = store.defer_rule(Idle(1), vec![(open, UPPER)]);
        store.fail_rule(rule);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_vertex_waits_for_an_undecided_vertex_that_goes_into_it() {
        let (toy, mut store, mut levels, open) = one_open();
        let lower = store.add_vertex(0);
        store.relate(&toy, lower, Flow, open, 0);
        assert!(!judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            open
        ));
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        store.relate(&toy, number, Flow, lower, 1);
        assert!(judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            lower
        ));
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_relation_from_a_vertex_to_itself_is_not_read() {
        let (toy, mut store, mut levels, open) = one_open();
        store.relate(&toy, open, Flow, open, 0);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Unit));
        // Such a labelled relation asks nothing of the vertex.
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_relation_that_asks_something_of_the_vertex_at_both_its_ends_keeps_it_waiting() {
        use crate::graph::toy::Cast;
        let (toy, mut store, mut levels, open) = one_open();
        store.relate(&toy, open, Cast, open, 0);
        assert!(!judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            open
        ));
        assert_eq!(levels.at(open), 0);
        assert_eq!(store.decision(open), None);
        assert!(store.take_refusals().is_empty());
    }
}

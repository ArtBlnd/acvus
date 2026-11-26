//! Judging a vertex: saying what value an undecided vertex takes, once what
//! it reads has all arrived.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided* until it is
//!   *decided*: it *takes a value*.
//! - A *level* is a number below the number of levels there are: those at
//!   which the domain declares a kind to be read, and one after them, the
//!   *last*. An undecided vertex is *at* a level, and *reads* at it some of
//!   the relations it is an end of.
//! - What a vertex reads *has arrived* at a level when nothing that it
//!   would read at that level or a lower one may still be brought to it.
//!   What a relation brings to a vertex may still be brought there while
//!   the vertex at its other end is undecided, so every relation the vertex
//!   reads there then has a decided vertex at its other end.
//!
//! # Operations
//!
//! - `judge_vertex` says what value an undecided vertex takes, where what
//!   it reads has arrived. It records nothing.
//! - `judge_and_record_vertex` does that and records the value.
//!
//! # What holds
//!
//! 1. `judge_vertex` answers a value only at a level at which what the
//!    vertex reads has arrived, and answers nothing otherwise.
//! 2. There the domain is asked to decide the vertex at that level from its
//!    contents and from what it reads. If it answers a value, that is the
//!    answer. If it answers that the next level is to be asked, the vertex
//!    is put at the next level and the same is tried there.
//! 3. The domain is asked about a vertex at a level at most once while
//!    the vertex stays at that level, and at the last level it is asked
//!    the question that has no "next level" for an answer.
//! 4. Whatever the domain answers is the answer. Nothing here looks at the
//!    value: that a value says something is wrong is not known here.
//! 5. `judge_vertex` changes nothing but the level the vertex is at, which
//!    it only raises.
//! 6. What `judge_vertex` answered for a vertex stays what it would answer
//!    for as long as the vertex is undecided: nothing it read can change,
//!    and nothing more that it reads can be brought to it.
//! 7. `judge_and_record_vertex` answers whether it recorded a value.
//!
//! # Panics
//!
//! The vertex is decided.

use crate::declared::levels as level_count;
use crate::domain::{Domain, Verdict};
use crate::graph::store::{Store, Vertex};
use crate::solve::ready::{Levels, Ready, readiness};

/// The value the undecided vertex `vertex` takes, where what it reads has
/// arrived.
///
/// # Panics
/// `vertex` is decided.
pub fn judge_vertex<D>(
    store: &Store<D>,
    domain: &D,
    levels: &mut Levels,
    vertex: Vertex,
) -> Option<D::Value>
where
    D: Domain,
{
    let vertex = store.named(vertex);
    loop {
        let level = levels.at(vertex);
        let Ready::Inputs(inputs) = readiness(store, vertex, level) else {
            return None;
        };
        let Some(contents) = store.contents(vertex) else {
            panic!("a vertex that is judged is undecided");
        };
        if level + 1 == level_count::<D>() {
            return Some(domain.decide_vertex_at_last(contents, &inputs));
        }
        if let Verdict::Value(value) = domain.decide_vertex(level, contents, &inputs) {
            return Some(value);
        }
        levels.set(vertex, level + 1);
    }
}

/// Judges the undecided vertex `vertex` and, where there is a value for it,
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
    let Some(value) = judge_vertex(store, domain, levels, vertex) else {
        return false;
    };
    store.record_value(domain, vertex, value);
    true
}

#[cfg(test)]
mod tests {
    use super::judge_and_record_vertex;
    use crate::graph::store::{Store, Vertex};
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
        store.decision(vertex).map(|entry| *store.value(entry))
    }

    #[test]
    fn a_vertex_becomes_the_join_of_what_goes_into_it() {
        let (toy, mut store, mut levels, open) = one_open();
        let exclusive =
            store.add_valued_vertex(&toy, Value::Reference(Mode::Exclusive), Vec::new());
        let shared = store.add_valued_vertex(&toy, Value::Reference(Mode::Shared), Vec::new());
        store.relate(&toy, exclusive, Flow, open);
        store.relate(&toy, shared, Flow, open);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Reference(Mode::Shared)));
    }

    #[test]
    fn a_vertex_with_nothing_going_into_it_becomes_where_it_goes() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        store.relate(&toy, open, Flow, number);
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
        store.relate_same(&toy, open, pair);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Pair));
    }

    #[test]
    fn a_vertex_that_goes_to_two_different_values_takes_what_the_domain_says_of_both() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        // Two undecided vertices that are the same, each going to a value of
        // another mode: their constructors agree, their values do not.
        let (left, right) = (store.add_vertex(0), store.add_vertex(0));
        let exclusive =
            store.add_valued_vertex(&toy, Value::Reference(Mode::Exclusive), Vec::new());
        let shared = store.add_valued_vertex(&toy, Value::Reference(Mode::Shared), Vec::new());
        store.relate(&toy, left, Flow, exclusive);
        store.relate(&toy, right, Flow, shared);
        store.relate_same(&toy, left, right);
        let one = store.merge_vertices(left, right).expect("the two were two");
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, one));
        // The domain is given both, and says what is wrong as a value.
        assert_eq!(taken(&store, one), Some(Value::Wrong));
    }

    #[test]
    fn a_vertex_does_not_wait_for_a_rule_that_can_only_bring_what_it_will_not_read() {
        let (toy, mut store, mut levels, open) = one_open();
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        store.relate(&toy, number, Flow, open);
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
        store.relate(&toy, number, Flow, open);
        let rule = store.defer_rule(Idle(1), vec![(open, LOWER)]);
        assert!(!judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            open
        ));
        assert_eq!(levels.at(open), 0);
        // The rule fires and brings nothing more.
        store.fire_rule(&toy, rule, Vec::new());
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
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
        store.relate(&toy, open, Flow, number);
        store.end_firing();
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_vertex_waits_for_an_undecided_vertex_that_goes_into_it() {
        let (toy, mut store, mut levels, open) = one_open();
        let lower = store.add_vertex(0);
        store.relate(&toy, lower, Flow, open);
        assert!(!judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            open
        ));
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        store.relate(&toy, number, Flow, lower);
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
        store.relate(&toy, open, Flow, open);
        assert!(judge_and_record_vertex(&mut store, &toy, &mut levels, open));
        assert_eq!(taken(&store, open), Some(Value::Unit));
        // Such a labelled relation asks nothing of the vertex.
    }

    #[test]
    fn a_relation_that_asks_something_of_the_vertex_at_both_its_ends_keeps_it_waiting() {
        use crate::graph::toy::Cast;
        let (toy, mut store, mut levels, open) = one_open();
        store.relate(&toy, open, Cast, open);
        assert!(!judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            open
        ));
        assert_eq!(levels.at(open), 0);
        assert_eq!(store.decision(open), None);
    }
}

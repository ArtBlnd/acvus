//! Running: going from one rest to the next until nothing is left.
//!
//! # Terms
//!
//! - A *vertex* is *undecided* until it is *decided*: it takes a value or is
//!   refused. A *rule* is *deferred* until it fires or fails. A *class* is
//!   the vertices whose shared constructors are kept as one; its shared
//!   constructor is unknown until it is known.
//! - Something is *left* while a vertex is undecided, a rule is deferred, or
//!   the shared constructor of a class is unknown.
//! - *Recording goes on* while a deferred rule has been woken and not yet
//!   been asked what it does next. Recording *is at rest* when no rule has.
//! - A *judgment* is one of four: of the rings, that their vertices are one
//!   vertex or cannot take values; of the undecided vertices whose inputs have
//!   arrived, the decision of each; of the classes to which no constructor can
//!   come, that they have none; of the knots, that a rule of them goes on
//!   with less or that they are refused. Each is made of everything it
//!   applies to at once.
//! - A *round* is: recording goes on until it is at rest; then the first of
//!   the four judgments, in that order, that changes something is made.
//!
//! # Operation
//!
//! `run` makes rounds until a round changes nothing, or until it has made as
//! many as it was allowed.
//!
//! # What holds
//!
//! 1. A judgment is made only of a state in which recording is at rest, and
//!    what it decides, makes one, closes or refuses is applied before
//!    recording goes on. No vertex is decided, no two are made one, and no
//!    class is closed, in any other way.
//! 2. The decision of a vertex is judged of the state the round came to rest
//!    in: all the undecided vertices whose inputs had arrived in that state are
//!    decided in that round, and no other.
//! 3. A judgment is made only where each one before it, in the order above,
//!    changes nothing in that state: vertices are decided only when there
//!    is no ring to deal with, and knots are dealt with only when nothing
//!    else can go on.
//! 4. `run` answers that it finished only when nothing is left.
//! 5. Every round but the last makes a rule fire or fail, decides a
//!    vertex, makes two vertices one, raises the level a vertex is at,
//!    or closes a class.
//!
//! # Why a round that changes nothing leaves nothing
//!
//! In such a round recording is at rest and no judgment changes anything.
//! The last judgment changes something whenever something is left: where
//! every thing left waits for another, some of them wait for one another,
//! and those are dealt with. So nothing is left. This module checks it.
//!
//! # What is not kept
//!
//! That rounds come to an end. A vertex that takes a value has parts,
//! which are new vertices, and a rule that fires may defer a rule; neither
//! is bounded here. `run` is given a number of rounds and answers that it
//! did not finish when it has made that many.
//!
//! # Panics
//!
//! A round changes nothing and something is left.

use crate::domain::Domain;
use crate::graph::rule::Stage;
use crate::graph::store::{RuleId, Store, Vertex, Waiter};
use crate::solve::classes::close_classes;
use crate::solve::judge::{judge_vertex, record_judged};
use crate::solve::knots::resolve_knots;
use crate::solve::poll::{Polled, poll_rule};
use crate::solve::ready::Levels;
use crate::solve::rings::resolve_rings;
use acvus_utils::LocalIdOps;

/// How `run` ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ran {
    /// A round changed nothing: nothing is left.
    Finished,
    /// As many rounds were made as were allowed, and the last changed
    /// something.
    OutOfRounds,
}

/// The order in which things that are done at once are taken. What `run`
/// leaves does not depend on it where no refusal is met.
pub trait Order {
    /// Puts `items` in the order they are to be taken in.
    fn arrange<T>(&mut self, items: &mut [T]);
}

/// The order things are listed in.
pub struct AsListed;

impl Order for AsListed {
    fn arrange<T>(&mut self, _: &mut [T]) {}
}

/// Asks every rule that was woken what it does next. Answers whether a rule
/// fired, failed or was refused: whether recording went on.
fn poll_woken_rules<D, O>(store: &mut Store<D>, domain: &D, order: &mut O) -> bool
where
    D: Domain,
    O: Order,
{
    let mut woken: Vec<RuleId> = store
        .take_woken()
        .into_iter()
        .map(|waiter| match waiter {
            Waiter::Rule(rule) => rule,
            Waiter::Relation(_) => panic!("only rules are woken"),
        })
        .collect();
    order.arrange(&mut woken);
    let mut went_on = false;
    for rule in woken {
        let polled = poll_rule(store, domain, rule);
        went_on |= matches!(polled, Polled::Fired | Polled::Failed | Polled::Refused);
    }
    went_on
}

/// Decides every undecided vertex whose inputs have arrived. Answers whether a
/// vertex was decided or the level of one was raised.
fn decide_ready_vertices<D, O>(
    store: &mut Store<D>,
    domain: &D,
    levels: &mut Levels,
    order: &mut O,
) -> bool
where
    D: Domain,
    O: Order,
{
    let mut decided = Vec::new();
    let mut raised = false;
    for index in 0..store.vertex_count() {
        let vertex = Vertex::from_raw(index);
        if store.named(vertex) != vertex || store.decision(vertex).is_some() {
            continue;
        }
        let level = levels.at(vertex);
        match judge_vertex(store, domain, levels, vertex) {
            Some(judged) => decided.push((vertex, judged)),
            None => raised |= levels.at(vertex) != level,
        }
    }
    order.arrange(&mut decided);
    let went_on = raised || !decided.is_empty();
    for (vertex, judged) in decided {
        assert!(
            store.named(vertex) == vertex && store.decision(vertex).is_none(),
            "deciding one vertex decides no other of the same round"
        );
        record_judged(store, domain, vertex, judged);
    }
    went_on
}

/// Whether anything is left.
fn anything_left<D>(store: &Store<D>) -> bool
where
    D: Domain,
{
    let vertices = (0..store.vertex_count()).map(Vertex::from_raw);
    let rules = (0..store.rule_count()).map(RuleId::from_raw);
    vertices.clone().any(|vertex| {
        store.decision(vertex).is_none() || store.shared_constructor(vertex).is_none()
    }) || rules
        .clone()
        .any(|rule| store.stage(rule) == Stage::Deferred)
}

/// Makes rounds until one changes nothing, or until `rounds` were made.
///
/// # Panics
/// A round changes nothing and something is left.
pub fn run<D>(store: &mut Store<D>, domain: &D, levels: &mut Levels, rounds: usize) -> Ran
where
    D: Domain,
{
    run_in(store, domain, levels, rounds, &mut AsListed)
}

/// `run`, taking what is done at once in the order `order` gives.
pub fn run_in<D, O>(
    store: &mut Store<D>,
    domain: &D,
    levels: &mut Levels,
    rounds: usize,
    order: &mut O,
) -> Ran
where
    D: Domain,
    O: Order,
{
    for _ in 0..rounds {
        let went_on = poll_woken_rules(store, domain, order)
            || resolve_rings(store, levels)
            || decide_ready_vertices(store, domain, levels, order)
            || close_classes(store)
            || resolve_knots(store, domain, levels);
        if !went_on {
            assert!(
                !anything_left(store),
                "a round that changes nothing leaves nothing"
            );
            return Ran::Finished;
        }
    }
    Ran::OutOfRounds
}

#[cfg(test)]
mod tests {
    use super::{Order, Ran, run, run_in};
    use crate::graph::store::{Decision, Store, Vertex};
    use crate::graph::toy::{
        CAST, Cast, Choose, Flow, LOWER, Mirror, Mode, Pick, Toy, UPPER, Value,
    };
    use crate::sample::Sample;
    use crate::solve::ready::Levels;
    use crate::structure::pending::Kinds;
    use acvus_utils::LocalIdOps;

    /// An order drawn from a seed.
    struct Shuffled(Sample);

    impl Order for Shuffled {
        fn arrange<T>(&mut self, items: &mut [T]) {
            for last in (1..items.len()).rev() {
                items.swap(last, self.0.below(last + 1));
            }
        }
    }

    /// What is left to see of a run: what each of the first `vertices`
    /// vertices is, and the refusals that were met, each as its cause and
    /// its origins in order, in order.
    fn seen(store: &mut Store<Toy>, vertices: usize) -> (Vec<String>, Vec<String>) {
        let decisions = (0..vertices)
            .map(|index| match store.decision(Vertex::from_raw(index)) {
                Some(Decision::Value(entry)) => format!("{:?}", store.value(entry)),
                Some(Decision::Refused) => "refused".to_string(),
                None => "undecided".to_string(),
            })
            .collect();
        let mut refusals: Vec<String> = store
            .take_refusals()
            .into_iter()
            .map(|met| {
                let mut origins = met.origins;
                origins.sort_unstable();
                format!("{:?} {origins:?}", met.cause)
            })
            .collect();
        refusals.sort();
        (decisions, refusals)
    }

    /// Records a small program into a new store, and answers how many
    /// vertices it made itself.
    type Program = fn(&mut Store<Toy>) -> usize;

    /// The small programs the tests run.
    const PROGRAMS: [(&str, Program); 9] = [
        ("what goes in decides", |store| {
            let (first, second) = (store.add_vertex(0), store.add_vertex(0));
            let exclusive =
                store.add_valued_vertex(&Toy, Value::Reference(Mode::Exclusive), Vec::new());
            let shared = store.add_valued_vertex(&Toy, Value::Reference(Mode::Shared), Vec::new());
            store.relate(&Toy, exclusive, Flow, first, 0);
            store.relate(&Toy, shared, Flow, first, 1);
            store.relate(&Toy, first, Flow, second, 2);
            4
        }),
        ("two that go into each other", |store| {
            let (left, right, lower) = (
                store.add_vertex(0),
                store.add_vertex(0),
                store.add_vertex(0),
            );
            let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
            store.relate(&Toy, left, Flow, right, 0);
            store.relate(&Toy, right, Flow, left, 1);
            store.relate(&Toy, lower, Flow, left, 2);
            store.relate(&Toy, number, Flow, right, 3);
            4
        }),
        ("a vertex inside what goes into it", |store| {
            let (vertex, part) = (store.add_vertex(0), store.add_vertex(0));
            let boxed = store.add_valued_vertex(&Toy, Value::Boxed, vec![(0, part)]);
            store.relate(&Toy, vertex, Flow, part, 1);
            store.relate(&Toy, boxed, Flow, vertex, 2);
            3
        }),
        ("a vertex that waits for itself", |store| {
            let (vertex, behind) = (store.add_vertex(0), store.add_vertex(0));
            store.relate(&Toy, vertex, Cast, vertex, 4);
            store.relate(&Toy, vertex, Flow, behind, 5);
            2
        }),
        ("a rule that reads what its result goes into", |store| {
            let (read, result) = (store.add_vertex(0), store.add_vertex(0));
            store.relate(&Toy, result, Flow, read, 1);
            let roles = vec![(read, Kinds::NONE), (result, LOWER.with(CAST))];
            store.defer_rule(Choose(7), roles);
            2
        }),
        ("a rule that goes on without one answer", |store| {
            let (read, result) = (store.add_vertex(0), store.add_vertex(0));
            let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
            store.relate(&Toy, result, Flow, read, 1);
            let roles = vec![(read, Kinds::NONE), (result, LOWER), (number, Kinds::NONE)];
            store.defer_rule(Pick(7), roles);
            3
        }),
        ("a value written anew, part by part", |store| {
            let (read, result, inner) = (
                store.add_vertex(0),
                store.add_vertex(0),
                store.add_vertex(0),
            );
            let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
            let outer =
                store.add_valued_vertex(&Toy, Value::Reference(Mode::Shared), vec![(0, inner)]);
            store.relate(&Toy, number, Flow, inner, 1);
            store.relate(&Toy, outer, Flow, read, 2);
            store.defer_rule(Mirror(7), vec![(read, Kinds::NONE), (result, LOWER)]);
            5
        }),
        (
            "two ready vertices and a ring one of them closes",
            |store| {
                let p = store.add_vertex(0);
                let m = store.add_valued_vertex(&Toy, Value::Pair, vec![(0, p)]);
                let q = store.add_vertex(0);
                let k = store.add_valued_vertex(&Toy, Value::Pair, vec![(0, q)]);
                let (a, b) = (store.add_vertex(0), store.add_vertex(0));
                store.relate(&Toy, m, Flow, b, 1);
                store.relate(&Toy, b, Flow, q, 2);
                store.relate(&Toy, k, Flow, a, 3);
                store.relate(&Toy, a, Flow, m, 4);
                6
            },
        ),
        ("a rule behind a knot", |store| {
            let (vertex, recorded) = (store.add_vertex(0), store.add_vertex(0));
            store.relate(&Toy, vertex, Cast, vertex, 4);
            let roles = vec![(vertex, UPPER), (recorded, LOWER)];
            store.defer_rule(crate::graph::toy::First(9), roles);
            2
        }),
    ];

    fn ran(program: Program) -> (Vec<String>, Vec<String>) {
        let mut store = Store::<Toy>::new();
        let vertices = program(&mut store);
        let mut levels = Levels::new();
        assert_eq!(run(&mut store, &Toy, &mut levels, 200), Ran::Finished);
        seen(&mut store, vertices)
    }

    fn all(decisions: &[&str]) -> Vec<String> {
        decisions
            .iter()
            .map(|decision| decision.to_string())
            .collect()
    }

    #[test]
    fn each_program_ends_as_it_should() {
        let exclusive = "Reference(Exclusive)";
        let shared = "Reference(Shared)";
        let expected: [(Vec<String>, Vec<String>); 9] = [
            (all(&[shared, shared, exclusive, shared]), all(&[])),
            (all(&["Number", "Number", "Number", "Number"]), all(&[])),
            (
                all(&["refused", "refused", "Boxed"]),
                all(&["Endless [1, 2]"]),
            ),
            (all(&["refused", "refused"]), all(&["Deadlock [4]"])),
            (all(&["refused", "refused"]), all(&["Deadlock [7]"])),
            (all(&["Number", "Number", "Number"]), all(&[])),
            (all(&[shared, shared, "Number", "Number", shared]), all(&[])),
            (
                all(&["refused", "Pair", "refused", "Pair", "Pair", "Pair"]),
                all(&["Endless [1, 2, 3, 4]"]),
            ),
            (all(&["refused", "refused"]), all(&["Deadlock [4]"])),
        ];
        for ((name, program), expected) in PROGRAMS.into_iter().zip(expected) {
            assert_eq!(ran(program), expected, "{name}");
        }
    }

    #[test]
    fn what_is_left_to_see_does_not_depend_on_the_order_things_are_taken_in() {
        for (name, program) in PROGRAMS {
            let in_order = ran(program);
            for seed in 0..200 {
                let mut store = Store::<Toy>::new();
                let vertices = program(&mut store);
                let mut levels = Levels::new();
                let mut order = Shuffled(Sample::new(seed));
                let ended = run_in(&mut store, &Toy, &mut levels, 200, &mut order);
                assert_eq!(ended, Ran::Finished, "{name}, seed {seed}");
                assert_eq!(seen(&mut store, vertices), in_order, "{name}, seed {seed}");
            }
        }
    }

    #[test]
    fn a_value_written_anew_into_its_own_part_does_not_come_to_an_end() {
        // What is read is a reference; the rule writes it anew, and what it
        // wrote goes into the part of what was read.
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let part = store.add_vertex(0);
        let outer = store.add_valued_vertex(&Toy, Value::Reference(Mode::Shared), vec![(0, part)]);
        let (read, written) = (store.add_vertex(0), store.add_vertex(0));
        store.relate(&Toy, outer, Flow, read, 1);
        store.relate(&Toy, written, Flow, part, 2);
        store.defer_rule(Mirror(7), vec![(read, Kinds::NONE), (written, LOWER)]);
        assert_eq!(run(&mut store, &Toy, &mut levels, 300), Ran::OutOfRounds);
        assert!(store.take_refusals().is_empty());
        assert!(store.vertex_count() > 100);
    }

    #[test]
    fn nothing_recorded_is_finished_at_once() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        assert_eq!(run(&mut store, &Toy, &mut levels, 1), Ran::Finished);
    }

    #[test]
    fn a_refusal_of_the_domain_is_met_where_the_vertex_is_decided() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let open = store.add_vertex(0);
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        let exclusive =
            store.add_valued_vertex(&Toy, Value::Reference(Mode::Exclusive), Vec::new());
        let shared = store.add_valued_vertex(&Toy, Value::Reference(Mode::Shared), Vec::new());
        let (left, right) = (store.add_vertex(0), store.add_vertex(0));
        store.relate(&Toy, number, Flow, open, 0);
        store.relate(&Toy, left, Flow, exclusive, 3);
        store.relate(&Toy, right, Flow, shared, 4);
        store.relate_same(&Toy, left, right, 5);
        assert_eq!(run(&mut store, &Toy, &mut levels, 50), Ran::Finished);
        let (decisions, refusals) = seen(&mut store, 1);
        assert_eq!(decisions, all(&["Number"]));
        let [refusal] = refusals.as_slice() else {
            panic!("one refusal is met");
        };
        assert!(refusal.starts_with("Domain(") && refusal.ends_with("[3, 4]"));
        assert_eq!(store.decision(left), Some(Decision::Refused));
    }

    #[test]
    fn a_round_decides_what_had_arrived_when_it_came_to_rest_and_no_more() {
        // Once with the vertex that is decided first made first, and once
        // with it made second.
        for first_made_first in [true, false] {
            let mut store = Store::<Toy>::new();
            let mut levels = Levels::new();
            let (one, other) = (store.add_vertex(0), store.add_vertex(0));
            let (first, second) = if first_made_first {
                (one, other)
            } else {
                (other, one)
            };
            let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
            store.relate(&Toy, number, Flow, first, 0);
            store.relate(&Toy, first, Flow, second, 1);
            // One round: what goes into the second vertex had not arrived
            // when the round came to rest.
            assert_eq!(run(&mut store, &Toy, &mut levels, 1), Ran::OutOfRounds);
            assert!(matches!(store.decision(first), Some(Decision::Value(_))));
            assert_eq!(store.decision(second), None);
            assert_eq!(run(&mut store, &Toy, &mut levels, 10), Ran::Finished);
            assert!(matches!(store.decision(second), Some(Decision::Value(_))));
        }
    }

    #[test]
    fn no_vertex_is_decided_in_a_round_in_which_a_rule_went_on() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        // A vertex whose inputs have arrived, and a rule that fires as
        // soon as it is asked.
        let open = store.add_vertex(0);
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        store.relate(&Toy, number, Flow, open, 0);
        let elsewhere = store.add_vertex(0);
        let rule = store.defer_rule(crate::graph::toy::Idle(1), vec![(elsewhere, UPPER)]);
        // The first round is the rule going on; the vertex is decided in
        // the next, when recording is at rest.
        assert_eq!(run(&mut store, &Toy, &mut levels, 1), Ran::OutOfRounds);
        assert_eq!(store.stage(rule), crate::graph::rule::Stage::Done);
        assert_eq!(store.decision(open), None);
        assert_eq!(run(&mut store, &Toy, &mut levels, 1), Ran::OutOfRounds);
        assert!(matches!(store.decision(open), Some(Decision::Value(_))));
        assert_eq!(run(&mut store, &Toy, &mut levels, 10), Ran::Finished);
    }
}

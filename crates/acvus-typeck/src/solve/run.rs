//! Running: going from one rest to the next until nothing is left, or until
//! what is recorded is found to have no answer.
//!
//! # Terms
//!
//! - A *vertex* is *undecided* until it is *decided*: it takes a value. A
//!   *rule* is *deferred* until it fires. A *class* is the vertices whose
//!   shared constructors are kept as one; its shared constructor is unknown
//!   until it is known.
//! - Something is *left* while a vertex is undecided, a rule is deferred, or
//!   the shared constructor of a class is unknown.
//! - *Recording goes on* while a deferred rule has been woken and not yet
//!   been asked what it does next. Recording *is at rest* when no rule has.
//! - A *cycle* is some vertices, classes and rules for which there is no
//!   answer: a value would hold itself as a part, or none of them can be
//!   decided, known or fired before another of them is.
//! - A *judgment* is one of four: of the rings, that their vertices are one
//!   vertex, or that they are cycles; of the undecided vertices whose inputs
//!   have arrived, the value each takes; of the classes to which no
//!   constructor can come, that they have none; of the knots, that a rule
//!   of them goes on with less, or that they are cycles. Each is made of
//!   everything it applies to at once.
//! - A *round* is: recording goes on until it is at rest; then the first of
//!   the four judgments, in that order, that changes something or finds a
//!   cycle is made.
//!
//! # Operation
//!
//! `run` makes rounds until a round changes nothing, until a judgment finds
//! a cycle, or until it has made as many rounds as it was allowed.
//!
//! # What holds
//!
//! 1. A judgment is made only of a state in which recording is at rest, and
//!    what it decides, makes one or closes is applied before recording goes
//!    on. No vertex is decided, no two are made one, and no class is closed,
//!    in any other way.
//! 2. The value a vertex takes is judged of the state the round came to
//!    rest in: all the undecided vertices whose inputs had arrived in that
//!    state are decided in that round, and no other.
//! 3. A judgment is made only where each one before it, in the order above,
//!    changes nothing in that state: vertices are decided only when there
//!    is no ring to deal with, and knots are dealt with only when nothing
//!    else can go on.
//! 4. `run` answers that it finished only when nothing is left.
//! 5. Where a judgment finds a cycle, `run` stops at once and answers with
//!    every cycle that judgment found in that state. Nothing is recorded of
//!    them: what was decided before stays decided, and what was not stays
//!    undecided.
//! 6. Every round after which `run` goes on makes a rule fire, decides a
//!    vertex, makes two vertices one, raises the level a vertex is at, or
//!    closes a class.
//! 7. Nothing here, and nothing it calls, knows of a value that it says
//!    something is wrong. A run that finished has given every vertex the
//!    value the domain answered for it.
//! 8. To find the undecided vertices whose inputs have arrived, only those
//!    that were stirred since vertices were last judged are looked at. No
//!    other vertex can be one of them: what a vertex reads comes to have all
//!    arrived only by one of the changes that stir it.
//!
//! # Why a round that changes nothing and finds no cycle leaves nothing
//!
//! In such a round recording is at rest and no judgment changes anything.
//! Where something is left, every thing left waits for another, so some of
//! them wait for one another; of those the last judgment either has a rule
//! go on or finds a cycle. So nothing is left. This module checks it.
//!
//! # What the keys in a cycle depend on
//!
//! A vertex or a relation that was made while solving has a key that
//! depends on the order in which things were taken. The cycles found do
//! not: taken in another order, they are of the same vertices, where a
//! vertex made while solving is told apart by what it is a part of.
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
//! A round changes nothing, finds no cycle, and something is left. In a
//! build that checks itself, also: a vertex whose inputs have arrived was
//! not stirred. That check looks at every vertex, each time vertices are
//! judged.

use crate::domain::Domain;
use crate::graph::rule::Stage;
use crate::graph::store::{RuleId, Store, Vertex, Waiter};
use crate::solve::classes::close_classes;
use crate::solve::cycle::Cycle;
use crate::solve::judge::judge_vertex;
use crate::solve::knots::resolve_knots;
use crate::solve::poll::{Polled, poll_rule};
use crate::solve::ready::{Levels, Ready, readiness};
use crate::solve::rings::resolve_rings;
use acvus_utils::LocalIdOps;

/// How `run` ended.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Ran {
    /// A round changed nothing: nothing is left.
    Finished,
    /// As many rounds were made as were allowed, and the last changed
    /// something.
    OutOfRounds,
    /// What is recorded has no answer: these are the cycles found in the
    /// state the last round came to rest in. Nothing was decided of them.
    NoAnswer(Vec<Cycle>),
}

/// The order in which things that are done at once are taken. What `run`
/// answers and leaves does not depend on it, but for the keys of the
/// vertices and relations that are made on the way.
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
/// fired: whether recording went on.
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
        went_on |= polled == Polled::Fired;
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
    // Only a vertex that was stirred can have come to have its inputs
    // arrive; the others are as they were when they were last looked at.
    let mut stirred: Vec<Vertex> = store
        .take_stirred()
        .into_iter()
        .map(|vertex| store.named(vertex))
        .filter(|&vertex| store.decision(vertex).is_none())
        .collect();
    stirred.sort_unstable_by_key(|vertex| vertex.to_raw());
    stirred.dedup();

    let mut judged = Vec::new();
    let mut raised = false;
    for &vertex in &stirred {
        let level = levels.at(vertex);
        match judge_vertex(store, domain, levels, vertex) {
            Some(value) => judged.push((vertex, value)),
            None => raised |= levels.at(vertex) != level,
        }
    }
    if cfg!(debug_assertions) {
        for index in 0..store.vertex_count() {
            let vertex = Vertex::from_raw(index);
            let looked_at = store.named(vertex) != vertex
                || store.decision(vertex).is_some()
                || stirred.contains(&vertex);
            let waits = matches!(readiness(store, vertex, levels.at(vertex)), Ready::NotYet);
            assert!(
                looked_at || waits,
                "a vertex whose inputs have arrived was stirred"
            );
        }
    }
    order.arrange(&mut judged);
    let went_on = raised || !judged.is_empty();
    for (vertex, value) in judged {
        assert!(
            store.named(vertex) == vertex && store.decision(vertex).is_none(),
            "deciding one vertex decides no other of the same round"
        );
        store.record_value(domain, vertex, value);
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
        if poll_woken_rules(store, domain, order) {
            continue;
        }
        match resolve_rings(store, levels) {
            Err(cycles) => return Ran::NoAnswer(cycles),
            Ok(true) => continue,
            Ok(false) => {}
        }
        if decide_ready_vertices(store, domain, levels, order) || close_classes(store) {
            continue;
        }
        match resolve_knots(store, domain, levels) {
            Err(cycles) => return Ran::NoAnswer(cycles),
            Ok(true) => continue,
            Ok(false) => {}
        }
        assert!(
            !anything_left(store),
            "a round that changes nothing leaves nothing"
        );
        return Ran::Finished;
    }
    Ran::OutOfRounds
}

#[cfg(test)]
mod tests {
    use super::{Order, Ran, run, run_in};
    use crate::graph::store::{Store, Vertex};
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
    /// vertices is.
    fn seen(store: &Store<Toy>, vertices: usize) -> Vec<String> {
        (0..vertices)
            .map(|index| match store.decision(Vertex::from_raw(index)) {
                Some(entry) => format!("{:?}", store.value(entry)),
                None => "undecided".to_string(),
            })
            .collect()
    }

    /// A name for `vertex` that does not depend on the order things were
    /// taken in. The key of a vertex made while solving does: so such a
    /// vertex is named by what it is a part of. A vertex the program made,
    /// one of the first `made`, is named by its index, the least where it
    /// is one with others.
    fn name(store: &Store<Toy>, vertex: Vertex, made: usize) -> String {
        let vertex = store.named(vertex);
        let of_program = (0..made).find(|&index| store.named(Vertex::from_raw(index)) == vertex);
        if let Some(index) = of_program {
            return index.to_string();
        }
        for index in 0..store.vertex_count() {
            let above = Vertex::from_raw(index);
            let Some(entry) = store.decision(above) else {
                continue;
            };
            for &(position, part) in store.parts_of(entry) {
                if store.named(part) == vertex {
                    return format!("{}.{position}", name(store, above, made));
                }
            }
        }
        "?".to_string()
    }

    /// How a run ended, with the cycles it was stopped by written out: what
    /// each is through, then its vertices, its classes, each by the least
    /// name of a member, its rules, and its relations, each by its two
    /// ends.
    fn told(ended: &Ran, store: &Store<Toy>, made: usize) -> String {
        let cycles = match ended {
            Ran::Finished => return "finished".to_string(),
            Ran::OutOfRounds => return "out of rounds".to_string(),
            Ran::NoAnswer(cycles) => cycles,
        };
        let sorted = |mut names: Vec<String>| {
            names.sort();
            names.join(" ")
        };
        let mut written: Vec<String> = cycles
            .iter()
            .map(|cycle| {
                let vertices = cycle.vertices.iter();
                let classes = cycle.classes.iter().map(|&class| {
                    let members = store.class_members(class);
                    sorted(members.map(|member| name(store, member, made)).collect())
                        .split(' ')
                        .next()
                        .expect("a class has a member")
                        .to_string()
                });
                let relations = cycle.relations.iter().map(|&relation| {
                    let (source, target) = store.ends(relation);
                    format!(
                        "{}>{}",
                        name(store, source, made),
                        name(store, target, made)
                    )
                });
                format!(
                    "{:?}: vertices [{}], classes [{}], rules {:?}, relations [{}]",
                    cycle.through,
                    sorted(vertices.map(|&vertex| name(store, vertex, made)).collect()),
                    sorted(classes.collect()),
                    cycle
                        .rules
                        .iter()
                        .map(|rule| rule.to_raw())
                        .collect::<Vec<_>>(),
                    sorted(relations.collect()),
                )
            })
            .collect();
        written.sort();
        written.join("; ")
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
            store.relate(&Toy, exclusive, Flow, first);
            store.relate(&Toy, shared, Flow, first);
            store.relate(&Toy, first, Flow, second);
            4
        }),
        ("two that go into each other", |store| {
            let (left, right, lower) = (
                store.add_vertex(0),
                store.add_vertex(0),
                store.add_vertex(0),
            );
            let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
            store.relate(&Toy, left, Flow, right);
            store.relate(&Toy, right, Flow, left);
            store.relate(&Toy, lower, Flow, left);
            store.relate(&Toy, number, Flow, right);
            4
        }),
        ("a vertex inside what goes into it", |store| {
            let (vertex, part) = (store.add_vertex(0), store.add_vertex(0));
            let boxed = store.add_valued_vertex(&Toy, Value::Boxed, vec![(0, part)]);
            store.relate(&Toy, vertex, Flow, part);
            store.relate(&Toy, boxed, Flow, vertex);
            3
        }),
        ("a vertex that waits for itself", |store| {
            let (vertex, behind) = (store.add_vertex(0), store.add_vertex(0));
            store.relate(&Toy, vertex, Cast, vertex);
            store.relate(&Toy, vertex, Flow, behind);
            2
        }),
        ("a rule that reads what its result goes into", |store| {
            let (read, result) = (store.add_vertex(0), store.add_vertex(0));
            store.relate(&Toy, result, Flow, read);
            let roles = vec![(read, Kinds::NONE), (result, LOWER.with(CAST))];
            store.defer_rule(Choose(7), roles);
            2
        }),
        ("a rule that goes on without one answer", |store| {
            let (read, result) = (store.add_vertex(0), store.add_vertex(0));
            let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
            store.relate(&Toy, result, Flow, read);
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
            store.relate(&Toy, number, Flow, inner);
            store.relate(&Toy, outer, Flow, read);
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
                store.relate(&Toy, m, Flow, b);
                store.relate(&Toy, b, Flow, q);
                store.relate(&Toy, k, Flow, a);
                store.relate(&Toy, a, Flow, m);
                6
            },
        ),
        ("a rule behind a knot", |store| {
            let (vertex, recorded) = (store.add_vertex(0), store.add_vertex(0));
            store.relate(&Toy, vertex, Cast, vertex);
            let roles = vec![(vertex, UPPER), (recorded, LOWER)];
            store.defer_rule(crate::graph::toy::First(9), roles);
            2
        }),
    ];

    fn ran(program: Program) -> (String, Vec<String>) {
        let mut store = Store::<Toy>::new();
        let vertices = program(&mut store);
        let mut levels = Levels::new();
        let ended = run(&mut store, &Toy, &mut levels, 200);
        (told(&ended, &store, vertices), seen(&store, vertices))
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
        let finished = "finished";
        let expected: [(&str, Vec<String>); 9] = [
            (finished, all(&[shared, shared, exclusive, shared])),
            (finished, all(&["Number", "Number", "Number", "Number"])),
            (
                "Part: vertices [0 1 2], classes [], rules [], relations [0>1 2>0]",
                all(&["undecided", "undecided", "Boxed"]),
            ),
            (
                "Wait: vertices [0], classes [], rules [], relations [0>0]",
                all(&["undecided", "undecided"]),
            ),
            (
                "Wait: vertices [], classes [0], rules [0], relations []",
                all(&["undecided", "undecided"]),
            ),
            (finished, all(&["Number", "Number", "Number"])),
            (finished, all(&[shared, shared, "Number", "Number", shared])),
            (
                "Part: vertices [0 2 4.0 5 5.0], classes [], rules [], relations [0>5.0 2>4.0 4.0>0 5>2]",
                all(&["undecided", "Pair", "undecided", "Pair", "Pair", "Pair"]),
            ),
            (
                "Wait: vertices [0], classes [], rules [], relations [0>0]",
                all(&["undecided", "undecided"]),
            ),
        ];
        for ((name, program), (ended, decisions)) in PROGRAMS.into_iter().zip(expected) {
            assert_eq!(ran(program), (ended.to_string(), decisions), "{name}");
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
                let left = (told(&ended, &store, vertices), seen(&store, vertices));
                assert_eq!(left, in_order, "{name}, seed {seed}");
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
        store.relate(&Toy, outer, Flow, read);
        store.relate(&Toy, written, Flow, part);
        store.defer_rule(Mirror(7), vec![(read, Kinds::NONE), (written, LOWER)]);
        assert_eq!(run(&mut store, &Toy, &mut levels, 300), Ran::OutOfRounds);
        assert!(store.vertex_count() > 100);
    }

    #[test]
    fn nothing_recorded_is_finished_at_once() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        assert_eq!(run(&mut store, &Toy, &mut levels, 1), Ran::Finished);
    }

    #[test]
    fn what_the_domain_says_is_wrong_is_the_value_of_the_vertex_it_is_decided_at() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let open = store.add_vertex(0);
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        let exclusive =
            store.add_valued_vertex(&Toy, Value::Reference(Mode::Exclusive), Vec::new());
        let shared = store.add_valued_vertex(&Toy, Value::Reference(Mode::Shared), Vec::new());
        let (left, right) = (store.add_vertex(0), store.add_vertex(0));
        store.relate(&Toy, number, Flow, open);
        store.relate(&Toy, left, Flow, exclusive);
        store.relate(&Toy, right, Flow, shared);
        store.relate_same(&Toy, left, right);
        assert_eq!(run(&mut store, &Toy, &mut levels, 50), Ran::Finished);
        assert_eq!(seen(&store, 1), all(&["Number"]));
        // The two that are the same go to two different values.
        let entry = store.decision(left).expect("it was decided");
        assert_eq!(*store.value(entry), Value::Wrong);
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
            store.relate(&Toy, number, Flow, first);
            store.relate(&Toy, first, Flow, second);
            // One round: what goes into the second vertex had not arrived
            // when the round came to rest.
            assert_eq!(run(&mut store, &Toy, &mut levels, 1), Ran::OutOfRounds);
            assert!(store.decision(first).is_some());
            assert_eq!(store.decision(second), None);
            assert_eq!(run(&mut store, &Toy, &mut levels, 10), Ran::Finished);
            assert!(store.decision(second).is_some());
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
        store.relate(&Toy, number, Flow, open);
        let elsewhere = store.add_vertex(0);
        let rule = store.defer_rule(crate::graph::toy::Idle(1), vec![(elsewhere, UPPER)]);
        // The first round is the rule going on; the vertex is decided in
        // the next, when recording is at rest.
        assert_eq!(run(&mut store, &Toy, &mut levels, 1), Ran::OutOfRounds);
        assert_eq!(store.stage(rule), crate::graph::rule::Stage::Done);
        assert_eq!(store.decision(open), None);
        assert_eq!(run(&mut store, &Toy, &mut levels, 1), Ran::OutOfRounds);
        assert!(store.decision(open).is_some());
        assert_eq!(run(&mut store, &Toy, &mut levels, 10), Ran::Finished);
    }

    #[test]
    fn what_a_vertex_takes_does_not_depend_on_the_order_its_relations_were_recorded_in() {
        // Values of three constructors go into one vertex. Whichever is
        // recorded first, the domain is given all three, once.
        for order in [[0usize, 1, 2], [1, 0, 2], [2, 1, 0], [1, 2, 0]] {
            let mut store = Store::<Toy>::new();
            let into = store.add_vertex(0);
            let sources = [
                store.add_valued_vertex(&Toy, Value::Number, Vec::new()),
                store.add_valued_vertex(&Toy, Value::Pair, Vec::new()),
                store.add_valued_vertex(&Toy, Value::Unit, Vec::new()),
            ];
            for at in order {
                store.relate(&Toy, sources[at], Flow, into);
            }
            let mut levels = Levels::new();
            assert_eq!(run(&mut store, &Toy, &mut levels, 50), Ran::Finished);
            assert_eq!(seen(&store, 4), all(&["Wrong", "Number", "Pair", "Unit"]));
            // Nothing but those four was made: no relation was given up, and
            // nothing was handed down as wrong a second time.
            assert_eq!(store.vertex_count(), 4, "{order:?}");
        }
    }

    #[test]
    fn a_value_of_another_constructor_than_the_class_has_is_recorded_like_any_other() {
        // A number is cast into a vertex whose class has the constructor of
        // a pair. The vertex takes the number; what is wrong with that is
        // said by the domain where the two meet.
        let mut store = Store::<Toy>::new();
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        let (cast_to, behind) = (store.add_vertex(0), store.add_vertex(0));
        let pair = store.add_valued_vertex(&Toy, Value::Pair, Vec::new());
        store.relate(&Toy, number, Cast, cast_to);
        store.relate(&Toy, cast_to, Flow, behind);
        store.relate(&Toy, pair, Flow, behind);
        let mut levels = Levels::new();
        assert_eq!(run(&mut store, &Toy, &mut levels, 50), Ran::Finished);
        assert_eq!(seen(&store, 4), all(&["Number", "Number", "Wrong", "Pair"]));
    }

    #[test]
    fn a_vertex_is_looked_at_again_when_what_was_pending_at_it_no_longer_is() {
        // The rule may bring the vertex what it reads, and waits for a
        // constructor that turns out to be absent. Nothing is recorded at
        // the vertex when the rule fires: only its role there is released.
        let mut store = Store::<Toy>::new();
        let (read, recorded, vertex) = (
            store.add_vertex(0),
            store.add_vertex(0),
            store.add_vertex(0),
        );
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        store.relate(&Toy, number, Flow, vertex);
        let roles = vec![(read, Kinds::NONE), (recorded, LOWER), (vertex, LOWER)];
        store.defer_rule(Pick(1), roles);
        let mut levels = Levels::new();
        assert_eq!(run(&mut store, &Toy, &mut levels, 50), Ran::Finished);
        assert_eq!(seen(&store, 3), all(&["Unit", "Wrong", "Number"]));
    }

    #[test]
    fn a_vertex_is_looked_at_again_when_it_is_made_one_with_another() {
        // The lower vertex reads where it goes only at the second level;
        // the two are found to be one after both were looked at.
        let mut store = Store::<Toy>::new();
        let (lower, upper) = (store.add_vertex(0), store.add_vertex(0));
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        store.relate(&Toy, lower, Flow, upper);
        store.relate(&Toy, number, Flow, upper);
        let mut levels = Levels::new();
        assert_eq!(run(&mut store, &Toy, &mut levels, 50), Ran::Finished);
        assert_eq!(seen(&store, 2), all(&["Number", "Number"]));
    }
}

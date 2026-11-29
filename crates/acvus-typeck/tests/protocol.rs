//! How the solver asks a type system: what it hands over, what it takes
//! back, and how often.

use acvus_typeck::{
    ClassId, Decided, Held, Instantiated, Node, Read, Same, Solver, Stage, Step, TypeModel,
};

/// A type system that says nothing of types, and keeps what it was asked.
///
/// A value is a number, and a class is the sum of the numbers that come
/// into it. The signature of a class is its quotient. An instance asks for
/// an id of its own the first two times it is asked; after that it says the
/// class and those ids are one class, which is the sum of the signatures
/// below, unless that sum is nothing, when it waits.
struct Probe;

#[derive(Default)]
struct Asked {
    /// How many nodes `decide` was given, each time it was asked.
    decided: Vec<usize>,
    /// How many where clauses `decide` was given.
    where_clauses: usize,
    /// What an instance had come to and how many ids it was handed, each
    /// time `instantiate` was asked.
    instantiated: Vec<(usize, usize)>,
    /// How many times `generalize` was asked.
    generalized: usize,
}

impl TypeModel for Probe {
    type Domain = ();
    type Quotient = u32;
    type Signature = u32;
    type Instance = usize;
    type WhereClause = u32;
    type Context = Asked;

    fn decide<'g, N>(
        nodes: N,
        where_clause: Option<u32>,
        _: Stage,
        asked: &mut Asked,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Probe>>,
    {
        let (mut given, mut sum) = (0, None);
        for held in nodes {
            given += 1;
            if let Node::Value(value) = held.node {
                sum = Some(sum.unwrap_or(0) + value);
            }
        }
        asked.decided.push(given);
        if let Some(value) = where_clause {
            asked.where_clauses += 1;
            sum = Some(sum.unwrap_or(0) + value);
        }
        Some(Decided {
            quotient: sum?,
            parts: Vec::new(),
        })
    }

    fn instantiate<'g, S, R>(
        so_far: usize,
        signatures: S,
        holes: &[ClassId],
        read: &mut R,
        _: Stage,
        asked: &mut Asked,
    ) -> Instantiated<Probe>
    where
        S: Iterator<Item = (ClassId, &'g u32)>,
        R: Read<'g, Probe>,
    {
        asked.instantiated.push((so_far, holes.len()));
        if so_far < 2 {
            return Instantiated::Pending {
                so_far: so_far + 1,
                holes: vec![()],
                where_clauses: Vec::new(),
            };
        }
        let sum: u32 = signatures.map(|(_, signature)| *signature).sum();
        if sum == 0 {
            return Instantiated::Pending {
                so_far,
                holes: Vec::new(),
                where_clauses: Vec::new(),
            };
        }
        let same = Same {
            first: read.class(),
            rest: holes.to_vec(),
        };
        Instantiated::Ready {
            where_clauses: vec![(same, sum)],
        }
    }

    fn generalize<'g, R>(_: u32, read: &mut R, _: Stage, asked: &mut Asked) -> Step<u32>
    where
        R: Read<'g, Probe>,
    {
        asked.generalized += 1;
        match read.quotient(read.class()) {
            Some((quotient, _)) => Step::Ready(*quotient),
            None => Step::Pending(0),
        }
    }
}

fn quotient(solver: &mut Solver<Probe>, id: ClassId) -> Option<u32> {
    solver.quotient(id).map(|(quotient, _)| *quotient)
}

#[test]
fn an_instance_is_handed_what_it_has_come_to_and_the_ids_it_asked_for() {
    let (mut solver, mut asked) = (Solver::<Probe>::default(), Asked::default());
    let lower = solver.value(5, Vec::new());
    let upper = solver.domain(());
    solver.flow(lower, upper);

    solver.solve(&mut asked);

    assert_eq!(asked.instantiated, [(0, 0), (1, 1), (2, 2)]);
    assert_eq!(quotient(&mut solver, upper), Some(5));
    assert_eq!(asked.where_clauses, 1);
}

/// The instance waits, having come to 2 with two ids of its own. Its class
/// is then made one with another, and it is asked again as it was.
#[test]
fn what_an_instance_has_come_to_is_kept_when_its_class_is_made_one_with_another() {
    let (mut solver, mut asked) = (Solver::<Probe>::default(), Asked::default());
    let lower = solver.value(0, Vec::new());
    let upper = solver.domain(());
    solver.flow(lower, upper);
    solver.solve(&mut asked);
    let asks = asked.instantiated.len();
    assert_eq!(asked.instantiated[asks - 1], (2, 2));

    let other = solver.domain(());
    solver.same(upper, other);
    solver.solve(&mut asked);

    assert!(asked.instantiated.len() > asks);
    assert!(asked.instantiated[asks..].iter().all(|at| *at == (2, 2)));
}

/// A class above many classes is asked for its instance once they all have
/// their signatures, and not as each of them gets its own.
#[test]
fn an_instance_is_asked_once_every_class_below_has_its_signature() {
    let (mut solver, mut asked) = (Solver::<Probe>::default(), Asked::default());
    let upper = solver.domain(());
    for value in 1..=100 {
        let lower = solver.value(value, Vec::new());
        solver.flow(lower, upper);
    }

    solver.solve(&mut asked);

    assert_eq!(asked.instantiated, [(0, 0), (1, 1), (2, 2)]);
    assert_eq!(quotient(&mut solver, upper), Some(5050));
    assert_eq!(asked.generalized, 100);
}

/// A signature is made once: a class that comes to be above it later is
/// instantiated from the one that was made.
#[test]
fn a_signature_is_made_once_and_every_class_above_is_instantiated_from_it() {
    let (mut solver, mut asked) = (Solver::<Probe>::default(), Asked::default());
    let lower = solver.value(5, Vec::new());
    let upper = solver.domain(());
    solver.flow(lower, upper);
    solver.solve(&mut asked);
    assert_eq!(asked.generalized, 1);

    let later = solver.domain(());
    solver.flow(lower, later);
    solver.solve(&mut asked);

    assert_eq!(asked.generalized, 1);
    assert_eq!(quotient(&mut solver, later), Some(5));
    assert_ne!(solver.find(later), solver.find(upper));
}

/// The quotient of a class stands for the ids that were in it: `decide` is
/// given every id once, and after that the quotient with what is new.
#[test]
fn an_id_is_given_to_decide_once_and_then_the_quotient_stands_for_it() {
    let (mut solver, mut asked) = (Solver::<Probe>::default(), Asked::default());
    let value = solver.value(7, Vec::new());
    for _ in 0..50 {
        let hole = solver.domain(());
        solver.same(value, hole);
    }
    solver.solve(&mut asked);
    assert_eq!(asked.decided, [51]);

    let hole = solver.domain(());
    solver.same(value, hole);
    solver.solve(&mut asked);

    assert_eq!(asked.decided, [51, 2]);
    assert_eq!(quotient(&mut solver, hole), Some(7));
}

/// Two classes that have their quotients are made one: `decide` is given the
/// two quotients, and what it says is the quotient of the one class.
#[test]
fn two_quotients_that_are_made_one_are_decided_as_one() {
    let (mut solver, mut asked) = (Solver::<Probe>::default(), Asked::default());
    let a = solver.value(3, Vec::new());
    let b = solver.value(4, Vec::new());
    solver.solve(&mut asked);
    assert!(
        asked.decided.is_empty(),
        "a value alone is its own quotient"
    );

    solver.same(a, b);
    solver.solve(&mut asked);

    assert_eq!(asked.decided, [2]);
    assert_eq!(quotient(&mut solver, a), Some(7));
}

/// A type system in which the instance of one class says that two other
/// classes are one class, and that keeps how many signatures each instance
/// was given.
///
/// A value is a number, a class is the sum of the numbers that come into
/// it, and the signature of a class is its quotient, as with [`Probe`].
struct Joining;

#[derive(Default)]
struct Joined {
    /// An id of the class whose instance says the two are one class, and
    /// the two.
    join: Option<(ClassId, [ClassId; 2])>,
    /// The class that was asked about and how many signatures it was given,
    /// each time `instantiate` was asked.
    given: Vec<(ClassId, usize)>,
}

impl TypeModel for Joining {
    type Domain = ();
    type Quotient = u32;
    type Signature = u32;
    type Instance = ();
    type WhereClause = ();
    type Context = Joined;

    fn decide<'g, N>(nodes: N, _: Option<()>, _: Stage, _: &mut Joined) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Joining>>,
    {
        let values = nodes.filter_map(|held| match held.node {
            Node::Value(value) => Some(*value),
            Node::Domain(()) => None,
        });
        let quotient = values.reduce(|sum, value| sum + value)?;
        let parts = Vec::new();
        Some(Decided { quotient, parts })
    }

    fn instantiate<'g, S, R>(
        (): (),
        signatures: S,
        _: &[ClassId],
        read: &mut R,
        _: Stage,
        joined: &mut Joined,
    ) -> Instantiated<Joining>
    where
        S: Iterator<Item = (ClassId, &'g u32)>,
        R: Read<'g, Joining>,
    {
        joined.given.push((read.class(), signatures.count()));
        let same = joined.join.and_then(|(by, same)| {
            let is_asked_of = read.find(by) == read.class();
            Same::of(same.into_iter().filter(|_| is_asked_of))
        });
        Instantiated::Ready {
            where_clauses: same.into_iter().map(|same| (same, ())).collect(),
        }
    }

    fn generalize<'g, R>(_: u32, read: &mut R, _: Stage, _: &mut Joined) -> Step<u32>
    where
        R: Read<'g, Joining>,
    {
        match read.quotient(read.class()) {
            Some((quotient, _)) => Step::Ready(*quotient),
            None => Step::Pending(0),
        }
    }
}

/// The instance of `upper` says that the class below it and another class
/// are one class. Both have their signatures by then, so there is a
/// signature below `upper` that its instance was not given, and that
/// instance has answered: `upper` is instantiated again, with both.
#[test]
fn a_class_is_instantiated_again_when_what_its_instance_said_puts_a_signature_below_it() {
    let (mut solver, mut joined) = (Solver::<Joining>::default(), Joined::default());
    let [lower, other] = [1, 2].map(|value| solver.value(value, Vec::new()));
    let [upper, above_other] = [(); 2].map(|()| solver.domain(()));
    solver.flow(other, above_other);
    solver.flow(lower, upper);
    joined.join = Some((upper, [lower, other]));

    solver.solve(&mut joined);

    assert_eq!(solver.find(lower), solver.find(other));
    let upper = solver.find(upper);
    let of_upper = joined.given.iter().filter(|(class, _)| *class == upper);
    let given: Vec<usize> = of_upper.map(|(_, signatures)| *signatures).collect();
    assert_eq!(given, [1, 2]);
}

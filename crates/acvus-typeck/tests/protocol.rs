//! How the solver asks a type system: what it hands over, what it takes
//! back, and how often.

use acvus_typeck::{
    ClassId, Decided, Held, Instantiated, Node, Read, Same, Solver, Stage, Step, TypeModel, Upper,
};

/// Adds an id that has no value and that classes are put below, with the
/// instance the type system's instances begin as here.
fn above<M>(solver: &mut Solver<M>) -> Upper
where
    M: TypeModel<Domain = ()>,
    M::Instance: Default,
{
    solver.domain_with((), M::Instance::default())
}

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
            so_far,
            where_clauses: vec![(same, sum)],
        }
    }

    fn generalize<'g, I, R>(_: u32, _: I, read: &mut R, _: Stage, asked: &mut Asked) -> Step<u32>
    where
        I: Iterator<Item = &'g Self::Instance>,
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
    let upper_above = above(&mut solver);
    let upper = upper_above.id();
    solver.flow(lower, upper_above);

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
    let upper_above = above(&mut solver);
    let upper = upper_above.id();
    solver.flow(lower, upper_above);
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
    let upper_above = above(&mut solver);
    let upper = upper_above.id();
    for value in 1..=100 {
        let lower = solver.value(value, Vec::new());
        solver.flow(lower, upper_above);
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
    let upper_above = above(&mut solver);
    let upper = upper_above.id();
    solver.flow(lower, upper_above);
    solver.solve(&mut asked);
    assert_eq!(asked.generalized, 1);

    let later_above = above(&mut solver);
    let later = later_above.id();
    solver.flow(lower, later_above);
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
            so_far: (),
            where_clauses: same.into_iter().map(|same| (same, ())).collect(),
        }
    }

    fn generalize<'g, I, R>(_: u32, _: I, read: &mut R, _: Stage, _: &mut Joined) -> Step<u32>
    where
        I: Iterator<Item = &'g Self::Instance>,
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
    let upper_above = above(&mut solver);
    let upper = upper_above.id();
    let above_other_above = above(&mut solver);
    solver.flow(other, above_other_above);
    solver.flow(lower, upper_above);
    joined.join = Some((upper, [lower, other]));

    solver.solve(&mut joined);

    assert_eq!(solver.find(lower), solver.find(other));
    let upper = solver.find(upper);
    let of_upper = joined.given.iter().filter(|(class, _)| *class == upper);
    let given: Vec<usize> = of_upper.map(|(_, signatures)| *signatures).collect();
    assert_eq!(given, [1, 2]);
}

/// The sum of the values among `nodes` and of `where_clause`, as a quotient
/// with no parts, if there is any.
fn sum<'g, M, N>(nodes: N, where_clause: Option<u32>) -> Option<Decided<u32>>
where
    M: TypeModel<Quotient = u32> + 'g,
    N: Iterator<Item = Held<'g, M>>,
{
    let values = nodes.filter_map(|held| match held.node {
        Node::Value(value) => Some(*value),
        Node::Domain(_) => None,
    });
    let quotient = values
        .chain(where_clause)
        .reduce(|sum, value| sum + value)?;
    let parts = Vec::new();
    Some(Decided { quotient, parts })
}

/// The quotient of the class that is asked about, as its signature, once it
/// has one.
fn quotient_as_signature<'g, M, R>(read: &mut R) -> Step<u32>
where
    M: TypeModel<Quotient = u32> + 'g,
    R: Read<'g, M>,
{
    match read.quotient(read.class()) {
        Some((quotient, _)) => Step::Ready(*quotient),
        None => Step::Pending(0),
    }
}

/// A type system in which an instance is never ready, and reads some
/// classes the first time it is asked and none after that.
struct Reading;

#[derive(Default)]
struct Reads {
    /// What an instance reads the first time it is asked.
    at_first: Vec<ClassId>,
    /// How many times `instantiate` was asked.
    asked: usize,
}

impl TypeModel for Reading {
    type Domain = ();
    type Quotient = u32;
    type Signature = u32;
    /// How many times it was asked.
    type Instance = usize;
    type WhereClause = u32;
    type Context = Reads;

    fn decide<'g, N>(nodes: N, said: Option<u32>, _: Stage, _: &mut Reads) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Reading>>,
    {
        sum(nodes, said)
    }

    fn instantiate<'g, S, R>(
        asked: usize,
        _: S,
        _: &[ClassId],
        read: &mut R,
        _: Stage,
        reads: &mut Reads,
    ) -> Instantiated<Reading>
    where
        S: Iterator<Item = (ClassId, &'g u32)>,
        R: Read<'g, Reading>,
    {
        reads.asked += 1;
        if asked == 0 {
            for class in &reads.at_first {
                read.find(*class);
            }
        }
        Instantiated::Pending {
            so_far: asked + 1,
            holes: Vec::new(),
            where_clauses: Vec::new(),
        }
    }

    fn generalize<'g, I, R>(_: u32, _: I, read: &mut R, _: Stage, _: &mut Reads) -> Step<u32>
    where
        I: Iterator<Item = &'g Self::Instance>,
        R: Read<'g, Reading>,
    {
        quotient_as_signature(read)
    }
}

/// An instance read `x` the first time it was asked, and not when it was
/// asked again. `x` then changes: nothing it last answered from has, and it
/// is not asked. Its own class then changes, and it is: while inferring, at
/// the fixpoint, and at the last one.
#[test]
fn a_request_is_asked_again_for_what_it_read_when_it_was_last_asked_and_for_its_class() {
    let (mut solver, mut reads) = (Solver::<Reading>::default(), Reads::default());
    let lower = solver.value(1, Vec::new());
    let upper_above = above(&mut solver);
    let upper = upper_above.id();
    let x = solver.domain(());
    solver.flow(lower, upper_above);
    reads.at_first = vec![x];
    solver.solve(&mut reads);
    assert_eq!(reads.asked, 3, "once in each stage");

    let other = solver.domain(());
    solver.same(x, other);
    solver.solve(&mut reads);
    assert_eq!(reads.asked, 3);

    let other = solver.domain(());
    solver.same(upper, other);
    solver.solve(&mut reads);
    assert_eq!(reads.asked, 6, "once in each stage");
}

/// A type system in which an instance, at the fixpoint and only there,
/// reads one class and says another is `1` while the one it reads has no
/// quotient.
struct Crossing;

#[derive(Default)]
struct Crossed {
    /// For each instance, by an id of its class: the class it reads, and
    /// the class it says is `1`.
    of: Vec<(ClassId, ClassId, ClassId)>,
    /// The class of each instance that was ready.
    ready: Vec<ClassId>,
}

impl TypeModel for Crossing {
    type Domain = ();
    type Quotient = u32;
    type Signature = u32;
    type Instance = ();
    type WhereClause = u32;
    type Context = Crossed;

    fn decide<'g, N>(nodes: N, said: Option<u32>, _: Stage, _: &mut Crossed) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Crossing>>,
    {
        sum(nodes, said)
    }

    fn instantiate<'g, S, R>(
        (): (),
        _: S,
        _: &[ClassId],
        read: &mut R,
        stage: Stage,
        crossed: &mut Crossed,
    ) -> Instantiated<Crossing>
    where
        S: Iterator<Item = (ClassId, &'g u32)>,
        R: Read<'g, Crossing>,
    {
        let mut where_clauses = Vec::new();
        if stage == Stage::Fixpoint {
            let me = read.class();
            let mine = crossed.of.iter().find(|(of, ..)| read.find(*of) == me);
            let (_, reads, says_of) = *mine.expect("every instance is one of these");
            if read.quotient(reads).is_some() {
                crossed.ready.push(me);
                return Instantiated::Ready {
                    so_far: (),
                    where_clauses,
                };
            }
            where_clauses.push((says_of.into(), 1));
        }
        Instantiated::Pending {
            so_far: (),
            holes: Vec::new(),
            where_clauses,
        }
    }

    fn generalize<'g, I, R>(_: u32, _: I, read: &mut R, _: Stage, _: &mut Crossed) -> Step<u32>
    where
        I: Iterator<Item = &'g Self::Instance>,
        R: Read<'g, Crossing>,
    {
        quotient_as_signature(read)
    }
}

/// Two instances are asked at the fixpoint, about the one graph. Each reads
/// the class the other says something of. Whichever answer is applied
/// first, the other instance read what it changes, and is asked again: so
/// both come to be ready.
#[test]
fn an_instance_is_asked_again_for_what_another_said_in_the_same_round_at_the_fixpoint() {
    let (mut solver, mut crossed) = (Solver::<Crossing>::default(), Crossed::default());
    let lower = solver.value(1, Vec::new());
    let first_above = above(&mut solver);
    let first = first_above.id();
    let second_above = above(&mut solver);
    let second = second_above.id();
    let a = solver.domain(());
    let b = solver.domain(());
    solver.flow(lower, first_above);
    solver.flow(lower, second_above);
    crossed.of = vec![(first, b, a), (second, a, b)];

    solver.solve(&mut crossed);

    let is_ready = |class: ClassId| crossed.ready.contains(&class);
    assert_eq!(crossed.ready.len(), 2);
    assert!(is_ready(solver.find(first)) && is_ready(solver.find(second)));
    assert_eq!(quotient_of(&mut solver, a), Some(1));
    assert_eq!(quotient_of(&mut solver, b), Some(1));
}

fn quotient_of<M>(solver: &mut Solver<M>, id: ClassId) -> Option<u32>
where
    M: TypeModel<Quotient = u32>,
{
    solver.quotient(id).map(|(quotient, _)| *quotient)
}

/// `a` and `b` are below one another, and neither has a quotient, so the
/// signature of neither is ready: the instance of each waits for the
/// signature of the other, and nothing that is asked ends that. They are
/// made one class, which is then instantiated from what is below it.
#[test]
fn classes_below_one_another_are_made_one_class_when_each_waits_for_the_other() {
    let (mut solver, mut asked) = (Solver::<Probe>::default(), Asked::default());
    let lower = solver.value(5, Vec::new());
    let a_above = above(&mut solver);
    let a = a_above.id();
    let b_above = above(&mut solver);
    let b = b_above.id();
    solver.flow(a, b_above);
    solver.flow(b, a_above);
    solver.flow(lower, a_above);

    solver.solve(&mut asked);

    assert_eq!(solver.find(a), solver.find(b));
    assert!(quotient(&mut solver, b).is_some());
}

/// Two values are below one another. Neither has a signature, and each
/// waits for that of the other: they are made one class, though each has
/// its quotient.
#[test]
fn classes_without_a_signature_are_made_one_for_being_below_one_another_whatever_they_are() {
    let (mut solver, mut asked) = (Solver::<Probe>::default(), Asked::default());
    let a_above = solver.value_with(1, Vec::new(), Default::default());
    let a = a_above.id();
    let b_above = solver.value_with(2, Vec::new(), Default::default());
    let b = b_above.id();
    solver.flow(a, b_above);
    solver.flow(b, a_above);

    solver.solve(&mut asked);

    assert_eq!(solver.find(a), solver.find(b));
    assert_eq!(quotient(&mut solver, a), Some(3));
}

/// `a` is below `b`, and both are solved: `a` has its signature. `b` is
/// then put below `a`. Nothing waits for `a`, which is in no group: they
/// stay two classes, and `a` is instantiated from `b`.
#[test]
fn a_class_that_has_its_signature_is_not_made_one_with_what_is_below_and_above_it() {
    let (mut solver, mut asked) = (Solver::<Probe>::default(), Asked::default());
    let lower = solver.value(5, Vec::new());
    let a_above = above(&mut solver);
    let a = a_above.id();
    let b_above = above(&mut solver);
    let b = b_above.id();
    solver.flow(lower, a_above);
    solver.flow(a, b_above);
    solver.solve(&mut asked);
    assert_eq!(quotient(&mut solver, a), Some(5));
    assert_eq!(quotient(&mut solver, b), Some(5));

    solver.flow(b, a_above);
    solver.solve(&mut asked);

    assert_ne!(solver.find(a), solver.find(b));
    // What it was, and what was below it and what is: 5 + (5 + 5).
    assert_eq!(quotient(&mut solver, a), Some(15));
}

/// A type system that keeps what it was asked, in order. A signature is
/// ready when it is asked for, except of the classes in `late`, of which it
/// is ready at the fixpoint; and an instance is ready when it is asked for,
/// except of the classes in `never`. The instance of one class may say that
/// two other classes are one class.
struct Sequenced;

#[derive(Default)]
struct Sequence {
    late: Vec<ClassId>,
    never: Vec<ClassId>,
    /// An id of the class whose instance says the two are one class, and
    /// the two.
    join: Option<(ClassId, [ClassId; 2])>,
    asked: Vec<Asking>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Asking {
    /// For the signature of this class.
    Generalize(ClassId, Stage),
    /// For the instance of this class, with this many signatures.
    Instantiate(ClassId, Stage, usize),
}

impl TypeModel for Sequenced {
    type Domain = ();
    type Quotient = u32;
    type Signature = ();
    type Instance = ();
    type WhereClause = u32;
    type Context = Sequence;

    fn decide<'g, N>(
        nodes: N,
        said: Option<u32>,
        _: Stage,
        _: &mut Sequence,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Sequenced>>,
    {
        sum(nodes, said)
    }

    fn instantiate<'g, S, R>(
        (): (),
        signatures: S,
        _: &[ClassId],
        read: &mut R,
        stage: Stage,
        sequence: &mut Sequence,
    ) -> Instantiated<Sequenced>
    where
        S: Iterator<Item = (ClassId, &'g ())>,
        R: Read<'g, Sequenced>,
    {
        let class = read.class();
        let asking = Asking::Instantiate(class, stage, signatures.count());
        sequence.asked.push(asking);
        let same = sequence.join.and_then(|(by, same)| {
            let is_asked_of = read.find(by) == class;
            Same::of(same.into_iter().filter(|_| is_asked_of))
        });
        let where_clauses = same.into_iter().map(|same| (same, 0)).collect();
        if sequence
            .never
            .iter()
            .any(|never| read.find(*never) == class)
        {
            return Instantiated::Pending {
                so_far: (),
                holes: Vec::new(),
                where_clauses,
            };
        }
        Instantiated::Ready {
            so_far: (),
            where_clauses,
        }
    }

    fn generalize<'g, I, R>(
        (): (),
        _: I,
        read: &mut R,
        stage: Stage,
        sequence: &mut Sequence,
    ) -> Step<()>
    where
        I: Iterator<Item = &'g Self::Instance>,
        R: Read<'g, Sequenced>,
    {
        let class = read.class();
        sequence.asked.push(Asking::Generalize(class, stage));
        let is_late = sequence.late.iter().any(|late| read.find(*late) == class);
        if is_late && stage == Stage::Infer {
            return Step::Pending(());
        }
        Step::Ready(())
    }
}

/// A function is above what its body uses and what it captures: `plus`,
/// whose signature is ready only at the fixpoint, and `capture`, whose
/// signature is ready at once. Its instance is never ready, and `user` is
/// above it.
///
/// It is asked for nothing until both below have their signatures. Its
/// instance is then given both, and its signature is asked for once, at the
/// fixpoint, after its instance was asked there; what it says then is made,
/// and `user` is instantiated from it. Its instance, which is still not
/// ready, is asked once more at the last fixpoint.
#[test]
fn a_class_is_asked_for_its_signature_once_what_is_below_it_has_one_and_its_instance_has_answered()
{
    let (mut solver, mut sequence) = (Solver::<Sequenced>::default(), Sequence::default());
    let [plus, capture] = [1, 2].map(|value| solver.value(value, Vec::new()));
    let function_above = above(&mut solver);
    let function = function_above.id();
    let user_above = above(&mut solver);
    let user = user_above.id();
    solver.flow(plus, function_above);
    solver.flow(capture, function_above);
    solver.flow(function, user_above);
    sequence.late = vec![plus];
    sequence.never = vec![function];

    solver.solve(&mut sequence);

    use Asking::{Generalize, Instantiate};
    use Stage::{AtLastFixpoint, Fixpoint, Infer};
    let of_function = |asking: &&Asking| match asking {
        Generalize(class, _) | Instantiate(class, ..) => *class == function,
    };
    let asked_of_function: Vec<Asking> =
        sequence.asked.iter().filter(of_function).copied().collect();
    assert_eq!(
        asked_of_function,
        [
            Instantiate(function, Infer, 2),
            Instantiate(function, Fixpoint, 2),
            Generalize(function, Fixpoint),
            Instantiate(function, AtLastFixpoint, 2),
        ]
    );
    let at = |asking: Asking| sequence.asked.iter().position(|asked| *asked == asking);
    let plus_signed = at(Generalize(plus, Fixpoint)).expect("it is ready there");
    let capture_signed = at(Generalize(capture, Infer)).expect("it is ready at once");
    let instantiated = at(Instantiate(function, Infer, 2)).expect("it is asked for");
    let generalized = at(Generalize(function, Fixpoint)).expect("it is asked for");
    let used = at(Instantiate(user, Infer, 1)).expect("it is asked for");
    assert!(plus_signed < instantiated && capture_signed < instantiated);
    assert!(generalized < used);
}

/// The signature of `a` rests: `a` has what is below it, and its instance
/// is not ready. Then the instance of `joiner` says `a` and `b` are one
/// class, and `b` is above `late`, which has no signature until the
/// fixpoint. So at that fixpoint the one class waits for what is below it,
/// and its signature, which rests, is not asked for there: it is asked for
/// at the next, after its instance was given both signatures.
#[test]
fn a_signature_that_rests_is_not_asked_for_at_the_fixpoint_while_its_class_waits_for_what_is_below()
{
    let (mut solver, mut sequence) = (Solver::<Sequenced>::default(), Sequence::default());
    let early = solver.value(1, Vec::new());
    let late = solver.domain(());
    let a_above = above(&mut solver);
    let a = a_above.id();
    let b_above = above(&mut solver);
    let b = b_above.id();
    let user_above = above(&mut solver);
    let joiner_above = above(&mut solver);
    let joiner = joiner_above.id();
    solver.flow(early, a_above);
    solver.flow(a, user_above);
    solver.flow(late, b_above);
    solver.flow(early, joiner_above);
    sequence.late = vec![late];
    sequence.never = vec![a, b];
    sequence.join = Some((joiner, [a, b]));

    solver.solve(&mut sequence);

    use Asking::{Generalize, Instantiate};
    assert_eq!(solver.find(a), solver.find(b));
    let class = solver.find(a);
    let asked = &sequence.asked;
    let generalized: Vec<&Asking> = asked
        .iter()
        .filter(|asking| matches!(asking, Generalize(of, _) if *of == a || *of == b))
        .collect();
    assert_eq!(generalized, [&Generalize(class, Stage::Fixpoint)]);
    let at = |asking: Asking| asked.iter().position(|asked| *asked == asking);
    let given_both = at(Instantiate(class, Stage::Infer, 2)).expect("it is asked for");
    let generalized = at(Generalize(class, Stage::Fixpoint)).expect("it is asked for");
    assert!(at(Generalize(late, Stage::Fixpoint)).expect("it is ready there") < given_both);
    assert!(given_both < generalized);
}

/// A type system in which one instance answers at the fixpoint and another
/// only at the last one, and that keeps what each was asked.
struct Last;

#[derive(Default)]
struct Lasts {
    /// An id of the class whose instance answers at the fixpoint, and the
    /// class it then says is `1`.
    at_fixpoint: Option<(ClassId, ClassId)>,
    /// An id of the class whose instance answers at the last fixpoint, and
    /// the class it reads there.
    at_last: Option<(ClassId, ClassId)>,
    /// Whether the class read at the last fixpoint had its quotient, each
    /// time it was read.
    seen_at_last: Vec<bool>,
    /// The class and the stage of each asking of `instantiate`.
    asked: Vec<(ClassId, Stage)>,
}

impl TypeModel for Last {
    type Domain = ();
    type Quotient = u32;
    type Signature = u32;
    type Instance = ();
    type WhereClause = u32;
    type Context = Lasts;

    fn decide<'g, N>(nodes: N, said: Option<u32>, _: Stage, _: &mut Lasts) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Last>>,
    {
        sum(nodes, said)
    }

    fn instantiate<'g, S, R>(
        (): (),
        _: S,
        _: &[ClassId],
        read: &mut R,
        stage: Stage,
        lasts: &mut Lasts,
    ) -> Instantiated<Last>
    where
        S: Iterator<Item = (ClassId, &'g u32)>,
        R: Read<'g, Last>,
    {
        let me = read.class();
        lasts.asked.push((me, stage));
        let is_of = |of: Option<(ClassId, ClassId)>, read: &mut R| {
            of.filter(|(class, _)| read.find(*class) == me)
                .map(|(_, other)| other)
        };
        if stage == Stage::Fixpoint
            && let Some(says_of) = is_of(lasts.at_fixpoint, read)
        {
            return Instantiated::Ready {
                so_far: (),
                where_clauses: vec![(says_of.into(), 1)],
            };
        }
        if stage == Stage::AtLastFixpoint
            && let Some(reads) = is_of(lasts.at_last, read)
        {
            lasts.seen_at_last.push(read.quotient(reads).is_some());
            return Instantiated::Ready {
                so_far: (),
                where_clauses: Vec::new(),
            };
        }
        Instantiated::Pending {
            so_far: (),
            holes: Vec::new(),
            where_clauses: Vec::new(),
        }
    }

    fn generalize<'g, I, R>(_: u32, _: I, read: &mut R, _: Stage, _: &mut Lasts) -> Step<u32>
    where
        I: Iterator<Item = &'g Self::Instance>,
        R: Read<'g, Last>,
    {
        quotient_as_signature(read)
    }
}

/// What is not ready is asked in each stage in turn: while inferring, at the
/// fixpoint, and at a fixpoint that is the last. After that it is not asked
/// until the graph changes.
#[test]
fn what_is_not_ready_is_asked_once_in_each_stage_in_turn() {
    let (mut solver, mut lasts) = (Solver::<Last>::default(), Lasts::default());
    let lower = solver.value(1, Vec::new());
    let upper_above = above(&mut solver);
    let upper = upper_above.id();
    solver.flow(lower, upper_above);

    solver.solve(&mut lasts);
    solver.solve(&mut lasts);

    assert_eq!(
        lasts.asked,
        [Stage::Infer, Stage::Fixpoint, Stage::AtLastFixpoint].map(|stage| (upper, stage))
    );
}

/// `first` answers at the fixpoint: it says `x` is `1`. `second` answers
/// only at the last fixpoint, and reads `x` there for the first time.
///
/// The last fixpoint is one at which what is asked at the fixpoint had
/// nothing to answer: so `second` is not asked there until what `first`
/// said is in the graph, and finds `x` with its quotient.
#[test]
fn the_last_fixpoint_is_after_everything_that_is_answered_at_a_fixpoint() {
    let (mut solver, mut lasts) = (Solver::<Last>::default(), Lasts::default());
    let lower = solver.value(1, Vec::new());
    let first_above = above(&mut solver);
    let first = first_above.id();
    let second_above = above(&mut solver);
    let second = second_above.id();
    let x = solver.domain(());
    solver.flow(lower, first_above);
    solver.flow(lower, second_above);
    lasts.at_fixpoint = Some((first, x));
    lasts.at_last = Some((second, x));

    solver.solve(&mut lasts);

    assert_eq!(lasts.seen_at_last, [true]);
    let stages = |class: ClassId| -> Vec<Stage> {
        let of_class = lasts.asked.iter().filter(|(asked, _)| *asked == class);
        of_class.map(|(_, stage)| *stage).collect()
    };
    assert_eq!(stages(first), [Stage::Infer, Stage::Fixpoint]);
    assert_eq!(
        stages(second),
        [Stage::Infer, Stage::Fixpoint, Stage::AtLastFixpoint]
    );
}

/// A type system in which a class without a value that is marked is `7` at
/// the fixpoint, with one place that two other classes are the part of; and
/// that keeps how many ids `decide` was given, each time it was asked.
struct Paired;

#[derive(Default)]
struct Pairs {
    /// The two classes that are the part of the marked class.
    part: Option<[ClassId; 2]>,
    /// The stage, and how many ids were given, each time `decide` was asked
    /// about a class without a value.
    given: Vec<(Stage, usize)>,
}

impl TypeModel for Paired {
    /// Whether the class is the marked one.
    type Domain = bool;
    type Quotient = u32;
    type Signature = u32;
    type Instance = ();
    type WhereClause = ();
    type Context = Pairs;

    fn decide<'g, N>(
        nodes: N,
        _: Option<()>,
        stage: Stage,
        pairs: &mut Pairs,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Paired>>,
    {
        let nodes: Vec<Held<'g, Paired>> = nodes.collect();
        if let Some(Node::Value(value)) = nodes.iter().map(|held| held.node).next() {
            return Some(Decided {
                quotient: *value,
                parts: Vec::new(),
            });
        }
        pairs.given.push((stage, nodes.len()));
        let is_marked = nodes
            .iter()
            .any(|held| matches!(held.node, Node::Domain(true)));
        let part = pairs
            .part
            .filter(|_| is_marked && stage == Stage::Fixpoint)?;
        Some(Decided {
            quotient: 7,
            parts: Same::of(part).into_iter().collect(),
        })
    }

    fn instantiate<'g, S, R>(
        (): (),
        _: S,
        _: &[ClassId],
        _: &mut R,
        _: Stage,
        _: &mut Pairs,
    ) -> Instantiated<Paired>
    where
        S: Iterator<Item = (ClassId, &'g u32)>,
        R: Read<'g, Paired>,
    {
        Instantiated::Ready {
            so_far: (),
            where_clauses: Vec::new(),
        }
    }

    fn generalize<'g, I, R>(_: u32, _: I, read: &mut R, _: Stage, _: &mut Pairs) -> Step<u32>
    where
        I: Iterator<Item = &'g Self::Instance>,
        R: Read<'g, Paired>,
    {
        quotient_as_signature(read)
    }
}

/// Three classes have no value. At the fixpoint one of them is decided, and
/// that makes the other two one class.
///
/// All three are asked about the graph as it is at the fixpoint, before
/// what is said of any is taken: each is one id when it is asked, whichever
/// is asked first. The class the two are made into has changed, and is
/// asked about again at the next fixpoint, and then at the last.
#[test]
fn classes_without_a_value_are_all_asked_about_the_one_graph_at_a_fixpoint() {
    let (mut solver, mut pairs) = (Solver::<Paired>::default(), Pairs::default());
    let marked = solver.domain(true);
    let [b, c] = [(); 2].map(|()| solver.domain(false));
    pairs.part = Some([b, c]);

    solver.solve(&mut pairs);

    assert_eq!(solver.quotient(marked).map(|(value, _)| *value), Some(7));
    assert_eq!(solver.find(b), solver.find(c));
    assert_eq!(
        pairs.given,
        [
            (Stage::Fixpoint, 1),
            (Stage::Fixpoint, 1),
            (Stage::Fixpoint, 1),
            (Stage::Fixpoint, 2),
            (Stage::AtLastFixpoint, 2),
        ]
    );
}

/// A type system in which an instance is a number: it is ready whenever it
/// is asked, and hands itself back with as many more as it was given
/// signatures. It keeps what each instance was when it was asked, and what
/// `generalize` was given.
struct Given;

#[derive(Default)]
struct Gave {
    /// The class and what its instance was, each time `instantiate` was
    /// asked.
    asked_as: Vec<(ClassId, u32)>,
    /// The class and the instances it was given, each time `generalize` was
    /// asked.
    generalized: Vec<(ClassId, Vec<u32>)>,
}

impl TypeModel for Given {
    type Domain = ();
    type Quotient = u32;
    type Signature = u32;
    type Instance = u32;
    type WhereClause = u32;
    type Context = Gave;

    fn decide<'g, N>(nodes: N, said: Option<u32>, _: Stage, _: &mut Gave) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Given>>,
    {
        sum(nodes, said)
    }

    fn instantiate<'g, S, R>(
        so_far: u32,
        signatures: S,
        _: &[ClassId],
        read: &mut R,
        _: Stage,
        gave: &mut Gave,
    ) -> Instantiated<Given>
    where
        S: Iterator<Item = (ClassId, &'g u32)>,
        R: Read<'g, Given>,
    {
        gave.asked_as.push((read.class(), so_far));
        let given = u32::try_from(signatures.count()).expect("a few");
        Instantiated::Ready {
            so_far: so_far + given,
            where_clauses: Vec::new(),
        }
    }

    fn generalize<'g, I, R>(
        _: u32,
        instances: I,
        read: &mut R,
        _: Stage,
        gave: &mut Gave,
    ) -> Step<u32>
    where
        I: Iterator<Item = &'g u32>,
        R: Read<'g, Given>,
    {
        gave.generalized
            .push((read.class(), instances.copied().collect()));
        quotient_as_signature(read)
    }
}

/// An instance is what the id was made with. Once it is ready it is kept as
/// it was handed back, and is asked again as that when a class comes below.
#[test]
fn an_instance_begins_as_it_was_given_and_is_asked_again_as_it_was_handed_back() {
    let (mut solver, mut gave) = (Solver::<Given>::default(), Gave::default());
    let lower = solver.value(1, Vec::new());
    let upper = solver.domain_with((), 7);
    solver.flow(lower, upper);

    solver.solve(&mut gave);
    assert_eq!(gave.asked_as, [(upper.id(), 7)]);

    let later = solver.value(2, Vec::new());
    solver.flow(later, upper);
    solver.solve(&mut gave);

    assert_eq!(gave.asked_as, [(upper.id(), 7), (upper.id(), 8)]);
}

/// The signature of a class is made of what its instances have come to:
/// `generalize` is given them, as each was last handed back, and is asked
/// after they have answered.
#[test]
fn generalize_is_given_the_instances_of_its_class_as_they_were_handed_back() {
    let (mut solver, mut gave) = (Solver::<Given>::default(), Gave::default());
    let lower = solver.value(1, Vec::new());
    let middle = solver.domain_with((), 7);
    let upper = solver.domain_with((), 0);
    solver.flow(lower, middle);
    solver.flow(middle.id(), upper);

    solver.solve(&mut gave);

    let of = |class: ClassId| -> Vec<&Vec<u32>> {
        let of_class = gave.generalized.iter().filter(|(asked, _)| *asked == class);
        of_class.map(|(_, instances)| instances).collect()
    };
    assert_eq!(of(lower), [&Vec::<u32>::new()]);
    assert!(!of(middle.id()).is_empty());
    assert!(
        of(middle.id())
            .into_iter()
            .all(|instances| *instances == [8])
    );
}

/// What is below a class that is made of two is what was below either. So an
/// instance that is settled is asked again, as it was handed back, when its
/// class is made one with a class that has classes below it: it is given
/// those, too.
#[test]
fn a_settled_instance_is_asked_again_when_its_class_is_made_one_with_one_that_has_classes_below() {
    let (mut solver, mut gave) = (Solver::<Given>::default(), Gave::default());
    let [one, two] = [1, 2].map(|value| solver.value(value, Vec::new()));
    let [first, second] = [10, 20].map(|instance| solver.domain_with((), instance));
    solver.flow(one, first);
    solver.flow(two, second);
    solver.solve(&mut gave);
    let asked_apart = [(first.id(), 10), (second.id(), 20)];
    assert_eq!(as_set(&gave.asked_as), as_set(&asked_apart));

    solver.same(first.id(), second.id());
    solver.solve(&mut gave);

    // Each was given one signature, and is given two.
    let class = solver.find(first.id());
    let asked_as_one = [(class, 11), (class, 21)];
    assert_eq!(as_set(&gave.asked_as[2..]), as_set(&asked_as_one));
}

/// A class that is made one with a class that has nothing below it has below
/// it what it had: its instance, which is settled, is not asked again.
#[test]
fn a_settled_instance_is_not_asked_again_when_its_class_is_made_one_with_one_that_has_nothing_below()
 {
    let (mut solver, mut gave) = (Solver::<Given>::default(), Gave::default());
    let one = solver.value(1, Vec::new());
    let upper = solver.domain_with((), 10);
    solver.flow(one, upper);
    solver.solve(&mut gave);

    let other = solver.domain(());
    solver.same(upper.id(), other);
    solver.solve(&mut gave);

    assert_eq!(gave.asked_as, [(upper.id(), 10)]);
}

fn as_set(asked: &[(ClassId, u32)]) -> std::collections::HashSet<(ClassId, u32)> {
    asked.iter().copied().collect()
}

//! How the solver asks a type system: what it hands over, what it takes
//! back, and how often.

use acvus_typeck::{
    ClassId, Decided, Generalized, Held, Instantiated, Node, Read, Same, Solver, Stage, TypeModel,
};

/// A type system that says nothing of types, and keeps what it was asked.
///
/// A value is a number, and a class is the sum of the numbers that come
/// into it. The signature of a class is its quotient, or nothing where it
/// has none when it is asked for. An instance asks for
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

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        where_clause: Option<u32>,
        _: &mut R,
        _: Stage,
        asked: &mut Asked,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Probe>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, Probe>,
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

    fn generalize<'g, I, A, R>(
        _: u32,
        _: I,
        _: A,
        read: &mut R,
        _: Stage,
        asked: &mut Asked,
    ) -> Generalized<u32>
    where
        I: Iterator<Item = &'g <Probe as TypeModel>::Instance>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Probe>,
    {
        asked.generalized += 1;
        Generalized::Ready(quotient_as_signature(read))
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
    solver.signature(lower, 0);
    solver.instance(upper, 0);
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
    solver.signature(lower, 0);
    solver.instance(upper, 0);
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
    solver.instance(upper, 0);
    for value in 1..=100 {
        let lower = solver.value(value, Vec::new());
        solver.signature(lower, 0);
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
    solver.signature(lower, 0);
    solver.instance(upper, 0);
    solver.flow(lower, upper);
    solver.solve(&mut asked);
    assert_eq!(asked.generalized, 1);

    let later = solver.domain(());
    solver.instance(later, 0);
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

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        _: Option<()>,
        _: &mut R,
        _: Stage,
        _: &mut Joined,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Joining>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, Joining>,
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

    fn generalize<'g, I, A, R>(
        _: u32,
        _: I,
        _: A,
        read: &mut R,
        _: Stage,
        _: &mut Joined,
    ) -> Generalized<u32>
    where
        I: Iterator<Item = &'g <Joining as TypeModel>::Instance>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Joining>,
    {
        Generalized::Ready(quotient_as_signature(read))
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
    solver.signature(lower, 0);
    solver.signature(other, 0);
    solver.instance(upper, ());
    solver.instance(above_other, ());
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

/// The quotient of the class that is asked about, as its signature: nothing
/// where it has none.
fn quotient_as_signature<'g, M, R>(read: &mut R) -> u32
where
    M: TypeModel<Quotient = u32> + 'g,
    R: Read<'g, M>,
{
    read.quotient(read.class())
        .map_or(0, |(quotient, _)| *quotient)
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

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        said: Option<u32>,
        _: &mut R,
        _: Stage,
        _: &mut Reads,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Reading>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, Reading>,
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

    fn generalize<'g, I, A, R>(
        _: u32,
        _: I,
        _: A,
        read: &mut R,
        _: Stage,
        _: &mut Reads,
    ) -> Generalized<u32>
    where
        I: Iterator<Item = &'g <Reading as TypeModel>::Instance>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Reading>,
    {
        Generalized::Ready(quotient_as_signature(read))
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
    let [upper, x] = [(); 2].map(|()| solver.domain(()));
    solver.signature(lower, 0);
    solver.instance(upper, 0);
    solver.flow(lower, upper);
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

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        said: Option<u32>,
        _: &mut R,
        _: Stage,
        _: &mut Crossed,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Crossing>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, Crossing>,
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

    fn generalize<'g, I, A, R>(
        _: u32,
        _: I,
        _: A,
        read: &mut R,
        _: Stage,
        _: &mut Crossed,
    ) -> Generalized<u32>
    where
        I: Iterator<Item = &'g <Crossing as TypeModel>::Instance>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Crossing>,
    {
        Generalized::Ready(quotient_as_signature(read))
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
    let [first, second, a, b] = [(); 4].map(|()| solver.domain(()));
    solver.signature(lower, 0);
    solver.instance(first, ());
    solver.instance(second, ());
    solver.flow(lower, first);
    solver.flow(lower, second);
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

/// `a` and `b` are below one another, so neither is asked for its signature:
/// each waits for the signature of the other, and nothing that is asked
/// ends that. They are made one class, which is then instantiated from what
/// is below it.
#[test]
fn classes_below_one_another_are_made_one_class_when_each_waits_for_the_other() {
    let (mut solver, mut asked) = (Solver::<Probe>::default(), Asked::default());
    let lower = solver.value(5, Vec::new());
    let [a, b] = [(); 2].map(|()| solver.domain(()));
    solver.signature(lower, 0);
    solver.signature(a, 0);
    solver.signature(b, 0);
    solver.instance(a, 0);
    solver.instance(b, 0);
    solver.flow(a, b);
    solver.flow(b, a);
    solver.flow(lower, a);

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
    let [a, b] = [1, 2].map(|value| solver.value(value, Vec::new()));
    solver.signature(a, 0);
    solver.signature(b, 0);
    solver.instance(a, 0);
    solver.instance(b, 0);
    solver.flow(a, b);
    solver.flow(b, a);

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
    let [a, b] = [(); 2].map(|()| solver.domain(()));
    solver.signature(lower, 0);
    solver.signature(a, 0);
    solver.signature(b, 0);
    solver.instance(a, 0);
    solver.instance(b, 0);
    solver.flow(lower, a);
    solver.flow(a, b);
    solver.solve(&mut asked);
    assert_eq!(quotient(&mut solver, a), Some(5));
    assert_eq!(quotient(&mut solver, b), Some(5));

    solver.flow(b, a);
    solver.solve(&mut asked);

    assert_ne!(solver.find(a), solver.find(b));
    // What it was, and what was below it and what is: 5 + (5 + 5).
    assert_eq!(quotient(&mut solver, a), Some(15));
}

/// A type system that keeps what it was asked, in order. An instance is
/// ready when it is asked for, except of the classes in `late`, whose is
/// ready only at a fixpoint, and of those in `never`. The instance of one
/// class may say that two other classes are one class.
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
    Generalize(ClassId),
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

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        said: Option<u32>,
        _: &mut R,
        _: Stage,
        _: &mut Sequence,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Sequenced>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, Sequenced>,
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
        let mut is_among = |classes: &[ClassId]| classes.iter().any(|of| read.find(*of) == class);
        let is_late = is_among(&sequence.late) && stage == Stage::Infer;
        if is_late || is_among(&sequence.never) {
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

    fn generalize<'g, I, A, R>(
        (): (),
        _: I,
        _: A,
        read: &mut R,
        _: Stage,
        sequence: &mut Sequence,
    ) -> Generalized<()>
    where
        I: Iterator<Item = &'g ()>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Sequenced>,
    {
        sequence.asked.push(Asking::Generalize(read.class()));
        Generalized::Ready(())
    }
}

/// A function is above what its body uses and what it captures: `plus`,
/// whose instance is ready only at a fixpoint, and `capture`, which has no
/// instance. Its own instance is ready only at a fixpoint, and `user` is
/// above it.
///
/// It is asked for nothing until both below have their signatures, and
/// `plus` has none until its instance is made. Its instance is then given
/// both, and its signature is asked for once, after its instance is made;
/// `user` is instantiated from that.
#[test]
fn a_class_is_asked_for_its_signature_once_what_is_below_it_has_one_and_its_instances_are_made() {
    let (mut solver, mut sequence) = (Solver::<Sequenced>::default(), Sequence::default());
    let [plus, capture] = [1, 2].map(|value| solver.value(value, Vec::new()));
    let [function, user] = [(); 2].map(|()| solver.domain(()));
    solver.signature(plus, ());
    solver.signature(capture, ());
    solver.signature(function, ());
    solver.instance(plus, ());
    solver.instance(function, ());
    solver.instance(user, ());
    solver.flow(plus, function);
    solver.flow(capture, function);
    solver.flow(function, user);
    sequence.late = vec![plus, function];

    solver.solve(&mut sequence);

    use Asking::{Generalize, Instantiate};
    use Stage::{Fixpoint, Infer};
    let of_function = |asking: &&Asking| match asking {
        Generalize(class) | Instantiate(class, ..) => *class == function,
    };
    let asked_of_function: Vec<Asking> =
        sequence.asked.iter().filter(of_function).copied().collect();
    assert_eq!(
        asked_of_function,
        [
            Instantiate(function, Infer, 2),
            Instantiate(function, Fixpoint, 2),
            Generalize(function),
        ]
    );
    let at = |asking: Asking| sequence.asked.iter().position(|asked| *asked == asking);
    let plus_made = at(Instantiate(plus, Fixpoint, 0)).expect("it is ready there");
    let plus_signed = at(Generalize(plus)).expect("its instance is made");
    let capture_signed = at(Generalize(capture)).expect("it has no instance");
    let instantiated = at(Instantiate(function, Infer, 2)).expect("it is asked for");
    let generalized = at(Generalize(function)).expect("its instance is made");
    let used = at(Instantiate(user, Infer, 1)).expect("it is asked for");
    assert!(plus_made < plus_signed);
    assert!(plus_signed < instantiated && capture_signed < instantiated);
    assert!(generalized < used);
}

/// The instance of `a` is made, and its signature is to be asked for. Then
/// the instance of `joiner` says `a` and `b` are one class, and `b` is above
/// `late`, which has no signature until its instance is made, at the
/// fixpoint. So the one class waits for what is below it, and its signature
/// is not asked for until its instances were given both signatures.
#[test]
fn a_signature_is_not_asked_for_while_its_class_waits_for_what_is_below() {
    let (mut solver, mut sequence) = (Solver::<Sequenced>::default(), Sequence::default());
    let early = solver.value(1, Vec::new());
    let [late, a, b, user, joiner] = [(); 5].map(|()| solver.domain(()));
    solver.signature(early, ());
    solver.signature(late, ());
    solver.signature(a, ());
    solver.instance(late, ());
    solver.instance(a, ());
    solver.instance(b, ());
    solver.instance(user, ());
    solver.instance(joiner, ());
    solver.flow(early, a);
    solver.flow(a, user);
    solver.flow(late, b);
    solver.flow(early, joiner);
    sequence.late = vec![late];
    sequence.join = Some((joiner, [a, b]));

    solver.solve(&mut sequence);

    use Asking::{Generalize, Instantiate};
    assert_eq!(solver.find(a), solver.find(b));
    let class = solver.find(a);
    let asked = &sequence.asked;
    let generalized: Vec<&Asking> = asked
        .iter()
        .filter(|asking| matches!(asking, Generalize(of) if *of == a || *of == b))
        .collect();
    assert_eq!(generalized, [&Generalize(class)]);
    let at = |asking: Asking| asked.iter().position(|asked| *asked == asking);
    let given_both = at(Instantiate(class, Stage::Infer, 2)).expect("it is asked for");
    let generalized = at(Generalize(class)).expect("it is asked for");
    assert!(at(Generalize(late)).expect("its instance is made") < given_both);
    assert!(given_both < generalized);
}

/// A class of which an instance is never ready has no signature, at any
/// fixpoint: so what is above it is not instantiated.
#[test]
fn a_class_whose_instance_is_never_ready_has_no_signature() {
    let (mut solver, mut sequence) = (Solver::<Sequenced>::default(), Sequence::default());
    let lower = solver.value(1, Vec::new());
    let [middle, upper] = [(); 2].map(|()| solver.domain(()));
    solver.signature(lower, ());
    solver.signature(middle, ());
    solver.instance(middle, ());
    solver.instance(upper, ());
    solver.flow(lower, middle);
    solver.flow(middle, upper);
    sequence.never = vec![middle];

    solver.solve(&mut sequence);

    use Asking::{Generalize, Instantiate};
    use Stage::{AtLastFixpoint, Fixpoint, Infer};
    let asked: Vec<Asking> = sequence
        .asked
        .iter()
        .copied()
        .filter(|asking| *asking != Generalize(lower))
        .collect();
    assert_eq!(
        asked,
        [Infer, Fixpoint, AtLastFixpoint].map(|stage| Instantiate(middle, stage, 1))
    );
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

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        said: Option<u32>,
        _: &mut R,
        _: Stage,
        _: &mut Lasts,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Last>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, Last>,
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

    fn generalize<'g, I, A, R>(
        _: u32,
        _: I,
        _: A,
        read: &mut R,
        _: Stage,
        _: &mut Lasts,
    ) -> Generalized<u32>
    where
        I: Iterator<Item = &'g <Last as TypeModel>::Instance>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Last>,
    {
        Generalized::Ready(quotient_as_signature(read))
    }
}

/// What is not ready is asked in each stage in turn: while inferring, at the
/// fixpoint, and at a fixpoint that is the last. After that it is not asked
/// until the graph changes.
#[test]
fn what_is_not_ready_is_asked_once_in_each_stage_in_turn() {
    let (mut solver, mut lasts) = (Solver::<Last>::default(), Lasts::default());
    let lower = solver.value(1, Vec::new());
    let upper = solver.domain(());
    solver.signature(lower, 0);
    solver.instance(upper, ());
    solver.flow(lower, upper);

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
    let [first, second, x] = [(); 3].map(|()| solver.domain(()));
    solver.signature(lower, 0);
    solver.instance(first, ());
    solver.instance(second, ());
    solver.flow(lower, first);
    solver.flow(lower, second);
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

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        _: Option<()>,
        _: &mut R,
        stage: Stage,
        pairs: &mut Pairs,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Paired>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, Paired>,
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

    fn generalize<'g, I, A, R>(
        _: u32,
        _: I,
        _: A,
        read: &mut R,
        _: Stage,
        _: &mut Pairs,
    ) -> Generalized<u32>
    where
        I: Iterator<Item = &'g <Paired as TypeModel>::Instance>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Paired>,
    {
        Generalized::Ready(quotient_as_signature(read))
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
/// is asked, and hands back itself and as many more as it was given
/// signatures. It keeps what each instance was when it was asked, and what
/// `generalize` was given.
struct Given;

#[derive(Default)]
struct Gave {
    /// The class, what its instance was and how many signatures it was
    /// given, each time `instantiate` was asked.
    asked: Vec<(ClassId, u32, u32)>,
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

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        said: Option<u32>,
        _: &mut R,
        _: Stage,
        _: &mut Gave,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Given>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, Given>,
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
        let given = u32::try_from(signatures.count()).expect("a few");
        gave.asked.push((read.class(), so_far, given));
        Instantiated::Ready {
            so_far: so_far + given,
            where_clauses: Vec::new(),
        }
    }

    fn generalize<'g, I, A, R>(
        _: u32,
        instances: I,
        _: A,
        read: &mut R,
        _: Stage,
        gave: &mut Gave,
    ) -> Generalized<u32>
    where
        I: Iterator<Item = &'g u32>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Given>,
    {
        let given = (read.class(), instances.copied().collect());
        gave.generalized.push(given);
        Generalized::Ready(quotient_as_signature(read))
    }
}

/// An instance begins as what its class was given. Once it is made, and what
/// is below its class is then not what it was, it is the one that is asked
/// again, as it was handed back: none begins from nothing.
#[test]
fn an_instance_begins_as_it_was_given_and_is_asked_again_as_it_was_made() {
    let (mut solver, mut gave) = (Solver::<Given>::default(), Gave::default());
    let lower = solver.value(1, Vec::new());
    let upper = solver.domain(());
    solver.signature(lower, 0);
    solver.instance(upper, 7);
    solver.flow(lower, upper);

    solver.solve(&mut gave);
    assert_eq!(gave.asked, [(upper, 7, 1)]);

    let later = solver.value(2, Vec::new());
    solver.signature(later, 0);
    solver.flow(later, upper);
    solver.solve(&mut gave);

    assert_eq!(gave.asked, [(upper, 7, 1), (upper, 8, 2)]);
}

/// An instance is asked for once each class below its class has its
/// signature: where nothing is below, that is at once, with none.
#[test]
fn an_instance_of_a_class_that_nothing_is_below_is_asked_with_no_signature() {
    let (mut solver, mut gave) = (Solver::<Given>::default(), Gave::default());
    let alone = solver.domain(());
    solver.instance(alone, 3);

    solver.solve(&mut gave);

    assert_eq!(gave.asked, [(alone, 3, 0)]);
}

/// The solver makes no instance: a class that was given none is not
/// instantiated, whatever is below it.
#[test]
fn a_class_that_was_given_no_instance_is_not_instantiated() {
    let (mut solver, mut gave) = (Solver::<Given>::default(), Gave::default());
    let lower = solver.value(1, Vec::new());
    let upper = solver.domain(());
    solver.signature(lower, 0);
    solver.flow(lower, upper);

    solver.solve(&mut gave);

    assert_eq!(gave.asked, []);
}

/// The solver makes no signature: a class that was given none is not
/// generalized, whatever is above it.
#[test]
fn a_class_that_was_given_no_signature_is_not_generalized() {
    let (mut solver, mut gave) = (Solver::<Given>::default(), Gave::default());
    let lower = solver.value(1, Vec::new());
    let upper = solver.domain(());
    solver.instance(upper, 0);
    solver.flow(lower, upper);

    solver.solve(&mut gave);

    assert_eq!(gave.generalized, []);
    assert_eq!(gave.asked, []);
}

/// The signature of a class is made of what its instances came to:
/// `generalize` is given them, each as it was handed back.
#[test]
fn generalize_is_given_the_instances_of_its_class_as_they_were_handed_back() {
    let (mut solver, mut gave) = (Solver::<Given>::default(), Gave::default());
    let lower = solver.value(1, Vec::new());
    let [middle, upper] = [(); 2].map(|()| solver.domain(()));
    solver.signature(lower, 0);
    solver.signature(middle, 0);
    solver.instance(middle, 7);
    solver.instance(upper, 0);
    solver.flow(lower, middle);
    solver.flow(middle, upper);

    solver.solve(&mut gave);

    assert_eq!(gave.generalized, [(lower, vec![]), (middle, vec![8])]);
}

/// A type system whose `generalize` advances a signature through `Pending`
/// across stages or watched-class updates before returning `Ready`.
struct StagedSig;

#[derive(Default)]
struct StagedSigs {
    /// Stage at which `generalize` returns `Ready` (None = never ready).
    ready_at: Option<Stage>,
    /// Optional class that `generalize` reads and waits to have a quotient.
    wait_for_quotient: Option<ClassId>,
    /// `(class, stage, so_far)` recorded on every `generalize` call.
    generalized: Vec<(ClassId, Stage, u32)>,
    /// Signatures received by `instantiate`.
    received: Vec<(ClassId, Vec<u32>)>,
}

impl TypeModel for StagedSig {
    type Domain = ();
    type Quotient = u32;
    type Signature = u32;
    type Instance = ();
    type WhereClause = u32;
    type Context = StagedSigs;

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        said: Option<u32>,
        _: &mut R,
        _: Stage,
        _: &mut StagedSigs,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, StagedSig>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, StagedSig>,
    {
        sum(nodes, said)
    }

    fn instantiate<'g, S, R>(
        (): (),
        signatures: S,
        _: &[ClassId],
        read: &mut R,
        _: Stage,
        ctx: &mut StagedSigs,
    ) -> Instantiated<StagedSig>
    where
        S: Iterator<Item = (ClassId, &'g u32)>,
        R: Read<'g, StagedSig>,
    {
        ctx.received
            .push((read.class(), signatures.map(|(_, &sig)| sig).collect()));
        Instantiated::Ready {
            so_far: (),
            where_clauses: Vec::new(),
        }
    }

    fn generalize<'g, I, A, R>(
        so_far: u32,
        _: I,
        _: A,
        read: &mut R,
        stage: Stage,
        ctx: &mut StagedSigs,
    ) -> Generalized<u32>
    where
        I: Iterator<Item = &'g ()>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, StagedSig>,
    {
        ctx.generalized.push((read.class(), stage, so_far));
        if let Some(target) = ctx.wait_for_quotient {
            return match read.quotient(target) {
                Some((&q, _)) => Generalized::Ready(so_far + q),
                None => Generalized::Pending(so_far + 1),
            };
        }
        if ctx.ready_at == Some(stage) {
            Generalized::Ready(so_far + 10)
        } else {
            Generalized::Pending(so_far + 1)
        }
    }
}

/// A signature that returns `Pending(so_far)` advances through `Infer`,
/// `Fixpoint`, and `AtLastFixpoint`, threading `so_far` across calls. Upper
/// classes wait until `Ready`, receive the final signature, and `generalize`
/// is not called again once `Ready`.
#[test]
fn a_signature_advances_through_pending_stages_and_becomes_permanent_when_ready() {
    let (mut solver, mut ctx) = (Solver::<StagedSig>::default(), StagedSigs::default());
    ctx.ready_at = Some(Stage::AtLastFixpoint);
    let [lower, upper] = [(); 2].map(|()| solver.domain(()));
    solver.signature(lower, 100);
    solver.instance(upper, ());
    solver.flow(lower, upper);

    solver.solve(&mut ctx);
    // Solving again (even after mutating `lower`) never re-asks a Ready signature.
    let extra = solver.domain(());
    solver.same(lower, extra);
    solver.solve(&mut ctx);

    assert_eq!(
        ctx.generalized,
        [
            (lower, Stage::Infer, 100),
            (lower, Stage::Fixpoint, 101),
            (lower, Stage::AtLastFixpoint, 102),
        ]
    );
    assert_eq!(ctx.received, [(upper, vec![112])]);
}

/// A pending signature wakes immediately in `Infer` when a class it read
/// changes, receives its last `so_far`, and unlocks upper classes upon `Ready`.
#[test]
fn a_pending_signature_wakes_when_a_class_it_read_changes() {
    let (mut solver, mut ctx) = (Solver::<StagedSig>::default(), StagedSigs::default());
    let [lower, upper, watched] = [(); 3].map(|()| solver.domain(()));
    ctx.wait_for_quotient = Some(watched);
    solver.signature(lower, 10);
    solver.instance(upper, ());
    solver.flow(lower, upper);

    solver.solve(&mut ctx);
    // Never ready yet: asked once per stage, upper still blocked.
    assert_eq!(
        ctx.generalized,
        [
            (lower, Stage::Infer, 10),
            (lower, Stage::Fixpoint, 11),
            (lower, Stage::AtLastFixpoint, 12),
        ]
    );
    assert!(ctx.received.is_empty());

    // Giving `watched` a value wakes the stalled generalization in `Infer`.
    let val = solver.value(50, Vec::new());
    solver.same(watched, val);
    solver.solve(&mut ctx);

    assert_eq!(ctx.generalized.last(), Some(&(lower, Stage::Infer, 13)));
    assert_eq!(ctx.received, [(upper, vec![63])]);
}

/// A type system that records `Stage::AtLastFixpoint` callbacks in order and
/// verifies the `decide -> generalize -> instantiate` priority chain.
struct LastPriority;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LastEvent {
    Decide(ClassId),
    Generalize(ClassId, Stage, Option<u32>),
    Instantiate(ClassId, Stage, Option<u32>, usize),
}

#[derive(Default)]
struct LastPriorityState {
    /// Class whose `decide` defaults to `10` at `Stage::AtLastFixpoint`.
    default_hole: Option<ClassId>,
    /// Class whose generalization watches `default_hole` and finishes once it
    /// has a quotient.
    watching_gen: Option<ClassId>,
    /// Class whose generalization finishes only when forced at `AtLastFixpoint`.
    forced_gen: Option<ClassId>,
    /// Class whose instance finishes only when forced at `AtLastFixpoint`.
    forced_inst: Option<ClassId>,
    /// Class above `forced_gen` that finishes as soon as `forced_gen` signs.
    above_forced: Option<ClassId>,
    events: Vec<LastEvent>,
}

impl TypeModel for LastPriority {
    /// Whether this valueless class defaults to `10` at `Stage::AtLastFixpoint`.
    type Domain = bool;
    type Quotient = u32;
    type Signature = u32;
    type Instance = ();
    type WhereClause = u32;
    type Context = LastPriorityState;

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        said: Option<u32>,
        _: &mut R,
        stage: Stage,
        state: &mut LastPriorityState,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, LastPriority>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, LastPriority>,
    {
        let mut is_default = false;
        let mut value_sum: Option<u32> = None;
        for held in nodes {
            match held.node {
                Node::Value(v) => value_sum = Some(value_sum.unwrap_or(0) + v),
                Node::Domain(flag) => is_default |= *flag,
            }
        }
        if let Some(v) = said {
            value_sum = Some(value_sum.unwrap_or(0) + v);
        }
        if let Some(quotient) = value_sum {
            return Some(Decided {
                quotient,
                parts: Vec::new(),
            });
        }
        if stage == Stage::AtLastFixpoint && is_default {
            let hole = state.default_hole.expect("default hole recorded");
            state.events.push(LastEvent::Decide(hole));
            return Some(Decided {
                quotient: 10,
                parts: Vec::new(),
            });
        }
        None
    }

    fn instantiate<'g, S, R>(
        (): (),
        signatures: S,
        _: &[ClassId],
        read: &mut R,
        stage: Stage,
        state: &mut LastPriorityState,
    ) -> Instantiated<LastPriority>
    where
        S: Iterator<Item = (ClassId, &'g u32)>,
        R: Read<'g, LastPriority>,
    {
        let me = read.class();
        let sig_count = signatures.count();
        if state.above_forced == Some(me) {
            state
                .events
                .push(LastEvent::Instantiate(me, stage, None, sig_count));
            return Instantiated::Ready {
                so_far: (),
                where_clauses: Vec::new(),
            };
        }
        if state.forced_inst == Some(me) && stage == Stage::AtLastFixpoint {
            state
                .events
                .push(LastEvent::Instantiate(me, stage, None, sig_count));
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

    fn generalize<'g, I, A, R>(
        so_far: u32,
        _: I,
        _: A,
        read: &mut R,
        stage: Stage,
        state: &mut LastPriorityState,
    ) -> Generalized<u32>
    where
        I: Iterator<Item = &'g ()>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, LastPriority>,
    {
        let me = read.class();
        if state.watching_gen == Some(me) {
            let hole = state.default_hole.expect("default hole recorded");
            let seen = read.quotient(hole).map(|(&q, _)| q);
            if let Some(q) = seen {
                state.events.push(LastEvent::Generalize(me, stage, Some(q)));
                return Generalized::Ready(so_far + q);
            }
            return Generalized::Pending(so_far);
        }
        if state.forced_gen == Some(me) && stage == Stage::AtLastFixpoint {
            state.events.push(LastEvent::Generalize(me, stage, None));
            return Generalized::Ready(so_far + 1);
        }
        Generalized::Pending(so_far)
    }
}

/// At `Stage::AtLastFixpoint`, priority is strictly:
/// `decide` -> `generalize` -> `instantiate`, re-entering `Infer` after each
/// phase that makes progress.
#[test]
fn at_last_fixpoint_runs_decide_then_generalize_then_instantiate_with_re_solving() {
    let (mut solver, mut state) = (
        Solver::<LastPriority>::default(),
        LastPriorityState::default(),
    );
    let hole = solver.domain(true);
    let [watching_gen, forced_gen, above_forced, forced_inst] =
        [(); 4].map(|()| solver.domain(false));
    state.default_hole = Some(hole);
    state.watching_gen = Some(watching_gen);
    state.forced_gen = Some(forced_gen);
    state.above_forced = Some(above_forced);
    state.forced_inst = Some(forced_inst);

    solver.signature(watching_gen, 0);
    solver.signature(forced_gen, 0);
    solver.instance(above_forced, ());
    solver.flow(forced_gen, above_forced);
    solver.instance(forced_inst, ());

    solver.solve(&mut state);

    assert_eq!(
        state.events,
        [
            // 1. decide_at_last_fixpoint runs first and defaults `hole` to 10.
            LastEvent::Decide(hole),
            // 2. Re-solving wakes `watching_gen` in Stage::Infer with hole=10
            //    before generalize_at_last_fixpoint runs.
            LastEvent::Generalize(watching_gen, Stage::Infer, Some(10)),
            // 3. Once decide has nothing left, generalize_at_last_fixpoint forces `forced_gen`.
            LastEvent::Generalize(forced_gen, Stage::AtLastFixpoint, None),
            // 4. Re-solving instantiates `above_forced` in Stage::Infer before
            //    instantiate_at_last_fixpoint runs.
            LastEvent::Instantiate(above_forced, Stage::Infer, None, 1),
            // 5. Finally, instantiate_at_last_fixpoint forces `forced_inst`.
            LastEvent::Instantiate(forced_inst, Stage::AtLastFixpoint, None, 0),
        ]
    );
}

/// A type system in which a signature is of what is above its class: it is
/// ready once as many of the classes above have a quotient as it was given
/// to wait for.
struct Above;

#[derive(Default)]
struct Aboves {
    /// Each time `generalize` was asked: the stage, the classes above it was
    /// given, and the quotients those had, both in the order of the classes.
    asked: Vec<(Stage, Vec<ClassId>, Vec<Option<u32>>)>,
    /// How many times `instantiate` was asked.
    instantiated: usize,
}

impl TypeModel for Above {
    type Domain = ();
    type Quotient = u32;
    /// How many of the classes above are to have a quotient before it is
    /// ready: written when the graph is built, and never found out later.
    type Signature = usize;
    type Instance = ();
    type WhereClause = u32;
    type Context = Aboves;

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        said: Option<u32>,
        _: &mut R,
        _: Stage,
        _: &mut Aboves,
    ) -> Option<Decided<u32>>
    where
        N: Iterator<Item = Held<'g, Above>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, Above>,
    {
        sum(nodes, said)
    }

    fn instantiate<'g, S, R>(
        (): (),
        _: S,
        _: &[ClassId],
        _: &mut R,
        _: Stage,
        aboves: &mut Aboves,
    ) -> Instantiated<Above>
    where
        S: Iterator<Item = (ClassId, &'g usize)>,
        R: Read<'g, Above>,
    {
        aboves.instantiated += 1;
        Instantiated::Ready {
            so_far: (),
            where_clauses: Vec::new(),
        }
    }

    fn generalize<'g, I, A, R>(
        waits_for: usize,
        _: I,
        above: A,
        read: &mut R,
        stage: Stage,
        aboves: &mut Aboves,
    ) -> Generalized<usize>
    where
        I: Iterator<Item = &'g ()>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Above>,
    {
        let mut classes: Vec<ClassId> = above.collect();
        classes.sort_by_key(|class| read.quotient(*class).map(|(quotient, _)| *quotient));
        let quotients: Vec<Option<u32>> = classes
            .iter()
            .map(|class| read.quotient(*class).map(|(quotient, _)| *quotient))
            .collect();
        let decided = quotients.iter().flatten().count();
        aboves.asked.push((stage, classes, quotients));
        if decided >= waits_for {
            Generalized::Ready(waits_for)
        } else {
            Generalized::Pending(waits_for)
        }
    }
}

/// `generalize` is given the classes its class was put below, as
/// `instantiate` is given what is below: each once, whatever was made one
/// with it since.
#[test]
fn generalize_is_given_the_classes_above_its_class() {
    let (mut solver, mut aboves) = (Solver::<Above>::default(), Aboves::default());
    let lower = solver.domain(());
    let [one, two] = [1, 2].map(|value| solver.value(value, Vec::new()));
    let also_two = solver.domain(());
    solver.signature(lower, 2);
    solver.flow(lower, one);
    solver.flow(lower, two);
    solver.flow(lower, also_two);
    solver.same(two, also_two);

    solver.solve(&mut aboves);

    let (_, classes, quotients) = aboves.asked.last().expect("it was asked");
    let names = [solver.find(one), solver.find(two)];
    assert_eq!(classes.as_slice(), names.as_slice());
    assert_eq!(quotients.as_slice(), [Some(1), Some(2)]);
}

/// A signature that waits for what is above is asked again each time a class
/// above gets its quotient, as an instance is each time a class below gets
/// its signature: here long after the last fixpoint it was asked at. What is
/// above it in turn is instantiated only then.
#[test]
fn a_signature_that_waits_is_asked_again_when_a_class_above_gets_its_quotient() {
    let (mut solver, mut aboves) = (Solver::<Above>::default(), Aboves::default());
    let [lower, hole, user] = [(); 3].map(|()| solver.domain(()));
    solver.signature(lower, 1);
    solver.flow(lower, hole);
    solver.instance(user, ());
    solver.flow(lower, user);
    solver.solve(&mut aboves);
    let stages: Vec<Stage> = aboves.asked.iter().map(|(stage, _, _)| *stage).collect();
    assert_eq!(
        stages,
        [Stage::Infer, Stage::Fixpoint, Stage::AtLastFixpoint],
        "once in each stage, and not ready"
    );
    assert_eq!(
        aboves.instantiated, 0,
        "what is above has nothing to be instantiated from"
    );

    let value = solver.value(5, Vec::new());
    solver.same(hole, value);
    solver.solve(&mut aboves);

    let (stage, _, quotients) = aboves.asked.last().expect("it was asked");
    assert_eq!(aboves.asked.len(), 4, "once more");
    assert_eq!(*stage, Stage::Infer);
    assert!(quotients.contains(&Some(5)));
    assert_eq!(aboves.instantiated, 1);
}

/// A signature that is ready is never asked again, whatever becomes of what
/// is above its class: how far it waits was written when the graph was built.
#[test]
fn a_signature_that_is_ready_is_not_asked_again_when_a_class_above_gets_its_quotient() {
    let (mut solver, mut aboves) = (Solver::<Above>::default(), Aboves::default());
    let [lower, hole] = [(); 2].map(|()| solver.domain(()));
    solver.signature(lower, 0);
    solver.flow(lower, hole);
    solver.solve(&mut aboves);
    assert_eq!(aboves.asked.len(), 1);
    assert_eq!(aboves.asked[0].2, [None]);

    let value = solver.value(5, Vec::new());
    solver.same(hole, value);
    solver.solve(&mut aboves);

    assert_eq!(aboves.asked.len(), 1);
}

//! A signature that waits for the structure of what is above its class.

use acvus_typeck::type_model::{
    Answer, Demand, Exact, Generalize, Indexed, Mutability, Quotient, Scalar, TypeDomain,
};
use acvus_typeck::{
    ClassId, Decided, Generalized, Held, Instantiated, Node, Read, Solver, Stage, TypeModel,
};

/// The signatures of the Acvus type system by themselves: nothing is
/// instantiated, a class is the value it was made with, and what
/// `generalize` answered is kept.
struct Waiting;

/// Each time `generalize` answered: the stage, and what it answered.
type Answers = Vec<(Stage, Generalize)>;

impl TypeModel for Waiting {
    type Domain = TypeDomain;
    type Quotient = Quotient;
    type Signature = Generalize;
    type Instance = ();
    type WhereClause = ();
    type Context = Answers;

    fn decide<'g, N, B, R>(
        nodes: N,
        _: B,
        _: Option<()>,
        _: &mut R,
        _: Stage,
        _: &mut Answers,
    ) -> Option<Decided<Quotient>>
    where
        N: Iterator<Item = Held<'g, Waiting>>,
        B: Iterator<Item = ClassId>,
        R: Read<'g, Waiting>,
    {
        let mut values = nodes.filter_map(|held| match held.node {
            Node::Value(value) => Some((value.clone(), held.parts)),
            Node::Domain(_) => None,
        });
        let (quotient, parts) = values.next()?;
        Some(Decided {
            quotient,
            parts: parts.iter().map(|part| (*part).into()).collect(),
        })
    }

    fn instantiate<'g, S, R>(
        (): (),
        _: S,
        _: &[ClassId],
        _: &mut R,
        _: Stage,
        _: &mut Answers,
    ) -> Instantiated<Waiting>
    where
        S: Iterator<Item = (ClassId, &'g Generalize)>,
        R: Read<'g, Waiting>,
    {
        Instantiated::Ready {
            so_far: (),
            where_clauses: Vec::new(),
        }
    }

    fn generalize<'g, I, A, R>(
        so_far: Generalize,
        _: I,
        _: A,
        read: &mut R,
        stage: Stage,
        answers: &mut Answers,
    ) -> Generalized<Generalize>
    where
        I: Iterator<Item = &'g ()>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Waiting>,
    {
        let answer = so_far.advance(std::iter::empty(), read, stage);
        answers.push((stage, answer.clone()));
        match answer {
            Generalize::Result { .. } => Generalized::Ready(answer),
            Generalize::Query { .. } => Generalized::Pending(answer),
        }
    }
}

fn scalar(solver: &mut Solver<Waiting>, scalar: Scalar) -> ClassId {
    solver.value(Exact::Scalar(scalar).into(), Vec::new())
}

fn reference(solver: &mut Solver<Waiting>, mutability: Mutability, target: ClassId) -> ClassId {
    solver.value(Indexed::Ref(mutability).into(), vec![target])
}

/// A class below `above`, whose signature waits for the structure of it.
fn waiting_for(solver: &mut Solver<Waiting>, above: ClassId) -> ClassId {
    let class = solver.domain(TypeDomain::Any);
    solver.signature(
        class,
        Generalize::Query {
            demands: vec![Demand::UntilStructuralEnds(above)],
        },
    );
    solver.flow(class, above);
    class
}

/// The classes the one demand went through, if it is met.
fn through(solver: &mut Solver<Waiting>, answers: &Answers) -> Option<Vec<ClassId>> {
    let Generalize::Result { results } = &answers.last()?.1 else {
        return None;
    };
    let [Answer::StructuralEnd(ids)] = results.as_slice() else {
        return None;
    };
    Some(ids.iter().map(|id| solver.find(*id)).collect())
}

#[test]
fn the_structure_of_a_stack_of_references_ends_at_what_they_refer_to() {
    // `&&mut u8`
    let (mut solver, mut answers) = (Solver::<Waiting>::default(), Answers::new());
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let inner = reference(&mut solver, Mutability::Mut, u8_ty);
    let outer = reference(&mut solver, Mutability::Shared, inner);
    waiting_for(&mut solver, outer);

    solver.solve(&mut answers);

    let expected = [outer, inner, u8_ty].map(|id| solver.find(id));
    assert_eq!(through(&mut solver, &answers), Some(expected.to_vec()));
}

#[test]
fn the_structure_of_what_is_no_structure_ends_at_once() {
    // `u8`
    let (mut solver, mut answers) = (Solver::<Waiting>::default(), Answers::new());
    let u8_ty = scalar(&mut solver, Scalar::U8);
    waiting_for(&mut solver, u8_ty);

    solver.solve(&mut answers);

    let expected = vec![solver.find(u8_ty)];
    assert_eq!(through(&mut solver, &answers), Some(expected));
    assert_eq!(answers.len(), 1, "it was ready when it was first asked");
}

#[test]
fn every_part_of_a_structure_is_followed_in_the_order_of_the_parts() {
    // `Option<(u8, &str)>`
    let (mut solver, mut answers) = (Solver::<Waiting>::default(), Answers::new());
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let str_ty = scalar(&mut solver, Scalar::Str);
    let shared = reference(&mut solver, Mutability::Shared, str_ty);
    let tuple = solver.value(Exact::Tuple(2).into(), vec![u8_ty, shared]);
    let option = solver.value(Exact::Option.into(), vec![tuple]);
    waiting_for(&mut solver, option);

    solver.solve(&mut answers);

    let expected = [option, tuple, u8_ty, shared, str_ty].map(|id| solver.find(id));
    assert_eq!(through(&mut solver, &answers), Some(expected.to_vec()));
}

#[test]
fn a_part_without_a_value_is_waited_for_until_the_last_fixpoint_and_ends_the_structure_there() {
    // `&_`
    let (mut solver, mut answers) = (Solver::<Waiting>::default(), Answers::new());
    let variable = solver.domain(TypeDomain::Any);
    let outer = reference(&mut solver, Mutability::Shared, variable);
    waiting_for(&mut solver, outer);

    solver.solve(&mut answers);

    let waited: Vec<(Stage, bool)> = answers
        .iter()
        .map(|(stage, answer)| (*stage, matches!(answer, Generalize::Result { .. })))
        .collect();
    assert_eq!(
        waited,
        [
            (Stage::Infer, false),
            (Stage::Fixpoint, false),
            (Stage::AtLastFixpoint, true)
        ]
    );
    let expected = [outer, variable].map(|id| solver.find(id));
    assert_eq!(through(&mut solver, &answers), Some(expected.to_vec()));
}

#[test]
fn the_structure_ends_at_a_literal_though_it_has_no_value_yet() {
    // `&0`: which type the literal is, is still to come; that it is a scalar
    // is not
    let (mut solver, mut answers) = (Solver::<Waiting>::default(), Answers::new());
    let zero = solver.domain(TypeDomain::Float);
    let outer = reference(&mut solver, Mutability::Shared, zero);
    waiting_for(&mut solver, outer);

    solver.solve(&mut answers);

    let expected = [outer, zero].map(|id| solver.find(id));
    assert_eq!(through(&mut solver, &answers), Some(expected.to_vec()));
    assert_eq!(answers.len(), 1, "it was ready when it was first asked");
}

#[test]
fn a_signature_that_is_ready_is_what_it_was_whatever_comes_above_later() {
    // `&&mut u8`, and later its class is made one with another
    let (mut solver, mut answers) = (Solver::<Waiting>::default(), Answers::new());
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let inner = reference(&mut solver, Mutability::Mut, u8_ty);
    let outer = reference(&mut solver, Mutability::Shared, inner);
    waiting_for(&mut solver, outer);
    solver.solve(&mut answers);
    let asked = answers.len();

    let other = solver.domain(TypeDomain::Any);
    solver.same(u8_ty, other);
    solver.solve(&mut answers);

    assert_eq!(answers.len(), asked);
}

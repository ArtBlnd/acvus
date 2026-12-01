//! The identity: an instance that only waits.
//!
//!     x  <  instance  <<  signature  <  y
//!
//! The signature waits for the structure of `y`, which is above it. The
//! instance has `x` and the signature below it, waits for nothing of `x`, and
//! says as soon as the signature is there that `x` and `y` are one type as
//! they are. Whoever reads the graph then finds what it would find had `x`
//! and `y` been made one class directly.

mod draw;

use acvus_typeck::Solver;
use acvus_typeck::type_model::{Constructor, Exact, Indexed, Mutability, Refusal, Scalar, Types};
use draw::{identity, read, reference, refusals, scalar, solve, variable};

#[test]
fn two_ends_are_one_type_once_the_structure_of_the_upper_one_is_there() {
    // `y: &u8`
    let mut solver = Solver::<Types>::default();
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let y = reference(&mut solver, Mutability::Shared, u8_ty);
    let x = variable(&mut solver);
    identity(&mut solver, x, y);

    solve(&mut solver);

    assert_eq!(solver.find(x), solver.find(y));
    assert_eq!(read(&mut solver, x), "&Exact(Scalar(U8))");
}

#[test]
fn it_reads_as_two_ends_that_were_made_one_class_directly() {
    let draw_y = |solver: &mut Solver<Types>| {
        let u8_ty = scalar(solver, Scalar::U8);
        let inner = reference(solver, Mutability::Mut, u8_ty);
        reference(solver, Mutability::Shared, inner)
    };
    let through_the_identity = {
        let mut solver = Solver::<Types>::default();
        let y = draw_y(&mut solver);
        let x = variable(&mut solver);
        identity(&mut solver, x, y);
        solve(&mut solver);
        read(&mut solver, x)
    };
    let directly = {
        let mut solver = Solver::<Types>::default();
        let y = draw_y(&mut solver);
        let x = variable(&mut solver);
        solver.same(x, y);
        solve(&mut solver);
        read(&mut solver, x)
    };

    assert_eq!(through_the_identity, directly);
    assert_eq!(directly, "&&mut Exact(Scalar(U8))");
}

#[test]
fn an_upper_end_nothing_gives_a_value_is_one_class_with_the_lower_all_the_same() {
    // `y` is nothing; later `y: &mut u8`
    let mut solver = Solver::<Types>::default();
    let y = variable(&mut solver);
    let x = variable(&mut solver);
    identity(&mut solver, x, y);

    solve(&mut solver);

    assert_eq!(solver.find(x), solver.find(y), "one class, of no type yet");
    assert_eq!(read(&mut solver, x), "_");

    let u8_ty = scalar(&mut solver, Scalar::U8);
    let value = reference(&mut solver, Mutability::Mut, u8_ty);
    solver.same(y, value);
    solve(&mut solver);

    assert_eq!(read(&mut solver, x), "&mut Exact(Scalar(U8))");
}

#[test]
fn the_lower_end_may_have_its_value_already_and_its_parts_are_made_one() {
    // `x: &u8`, `y: &u8`, written apart
    let mut solver = Solver::<Types>::default();
    let (below_u8, above_u8) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::U8),
    );
    let x = reference(&mut solver, Mutability::Shared, below_u8);
    let y = reference(&mut solver, Mutability::Shared, above_u8);
    identity(&mut solver, x, y);

    solve(&mut solver);

    assert_eq!(solver.find(x), solver.find(y));
    assert_eq!(solver.find(below_u8), solver.find(above_u8));
}

#[test]
fn two_ends_that_are_not_one_type_as_they_are_are_refused() {
    // `x: str`, `y: &u8`
    let mut solver = Solver::<Types>::default();
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let y = reference(&mut solver, Mutability::Shared, u8_ty);
    let x = scalar(&mut solver, Scalar::Str);
    identity(&mut solver, x, y);

    solve(&mut solver);

    let met = vec![
        Constructor::Exact(Exact::Scalar(Scalar::Str)),
        Constructor::Indexed(Indexed::Ref(Mutability::Shared)),
    ];
    assert_eq!(refusals(&mut solver, x), [Refusal::Mismatch(met)]);
    assert_eq!(
        solver.find(x),
        solver.find(y),
        "both are of the class that is refused"
    );
    assert_eq!(
        read(&mut solver, u8_ty),
        "Exact(Scalar(U8))",
        "its parts are as they were"
    );
}

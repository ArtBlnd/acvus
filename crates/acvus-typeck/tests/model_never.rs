//! Never: the type of what is written where no value comes to be.
//!
//! It is a type that whoever builds the graph puts where a `return` or the
//! like is written. It is below every type: in a class with anything else,
//! the class is that, and nothing has to say so.

mod draw;

use acvus_typeck::type_model::{Mutability, Scalar, Types};
use acvus_typeck::{ClassId, Solver};
use draw::{
    Named, axioms, call, declared, hole, identity, join, literal, never, read, references,
    refusals, scalar, solve,
};

const U8: &str = "Exact(Scalar(U8))";
const I32: &str = "Exact(Scalar(I32))";

/// What `end` and never meet at, and the axioms said of it.
fn with_never<F>(draw: F) -> (String, Vec<String>)
where
    F: FnOnce(&mut Solver<Types>) -> ClassId,
{
    let mut solver = Solver::<Types>::default();
    let ends = [draw(&mut solver), never(&mut solver)];
    let x = hole(&mut solver);
    join(&mut solver, x, &ends);
    solve(&mut solver);
    (read(&mut solver, x), axioms(&mut solver, x, &ends))
}

#[test]
fn a_type_and_never_meet_at_the_type() {
    // `if c { 1u8 } else { return }`
    let (x, _) = with_never(|solver| scalar(solver, Scalar::U8));

    assert_eq!(x, U8);
}

#[test]
fn a_reference_and_never_meet_at_the_reference_and_nothing_is_taken_off_it() {
    // `if c { &a } else { return }`
    let (x, said) = with_never(|solver| {
        let u8_ty = scalar(solver, Scalar::U8);
        references(solver, &[Mutability::Shared], u8_ty)[0]
    });

    assert_eq!(x, format!("&{U8}"));
    assert_eq!(said, ["Join"]);
}

#[test]
fn a_literal_and_never_meet_at_what_the_literal_is_by_default() {
    // `if c { 1 } else { return }`
    let (x, _) = with_never(literal);

    assert_eq!(x, I32);
}

#[test]
fn never_and_never_meet_at_never() {
    let (x, _) = with_never(never);

    assert_eq!(x, "Never");
}

#[test]
fn an_object_and_never_meet_at_the_object() {
    // `if c { {a: 1u8} } else { return }`
    let (mut solver, mut named) = (Solver::<Types>::default(), Named::new());
    let a = scalar(&mut solver, Scalar::U8);
    let ends = [named.object(&mut solver, &[("a", a)]), never(&mut solver)];
    let x = hole(&mut solver);
    join(&mut solver, x, &ends);

    named.solve(&mut solver);

    assert_eq!(named.read(&mut solver, x), "{a: U8}");
}

#[test]
fn never_is_what_a_place_is_written_to_be() {
    // `let x: u8 = return;`
    let mut solver = Solver::<Types>::default();
    let (x, returned) = (scalar(&mut solver, Scalar::U8), never(&mut solver));
    identity(&mut solver, x, returned);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), U8);
    assert!(refusals(&mut solver, x).is_empty());
}

#[test]
fn never_is_what_a_candidate_wants_of_it() {
    // `len(str) -> u8`;  `len(return)`
    let mut solver = Solver::<Types>::default();
    let (str_ty, u8_ty) = (
        scalar(&mut solver, Scalar::Str),
        scalar(&mut solver, Scalar::U8),
    );
    let len = declared(&mut solver, &[str_ty], u8_ty);
    let returned = never(&mut solver);
    let length = call(&mut solver, &[len], &[returned]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, length), U8);
    assert!(refusals(&mut solver, returned).is_empty());
}

#[test]
fn never_speaks_against_no_candidate() {
    // `add(u8, u8)`, `add(i32, i32)`;  `add(return, y)` with `y: u8`
    let mut solver = Solver::<Types>::default();
    let adds = [Scalar::U8, Scalar::I32].map(|of| {
        let ty = scalar(&mut solver, of);
        declared(&mut solver, &[ty, ty], ty)
    });
    let (returned, y) = (never(&mut solver), scalar(&mut solver, Scalar::U8));
    let sum = call(&mut solver, &adds, &[returned, y]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, sum), U8);
}

//! A coercion is a casting written at the use: a candidate that is applied.
//!
//! Nothing converts a value where it flows. Where one type is to become
//! another, whoever builds the graph puts the casting there by its name, as a
//! call of a candidate of one parameter, and the call is chosen and decided
//! as any other.

mod draw;

use acvus_typeck::type_model::{Mutability, Scalar, Types};
use acvus_typeck::{ClassId, Solver};
use draw::{call, declared, hole, identity, literal, read, references, scalar, solve, variable};

use Mutability::{Mut, Shared};

const U8: &str = "Exact(Scalar(U8))";
const I32: &str = "Exact(Scalar(I32))";

/// `(&mut T) -> &T`
fn shared(solver: &mut Solver<Types>) -> ClassId {
    let t = variable(solver);
    let from = references(solver, &[Mut], t)[0];
    let into = references(solver, &[Shared], t)[0];
    declared(solver, &[from], into)
}

/// `(from) -> into`
fn widening(solver: &mut Solver<Types>, from: Scalar, into: Scalar) -> ClassId {
    let (from, into) = (scalar(solver, from), scalar(solver, into));
    declared(solver, &[from], into)
}

#[test]
fn a_mutable_reference_is_cast_to_a_shared_one_and_is_what_it_was() {
    // `a: &mut u8`;  `a as &_`
    let mut solver = Solver::<Types>::default();
    let cast = shared(&mut solver);
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let a = references(&mut solver, &[Mut], u8_ty)[0];
    let of_a = call(&mut solver, &[cast], &[a]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_a), format!("&{U8}"));
    assert_eq!(read(&mut solver, a), format!("&mut {U8}"));
}

#[test]
fn what_is_cast_goes_on_as_what_it_was_cast_to() {
    // `a: &mut u8`;  `let x: &u8 = a as &_;`
    let mut solver = Solver::<Types>::default();
    let cast = shared(&mut solver);
    let (one, other) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::U8),
    );
    let a = references(&mut solver, &[Mut], one)[0];
    let x = references(&mut solver, &[Shared], other)[0];
    let of_a = call(&mut solver, &[cast], &[a]);
    identity(&mut solver, x, of_a);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), format!("&{U8}"));
    assert_eq!(solver.find(one), solver.find(other));
}

#[test]
fn a_casting_of_what_has_no_type_gives_it_the_type_it_casts_from() {
    // `let a;  a as &_`
    let mut solver = Solver::<Types>::default();
    let cast = shared(&mut solver);
    let a = hole(&mut solver);
    let of_a = call(&mut solver, &[cast], &[a]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, a), "&mut _");
    assert_eq!(read(&mut solver, of_a), "&_");
}

#[test]
fn among_castings_of_one_name_the_one_that_takes_the_value_is_applied() {
    // `(u8) -> i32`, `(&mut T) -> &T`;  `a: &mut u8`, `b: u8`
    let mut solver = Solver::<Types>::default();
    let casts = [
        widening(&mut solver, Scalar::U8, Scalar::I32),
        shared(&mut solver),
    ];
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let a = references(&mut solver, &[Mut], u8_ty)[0];
    let b = scalar(&mut solver, Scalar::U8);
    let of_a = call(&mut solver, &casts, &[a]);
    let of_b = call(&mut solver, &casts, &[b]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_a), format!("&{U8}"));
    assert_eq!(read(&mut solver, of_b), I32);
}

#[test]
fn a_literal_is_cast_once_it_has_taken_its_default() {
    // `(u8) -> i32`, `(i32) -> u8`;  `1 as _`
    let mut solver = Solver::<Types>::default();
    let casts = [
        widening(&mut solver, Scalar::U8, Scalar::I32),
        widening(&mut solver, Scalar::I32, Scalar::U8),
    ];
    let one = literal(&mut solver);
    let of_one = call(&mut solver, &casts, &[one]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, one), I32);
    assert_eq!(read(&mut solver, of_one), U8);
}

#[test]
fn what_no_casting_takes_is_refused_and_is_what_it_was() {
    // `(u8) -> i32`, `(&mut T) -> &T`;  `"s" as _`
    let mut solver = Solver::<Types>::default();
    let casts = [
        widening(&mut solver, Scalar::U8, Scalar::I32),
        shared(&mut solver),
    ];
    let s = scalar(&mut solver, Scalar::Str);
    let of_s = call(&mut solver, &casts, &[s]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_s), r#"refused["NoCandidate"]"#);
    assert_eq!(read(&mut solver, s), "Exact(Scalar(Str))");
}

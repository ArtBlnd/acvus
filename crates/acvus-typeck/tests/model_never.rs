//! Never: the type of what is written where no value comes to be.
//!
//! Whoever builds the graph puts it where a `return` or the like is written.
//! It is the empty type: it adds nothing to a class. What it is made one
//! class with is what that would be without it, and nothing has to say so;
//! and a class nothing else is in is never.

mod draw;

use acvus_typeck::type_model::{Mutability, Scalar, Types};
use acvus_typeck::{ClassId, Solver};
use draw::{
    Named, adjust, axioms, body, call, declared, hole, identity, join, lambda, literal, never,
    read, references, refusals, scalar, solve, variable,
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
    let x = variable(&mut solver);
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
    let x = variable(&mut solver);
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

// -- Never adds nothing to a class --------------------------------------------------------
//
// What never is made one class with is what it would be without it. So a
// literal that meets never is still to take its type, from what it meets
// after or by its default, however the two came to be one class.

#[test]
fn a_literal_that_meets_never_is_what_it_is_given_to_afterwards() {
    // `let y: u8 = if c { 0 } else { return };`
    let mut solver = Solver::<Types>::default();
    let (zero, returned) = (literal(&mut solver), never(&mut solver));
    let x = variable(&mut solver);
    join(&mut solver, x, &[zero, returned]);
    let y = scalar(&mut solver, Scalar::U8);
    adjust(&mut solver, x, y);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), U8);
    assert_eq!(read(&mut solver, zero), U8);
    assert!(refusals(&mut solver, y).is_empty());
}

#[test]
fn what_never_and_a_literal_are_both_put_in_is_what_the_literal_is_in_either_order() {
    // `let x = return; x = 0;`, and `let x = 0; x = return;`
    for is_never_first in [true, false] {
        let mut solver = Solver::<Types>::default();
        let (zero, returned) = (literal(&mut solver), never(&mut solver));
        let x = variable(&mut solver);
        if is_never_first {
            adjust(&mut solver, returned, x);
            adjust(&mut solver, zero, x);
        } else {
            adjust(&mut solver, zero, x);
            adjust(&mut solver, returned, x);
        }

        solve(&mut solver);

        assert_eq!(read(&mut solver, x), I32);
    }
}

#[test]
fn what_nothing_but_never_is_put_in_is_never() {
    // `let x = return;`
    let mut solver = Solver::<Types>::default();
    let returned = never(&mut solver);
    let x = variable(&mut solver);
    adjust(&mut solver, returned, x);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), "Never");
}

#[test]
fn never_says_nothing_of_a_place_that_has_its_type() {
    // `let mut x = 1u8; x = return;`
    let mut solver = Solver::<Types>::default();
    let (x, returned) = (scalar(&mut solver, Scalar::U8), never(&mut solver));
    adjust(&mut solver, returned, x);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), U8);
    assert!(refusals(&mut solver, x).is_empty());
}

#[test]
fn a_literal_and_never_that_a_call_makes_one_are_what_the_literal_is() {
    // `fn g<T>(a: T, b: T) -> T;  g(1, return)`
    let mut solver = Solver::<Types>::default();
    let t = hole(&mut solver);
    let g = declared(&mut solver, &[t, t], t);
    let (one, returned) = (literal(&mut solver), never(&mut solver));
    let given = call(&mut solver, &[g], &[one, returned]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, given), I32);
    assert_eq!(read(&mut solver, one), I32);
}

#[test]
fn a_literal_and_never_that_a_call_makes_one_are_what_they_are_given_to() {
    // `fn g<T>(a: T, b: T) -> T;  fn f(x: u8);  f(g(1, return))`
    let mut solver = Solver::<Types>::default();
    let t = hole(&mut solver);
    let g = declared(&mut solver, &[t, t], t);
    let (one, returned) = (literal(&mut solver), never(&mut solver));
    let given = call(&mut solver, &[g], &[one, returned]);
    let (u8_ty, unit) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::Unit),
    );
    let f = declared(&mut solver, &[u8_ty], unit);
    call(&mut solver, &[f], &[given]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, given), U8);
    assert_eq!(read(&mut solver, one), U8);
}

#[test]
fn what_a_function_that_gives_never_gives_is_never_for_each_call_by_itself() {
    // `fn stop() -> !;  if c { 1u8 } else { stop() };  if d { "s" } else { stop() }`
    let mut solver = Solver::<Types>::default();
    let gives = never(&mut solver);
    let stop = declared(&mut solver, &[], gives);
    let (u8_ty, str_ty) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::Str),
    );
    let (first, second) = (
        call(&mut solver, &[stop], &[]),
        call(&mut solver, &[stop], &[]),
    );
    let (x, y) = (variable(&mut solver), variable(&mut solver));
    join(&mut solver, x, &[u8_ty, first]);
    join(&mut solver, y, &[str_ty, second]);
    let alone = call(&mut solver, &[stop], &[]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), U8);
    assert_eq!(read(&mut solver, y), "Exact(Scalar(Str))");
    assert_eq!(read(&mut solver, alone), "Never");
}

#[test]
fn a_lambda_that_gives_never_is_not_waited_for() {
    // `let f = |x: u8| return;  f(0)`: the literal is what `f` takes
    let mut solver = Solver::<Types>::default();
    let (u8_ty, returned) = (scalar(&mut solver, Scalar::U8), never(&mut solver));
    let f = body(&mut solver);
    lambda(&mut solver, f, &[u8_ty], returned);
    let zero = literal(&mut solver);
    let given = call(&mut solver, &[f], &[zero]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, zero), U8);
    assert_eq!(read(&mut solver, given), "Never");
}

#[test]
fn what_comes_into_a_class_that_was_found_to_be_never_is_decided_as_it_comes() {
    // `let x = return;` is solved, and then `x = 0;` is drawn
    let mut solver = Solver::<Types>::default();
    let returned = never(&mut solver);
    let x = variable(&mut solver);
    adjust(&mut solver, returned, x);
    solve(&mut solver);
    assert_eq!(read(&mut solver, x), "Never");

    let zero = literal(&mut solver);
    adjust(&mut solver, zero, x);
    solve(&mut solver);

    assert_eq!(read(&mut solver, x), I32);
}

//! An adjustment: a value brought to the type of where it goes.
//!
//!     instance  <<  signature  <  d            (the instance names `a`)
//!
//! The signature waits for the structure of `d`, where the value goes. The
//! instance waits for the references of `a`, the value, and counts them
//! against those of `d`: the ones `a` has too many are taken off, the ones it
//! lacks are put on, and what is then as deep as `d` is one class with it as
//! it is. The class of `d` holds what was done to `a`.

mod draw;

use acvus_typeck::Solver;
use acvus_typeck::type_model::{Mutability, Scalar, Types};
use draw::{adjust, axioms, identity, literal, read, references, scalar, solve, variable};

use Mutability::{Mut, Shared};

const U8: &str = "Exact(Scalar(U8))";

/// `u8` under `stack`: the id of the whole, and of each reference.
fn written(solver: &mut Solver<Types>, stack: &[Mutability]) -> acvus_typeck::ClassId {
    let end = scalar(solver, Scalar::U8);
    references(solver, stack, end)
        .first()
        .copied()
        .unwrap_or(end)
}

/// `a` of the one stack adjusted to `d` of the other: what each reads as
/// afterwards, and the axioms said of `d`.
fn adjusted(a: &[Mutability], d: &[Mutability]) -> (String, String, Vec<String>) {
    let mut solver = Solver::<Types>::default();
    let (a, d) = (written(&mut solver, a), written(&mut solver, d));
    adjust(&mut solver, a, d);
    solve(&mut solver);
    (
        read(&mut solver, a),
        read(&mut solver, d),
        axioms(&mut solver, d, &[a]),
    )
}

#[test]
fn a_value_that_is_what_is_wanted_is_adjusted_by_nothing() {
    // `a: &mut u8` to `d: &mut u8`, written apart
    let mut solver = Solver::<Types>::default();
    let (a, d) = (written(&mut solver, &[Mut]), written(&mut solver, &[Mut]));
    adjust(&mut solver, a, d);

    solve(&mut solver);

    assert_eq!(solver.find(a), solver.find(d));
    assert_eq!(read(&mut solver, d), format!("&mut {U8}"));
    assert!(
        axioms(&mut solver, d, &[a]).is_empty(),
        "an adjustment by nothing is not kept"
    );
}

#[test]
fn a_reference_is_put_on_a_value_that_lacks_one() {
    // `a: u8` to `d: &mut u8`
    let (a, d, said) = adjusted(&[], &[Mut]);

    assert_eq!(a, U8, "the value is what it was");
    assert_eq!(d, format!("&mut {U8}"));
    assert_eq!(said, ["Autoref(0)"]);
}

#[test]
fn the_value_a_reference_is_put_on_is_what_the_reference_refers_to() {
    // `a: u8` to `d: &mut _`
    let mut solver = Solver::<Types>::default();
    let a = scalar(&mut solver, Scalar::U8);
    let refers_to = variable(&mut solver);
    let d = references(&mut solver, &[Mut], refers_to)[0];
    adjust(&mut solver, a, d);

    solve(&mut solver);

    assert_eq!(solver.find(refers_to), solver.find(a));
    assert_eq!(read(&mut solver, d), format!("&mut {U8}"));
}

#[test]
fn a_reference_is_taken_off_a_value_that_has_one_too_many() {
    // `a: &&mut u8` to `d: &mut u8`
    let (a, d, said) = adjusted(&[Shared, Mut], &[Mut]);

    assert_eq!(a, format!("&&mut {U8}"), "the value is what it was");
    assert_eq!(d, format!("&mut {U8}"));
    assert_eq!(said, ["Deref(0)"]);
}

#[test]
fn as_many_references_are_put_on_or_taken_off_as_the_two_differ_by() {
    assert_eq!(
        adjusted(&[], &[Shared, Mut]).2,
        ["Autoref(0)", "Autoref(0)"]
    );
    assert_eq!(adjusted(&[Mut], &[Shared, Mut]).2, ["Autoref(0)"]);
    assert_eq!(
        adjusted(&[Shared, Shared, Mut], &[Mut]).2,
        ["Deref(0)", "Deref(0)"]
    );
}

#[test]
fn the_references_that_are_left_are_to_be_the_same() {
    // `a: &u8` to `d: &mut &mut u8`: one is put on, and `&` is left against `&mut`
    let (a, d, said) = adjusted(&[Shared], &[Mut, Mut]);

    assert_eq!(a, r#"refused["Mismatch"]"#);
    assert_eq!(d, r#"&mut refused["Mismatch"]"#);
    assert_eq!(said, ["Autoref(0)"], "what was done to the value is kept");
}

#[test]
fn two_of_one_depth_that_differ_are_not_adjusted() {
    // `a: &mut u8` to `d: &u8`
    let (a, d, _) = adjusted(&[Mut], &[Shared]);

    assert_eq!(a, r#"refused["Mismatch"]"#);
    assert_eq!(d, r#"refused["Mismatch"]"#);
}

#[test]
fn what_is_under_the_references_is_to_be_one_type() {
    // `a: str` to `d: &mut u8`
    let mut solver = Solver::<Types>::default();
    let a = scalar(&mut solver, Scalar::Str);
    let d = written(&mut solver, &[Mut]);
    adjust(&mut solver, a, d);

    solve(&mut solver);

    assert_eq!(read(&mut solver, a), r#"refused["Mismatch"]"#);
    assert_eq!(read(&mut solver, d), r#"&mut refused["Mismatch"]"#);
}

#[test]
fn a_value_that_gets_its_type_while_solving_is_waited_for() {
    // `a` is `u8` by an identity; `d: &mut u8`
    let mut solver = Solver::<Types>::default();
    let a = variable(&mut solver);
    let d = written(&mut solver, &[Mut]);
    adjust(&mut solver, a, d);
    let given = scalar(&mut solver, Scalar::U8);
    identity(&mut solver, a, given);

    solve(&mut solver);

    assert_eq!(read(&mut solver, a), U8);
    assert_eq!(axioms(&mut solver, d, &[a]), ["Autoref(0)"]);
}

#[test]
fn a_value_nothing_gives_a_type_is_what_is_wanted() {
    // `a` is nothing; `d: &mut u8`
    let mut solver = Solver::<Types>::default();
    let a = variable(&mut solver);
    let d = written(&mut solver, &[Mut]);
    adjust(&mut solver, a, d);

    solve(&mut solver);

    assert_eq!(solver.find(a), solver.find(d));
    assert_eq!(read(&mut solver, a), format!("&mut {U8}"));
    assert!(axioms(&mut solver, d, &[a]).is_empty());
}

#[test]
fn where_nothing_is_wanted_the_value_goes_as_it_is() {
    // `a: &u8`; `d` is nothing
    let mut solver = Solver::<Types>::default();
    let a = written(&mut solver, &[Shared]);
    let d = variable(&mut solver);
    adjust(&mut solver, a, d);

    solve(&mut solver);

    assert_eq!(solver.find(a), solver.find(d));
    assert_eq!(read(&mut solver, d), format!("&{U8}"));
}

#[test]
fn what_is_adjusted_does_not_depend_on_the_run() {
    let results: Vec<_> = (0..50).map(|_| adjusted(&[Shared, Mut], &[Mut])).collect();

    assert!(results.windows(2).all(|pair| pair[0] == pair[1]));
}

// -- A literal that is adjusted ---------------------------------------------------------
//
// Which type a literal is, is still to come, but it is a scalar whichever:
// it has no references. So it is not waited for, and is adjusted as it is.

#[test]
fn a_literal_is_the_type_of_where_it_goes() {
    // `let x = {y: 1u8}; x.y = 0;`: `0` to `d: u8`
    let mut solver = Solver::<Types>::default();
    let (zero, d) = (literal(&mut solver), written(&mut solver, &[]));
    adjust(&mut solver, zero, d);

    solve(&mut solver);

    assert_eq!(read(&mut solver, zero), U8);
    assert_eq!(read(&mut solver, d), U8);
}

#[test]
fn a_reference_is_put_on_a_literal_as_on_any_value() {
    // `0` to `d: &u8`
    let mut solver = Solver::<Types>::default();
    let (zero, d) = (literal(&mut solver), written(&mut solver, &[Shared]));
    adjust(&mut solver, zero, d);

    solve(&mut solver);

    assert_eq!(
        read(&mut solver, zero),
        U8,
        "the literal is what is referred to"
    );
    assert_eq!(read(&mut solver, d), format!("&{U8}"));
    assert_eq!(axioms(&mut solver, d, &[zero]), ["Autoref(0)"]);
}

#[test]
fn a_literal_that_goes_where_nothing_is_known_takes_its_default() {
    // `let x = 0;`
    let mut solver = Solver::<Types>::default();
    let (zero, d) = (literal(&mut solver), variable(&mut solver));
    adjust(&mut solver, zero, d);

    solve(&mut solver);

    assert_eq!(read(&mut solver, d), "Exact(Scalar(I32))");
}

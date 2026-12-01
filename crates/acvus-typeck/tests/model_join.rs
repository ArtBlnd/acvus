//! A join: values that meet in one position.
//!
//!     x  <  instance  <<  signature  <  { y, z, .. }
//!
//! The signature waits for the structure of every upper end. The instance has
//! `x` and the signature below it and waits for nothing of `x`. Once the
//! signature is there, how many references each upper end begins with is
//! there to read: the deeper ones are dereferenced down to the shallowest,
//! and every reference of every end is then one class, which is the reference
//! they meet at. What the references refer to is one class by itself, as it
//! is.

mod draw;

use acvus_typeck::type_model::{Mutability, Scalar, Types};
use acvus_typeck::{ClassId, Solver};
use draw::{axioms, identity, join, literal, read, references, scalar, solve, variable};

use Mutability::{Mut, Shared};

const U8: &str = "Exact(Scalar(U8))";

/// The join of types that are `u8` under each of `stacks`: what the position
/// reads as, and the axioms that were said of it.
fn joined(stacks: &[&[Mutability]]) -> (String, Vec<String>) {
    let mut solver = Solver::<Types>::default();
    let above: Vec<ClassId> = stacks
        .iter()
        .map(|stack| {
            let end = scalar(&mut solver, Scalar::U8);
            references(&mut solver, stack, end)
                .first()
                .copied()
                .unwrap_or(end)
        })
        .collect();
    let x = variable(&mut solver);
    join(&mut solver, x, &above);
    solve(&mut solver);
    (read(&mut solver, x), axioms(&mut solver, x, &above))
}

// -- `&&&&T` and `&T` ----------------------------------------------------------

#[test]
fn every_reference_of_every_end_is_one_class_and_what_they_refer_to_another() {
    // `y: &&&&T`, `z: &T`, and nothing says what either `T` is
    let mut solver = Solver::<Types>::default();
    let (t_of_y, t_of_z) = (variable(&mut solver), variable(&mut solver));
    let y = references(&mut solver, &[Shared; 4], t_of_y);
    let z = references(&mut solver, &[Shared], t_of_z);
    let x = variable(&mut solver);
    join(&mut solver, x, &[y[0], z[0]]);

    solve(&mut solver);

    let class = solver.find(x);
    for reference in y.iter().chain(&z) {
        assert_eq!(solver.find(*reference), class);
    }
    assert_eq!(
        axioms(&mut solver, x, &[y[0], z[0]]),
        ["Deref(0)", "Deref(0)", "Deref(0)", "Join"]
    );
    for id in y.iter().chain(&z).chain([&x]) {
        assert_eq!(
            read(&mut solver, *id),
            "&_",
            "it reads the same from anywhere"
        );
    }
    assert_eq!(
        solver.find(t_of_y),
        solver.find(t_of_z),
        "one class, of no type yet"
    );
    assert_ne!(solver.find(t_of_y), class);
}

#[test]
fn what_the_references_refer_to_is_one_class_where_it_is_one_type() {
    // `&&&&u8`, `&u8`, each `u8` written apart
    let mut solver = Solver::<Types>::default();
    let (t_of_y, t_of_z) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::U8),
    );
    let y = references(&mut solver, &[Shared; 4], t_of_y);
    let z = references(&mut solver, &[Shared], t_of_z);
    let x = variable(&mut solver);
    join(&mut solver, x, &[y[0], z[0]]);

    solve(&mut solver);

    assert_eq!(solver.find(t_of_y), solver.find(t_of_z));
    assert_eq!(read(&mut solver, y[2]), format!("&{U8}"));
}

#[test]
fn what_one_end_refers_to_may_be_what_gives_the_other_its_type() {
    // `&&&&_`, `&u8`
    let mut solver = Solver::<Types>::default();
    let (t_of_y, t_of_z) = (variable(&mut solver), scalar(&mut solver, Scalar::U8));
    let y = references(&mut solver, &[Shared; 4], t_of_y);
    let z = references(&mut solver, &[Shared], t_of_z);
    let x = variable(&mut solver);
    join(&mut solver, x, &[y[0], z[0]]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, t_of_y), U8);
    assert_eq!(read(&mut solver, x), format!("&{U8}"));
}

#[test]
fn what_the_references_refer_to_is_to_be_one_type() {
    // `&&&&u8`, `&str`
    let mut solver = Solver::<Types>::default();
    let (t_of_y, t_of_z) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::Str),
    );
    let y = references(&mut solver, &[Shared; 4], t_of_y);
    let z = references(&mut solver, &[Shared], t_of_z);
    let x = variable(&mut solver);
    join(&mut solver, x, &[y[0], z[0]]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, t_of_y), r#"refused["Mismatch"]"#);
    assert_eq!(
        read(&mut solver, x),
        r#"&refused["Mismatch"]"#,
        "the references met all the same"
    );
}

// -- What meets at what --------------------------------------------------------

#[test]
fn a_mutable_and_a_shared_reference_meet_at_the_shared_one() {
    assert_eq!(
        joined(&[&[Mut], &[Shared]]),
        (format!("&{U8}"), vec!["Join".into()])
    );
}

#[test]
fn two_mutable_references_meet_at_a_mutable_one() {
    assert_eq!(
        joined(&[&[Mut], &[Mut]]),
        (format!("&mut {U8}"), vec!["Join".into()])
    );
}

#[test]
fn a_reference_that_is_taken_off_is_met_with_too() {
    // `&&mut u8`, `&mut u8`: through a shared reference nothing is mutable
    let (x, said) = joined(&[&[Shared, Mut], &[Mut]]);

    assert_eq!(x, format!("&{U8}"));
    assert_eq!(said, ["Deref(0)", "Join"]);
}

#[test]
fn ends_as_deep_as_one_another_meet_reference_by_reference() {
    // `&&mut u8`, `&&u8`
    let (x, said) = joined(&[&[Shared, Mut], &[Shared, Shared]]);

    assert_eq!(x, format!("&&{U8}"));
    assert_eq!(said, ["Join", "Join"]);
}

#[test]
fn three_ends_of_three_depths_meet() {
    // `&mut u8`, `&&&u8`, `&&mut u8`
    let (x, said) = joined(&[&[Mut], &[Shared, Shared, Shared], &[Shared, Mut]]);

    assert_eq!(x, format!("&{U8}"));
    assert_eq!(said, ["Deref(1)", "Deref(1)", "Deref(2)", "Join"]);
}

#[test]
fn what_is_no_reference_meets_what_it_is() {
    // `u8`, `u8`: nothing to dereference and nothing to join
    assert_eq!(joined(&[&[], &[]]), (U8.to_string(), Vec::new()));
}

#[test]
fn what_meets_does_not_depend_on_the_order_the_ends_were_given_in() {
    let orders: [&[&[Mutability]]; 2] = [
        &[&[Shared, Mut], &[Shared], &[Mut]],
        &[&[Mut], &[Shared], &[Shared, Mut]],
    ];
    let results: Vec<String> = orders
        .into_iter()
        .flat_map(|stacks| (0..50).map(move |_| joined(stacks).0))
        .collect();

    assert!(
        results.iter().all(|x| *x == format!("&{U8}")),
        "{results:?}"
    );
}

#[test]
fn what_two_mutable_references_refer_to_is_held_fixed() {
    // `&mut &mut u8`, `&mut &u8`
    let (x, _) = joined(&[&[Mut, Mut], &[Mut, Shared]]);

    assert_eq!(x, r#"&mut refused["Mismatch"]"#);
}

// -- What is waited for --------------------------------------------------------

#[test]
fn an_end_that_gets_its_value_while_solving_is_waited_for() {
    // `&mut u8`, and `z` that is `&u8` by an identity
    let mut solver = Solver::<Types>::default();
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let y = references(&mut solver, &[Mut], u8_ty)[0];
    let z = variable(&mut solver);
    let x = variable(&mut solver);
    join(&mut solver, x, &[y, z]);
    let other_u8 = scalar(&mut solver, Scalar::U8);
    let given = references(&mut solver, &[Shared], other_u8)[0];
    identity(&mut solver, z, given);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), format!("&{U8}"));
    assert_eq!(solver.find(z), solver.find(x));
}

#[test]
fn an_end_nothing_gives_a_value_is_what_the_others_meet_at() {
    // `&mut u8`, and `z` that nothing says the type of
    let mut solver = Solver::<Types>::default();
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let y = references(&mut solver, &[Mut], u8_ty)[0];
    let z = variable(&mut solver);
    let x = variable(&mut solver);
    join(&mut solver, x, &[y, z]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), format!("&mut {U8}"));
    assert_eq!(read(&mut solver, z), format!("&mut {U8}"));
}

#[test]
fn a_lower_end_that_is_written_takes_part_as_far_as_it_is_written() {
    // `x: &_`, with `&mut u8` and `&u8` meeting in it
    let mut solver = Solver::<Types>::default();
    let t_of_x = variable(&mut solver);
    let x = references(&mut solver, &[Shared], t_of_x)[0];
    let (a, b) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::U8),
    );
    let y = references(&mut solver, &[Mut], a)[0];
    let z = references(&mut solver, &[Shared], b)[0];
    join(&mut solver, x, &[y, z]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), format!("&{U8}"));
    assert_eq!(read(&mut solver, t_of_x), U8);
}

// -- A literal among the ends ----------------------------------------------------------
//
// Which type a literal is, is still to come, but it is a scalar whichever:
// it has no references. So it is not waited for, and is met as it is.

#[test]
fn a_literal_and_a_type_meet_at_the_type_in_either_order() {
    // `if c { 1u8 } else { 0 }`, and `if c { 0 } else { 1u8 }`
    for is_literal_first in [false, true] {
        let mut solver = Solver::<Types>::default();
        let (written, zero) = (scalar(&mut solver, Scalar::U8), literal(&mut solver));
        let x = variable(&mut solver);
        let ends = if is_literal_first {
            [zero, written]
        } else {
            [written, zero]
        };
        join(&mut solver, x, &ends);

        solve(&mut solver);

        assert_eq!(read(&mut solver, x), U8);
        assert_eq!(read(&mut solver, zero), U8, "the literal is what it met");
    }
}

#[test]
fn a_literal_that_meets_a_type_it_cannot_be_is_refused() {
    // `if c { "s" } else { 0 }`
    let mut solver = Solver::<Types>::default();
    let (written, zero) = (scalar(&mut solver, Scalar::Str), literal(&mut solver));
    let x = variable(&mut solver);
    join(&mut solver, x, &[written, zero]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), r#"refused["Literal"]"#);
}

#[test]
fn literals_that_meet_nothing_else_take_their_default_together() {
    // `if c { 1 } else { 0 }`
    let mut solver = Solver::<Types>::default();
    let (one, zero) = (literal(&mut solver), literal(&mut solver));
    let x = variable(&mut solver);
    join(&mut solver, x, &[one, zero]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), "Exact(Scalar(I32))");
    assert_eq!(solver.find(one), solver.find(zero));
}

#[test]
fn a_reference_is_taken_off_an_end_that_meets_a_literal() {
    // `if c { &a } else { 0 }` with `a: u8`: a literal has no references
    let mut solver = Solver::<Types>::default();
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let referring = references(&mut solver, &[Shared], u8_ty)[0];
    let zero = literal(&mut solver);
    let x = variable(&mut solver);
    join(&mut solver, x, &[referring, zero]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), U8);
    assert_eq!(axioms(&mut solver, x, &[referring, zero]), ["Deref(0)"]);
}

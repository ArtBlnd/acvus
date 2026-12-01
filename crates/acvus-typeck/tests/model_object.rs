//! Objects and enums that meet.
//!
//! Where values meet, an object of some fields and an object of others are
//! the object of the fields of both, and an enum that may be some variants
//! and the same enum that may be others are the enum that may be any of
//! them. What is under one name meets in turn. Nothing of it is new: the
//! signature follows the structure of each end to where it ends, the instance
//! says what meets, from the innermost out, and `decide` makes the classes.

mod draw;

use acvus_typeck::type_model::{Exact, Mutability, Scalar, Types};
use acvus_typeck::{ClassId, Solver};
use draw::{Named, join, references, scalar, variable};

use Mutability::{Mut, Shared};

/// What `ends` meet at, as it reads.
fn met<F>(draw: F) -> String
where
    F: FnOnce(&mut Solver<Types>, &mut Named) -> Vec<ClassId>,
{
    let (mut solver, mut named) = (Solver::<Types>::default(), Named::new());
    let ends = draw(&mut solver, &mut named);
    let x = variable(&mut solver);
    join(&mut solver, x, &ends);
    named.solve(&mut solver);
    named.read(&mut solver, x)
}

#[test]
fn two_objects_meet_at_the_object_of_the_fields_of_both() {
    // `{a: u8}`, `{b: str}`
    let x = met(|solver, named| {
        let (a, b) = (scalar(solver, Scalar::U8), scalar(solver, Scalar::Str));
        vec![
            named.object(solver, &[("a", a)]),
            named.object(solver, &[("b", b)]),
        ]
    });

    assert_eq!(x, "{a: U8, b: Str}");
}

#[test]
fn a_field_both_have_is_one_type() {
    // `{a: u8}`, `{a: u8, b: str}`, each `u8` written apart
    let (mut solver, mut named) = (Solver::<Types>::default(), Named::new());
    let (one, other) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::U8),
    );
    let b = scalar(&mut solver, Scalar::Str);
    let ends = [
        named.object(&mut solver, &[("a", one)]),
        named.object(&mut solver, &[("a", other), ("b", b)]),
    ];
    let x = variable(&mut solver);
    join(&mut solver, x, &ends);

    named.solve(&mut solver);

    assert_eq!(named.read(&mut solver, x), "{a: U8, b: Str}");
    assert_eq!(solver.find(one), solver.find(other));
    assert_eq!(
        solver.find(ends[0]),
        solver.find(ends[1]),
        "either reads as what they met at"
    );
}

#[test]
fn a_field_that_is_two_types_is_refused_and_the_object_is_what_it_was() {
    // `{a: u8, c: u8}`, `{a: str}`
    let x = met(|solver, named| {
        let (u8_ty, str_ty) = (scalar(solver, Scalar::U8), scalar(solver, Scalar::Str));
        let c = scalar(solver, Scalar::U8);
        vec![
            named.object(solver, &[("a", u8_ty), ("c", c)]),
            named.object(solver, &[("a", str_ty)]),
        ]
    });

    assert_eq!(x, r#"{a: refused["Mismatch"], c: U8}"#);
}

#[test]
fn what_is_under_one_name_meets_in_turn() {
    // `{a: &mut u8}`, `{a: &u8}`
    let x = met(|solver, named| {
        let (one, other) = (scalar(solver, Scalar::U8), scalar(solver, Scalar::U8));
        let (unique, shared) = (
            references(solver, &[Mut], one)[0],
            references(solver, &[Shared], other)[0],
        );
        vec![
            named.object(solver, &[("a", unique)]),
            named.object(solver, &[("a", shared)]),
        ]
    });

    assert_eq!(x, "{a: &U8}");
}

#[test]
fn objects_within_objects_meet() {
    // `{p: {a: u8}}`, `{p: {b: str}}`
    let x = met(|solver, named| {
        let (a, b) = (scalar(solver, Scalar::U8), scalar(solver, Scalar::Str));
        let (of_a, of_b) = (
            named.object(solver, &[("a", a)]),
            named.object(solver, &[("b", b)]),
        );
        vec![
            named.object(solver, &[("p", of_a)]),
            named.object(solver, &[("p", of_b)]),
        ]
    });

    assert_eq!(x, "{p: {a: U8, b: Str}}");
}

#[test]
fn objects_meet_under_a_shared_reference_and_are_held_fixed_under_a_mutable_one() {
    // `&{a: u8}`, `&{b: str}`;  `&mut {a: u8}`, `&mut {b: str}`
    let under = |mutability: Mutability| {
        met(|solver, named| {
            let (a, b) = (scalar(solver, Scalar::U8), scalar(solver, Scalar::Str));
            let (of_a, of_b) = (
                named.object(solver, &[("a", a)]),
                named.object(solver, &[("b", b)]),
            );
            vec![
                references(solver, &[mutability], of_a)[0],
                references(solver, &[mutability], of_b)[0],
            ]
        })
    };

    assert_eq!(under(Shared), "&{a: U8, b: Str}");
    assert_eq!(under(Mut), r#"&mut refused["Mismatch"]"#);
}

#[test]
fn an_enum_that_may_be_some_variants_grows_by_the_others() {
    // `E::A`, `E::B(u8)`
    let x = met(|solver, named| {
        let (unit, u8_ty) = (scalar(solver, Scalar::Unit), scalar(solver, Scalar::U8));
        vec![
            named.variants(solver, "E", &[("A", unit)]),
            named.variants(solver, "E", &[("B", u8_ty)]),
        ]
    });

    assert_eq!(x, "E{A: Unit, B: U8}");
}

#[test]
fn two_enums_of_two_names_do_not_meet() {
    // `E::A`, `F::A`
    let x = met(|solver, named| {
        let (one, other) = (scalar(solver, Scalar::Unit), scalar(solver, Scalar::Unit));
        vec![
            named.variants(solver, "E", &[("A", one)]),
            named.variants(solver, "F", &[("A", other)]),
        ]
    });

    assert_eq!(x, r#"refused["Mismatch"]"#);
}

#[test]
fn an_object_and_what_is_none_do_not_meet() {
    // `{a: u8}`, `u8`
    let x = met(|solver, named| {
        let (a, u8_ty) = (scalar(solver, Scalar::U8), scalar(solver, Scalar::U8));
        vec![named.object(solver, &[("a", a)]), u8_ty]
    });

    assert_eq!(x, r#"refused["Mismatch"]"#);
}

#[test]
fn a_field_nothing_has_given_a_type_is_what_the_other_object_says() {
    // `{a: _}`, `{a: u8}`
    let x = met(|solver, named| {
        let (unknown, u8_ty) = (variable(solver), scalar(solver, Scalar::U8));
        vec![
            named.object(solver, &[("a", unknown)]),
            named.object(solver, &[("a", u8_ty)]),
        ]
    });

    assert_eq!(x, "{a: U8}");
}

#[test]
fn what_has_its_parts_by_their_place_meets_part_by_part() {
    // `Option<&mut u8>`, `Option<&u8>`
    let x = met(|solver, _| {
        let (one, other) = (scalar(solver, Scalar::U8), scalar(solver, Scalar::U8));
        let (unique, shared) = (
            references(solver, &[Mut], one)[0],
            references(solver, &[Shared], other)[0],
        );
        vec![
            solver.value(Exact::Option.into(), vec![unique]),
            solver.value(Exact::Option.into(), vec![shared]),
        ]
    });

    assert_eq!(x, "Option<&U8>");
}

#[test]
fn what_objects_meet_at_does_not_depend_on_the_order_they_were_given_in() {
    // `{a: u8}`, `{b: str}`, `{a: u8, c: &u8}`
    let results: Vec<String> = (0..60)
        .map(|run| {
            met(|solver, named| {
                let (a, b) = (scalar(solver, Scalar::U8), scalar(solver, Scalar::Str));
                let (again, under) = (scalar(solver, Scalar::U8), scalar(solver, Scalar::U8));
                let c = references(solver, &[Shared], under)[0];
                let mut ends = vec![
                    named.object(solver, &[("a", a)]),
                    named.object(solver, &[("b", b)]),
                    named.object(solver, &[("c", c), ("a", again)]),
                ];
                ends.rotate_left(run % 3);
                if run % 2 == 1 {
                    ends.reverse();
                }
                ends
            })
        })
        .collect();

    assert!(
        results.iter().all(|x| x == "{a: U8, b: Str, c: &U8}"),
        "{results:?}"
    );
}

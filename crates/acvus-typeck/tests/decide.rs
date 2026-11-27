//! Programs, as graphs of Acvus values, and what solving them decides from
//! what a class holds and what is below it.

use acvus_typeck::solver::{Class, ClassId, KnownId, Node, Store, infinite, solve};
use acvus_typeck::value::{
    Context, Decided, Domain, Exact, Indexed, Mutability, Scalar, TypeError,
};
use acvus_utils::Interner;

const U8: Decided = Decided::Exact(Exact::Scalar(Scalar::U8));
const I32: Decided = Decided::Exact(Exact::Scalar(Scalar::I32));
const F64: Decided = Decided::Exact(Exact::Scalar(Scalar::F64));
const STR: Decided = Decided::Exact(Exact::Scalar(Scalar::Str));
const REF: Decided = Decided::Indexed(Indexed::Ref(Mutability::Shared));
const REF_MUT: Decided = Decided::Indexed(Indexed::Ref(Mutability::Mut));

// Building a graph.

/// A type that is written out.
fn ty(store: &mut Store<Domain>, value: Decided, parts: &[ClassId]) -> ClassId {
    store.quotient(value, parts.to_vec())
}

/// A value of type `from` flows into `to`: `to` is at least `from`.
fn flow(store: &mut Store<Domain>, from: ClassId, to: ClassId) {
    store.node(
        to,
        Node {
            lower_bound: vec![from],
            upper_bound: Vec::new(),
        },
    );
}

/// A class that every one of `from` flows into.
fn above(store: &mut Store<Domain>, from: &[ClassId]) -> ClassId {
    let to = store.set(Domain::Any);
    for from in from {
        flow(store, *from, to);
    }
    to
}

// Reading a solved graph.

/// The known type `class` holds, if it is decided.
fn known(store: &Store<Domain>, class: ClassId) -> Option<KnownId> {
    match &store[class] {
        Class::Quotient(known) => Some(*known),
        Class::Set { .. } => None,
    }
}

fn value(store: &Store<Domain>, class: ClassId) -> Option<Decided> {
    known(store, class).map(|known| store[known].value)
}

/// The parts of a class that is decided, each by the id that stands for it.
fn parts(store: &Store<Domain>, class: ClassId) -> Vec<ClassId> {
    let known = known(store, class).expect("the class is decided");
    store[known]
        .parts
        .iter()
        .map(|part| store.find(*part))
        .collect()
}

/// Why `class` failed, if it did.
fn error(store: &Store<Domain>, context: &Context, class: ClassId) -> Option<TypeError> {
    match value(store, class) {
        Some(Decided::Failed(failure)) => Some(context.failure(failure).error()),
        _ => None,
    }
}

/// `let r = if c { &mut x } else { &y };`, for `x: u8` and `y: u8`.
#[test]
fn two_references_join_at_the_shared_one_and_their_targets_are_one_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let x = ty(&mut store, U8, &[]);
    let y = ty(&mut store, U8, &[]);
    let mut_x = ty(&mut store, REF_MUT, &[x]);
    let ref_y = ty(&mut store, REF, &[y]);
    let r = above(&mut store, &[mut_x, ref_y]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, r), Some(REF));
    assert_eq!(parts(&store, r), [store.find(x)]);
    assert_eq!(store.find(x), store.find(y));
    assert_eq!(value(&store, x), Some(U8));
    assert_eq!(
        value(&store, mut_x),
        Some(REF_MUT),
        "the lower bound keeps its own type"
    );
}

/// The same, for `x: u8` and `y: i32`: the references join, and what they
/// refer to is two types at once.
#[test]
fn two_references_to_different_types_fail_at_the_target() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let x = ty(&mut store, U8, &[]);
    let y = ty(&mut store, I32, &[]);
    let mut_x = ty(&mut store, REF_MUT, &[x]);
    let ref_y = ty(&mut store, REF, &[y]);
    let r = above(&mut store, &[mut_x, ref_y]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, r), Some(REF));
    assert_eq!(error(&store, &context, x), Some(TypeError::NotOneType));
    let Some(Decided::Failed(failure)) = value(&store, x) else {
        panic!("the target failed");
    };
    let merged: Vec<Decided> = context
        .failure(failure)
        .known()
        .iter()
        .map(|known| store[*known].value)
        .collect();
    assert!(merged.contains(&U8) && merged.contains(&I32), "{merged:?}");
}

/// `let r = if c { 0u8 } else { "s" };`
#[test]
fn types_of_different_constructors_below_a_class_fail_it_with_all_it_was_bounded_by() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let zero = ty(&mut store, U8, &[]);
    let s = ty(&mut store, STR, &[]);
    let r = above(&mut store, &[zero, s]);

    solve(&mut store, &mut context);

    assert_eq!(
        error(&store, &context, r),
        Some(TypeError::DifferentConstructors),
    );
    let Some(Decided::Failed(failure)) = value(&store, r) else {
        panic!("the class failed");
    };
    let below: Vec<ClassId> = context
        .failure(failure)
        .nodes()
        .iter()
        .flat_map(|node| store[*node].lower_bound.iter().copied())
        .collect();
    assert_eq!(below, [zero, s]);
}

/// `let r = if c { 0u8 } else { "s" }; let a = r; let b = if d { a } else {
/// 1i32 }; let e = if f { r } else if g { 0u8 } else { "s" };`: one
/// disagreement, carried to every class above it.
#[test]
fn a_class_above_a_failed_class_is_that_failure_and_not_another() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let zero = ty(&mut store, U8, &[]);
    let s = ty(&mut store, STR, &[]);
    let r = above(&mut store, &[zero, s]);
    let a = above(&mut store, &[r]);
    let one = ty(&mut store, I32, &[]);
    let b = above(&mut store, &[a, one]);
    let e = above(&mut store, &[r, zero, s]);

    solve(&mut store, &mut context);

    let failed = known(&store, r);
    assert!(matches!(value(&store, r), Some(Decided::Failed(_))));
    assert_eq!(known(&store, a), failed);
    assert_eq!(known(&store, b), failed);
    assert_eq!(
        known(&store, e),
        failed,
        "what else is below `e` disagrees too"
    );
}

/// `let r = if c { 0u8 } else { "s" }; let i = if d { r } else { 1 };`: the
/// literal is above a failed class, and is that failure; it is not found to
/// be outside its domain.
#[test]
fn a_class_in_a_domain_above_a_failed_class_is_that_failure() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let zero = ty(&mut store, U8, &[]);
    let s = ty(&mut store, STR, &[]);
    let r = above(&mut store, &[zero, s]);
    let literal = store.set(Domain::Integer);
    flow(&mut store, r, literal);

    solve(&mut store, &mut context);

    assert!(matches!(value(&store, r), Some(Decided::Failed(_))));
    assert_eq!(value(&store, literal), value(&store, r));
}

/// `let r = if c { 0u8 } else { "s" };`, and once that is solved,
/// `let q = if d { &r } else { &y };` for `y: u8`: what `q` refers to is `r`
/// and `y` made one, and is the failure `r` was.
#[test]
fn a_failed_class_made_one_with_a_type_is_that_failure() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let zero = ty(&mut store, U8, &[]);
    let s = ty(&mut store, STR, &[]);
    let r = above(&mut store, &[zero, s]);
    solve(&mut store, &mut context);
    let failed = value(&store, r);
    assert!(matches!(failed, Some(Decided::Failed(_))));

    let y = ty(&mut store, U8, &[]);
    let ref_r = ty(&mut store, REF, &[r]);
    let ref_y = ty(&mut store, REF, &[y]);
    let q = above(&mut store, &[ref_r, ref_y]);
    solve(&mut store, &mut context);

    assert_eq!(value(&store, q), Some(REF));
    assert_eq!(store.find(r), store.find(y));
    assert_eq!(value(&store, y), failed);
}

/// `let r = if c { &1 } else { &x };`, for `x: u8` and for `x: str`: the
/// literal is made one with a written type, and is that type if it is an
/// integer type.
#[test]
fn a_class_in_a_domain_made_one_with_a_type_is_that_type_or_fails() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [with_u8, with_str] = [U8, STR].map(|written| {
        let literal = store.set(Domain::Integer);
        let x = ty(&mut store, written, &[]);
        let ref_literal = ty(&mut store, REF, &[literal]);
        let ref_x = ty(&mut store, REF, &[x]);
        above(&mut store, &[ref_literal, ref_x]);
        literal
    });

    solve(&mut store, &mut context);

    assert_eq!(value(&store, with_u8), Some(U8));
    assert_eq!(
        error(&store, &context, with_str),
        Some(TypeError::OutsideDomain),
    );
}

/// `p` is above a reference to `a`, and is made one with a reference that
/// is written out, by being what one of two references that join refers to.
/// A `&mut` below a written `&` is below it; a `&` below a written `&mut`
/// is not.
#[test]
fn a_class_made_one_with_a_type_is_that_type_when_what_is_below_it_is_below_that_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [mut_below_shared, shared_below_mut] =
        [(REF_MUT, REF), (REF, REF_MUT)].map(|(below, written)| {
            let a = ty(&mut store, U8, &[]);
            let ref_a = ty(&mut store, below, &[a]);
            let p = above(&mut store, &[ref_a]);
            let written_a = ty(&mut store, U8, &[]);
            let written = ty(&mut store, written, &[written_a]);
            let to_p = ty(&mut store, REF, &[p]);
            let to_written = ty(&mut store, REF, &[written]);
            above(&mut store, &[to_p, to_written]);
            p
        });

    solve(&mut store, &mut context);

    assert_eq!(value(&store, mut_below_shared), Some(REF));
    assert_eq!(
        error(&store, &context, shared_below_mut),
        Some(TypeError::NotBelowKnown),
    );
}

/// `let a = &x; let b = a; let c = b;`: nothing is made for `b` and `c`.
#[test]
fn a_class_decided_to_the_type_of_a_class_below_it_holds_the_same_known_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let x = ty(&mut store, U8, &[]);
    let a = ty(&mut store, REF, &[x]);
    let b = above(&mut store, &[a]);
    let c = above(&mut store, &[b]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, c), Some(REF));
    assert_eq!(known(&store, b), known(&store, a));
    assert_eq!(known(&store, c), known(&store, a));
}

/// `let d = panic!(); let c = if x { 0u8 } else { d };`
#[test]
fn the_bottom_type_below_a_class_decides_it_only_when_nothing_else_is_below() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let never = ty(&mut store, Decided::Never, &[]);
    let d = above(&mut store, &[never]);
    let zero = ty(&mut store, U8, &[]);
    let c = above(&mut store, &[zero, d]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, d), Some(Decided::Never));
    assert_eq!(value(&store, c), Some(U8));
}

/// `let i = 1; let f = 1.0; let x;`
#[test]
fn a_class_nothing_decides_falls_back_to_what_its_domain_says() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let i = store.set(Domain::Integer);
    let f = store.set(Domain::Fp);
    let x = store.set(Domain::Any);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, i), Some(I32));
    assert_eq!(value(&store, f), Some(F64));
    assert_eq!(value(&store, x), Some(Decided::Never));
}

/// A literal that `0u8` flows into, one that `"s"` flows into, and one that
/// only `panic!()` flows into.
#[test]
fn a_class_in_a_domain_is_a_type_of_the_domain_that_is_below_it_or_fails() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let zero = ty(&mut store, U8, &[]);
    let s = ty(&mut store, STR, &[]);
    let never = ty(&mut store, Decided::Never, &[]);
    let [above_zero, above_s, above_never] = [zero, s, never].map(|below| {
        let literal = store.set(Domain::Integer);
        flow(&mut store, below, literal);
        literal
    });

    solve(&mut store, &mut context);

    assert_eq!(value(&store, above_zero), Some(U8));
    assert_eq!(
        error(&store, &context, above_s),
        Some(TypeError::OutsideDomain),
    );
    assert_eq!(
        value(&store, above_never),
        Some(I32),
        "the bottom type leaves the literal to its domain",
    );
}

/// `let r = if c { &1 } else { &1.0 };`: the two literals are one class.
#[test]
fn classes_of_two_domains_with_nothing_in_common_fail_when_they_are_made_one() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let integer = store.set(Domain::Integer);
    let float = store.set(Domain::Fp);
    let ref_integer = ty(&mut store, REF, &[integer]);
    let ref_float = ty(&mut store, REF, &[float]);
    let r = above(&mut store, &[ref_integer, ref_float]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, r), Some(REF));
    assert_eq!(store.find(integer), store.find(float));
    assert_eq!(
        error(&store, &context, integer),
        Some(TypeError::DisjointDomains(Domain::Integer, Domain::Fp)),
    );
    let Some(Decided::Failed(failure)) = value(&store, integer) else {
        panic!("the literal failed");
    };
    assert_eq!(context.failure(failure).domains().len(), 2);
}

/// `let r = if c { { a: 0u8, b: x } } else { { b: y, c: "s" } };`, for
/// `x: i32` and `y: i32`: the record of all three fields, with the field
/// both have one type. The two records are below `r` in either order.
#[test]
fn two_records_join_at_the_record_of_the_fields_of_both_with_a_shared_field_one_type() {
    for left_first in [true, false] {
        let (mut store, mut context) = (Store::default(), Context::default());
        let interner = Interner::new();
        let [a, b, c] = ["a", "b", "c"].map(|name| interner.intern(name));
        let zero = ty(&mut store, U8, &[]);
        let x = ty(&mut store, I32, &[]);
        let y = ty(&mut store, I32, &[]);
        let s = ty(&mut store, STR, &[]);
        let ab = Decided::Indexed(Indexed::Object(context.name_set([a, b])));
        let bc = Decided::Indexed(Indexed::Object(context.name_set([b, c])));
        let left = ty(&mut store, ab, &[zero, x]);
        let right = ty(&mut store, bc, &[y, s]);
        let r = if left_first {
            above(&mut store, &[left, right])
        } else {
            above(&mut store, &[right, left])
        };

        solve(&mut store, &mut context);

        let abc = Decided::Indexed(Indexed::Object(context.name_set([a, b, c])));
        assert_eq!(value(&store, r), Some(abc), "left first: {left_first}");
        assert_eq!(
            parts(&store, r),
            [store.find(zero), store.find(x), store.find(s)],
        );
        assert_eq!(store.find(x), store.find(y));
        assert_eq!(value(&store, x), Some(I32));
    }
}

/// `x = Some(x);`
#[test]
fn a_type_among_its_own_parts_is_infinite() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let x = store.set(Domain::Any);
    let some_x = ty(&mut store, Decided::Exact(Exact::Option), &[x]);
    flow(&mut store, some_x, x);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, x), Some(Decided::Exact(Exact::Option)));
    assert!(infinite(&store).contains(&store.find(x)));
}

/// A class with a class above it: what is above is not looked at, so the
/// class is left as it is, and so is what waits for it.
#[test]
fn a_class_with_a_class_above_it_is_left_undecided() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let zero = ty(&mut store, U8, &[]);
    let param = ty(&mut store, U8, &[]);
    let site = store.set(Domain::Any);
    store.node(
        site,
        Node {
            lower_bound: vec![zero],
            upper_bound: vec![param],
        },
    );
    let after = above(&mut store, &[site]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, site), None);
    assert_eq!(value(&store, after), None);
}

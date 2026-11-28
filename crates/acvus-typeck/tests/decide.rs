//! Programs, as graphs of Acvus values, and what solving them decides from
//! what a class holds and what is below it.

use acvus_typeck::solver::{Class, ClassId, KnownId, Node, Store, infinite, solve};
use acvus_typeck::value::{
    Context, Decided, Domain, Exact, Indexed, Mutability, Scalar, TypeError,
};
use acvus_utils::{Interner, QualifiedRef};

const U8: Decided = Decided::Exact(Exact::Scalar(Scalar::U8));
const I32: Decided = Decided::Exact(Exact::Scalar(Scalar::I32));
const F64: Decided = Decided::Exact(Exact::Scalar(Scalar::F64));
const STR: Decided = Decided::Exact(Exact::Scalar(Scalar::Str));
const REF: Decided = Decided::Indexed(Indexed::Ref(Mutability::Shared));
const REF_MUT: Decided = Decided::Indexed(Indexed::Ref(Mutability::Mut));
const OPTION: Decided = Decided::Exact(Exact::Option);

const fn tuple(length: usize) -> Decided {
    Decided::Exact(Exact::Tuple(length))
}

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

/// `if c { &mut a } else { &mut b }`: what a `&mut` refers to is the same
/// type as what a `&mut` below it refers to, so `a` and `b` are one type.
fn make_one(store: &mut Store<Domain>, a: ClassId, b: ClassId) {
    let to_a = ty(store, REF_MUT, &[a]);
    let to_b = ty(store, REF_MUT, &[b]);
    above(store, &[to_a, to_b]);
}

// Reading a solved graph.

/// The known type `class` holds, if it is decided.
fn known(store: &Store<Domain>, class: ClassId) -> Option<KnownId> {
    match &store[class] {
        Class::Quotient(known) | Class::Decided { known, .. } => Some(*known),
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

/// The classes `class` holds as below it, each by the id that stands for
/// it. A class that is quotiented holds none.
fn below(store: &Store<Domain>, class: ClassId) -> Vec<ClassId> {
    let set = match &store[class] {
        Class::Set { set, .. } | Class::Decided { set, .. } => set.as_slice(),
        Class::Quotient(_) => &[],
    };
    set.iter()
        .flat_map(|node| &store[*node].lower_bound)
        .map(|lower| store.find(*lower))
        .collect()
}

/// Why `class` failed, if it did.
fn error(store: &Store<Domain>, context: &Context, class: ClassId) -> Option<TypeError> {
    match value(store, class) {
        Some(Decided::Failed(failure)) => Some(context.failure(failure).error()),
        _ => None,
    }
}

/// `let r = if c { &mut x } else { &y };`, for `x: u8` and `y: u8`: what `r`
/// refers to is above `x` and above `y`, and is neither.
#[test]
fn two_references_join_at_the_shared_one_and_what_it_refers_to_is_above_both_targets() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let x = ty(&mut store, U8, &[]);
    let y = ty(&mut store, U8, &[]);
    let mut_x = ty(&mut store, REF_MUT, &[x]);
    let ref_y = ty(&mut store, REF, &[y]);
    let r = above(&mut store, &[mut_x, ref_y]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, r), Some(REF));
    let [target] = parts(&store, r)[..] else {
        panic!("a reference has one part");
    };
    assert_eq!(value(&store, target), Some(U8));
    assert_ne!(target, store.find(x));
    assert_ne!(target, store.find(y));
    assert_ne!(store.find(x), store.find(y));
    assert_eq!(
        value(&store, mut_x),
        Some(REF_MUT),
        "the lower bound keeps its own type"
    );
    assert_eq!(parts(&store, mut_x), [store.find(x)]);
}

/// The same, for `x: u8` and `y: i32`: the references join, and what the
/// join refers to has no type. `x` and `y` are what they were.
#[test]
fn two_references_to_different_types_fail_at_what_the_join_refers_to() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let x = ty(&mut store, U8, &[]);
    let y = ty(&mut store, I32, &[]);
    let mut_x = ty(&mut store, REF_MUT, &[x]);
    let ref_y = ty(&mut store, REF, &[y]);
    let r = above(&mut store, &[mut_x, ref_y]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, r), Some(REF));
    let [target] = parts(&store, r)[..] else {
        panic!("a reference has one part");
    };
    assert_eq!(
        error(&store, &context, target),
        Some(TypeError::DifferentConstructors),
    );
    let Some(Decided::Failed(failure)) = value(&store, target) else {
        panic!("the target failed");
    };
    let below: Vec<ClassId> = context
        .failure(failure)
        .nodes()
        .iter()
        .flat_map(|node| store[*node].lower_bound.iter().copied())
        .collect();
    assert_eq!(below, [x, y]);
    assert_eq!(value(&store, x), Some(U8));
    assert_eq!(value(&store, y), Some(I32));
}

/// `let r = if c { &mut x } else { &mut y };`: what a `&mut` refers to is
/// the same type as what a reference below it refers to, so `x` and `y` are
/// one type.
#[test]
fn two_mutable_references_join_when_their_targets_are_one_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [same, different] = [U8, I32].map(|other| {
        let x = ty(&mut store, U8, &[]);
        let y = ty(&mut store, other, &[]);
        let mut_x = ty(&mut store, REF_MUT, &[x]);
        let mut_y = ty(&mut store, REF_MUT, &[y]);
        let r = above(&mut store, &[mut_x, mut_y]);
        (r, x, y)
    });

    solve(&mut store, &mut context);

    for (r, x, y) in [same, different] {
        assert_eq!(value(&store, r), Some(REF_MUT));
        assert_eq!(parts(&store, r), [store.find(x)]);
        assert_eq!(store.find(x), store.find(y));
    }
    assert_eq!(value(&store, same.1), Some(U8));
    assert_eq!(
        error(&store, &context, different.1),
        Some(TypeError::NotOneType)
    );
}

/// `let t = if c { v } else { w };`, for `v: Vec<(&mut u8,)>` and for `w` a
/// `Vec<(&mut u8,)>` and a `Vec<(&u8,)>`: what a `struct` holds is the same
/// type as what a `struct` below it holds, so the two tuples are one class,
/// and in a class that is one type every part is one type too, a tuple's as
/// well.
#[test]
fn what_a_struct_holds_is_one_type_with_what_is_below_all_the_way_in() {
    let interner = Interner::new();
    let vec = Decided::Exact(Exact::Struct(QualifiedRef::root(interner.intern("Vec"))));
    let (mut store, mut context) = (Store::default(), Context::default());
    let [same, different] = [REF_MUT, REF].map(|other| {
        let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
        let mut_a = ty(&mut store, REF_MUT, &[a]);
        let to_b = ty(&mut store, other, &[b]);
        let [of_a, of_b] = [mut_a, to_b].map(|part| ty(&mut store, tuple(1), &[part]));
        let [v, w] = [of_a, of_b].map(|element| ty(&mut store, vec, &[element]));
        let t = above(&mut store, &[v, w]);
        (t, of_a, of_b, mut_a, to_b)
    });

    solve(&mut store, &mut context);

    for (t, of_a, of_b, mut_a, to_b) in [same, different] {
        assert_eq!(value(&store, t), Some(vec));
        assert_eq!(parts(&store, t), [store.find(of_a)]);
        assert_eq!(store.find(of_a), store.find(of_b));
        assert_eq!(store.find(mut_a), store.find(to_b));
    }
    assert_eq!(value(&store, same.3), Some(REF_MUT));
    assert_eq!(
        error(&store, &context, different.3),
        Some(TypeError::NotOneType)
    );
}

/// `let t = if c { (&mut x,) } else { (&y,) };`, with the two tuples below
/// `t` and with each reaching `t` through a class of its own: the tuple of
/// the shared reference either way, and each tuple below is what it was.
#[test]
fn two_tuples_join_at_the_tuple_of_the_joins_of_their_parts_whenever_they_reach_the_join() {
    for through in [false, true] {
        let (mut store, mut context) = (Store::default(), Context::default());
        let x = ty(&mut store, U8, &[]);
        let y = ty(&mut store, U8, &[]);
        let mut_x = ty(&mut store, REF_MUT, &[x]);
        let ref_y = ty(&mut store, REF, &[y]);
        let of_mut = ty(&mut store, tuple(1), &[mut_x]);
        let of_ref = ty(&mut store, tuple(1), &[ref_y]);
        let t = if through {
            let a = above(&mut store, &[of_mut]);
            let b = above(&mut store, &[of_ref]);
            above(&mut store, &[a, b])
        } else {
            above(&mut store, &[of_mut, of_ref])
        };

        solve(&mut store, &mut context);

        assert_eq!(value(&store, t), Some(tuple(1)), "through: {through}");
        let [element] = parts(&store, t)[..] else {
            panic!("the tuple has one part");
        };
        assert_eq!(value(&store, element), Some(REF), "through: {through}");
        assert_eq!(parts(&store, of_mut), [store.find(mut_x)]);
        assert_eq!(value(&store, mut_x), Some(REF_MUT));
        assert_ne!(store.find(mut_x), store.find(ref_y));
    }
}

/// `let t = if c { &mut x } else if d { &mut y } else { w };`, where `w` is
/// found to be a `&z` only after the two `&mut` are known: while `w` is not
/// known `t` could still be a `&mut`, whose target is one type with `x` and
/// `y`, and it is not said to be.
#[test]
fn what_two_mutable_references_refer_to_is_not_made_one_type_while_a_class_below_is_unknown() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [x, y, z] = [(); 3].map(|()| ty(&mut store, U8, &[]));
    let mut_x = ty(&mut store, REF_MUT, &[x]);
    let mut_y = ty(&mut store, REF_MUT, &[y]);
    let ref_z = ty(&mut store, REF, &[z]);
    let a = above(&mut store, &[ref_z]);
    let w = above(&mut store, &[a]);
    let t = above(&mut store, &[mut_x, mut_y, w]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, t), Some(REF));
    assert_ne!(store.find(x), store.find(y));
    let [target] = parts(&store, t)[..] else {
        panic!("a reference has one part");
    };
    assert_eq!(value(&store, target), Some(U8));
}

/// `let t = if c { (0u8,) } else { (0u8, 0u8) };`
#[test]
fn tuples_of_different_lengths_have_no_join() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let zero = ty(&mut store, U8, &[]);
    let one = ty(&mut store, tuple(1), &[zero]);
    let two = ty(&mut store, tuple(2), &[zero, zero]);
    let t = above(&mut store, &[one, two]);

    solve(&mut store, &mut context);

    assert_eq!(
        error(&store, &context, t),
        Some(TypeError::DifferentConstructors),
    );
}

/// `let d = panic!(); let t = if c { (d,) } else { d };`: `d` is a part of
/// what is below `t` and is below `t` itself.
#[test]
fn a_class_that_is_a_part_of_what_is_below_and_is_below_too_waits_for_nothing() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let never = ty(&mut store, Decided::Never, &[]);
    let d = above(&mut store, &[never]);
    let of_d = ty(&mut store, tuple(1), &[d]);
    let t = above(&mut store, &[of_d, d]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, d), Some(Decided::Never));
    assert_eq!(value(&store, t), Some(tuple(1)));
    let [element] = parts(&store, t)[..] else {
        panic!("the tuple has one part");
    };
    assert_eq!(value(&store, element), Some(Decided::Never));
    assert_ne!(element, store.find(d));
}

/// `let t1 = if c { (a,) } else { (b,) }; let t2 = if d { t1 } else { (e,) };
/// let t3 = if f { t2 } else { (a,) };`: the part of `t3` is above `a`, `b`
/// and `e`, which the part of `t2` is already.
#[test]
fn the_class_above_a_set_of_classes_is_one_class_however_the_set_is_reached() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [a, b, e] = [(); 3].map(|()| ty(&mut store, U8, &[]));
    let [of_a, of_b, of_e, of_a_again] = [a, b, e, a].map(|part| ty(&mut store, tuple(1), &[part]));
    let t1 = above(&mut store, &[of_a, of_b]);
    let t2 = above(&mut store, &[t1, of_e]);
    let t3 = above(&mut store, &[t2, of_a_again]);
    let classes_given = store.classes().count();

    solve(&mut store, &mut context);

    assert_eq!(parts(&store, t3), parts(&store, t2));
    assert_ne!(parts(&store, t2), parts(&store, t1));
    assert_eq!(known(&store, t3), known(&store, t2));
    assert_eq!(
        store.classes().count() - classes_given,
        2,
        "one class above `a` and `b`, one above `a`, `b` and `e`",
    );
}

/// `let t = (p,);`, solved; then `t` and a written `(z,)` are made one type
/// by being what two `&mut` that join refer to, solved; then `let f = (p,);`.
/// The part of `t` was the class above `p` alone and is one class with `z`
/// now, so the part of `f`, which is the class above `p` alone, is another
/// class.
#[test]
fn a_class_above_a_set_that_has_been_made_one_with_a_class_is_that_no_more() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [x, y] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let p = ty(&mut store, REF_MUT, &[x]);
    let z = ty(&mut store, REF_MUT, &[y]);
    let of_p = ty(&mut store, tuple(1), &[p]);
    let t = above(&mut store, &[of_p]);
    solve(&mut store, &mut context);
    let [above_p] = parts(&store, t)[..] else {
        panic!("the tuple has one part");
    };
    assert_ne!(above_p, store.find(p));

    let d = ty(&mut store, tuple(1), &[z]);
    let to_t = ty(&mut store, REF_MUT, &[t]);
    let to_d = ty(&mut store, REF_MUT, &[d]);
    above(&mut store, &[to_t, to_d]);
    solve(&mut store, &mut context);
    assert_eq!(store.find(t), store.find(d));
    assert_eq!(store.find(above_p), store.find(z));

    let of_p_again = ty(&mut store, tuple(1), &[p]);
    let f = above(&mut store, &[of_p_again]);
    solve(&mut store, &mut context);

    let [element] = parts(&store, f)[..] else {
        panic!("the tuple has one part");
    };
    assert_eq!(value(&store, element), Some(REF_MUT));
    assert_ne!(element, store.find(z));
    assert_ne!(element, store.find(p));
}

/// Types that are among their own parts, below one class: `x = Some(x)` and
/// `y = Some(y)`, with `t` above both. Solving ends, and what it leaves is
/// a type among its own parts.
#[test]
fn the_join_of_types_that_are_among_their_own_parts_is_among_its_own_parts() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [x, y] = [(); 2].map(|()| {
        let class = store.set(Domain::Any);
        let some = ty(&mut store, OPTION, &[class]);
        flow(&mut store, some, class);
        class
    });
    let t = above(&mut store, &[x, y]);
    let classes_given = store.classes().count();

    solve(&mut store, &mut context);

    assert_eq!(value(&store, t), Some(OPTION));
    let [inner] = parts(&store, t)[..] else {
        panic!("an option has one part");
    };
    assert_eq!(parts(&store, inner), [inner]);
    assert!(infinite(&store).contains(&store.find(t)));
    assert!(store.classes().count() - classes_given <= 3);
}

/// `x` above `Some(x)` and `Some(y)`, and `y` above `Some(x)`: the class
/// that is being decided is among the classes its part is above.
#[test]
fn a_type_above_itself_in_an_option_and_another_ends_among_its_own_parts() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let x = store.set(Domain::Any);
    let y = store.set(Domain::Any);
    let some_x = ty(&mut store, OPTION, &[x]);
    let some_y = ty(&mut store, OPTION, &[y]);
    let some_x_again = ty(&mut store, OPTION, &[x]);
    flow(&mut store, some_x, x);
    flow(&mut store, some_y, x);
    flow(&mut store, some_x_again, y);
    let classes_given = store.classes().count();

    solve(&mut store, &mut context);

    assert_eq!(value(&store, x), Some(OPTION));
    assert_eq!(value(&store, y), Some(OPTION));
    assert!(infinite(&store).contains(&store.find(x)));
    assert!(store.classes().count() - classes_given <= 3);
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
/// `let q = if d { &mut r } else { &mut y };` for `y: u8`: what `q` refers
/// to is `r` and `y` made one, and is the failure `r` was.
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
    let ref_r = ty(&mut store, REF_MUT, &[r]);
    let ref_y = ty(&mut store, REF_MUT, &[y]);
    let q = above(&mut store, &[ref_r, ref_y]);
    solve(&mut store, &mut context);

    assert_eq!(value(&store, q), Some(REF_MUT));
    assert_eq!(store.find(r), store.find(y));
    assert_eq!(value(&store, y), failed);
}

/// `let r = if c { &mut 1 } else { &mut x };`, for `x: u8` and for `x: str`:
/// the literal is made one with a written type, and is that type if it is
/// an integer type.
#[test]
fn a_class_in_a_domain_made_one_with_a_type_is_that_type_or_fails() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [with_u8, with_str] = [U8, STR].map(|written| {
        let literal = store.set(Domain::Integer);
        let x = ty(&mut store, written, &[]);
        let ref_literal = ty(&mut store, REF_MUT, &[literal]);
        let ref_x = ty(&mut store, REF_MUT, &[x]);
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

/// `p` is above a reference to `a`, and is made one with a reference that is
/// written out, by being what one of two `&mut` that join refers to.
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
            let to_p = ty(&mut store, REF_MUT, &[p]);
            let to_written = ty(&mut store, REF_MUT, &[written]);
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

/// `let mut x = (&mut a,); let r = if c { &mut x } else { &mut d };`, for
/// `d: (&u8,)`: `x` is the written tuple, and what the tuple below `x` has is
/// below what the written tuple has. The `&mut` is below the `&` and is no
/// part of `x`, and the `&` holds it.
#[test]
fn what_is_below_a_class_made_one_with_a_written_type_is_below_that_type_part_for_part() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let p = ty(&mut store, REF_MUT, &[a]);
    let z = ty(&mut store, REF, &[b]);
    let of_p = ty(&mut store, tuple(1), &[p]);
    let x = above(&mut store, &[of_p]);
    let d = ty(&mut store, tuple(1), &[z]);
    let written = known(&store, d);
    make_one(&mut store, x, d);

    solve(&mut store, &mut context);

    assert_eq!(store.find(x), store.find(d));
    assert_eq!(known(&store, x), written);
    assert_eq!(parts(&store, x), [store.find(z)]);
    assert_eq!(value(&store, z), Some(REF));
    assert_eq!(below(&store, z), [store.find(p)]);
    assert_eq!(value(&store, p), Some(REF_MUT));
    assert_ne!(store.find(p), store.find(z));
    assert_eq!(below(&store, b), [store.find(a)]);
    assert_ne!(store.find(a), store.find(b));
}

/// The same, for `x = (&a,)` and `d: (&mut u8,)`: the `&` is not below the
/// `&mut`, which fails with the `&` as what was below it.
#[test]
fn a_written_part_that_is_not_above_what_is_put_below_it_fails() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let p = ty(&mut store, REF, &[a]);
    let z = ty(&mut store, REF_MUT, &[b]);
    let of_p = ty(&mut store, tuple(1), &[p]);
    let x = above(&mut store, &[of_p]);
    let d = ty(&mut store, tuple(1), &[z]);
    make_one(&mut store, x, d);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, x), Some(tuple(1)));
    assert_eq!(error(&store, &context, z), Some(TypeError::NotBelowKnown));
    let Some(Decided::Failed(failure)) = value(&store, z) else {
        panic!("the part failed");
    };
    let named: Vec<ClassId> = context
        .failure(failure)
        .nodes()
        .iter()
        .flat_map(|node| store[*node].lower_bound.iter().copied())
        .collect();
    assert_eq!(named, [p]);
    assert_eq!(value(&store, p), Some(REF));
}

/// `x.y.z = 0u8`, written as `x` above `{ y: { z: u8 } }`, and `x` made one
/// with a written `{ y: { z: u8, w: str } }`: the record of one field is
/// below the written record of two and stays what it was.
#[test]
fn a_record_below_a_written_record_of_more_fields_is_below_it_field_for_field() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let interner = Interner::new();
    let [y, z, w] = ["y", "z", "w"].map(|name| interner.intern(name));
    let only_y = Decided::Indexed(Indexed::Object(context.name_set([y])));
    let only_z = Decided::Indexed(Indexed::Object(context.name_set([z])));
    let z_and_w = context.name_set([z, w]);
    let [assigned, written_z] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let written_w = ty(&mut store, STR, &[]);
    let inner_below = ty(&mut store, only_z, &[assigned]);
    let outer_below = ty(&mut store, only_y, &[inner_below]);
    let x = above(&mut store, &[outer_below]);
    let fields: Vec<ClassId> = context
        .names(z_and_w)
        .iter()
        .map(|name| if *name == z { written_z } else { written_w })
        .collect();
    let inner_written = ty(
        &mut store,
        Decided::Indexed(Indexed::Object(z_and_w)),
        &fields,
    );
    let d = ty(&mut store, only_y, &[inner_written]);
    make_one(&mut store, x, d);

    solve(&mut store, &mut context);

    assert_eq!(parts(&store, x), [store.find(inner_written)]);
    assert_eq!(
        value(&store, inner_written),
        Some(Decided::Indexed(Indexed::Object(z_and_w))),
    );
    assert_eq!(below(&store, inner_written), [store.find(inner_below)]);
    assert_eq!(value(&store, inner_below), Some(only_z));
    assert_eq!(parts(&store, inner_below), [store.find(assigned)]);
    assert_eq!(below(&store, written_z), [store.find(assigned)]);
    assert!(below(&store, written_w).is_empty());
}

/// `let mut x = if c { (&mut a,) } else { (&b,) };`, and `x` made one with a
/// written `(_,)`: the part that was left out is decided from what the
/// tuples below `x` have there.
#[test]
fn a_written_part_that_is_still_to_be_decided_is_decided_from_what_is_put_below_it() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let p = ty(&mut store, REF_MUT, &[a]);
    let q = ty(&mut store, REF, &[b]);
    let of_p = ty(&mut store, tuple(1), &[p]);
    let of_q = ty(&mut store, tuple(1), &[q]);
    let x = above(&mut store, &[of_p, of_q]);
    let left_out = store.set(Domain::Any);
    let d = ty(&mut store, tuple(1), &[left_out]);
    make_one(&mut store, x, d);

    solve(&mut store, &mut context);

    assert_eq!(parts(&store, x), [store.find(left_out)]);
    assert_eq!(value(&store, left_out), Some(REF));
    let [target] = parts(&store, left_out)[..] else {
        panic!("a reference has one part");
    };
    assert_eq!(value(&store, target), Some(U8));
    assert_eq!(value(&store, p), Some(REF_MUT));
}

/// `p` is above the written `&b` and, late, above another reference; `x`
/// above `(p,)` is made one with the written `(&b,)`, which puts `p` below
/// the `&b` while `p` is still to be decided. The `&b` has its type whatever
/// is below it, so `p` does not wait for it.
#[test]
fn a_class_above_a_written_part_and_put_below_it_is_decided() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [b, other] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let z = ty(&mut store, REF, &[b]);
    let mut_other = ty(&mut store, REF_MUT, &[other]);
    let late = above(&mut store, &[mut_other]);
    let late = above(&mut store, &[late]);
    let late = above(&mut store, &[late]);
    let p = above(&mut store, &[z, late]);
    let of_p = ty(&mut store, tuple(1), &[p]);
    let x = above(&mut store, &[of_p]);
    let d = ty(&mut store, tuple(1), &[z]);
    make_one(&mut store, x, d);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, p), Some(REF));
    assert_eq!(value(&store, z), Some(REF));
    assert_eq!(below(&store, z), [store.find(p)]);
    assert_eq!(parts(&store, x), [store.find(z)]);
}

/// A written `&b` holds a class that was put below it and is never decided:
/// a class above that class is not looked at. `w`, above the `&b` and, late,
/// above a `&mut`, is asked once the `&b` holds it, and reads the type the
/// `&b` has all the same.
#[test]
fn a_class_above_a_decided_class_reads_its_type_whatever_that_class_holds() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [b, other, another, param] = [(); 4].map(|()| ty(&mut store, U8, &[]));
    let z = ty(&mut store, REF, &[b]);
    let mut_other = ty(&mut store, REF_MUT, &[other]);
    let held_up = store.set(Domain::Any);
    store.node(
        held_up,
        Node {
            lower_bound: vec![mut_other],
            upper_bound: vec![param],
        },
    );
    let of_it = ty(&mut store, tuple(1), &[held_up]);
    let x = above(&mut store, &[of_it]);
    let d = ty(&mut store, tuple(1), &[z]);
    make_one(&mut store, x, d);
    let mut_another = ty(&mut store, REF_MUT, &[another]);
    let late = above(&mut store, &[mut_another]);
    let late = above(&mut store, &[late]);
    let late = above(&mut store, &[late]);
    let late = above(&mut store, &[late]);
    let w = above(&mut store, &[z, late]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, held_up), None);
    assert_eq!(below(&store, z), [store.find(held_up)]);
    assert_eq!(value(&store, z), Some(REF));
    assert_eq!(value(&store, w), Some(REF));
}

/// `let mut a; let mut b; a = b; b = a; b = 0u8;`, and three classes in a
/// ring with a `&mut x` below one and a `&y` below another: classes that are
/// below one another are one class, above everything that was below any of
/// them.
#[test]
fn classes_that_are_below_one_another_are_one_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let zero = ty(&mut store, U8, &[]);
    let [a, b] = [(); 2].map(|()| store.set(Domain::Any));
    flow(&mut store, a, b);
    flow(&mut store, b, a);
    flow(&mut store, zero, b);
    let [x, y] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let mut_x = ty(&mut store, REF_MUT, &[x]);
    let ref_y = ty(&mut store, REF, &[y]);
    let [c, d, e] = [(); 3].map(|()| store.set(Domain::Any));
    flow(&mut store, c, d);
    flow(&mut store, d, e);
    flow(&mut store, e, c);
    flow(&mut store, mut_x, c);
    flow(&mut store, ref_y, e);

    solve(&mut store, &mut context);

    assert_eq!(store.find(a), store.find(b));
    assert_eq!(value(&store, a), Some(U8));
    assert_eq!(store.find(c), store.find(d));
    assert_eq!(store.find(d), store.find(e));
    assert_eq!(value(&store, c), Some(REF));
    let [target] = parts(&store, c)[..] else {
        panic!("a reference has one part");
    };
    assert_eq!(value(&store, target), Some(U8));
    assert_ne!(store.find(x), store.find(y));
}

/// `f` is above `g`, and `h` is above `f`; `g` and `h` are made one type
/// while the graph is solved. That puts `f` and the class of `g` and `h`
/// below one another, and they are one class.
#[test]
fn classes_that_a_merge_puts_below_one_another_are_one_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let zero = ty(&mut store, U8, &[]);
    let [f, g, h] = [(); 3].map(|()| store.set(Domain::Any));
    flow(&mut store, g, f);
    flow(&mut store, f, h);
    flow(&mut store, zero, g);
    make_one(&mut store, g, h);

    solve(&mut store, &mut context);

    assert_eq!(store.find(f), store.find(g));
    assert_eq!(store.find(g), store.find(h));
    assert_eq!(value(&store, f), Some(U8));
}

/// A written `(h,)` whose part `h` is decided in the round in which a `&a`
/// is put below it: `h` is above a `&mut` only, through a class of its own,
/// so it is a `&mut` by an answer that was given without the `&a`. The `&a`
/// is held against that type, and is not below it.
#[test]
fn a_class_put_below_a_part_that_is_decided_in_the_same_round_is_held_against_its_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let p = ty(&mut store, REF, &[a]);
    let of_p = ty(&mut store, tuple(1), &[p]);
    let x = above(&mut store, &[of_p]);
    let mut_b = ty(&mut store, REF_MUT, &[b]);
    let through = above(&mut store, &[mut_b]);
    let h = above(&mut store, &[through]);
    let d = ty(&mut store, tuple(1), &[h]);
    make_one(&mut store, x, d);

    solve(&mut store, &mut context);

    assert_eq!(parts(&store, x), [store.find(h)]);
    assert_eq!(error(&store, &context, h), Some(TypeError::NotBelowKnown));
}

/// `x` above `(&mut a,)` made one with a written `(&mut b,)`: the `&mut a` is
/// put below the written `&mut b`, which keeps its type and holds it, and
/// what a `&mut` refers to is one type with what a `&mut` below it refers
/// to.
#[test]
fn what_a_mutable_reference_put_below_a_written_one_refers_to_is_one_type_with_its_target() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let p = ty(&mut store, REF_MUT, &[a]);
    let z = ty(&mut store, REF_MUT, &[b]);
    let written = known(&store, z);
    let of_p = ty(&mut store, tuple(1), &[p]);
    let x = above(&mut store, &[of_p]);
    let d = ty(&mut store, tuple(1), &[z]);
    make_one(&mut store, x, d);

    solve(&mut store, &mut context);

    assert_eq!(known(&store, z), written);
    assert_eq!(below(&store, z), [store.find(p)]);
    assert_ne!(store.find(p), store.find(z));
    assert_eq!(store.find(a), store.find(b));
}

/// A written `&b` holds a `&a` that was put below it, and has been asked
/// in both stages: a literal elsewhere took its default. Then the `&a`
/// fails, by a `u8` being put below it. The `&b` is above a failed class
/// now, and is that failure.
#[test]
fn a_decided_class_is_asked_again_when_a_class_it_holds_changes_after_a_round_of_choosing() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let p = ty(&mut store, REF, &[a]);
    let z = ty(&mut store, REF, &[b]);
    let of_p = ty(&mut store, tuple(1), &[p]);
    let x = above(&mut store, &[of_p]);
    let d = ty(&mut store, tuple(1), &[z]);
    make_one(&mut store, x, d);
    let literal = store.set(Domain::Integer);
    solve(&mut store, &mut context);
    assert_eq!(value(&store, literal), Some(I32));
    assert_eq!(below(&store, z), [store.find(p)]);
    assert_eq!(value(&store, z), Some(REF));

    let not_a_reference = ty(&mut store, U8, &[]);
    let of_it = ty(&mut store, tuple(1), &[not_a_reference]);
    let y = above(&mut store, &[of_it]);
    make_one(&mut store, y, of_p);
    solve(&mut store, &mut context);

    assert_eq!(error(&store, &context, p), Some(TypeError::NotBelowKnown));
    assert_eq!(known(&store, z), known(&store, p));
}

/// `let t = (a,);`, solved; then `let mut y = (a,);` and `y` made one with
/// `t`. The part of `t` is the class above `a` alone, so `a` is below it
/// already: nothing is put, and it is still the class that is found above
/// `a` alone.
#[test]
fn what_is_put_below_a_part_that_is_exactly_above_it_changes_nothing() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let a = ty(&mut store, U8, &[]);
    let [of_a, of_a_again, of_a_last] = [(); 3].map(|()| ty(&mut store, tuple(1), &[a]));
    let t = above(&mut store, &[of_a]);
    solve(&mut store, &mut context);
    let [above_a] = parts(&store, t)[..] else {
        panic!("the tuple has one part");
    };
    assert_ne!(above_a, store.find(a));

    let y = above(&mut store, &[of_a_again]);
    make_one(&mut store, t, y);
    solve(&mut store, &mut context);
    assert_eq!(store.find(t), store.find(y));
    assert_eq!(parts(&store, t), [above_a]);
    assert!(matches!(store[above_a], Class::Quotient(_)));

    let f = above(&mut store, &[of_a_last]);
    solve(&mut store, &mut context);
    assert_eq!(parts(&store, f), [above_a]);
}

/// `a = Some(a)` and `z = Some(Some(z))`, solved; then `x` above `(a,)` is
/// made one with a written `(z,)`. Putting `a` below `z` puts it below what
/// `z` holds, which puts it below `z` again, where it is already: solving
/// ends.
#[test]
fn a_type_among_its_own_parts_put_below_another_is_put_below_each_part_once() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let a = store.set(Domain::Any);
    let some_a = ty(&mut store, OPTION, &[a]);
    flow(&mut store, some_a, a);
    let [z, inner] = [(); 2].map(|()| store.set(Domain::Any));
    let some_inner = ty(&mut store, OPTION, &[inner]);
    let some_z = ty(&mut store, OPTION, &[z]);
    flow(&mut store, some_inner, z);
    flow(&mut store, some_z, inner);
    solve(&mut store, &mut context);

    let of_a = ty(&mut store, tuple(1), &[a]);
    let x = above(&mut store, &[of_a]);
    let d = ty(&mut store, tuple(1), &[z]);
    make_one(&mut store, x, d);
    solve(&mut store, &mut context);

    assert_eq!(parts(&store, x), [store.find(z)]);
    assert_eq!(value(&store, z), Some(OPTION));
    assert!(below(&store, z).contains(&store.find(a)));
    assert!(infinite(&store).contains(&store.find(x)));
}

/// `let a = &mut x; let b = a; let c = b;`: what `b` refers to is the same
/// type as what `a` refers to, so `b` and `c` are the type `a` is, and
/// nothing is made for them.
#[test]
fn a_class_decided_to_the_type_of_a_class_below_it_holds_the_same_known_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let x = ty(&mut store, U8, &[]);
    let a = ty(&mut store, REF_MUT, &[x]);
    let b = above(&mut store, &[a]);
    let c = above(&mut store, &[b]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, c), Some(REF_MUT));
    assert_eq!(known(&store, b), known(&store, a));
    assert_eq!(known(&store, c), known(&store, a));
}

/// `let a = &x; let b = a; let c = b;`: what `b` refers to is above `x` and
/// is a class of its own, so `b` is a type `a` is not; `c` is the type `b`
/// is, and nothing is made for it.
#[test]
fn a_part_that_is_above_one_class_is_a_class_of_its_own() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let x = ty(&mut store, U8, &[]);
    let a = ty(&mut store, REF, &[x]);
    let b = above(&mut store, &[a]);
    let c = above(&mut store, &[b]);
    let classes_given = store.classes().count();

    solve(&mut store, &mut context);

    assert_eq!(value(&store, c), Some(REF));
    let [target] = parts(&store, b)[..] else {
        panic!("a reference has one part");
    };
    assert_ne!(target, store.find(x));
    assert_eq!(known(&store, target), known(&store, x));
    assert_ne!(known(&store, b), known(&store, a));
    assert_eq!(known(&store, c), known(&store, b));
    assert_eq!(store.classes().count() - classes_given, 1);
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

/// `let r = if c { 1 } else { 0u8 };`, the same with `"s"` for `0u8`, and
/// `let x; let r = if c { x } else { 0u8 };`: nothing is below the literal
/// and nothing is below `x`, so each is the type of `r`.
#[test]
fn a_class_nothing_decides_is_the_type_of_the_class_it_is_below() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [literal_and_u8, literal_and_str, any_and_u8] = [
        (Domain::Integer, U8),
        (Domain::Integer, STR),
        (Domain::Any, U8),
    ]
    .map(|(domain, other)| {
        let undecided = store.set(domain);
        let other = ty(&mut store, other, &[]);
        let r = above(&mut store, &[undecided, other]);
        (undecided, r)
    });

    solve(&mut store, &mut context);

    for (undecided, r) in [literal_and_u8, literal_and_str, any_and_u8] {
        assert_eq!(store.find(undecided), store.find(r));
    }
    assert_eq!(value(&store, literal_and_u8.1), Some(U8));
    assert_eq!(
        error(&store, &context, literal_and_str.1),
        Some(TypeError::OutsideDomain),
    );
    assert_eq!(value(&store, any_and_u8.1), Some(U8));
}

/// `let a = 1; let r = if c { a } else { 0u8 }; let s = if d { a } else {
/// 0i32 };`: the literal is the type of `r` and the type of `s`, so the two
/// are one class, and that class is above a `u8` and an `i32`.
#[test]
fn a_class_nothing_decides_makes_the_classes_it_is_below_one_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let a = store.set(Domain::Integer);
    let zero = ty(&mut store, U8, &[]);
    let other = ty(&mut store, I32, &[]);
    let r = above(&mut store, &[a, zero]);
    let s = above(&mut store, &[a, other]);

    solve(&mut store, &mut context);

    assert_eq!(store.find(r), store.find(s));
    assert_eq!(store.find(a), store.find(r));
    assert_eq!(
        error(&store, &context, r),
        Some(TypeError::DifferentConstructors),
    );
}

/// `let mut x = 1; let r = if c { &mut x } else { &mut y };`, for `y: u8`:
/// `x` is made one with a written type while the literal below it is still
/// to be decided, and the literal is that type.
#[test]
fn a_class_nothing_decides_below_a_class_made_one_with_a_type_is_that_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let literal = store.set(Domain::Integer);
    let x = above(&mut store, &[literal]);
    let y = ty(&mut store, U8, &[]);
    let ref_x = ty(&mut store, REF_MUT, &[x]);
    let ref_y = ty(&mut store, REF_MUT, &[y]);
    above(&mut store, &[ref_x, ref_y]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, x), Some(U8));
    assert_eq!(value(&store, literal), Some(U8));
}

/// Two classes still to be decided when nothing more can be inferred, each
/// held up by a class above it. One has a class below it and the other has
/// been made one with a written type: each has something to be decided
/// from, so neither is taken to be the type of the class it is below.
#[test]
fn a_class_that_something_decides_is_not_made_one_with_the_class_it_is_below() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [zero, param, written] = [(); 3].map(|()| ty(&mut store, U8, &[]));
    let [above_a_class, one_with_a_type] = [vec![zero], Vec::new()].map(|lower_bound| {
        let held_up = store.set(Domain::Any);
        store.node(
            held_up,
            Node {
                lower_bound,
                upper_bound: vec![param],
            },
        );
        held_up
    });
    make_one(&mut store, one_with_a_type, written);
    let [r, s] = [above_a_class, one_with_a_type].map(|below| above(&mut store, &[below]));

    solve(&mut store, &mut context);

    assert_eq!(store.find(one_with_a_type), store.find(written));
    assert_ne!(store.find(above_a_class), store.find(r));
    assert_ne!(store.find(one_with_a_type), store.find(s));
    assert_eq!(value(&store, r), None);
    assert_eq!(value(&store, s), None);
}

/// `let r = if c { &mut 1 } else { &mut 1.0 };`: the two literals are one
/// class.
#[test]
fn classes_of_two_domains_with_nothing_in_common_fail_when_they_are_made_one() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let integer = store.set(Domain::Integer);
    let float = store.set(Domain::Fp);
    let ref_integer = ty(&mut store, REF_MUT, &[integer]);
    let ref_float = ty(&mut store, REF_MUT, &[float]);
    let r = above(&mut store, &[ref_integer, ref_float]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, r), Some(REF_MUT));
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
/// `x: i32` and `y: i32`: the record of all three fields, each above what
/// the records below have at that name. The two records are below `r` in
/// either order.
#[test]
fn two_records_join_at_the_record_of_the_fields_of_both_with_each_field_above_what_is_below() {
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
        let fields = parts(&store, r);
        let types: Vec<Option<Decided>> =
            fields.iter().map(|field| value(&store, *field)).collect();
        assert_eq!(types, [Some(U8), Some(I32), Some(STR)]);
        assert_ne!(store.find(x), store.find(y));
        assert!(!fields.contains(&store.find(x)) && !fields.contains(&store.find(y)));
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

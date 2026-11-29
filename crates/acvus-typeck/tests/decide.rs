//! Programs, as graphs of Acvus values, and what solving them decides from
//! what a class holds and what is below it.

use acvus_typeck::solver::{Class, ClassId, KnownId, Node, Store, solve};
use acvus_typeck::value::{
    Context, Decided, Domain, Exact, Indexed, Mutability, Scalar, TypeError,
};
use acvus_utils::{Interner, QualifiedRef};

const U8: Decided = Decided::Exact(Exact::Scalar(Scalar::U8));
const I32: Decided = Decided::Exact(Exact::Scalar(Scalar::I32));
const U16: Decided = Decided::Exact(Exact::Scalar(Scalar::U16));
const F64: Decided = Decided::Exact(Exact::Scalar(Scalar::F64));
const STR: Decided = Decided::Exact(Exact::Scalar(Scalar::Str));
const REF: Decided = Decided::Indexed(Indexed::Ref(Mutability::Shared));
const REF_MUT: Decided = Decided::Indexed(Indexed::Ref(Mutability::Mut));
const OPTION: Decided = Decided::Exact(Exact::Option);

const fn tuple(length: usize) -> Decided {
    Decided::Exact(Exact::Tuple(length))
}

// Building a graph.

/// Whether a part of a type of `value` is the same type as what is at its
/// place: what a `&mut` refers to is, and so is what a `struct` holds.
fn is_invariant(value: Decided) -> bool {
    matches!(
        value,
        Decided::Exact(Exact::Fn(_) | Exact::Struct(_) | Exact::Extern(_))
            | Decided::Indexed(Indexed::Ref(Mutability::Mut))
    )
}

/// The type of a value that is made of `at`: `&mut y`, `&y`, `(y,)`. It is
/// `&mut ?0` and not `&mut y`. Where a part is the same type as what is at
/// its place, as what a `&mut` refers to is, `?0` is `y`. Where it is only
/// above it, `?0` is a class of its own, with `y` below it.
fn ty(store: &mut Store<Domain>, value: Decided, at: &[ClassId]) -> ClassId {
    let parts: Vec<ClassId> = at
        .iter()
        .map(|at| {
            if is_invariant(value) {
                *at
            } else {
                above(store, &[*at])
            }
        })
        .collect();
    store.written(value, parts)
}

/// A type with `parts` as its parts: one whose parts were made beforehand,
/// or one that is written inside a type whose part is the same type as what
/// is at its place. What a `Vec<T>` holds is `T` and no type above it, so in
/// `Vec<(&u8,)>` the tuple and the `&` have what is at their places for
/// their parts too.
fn written(store: &mut Store<Domain>, value: Decided, parts: &[ClassId]) -> ClassId {
    store.written(value, parts.to_vec())
}

/// A value of type `from` flows into `to`: `to` is at least `from`.
fn flow(store: &mut Store<Domain>, from: ClassId, to: ClassId) {
    store.node(
        to,
        Node {
            lower_bound: vec![from],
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

/// `class`, reached through `steps` classes that are each above the last.
fn through(store: &mut Store<Domain>, class: ClassId, steps: usize) -> ClassId {
    (0..steps).fold(class, |class, _| above(store, &[class]))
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
    let [of_y] = parts(&store, ref_y)[..] else {
        panic!("a reference has one part");
    };
    assert_eq!(below.len(), 2);
    assert!(below.contains(&x) && below.contains(&of_y));
    assert_eq!(value(&store, x), Some(U8));
    assert_eq!(value(&store, y), Some(I32));
}

/// `let r = if c { &mut x } else { &mut y };`, for `x: u8` and for `y` a `u8`
/// and an `i32`: what a `&mut` refers to is the same type as what a `&mut`
/// below it refers to. `x` and `y` have their types. Where those are one
/// type, `r` refers to it; where they are not, `r` fails, and `x` and `y`
/// are what they were.
#[test]
fn two_mutable_references_join_when_what_they_refer_to_is_one_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [same, different] = [U8, I32].map(|other| {
        let x = ty(&mut store, U8, &[]);
        let y = ty(&mut store, other, &[]);
        let mut_x = ty(&mut store, REF_MUT, &[x]);
        let mut_y = ty(&mut store, REF_MUT, &[y]);
        let r = above(&mut store, &[mut_x, mut_y]);
        (r, x, y, mut_y)
    });

    solve(&mut store, &mut context);

    let (r, x, y, _) = same;
    assert_eq!(value(&store, r), Some(REF_MUT));
    assert_eq!(parts(&store, r), [store.find(x)]);
    assert_ne!(store.find(x), store.find(y));
    let (r, x, y, mut_y) = different;
    assert_eq!(error(&store, &context, r), Some(TypeError::NotOneType));
    assert_eq!(value(&store, x), Some(U8));
    assert_eq!(value(&store, y), Some(I32));
    assert_eq!(value(&store, mut_y), Some(REF_MUT));
}

/// `let t = if c { v } else { w };`, for `v: Vec<(&mut u8,)>` and for `w` a
/// `Vec<(&mut u8,)>` and a `Vec<(&u8,)>`: what a `struct` holds is the same
/// type as what a `struct` below it holds. The tuples have their types, and
/// are one type when every part is, all the way in. Where they are not,
/// `t` fails, and they are what they were.
#[test]
fn what_a_struct_holds_is_one_type_with_what_is_below_all_the_way_in() {
    let interner = Interner::new();
    let vec = Decided::Exact(Exact::Struct(QualifiedRef::root(interner.intern("Vec"))));
    let (mut store, mut context) = (Store::default(), Context::default());
    let [same, different] = [REF_MUT, REF].map(|other| {
        let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
        let mut_a = ty(&mut store, REF_MUT, &[a]);
        // Inside `Vec<..>` every part is what is at its place.
        let to_b = written(&mut store, other, &[b]);
        let [of_a, of_b] = [mut_a, to_b].map(|part| written(&mut store, tuple(1), &[part]));
        let [v, w] = [of_a, of_b].map(|element| ty(&mut store, vec, &[element]));
        let t = above(&mut store, &[v, w]);
        (t, of_a, of_b, to_b)
    });

    solve(&mut store, &mut context);

    let (t, of_a, of_b, _) = same;
    assert_eq!(value(&store, t), Some(vec));
    assert_eq!(parts(&store, t), [store.find(of_a)]);
    assert_ne!(store.find(of_a), store.find(of_b));
    let (t, of_a, of_b, to_b) = different;
    assert_eq!(error(&store, &context, t), Some(TypeError::NotOneType));
    assert_eq!(value(&store, of_a), Some(tuple(1)));
    assert_eq!(value(&store, of_b), Some(tuple(1)));
    assert_eq!(value(&store, to_b), Some(REF));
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
        let [of_mut_part] = parts(&store, of_mut)[..] else {
            panic!("the tuple has one part");
        };
        assert_eq!(value(&store, of_mut_part), Some(REF_MUT));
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

/// `let d = panic!(); let t = if c { (d,) } else { d };`: `d` is below what
/// the tuple holds and below `t`, and is a part of neither. It is `!`, and
/// `t` is the tuple.
#[test]
fn a_class_below_a_part_of_what_is_below_a_class_and_below_that_class_too_is_decided_by_itself() {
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
}

/// The same with `&mut d` for `(d,)`: what a `&mut` refers to is `d` itself,
/// so `d` waits for `t`; and `d` is below `t`, so `t` waits for `d`. Neither
/// is decided.
#[test]
fn what_a_mutable_reference_below_a_class_refers_to_that_is_below_the_class_too_leaves_both_undecided()
 {
    let (mut store, mut context) = (Store::default(), Context::default());
    let never = ty(&mut store, Decided::Never, &[]);
    let d = above(&mut store, &[never]);
    let to_d = ty(&mut store, REF_MUT, &[d]);
    let t = above(&mut store, &[to_d, d]);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, d), None);
    assert_eq!(value(&store, t), None);
}

/// `let p = (a,); let t1 = if c { p } else { (b,) }; let t2 = if d { t1 }
/// else { (e,) }; let t3 = if f { t2 } else { p };`: the part of `t3` is
/// above what `p`, `(b,)` and `(e,)` hold, which the part of `t2` is already.
#[test]
fn the_class_above_a_set_of_classes_is_one_class_however_the_set_is_reached() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [a, b, e] = [(); 3].map(|()| ty(&mut store, U8, &[]));
    let [p, of_b, of_e] = [a, b, e].map(|at| ty(&mut store, tuple(1), &[at]));
    let t1 = above(&mut store, &[p, of_b]);
    let t2 = above(&mut store, &[t1, of_e]);
    let t3 = above(&mut store, &[t2, p]);
    let classes_given = store.classes().count();

    solve(&mut store, &mut context);

    assert_eq!(parts(&store, t3), parts(&store, t2));
    assert_ne!(parts(&store, t2), parts(&store, t1));
    assert_eq!(known(&store, t3), known(&store, t2));
    assert_eq!(
        store.classes().count() - classes_given,
        2,
        "one class above what `p` and `(b,)` hold, one above those and what `(e,)` holds",
    );
}

/// `x = Some(x)` and `y = Some(y)`, with `t` above both: `x` is an `Option`,
/// and what it holds is above what `Some(x)` holds, which is above `x`. That
/// part is above a type it is a part of: it waits for itself and is left
/// undecided. Nothing reports it.
#[test]
fn a_part_that_is_above_a_type_it_is_a_part_of_is_left_undecided() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [x, y] = [(); 2].map(|()| {
        let class = store.set(Domain::Any);
        let some = ty(&mut store, OPTION, &[class]);
        flow(&mut store, some, class);
        class
    });
    let t = above(&mut store, &[x, y]);

    solve(&mut store, &mut context);

    for class in [x, y] {
        assert_eq!(value(&store, class), Some(OPTION));
        let [held] = parts(&store, class)[..] else {
            panic!("an option has one part");
        };
        assert_eq!(value(&store, held), None);
    }
    assert_eq!(value(&store, t), Some(OPTION));
}

/// `let mut s; let r = if c { &mut s } else { &mut &&s };`: `s` is made one
/// with a `&` to a `&` to `s`. It is a `&`, and what it refers to is above a
/// type it is a part of, and is left undecided.
#[test]
fn a_class_made_one_with_a_type_it_is_inside_has_a_part_that_is_left_undecided() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let s = store.set(Domain::Any);
    let to_s = ty(&mut store, REF, &[s]);
    let to_to_s = ty(&mut store, REF, &[to_s]);
    make_one(&mut store, s, to_to_s);

    solve(&mut store, &mut context);

    assert_eq!(store.find(s), store.find(to_to_s));
    assert_eq!(value(&store, s), Some(REF));
    let [target] = parts(&store, s)[..] else {
        panic!("a reference has one part");
    };
    assert_eq!(value(&store, target), None);
}

/// `x` above `Some(x)` and `Some(y)`, and `y` above `Some(x)`: each is an
/// `Option`, and what each holds is above a type it is a part of.
#[test]
fn parts_that_are_above_types_they_are_parts_of_by_way_of_one_another_are_left_undecided() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let x = store.set(Domain::Any);
    let y = store.set(Domain::Any);
    let some_x = ty(&mut store, OPTION, &[x]);
    let some_y = ty(&mut store, OPTION, &[y]);
    let some_x_again = ty(&mut store, OPTION, &[x]);
    flow(&mut store, some_x, x);
    flow(&mut store, some_y, x);
    flow(&mut store, some_x_again, y);

    solve(&mut store, &mut context);

    for class in [x, y] {
        assert_eq!(value(&store, class), Some(OPTION));
        let [held] = parts(&store, class)[..] else {
            panic!("an option has one part");
        };
        assert_eq!(value(&store, held), None);
    }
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
    assert_eq!(below.len(), 2);
    assert!(below.contains(&zero) && below.contains(&s));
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

/// `a` and `b` each fail, and `c` is above both, with `a` reaching it through
/// `steps` classes: the two are not one failure, so `c` is neither of them
/// and fails for itself, however late each is known to be below it.
#[test]
fn a_class_above_two_failed_classes_is_neither_failure_whenever_each_is_known() {
    for steps in 0..4 {
        let (mut store, mut context) = (Store::default(), Context::default());
        let zero = ty(&mut store, U8, &[]);
        let s = ty(&mut store, STR, &[]);
        let a = above(&mut store, &[zero, s]);
        let b = above(&mut store, &[zero, s]);
        let late = through(&mut store, a, steps);
        let c = above(&mut store, &[late, b]);

        solve(&mut store, &mut context);

        assert_ne!(known(&store, c), known(&store, a), "steps: {steps}");
        assert_ne!(known(&store, c), known(&store, b), "steps: {steps}");
        assert_eq!(
            error(&store, &context, c),
            Some(TypeError::SeveralFailures),
            "steps: {steps}",
        );
    }
}

/// `let x: u8 = e;`, where `x` is made one type with a `str` too, and `e` is
/// a class that failed and reaches `x` through `steps` classes: `x` is the
/// failure below it, and not a failure of its own for the two types it
/// holds, however late that failure is known to be below it.
#[test]
fn a_class_whose_types_disagree_is_the_failure_below_it_whenever_that_is_known() {
    for steps in 0..7 {
        let (mut store, mut context) = (Store::default(), Context::default());
        let zero = ty(&mut store, U8, &[]);
        let s = ty(&mut store, STR, &[]);
        let failed = above(&mut store, &[zero, s]);
        let declared = written(&mut store, U8, &[]);
        let x = store.holding(declared);
        let other = written(&mut store, STR, &[]);
        make_one(&mut store, x, other);
        let late = through(&mut store, failed, steps);
        flow(&mut store, late, x);

        solve(&mut store, &mut context);

        assert_eq!(known(&store, x), known(&store, failed), "steps: {steps}");
    }
}

/// `r` is above a class that failed and above `d`, which is never decided:
/// what a `&mut` below a class refers to, below that class too. `r` waits
/// for `d` and says nothing, a failure though there is below it.
#[test]
fn a_class_above_a_failed_class_and_a_class_that_is_never_decided_is_not_decided() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let zero = ty(&mut store, U8, &[]);
    let s = ty(&mut store, STR, &[]);
    let failed = above(&mut store, &[zero, s]);
    let never = ty(&mut store, Decided::Never, &[]);
    let d = above(&mut store, &[never]);
    let to_d = ty(&mut store, REF_MUT, &[d]);
    above(&mut store, &[to_d, d]);
    let r = above(&mut store, &[failed, d]);

    solve(&mut store, &mut context);

    assert!(matches!(value(&store, failed), Some(Decided::Failed(_))));
    assert_eq!(value(&store, d), None);
    assert_eq!(value(&store, r), None);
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

/// `let mut x = (&mut a,); let d = (&b,); let r = if c { &mut x } else { &mut
/// d };`, and the same for `x = (&a,)` and `d = (&mut b,)`: `x` and `d` are
/// one type, whose part is the part of `d`, above the reference `d` was made
/// of and above what the tuple below `x` holds. Both references stay what
/// they were.
#[test]
fn the_part_of_a_class_made_one_with_a_written_type_is_above_what_is_at_its_place_in_both() {
    for (below, written) in [(REF_MUT, REF), (REF, REF_MUT)] {
        let (mut store, mut context) = (Store::default(), Context::default());
        let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
        let p = ty(&mut store, below, &[a]);
        let z = ty(&mut store, written, &[b]);
        let of_p = ty(&mut store, tuple(1), &[p]);
        let x = above(&mut store, &[of_p]);
        let d = ty(&mut store, tuple(1), &[z]);
        make_one(&mut store, x, d);

        solve(&mut store, &mut context);

        assert_eq!(store.find(x), store.find(d));
        assert_eq!(value(&store, x), Some(tuple(1)));
        let [part] = parts(&store, x)[..] else {
            panic!("the tuple has one part");
        };
        assert_eq!(value(&store, part), Some(REF), "{written:?} written");
        assert_ne!(part, store.find(p));
        assert_ne!(part, store.find(z));
        assert_eq!(value(&store, p), Some(below));
        assert_eq!(value(&store, z), Some(written));
        let [target] = parts(&store, part)[..] else {
            panic!("a reference has one part");
        };
        assert_eq!(value(&store, target), Some(U8));
        assert_ne!(store.find(a), store.find(b));
    }
}

/// `x.y.z = 0u8`, written as `x` above `{ y: { z: u8 } }`, and `x` made one
/// with a `{ y: { z: u8, w: str } }`: what `x` has at `y` is above the
/// record of one field and the record of two, which stay what they were.
#[test]
fn the_part_of_a_class_made_one_with_a_written_record_has_the_fields_written_and_below() {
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

    let two = Some(Decided::Indexed(Indexed::Object(z_and_w)));
    let [part] = parts(&store, x)[..] else {
        panic!("the record has one field");
    };
    assert_eq!(value(&store, part), two);
    assert_ne!(part, store.find(inner_written));
    assert_ne!(part, store.find(inner_below));
    let types: Vec<Option<Decided>> = parts(&store, part)
        .iter()
        .map(|field| value(&store, *field))
        .collect();
    let written: Vec<Option<Decided>> = fields.iter().map(|field| value(&store, *field)).collect();
    assert_eq!(types, written);
    assert_eq!(value(&store, inner_written), two);
    assert_eq!(value(&store, inner_below), Some(only_z));
    assert_ne!(store.find(assigned), store.find(written_z));
}

/// `x.z = 0u8`, written as `x` above `{ z: u8 }`, and `x` made one with a
/// `{ z: u8, w: str }` whose parts were made beforehand: `x` has those
/// parts. What was assigned is put below the part at `z`, and nothing is
/// put below the part at `w`.
#[test]
fn a_class_made_one_with_a_written_type_has_the_parts_of_that_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let interner = Interner::new();
    let [z, w] = ["z", "w"].map(|name| interner.intern(name));
    let only_z = Decided::Indexed(Indexed::Object(context.name_set([z])));
    let z_and_w = context.name_set([z, w]);
    let [assigned, at_z] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let at_w = ty(&mut store, STR, &[]);
    let below = ty(&mut store, only_z, &[assigned]);
    let x = above(&mut store, &[below]);
    let names = context.names(z_and_w).to_vec();
    let fields: Vec<ClassId> = names
        .iter()
        .map(|name| above(&mut store, &[if *name == z { at_z } else { at_w }]))
        .collect();
    let d = written(
        &mut store,
        Decided::Indexed(Indexed::Object(z_and_w)),
        &fields,
    );
    make_one(&mut store, x, d);

    solve(&mut store, &mut context);

    assert_eq!(
        value(&store, x),
        Some(Decided::Indexed(Indexed::Object(z_and_w)))
    );
    assert_eq!(parts(&store, x), fields);
    for (name, field) in names.iter().zip(&fields) {
        let expected = if *name == z { U8 } else { STR };
        assert_eq!(value(&store, *field), Some(expected));
    }
    assert_ne!(store.find(assigned), store.find(at_z));
}

/// `let mut x = if c { (&mut a,) } else { (&b,) };`, and `x` made one with a
/// written `(_,)`: the part that was left out is the part of `x`, and what
/// the tuples below `x` hold is put below it.
#[test]
fn a_part_that_was_left_out_is_decided_from_what_is_put_below_it() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let p = ty(&mut store, REF_MUT, &[a]);
    let q = ty(&mut store, REF, &[b]);
    let of_p = ty(&mut store, tuple(1), &[p]);
    let of_q = ty(&mut store, tuple(1), &[q]);
    let x = above(&mut store, &[of_p, of_q]);
    let left_out = store.set(Domain::Any);
    let d = written(&mut store, tuple(1), &[left_out]);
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

/// `let mut x = (&a,); let r = if c { &mut x } else { &mut (e,) };`, where
/// `e` is a `&mut b` that reaches the tuple through `steps` classes. The part
/// `h` of the tuple is above `e`, and what `x` holds is put below it once
/// `x` and the tuple are one type. `h` waits for that: it is the `&` above
/// both however early `e` is known, and so is a class above `h`.
#[test]
fn a_part_is_decided_from_all_that_is_below_it_whenever_each_comes_to_be_there() {
    for steps in 0..5 {
        let (mut store, mut context) = (Store::default(), Context::default());
        let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
        let p = ty(&mut store, REF, &[a]);
        let of_p = ty(&mut store, tuple(1), &[p]);
        let x = above(&mut store, &[of_p]);
        let mut_b = ty(&mut store, REF_MUT, &[b]);
        let e = through(&mut store, mut_b, steps);
        let h = above(&mut store, &[e]);
        let d = written(&mut store, tuple(1), &[h]);
        make_one(&mut store, x, d);
        let w = above(&mut store, &[h]);

        solve(&mut store, &mut context);

        assert_eq!(parts(&store, x), [store.find(h)], "steps: {steps}");
        assert_eq!(value(&store, h), Some(REF), "steps: {steps}");
        assert_eq!(value(&store, w), Some(REF), "steps: {steps}");
    }
}

/// `x` above `(&a,)` is made one with a `(&mut b,)`, and `w` is above that
/// `&mut b` and above a `&mut c` that reaches it through `steps` classes.
/// The `&mut b` is below the part of the tuple and is no part of it: it is
/// a `&mut` whenever `w` is asked about.
#[test]
fn a_class_above_what_is_at_a_place_of_a_type_reads_it_whatever_is_put_below_the_part() {
    for steps in 0..6 {
        let (mut store, mut context) = (Store::default(), Context::default());
        let [a, b, c] = [(); 3].map(|()| ty(&mut store, U8, &[]));
        let p = ty(&mut store, REF, &[a]);
        let z = ty(&mut store, REF_MUT, &[b]);
        let of_p = ty(&mut store, tuple(1), &[p]);
        let x = above(&mut store, &[of_p]);
        let d = ty(&mut store, tuple(1), &[z]);
        make_one(&mut store, x, d);
        let mut_c = ty(&mut store, REF_MUT, &[c]);
        let late = through(&mut store, mut_c, steps);
        let w = above(&mut store, &[z, late]);

        solve(&mut store, &mut context);

        assert_eq!(value(&store, z), Some(REF_MUT), "steps: {steps}");
        assert_eq!(value(&store, w), Some(REF_MUT), "steps: {steps}");
    }
}

/// `let mut x: u8; let mut y: i32; let r = if c { &mut x } else { &mut y };
/// let w = x; let v = if d { x } else { "s" };`, with the `&mut y` reaching
/// `r` through `steps` classes. `x` and `y` have their types and are not
/// changed, and neither are the two `&mut`: `r` is what is to refer to both
/// as one type, and fails. `w` is a `u8`, `v` fails for itself, and the
/// `&mut x` is handed to an `f(&mut u8)` as it is, however late `r` is
/// decided.
#[test]
fn types_that_are_not_one_type_fail_the_class_that_is_to_refer_to_both_and_stay_what_they_are() {
    for steps in 0..4 {
        let (mut store, mut context) = (Store::default(), Context::default());
        let x = ty(&mut store, U8, &[]);
        let y = ty(&mut store, I32, &[]);
        let to_x = ty(&mut store, REF_MUT, &[x]);
        let to_y = ty(&mut store, REF_MUT, &[y]);
        let late = through(&mut store, to_y, steps);
        let r = above(&mut store, &[to_x, late]);
        let w = above(&mut store, &[x]);
        let s = ty(&mut store, STR, &[]);
        let v = above(&mut store, &[x, s]);
        // `f(&mut x);`, for `f(&mut u8)`.
        let target = written(&mut store, U8, &[]);
        let param = written(&mut store, REF_MUT, &[target]);
        let handed = store.holding(param);
        flow(&mut store, to_x, handed);

        solve(&mut store, &mut context);

        assert_eq!(
            error(&store, &context, r),
            Some(TypeError::NotOneType),
            "steps: {steps}",
        );
        assert_eq!(value(&store, handed), Some(REF_MUT), "steps: {steps}");
        assert_eq!(value(&store, x), Some(U8), "steps: {steps}");
        assert_eq!(value(&store, y), Some(I32), "steps: {steps}");
        assert_eq!(value(&store, to_x), Some(REF_MUT), "steps: {steps}");
        assert_eq!(value(&store, w), Some(U8), "steps: {steps}");
        assert_eq!(
            error(&store, &context, v),
            Some(TypeError::DifferentConstructors),
            "steps: {steps}",
        );
    }
}

/// `let a = { target: 0u8 }; let b = { target: 0u16 }; let x = if c {
/// f8(a); a } else { f16(b); b };`, for `f8({ target: u8 })` and `f16({
/// target: u16 })`: each record is handed to its function as it is, and is
/// what it was. `x` is a record, and what it has at `target` is above a
/// `u8` and a `u16`: the failure is there and nowhere else.
#[test]
fn what_fails_is_the_part_above_two_types_and_not_the_types_that_were_handed_on() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let interner = Interner::new();
    let record = Decided::Indexed(Indexed::Object(
        context.name_set([interner.intern("target")]),
    ));
    let [(a, handed_a), (b, handed_b)] = [U8, U16].map(|scalar| {
        let zero = ty(&mut store, scalar, &[]);
        let value = ty(&mut store, record, &[zero]);
        let declared = written(&mut store, scalar, &[]);
        let param = written(&mut store, record, &[declared]);
        let handed = store.holding(param);
        flow(&mut store, value, handed);
        (value, handed)
    });
    let x = above(&mut store, &[a, b]);

    solve(&mut store, &mut context);

    for (class, scalar) in [(a, U8), (b, U16), (handed_a, U8), (handed_b, U16)] {
        assert_eq!(value(&store, class), Some(record));
        let [at_target] = parts(&store, class)[..] else {
            panic!("the record has one field");
        };
        assert_eq!(value(&store, at_target), Some(scalar));
    }
    assert_eq!(value(&store, x), Some(record));
    let [at_target] = parts(&store, x)[..] else {
        panic!("the record has one field");
    };
    assert_eq!(
        error(&store, &context, at_target),
        Some(TypeError::DifferentConstructors),
    );
}

/// `x` above `(&a,)` is made one with a `(&mut b,)`, `steps` classes late,
/// and `w` is above that tuple: what `w` holds is above what the class of
/// the two holds, a `&`, however late they are made one.
#[test]
fn a_class_above_a_written_class_is_above_what_that_class_is_made_one_with() {
    for steps in 0..4 {
        let (mut store, mut context) = (Store::default(), Context::default());
        let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
        let p = ty(&mut store, REF, &[a]);
        let of_p = ty(&mut store, tuple(1), &[p]);
        let x = above(&mut store, &[of_p]);
        let z = ty(&mut store, REF_MUT, &[b]);
        let d = ty(&mut store, tuple(1), &[z]);
        let to_x = ty(&mut store, REF_MUT, &[x]);
        let to_d = ty(&mut store, REF_MUT, &[d]);
        let late = through(&mut store, to_d, steps);
        above(&mut store, &[to_x, late]);
        let w = above(&mut store, &[d]);

        solve(&mut store, &mut context);

        assert_eq!(store.find(x), store.find(d), "steps: {steps}");
        let [part] = parts(&store, w)[..] else {
            panic!("the tuple has one part");
        };
        assert_eq!(value(&store, part), Some(REF), "steps: {steps}");
        assert_eq!(value(&store, z), Some(REF_MUT), "steps: {steps}");
    }
}

/// `let x: &u8 = &mut a; let y: &mut u8 = &b;`: the type that is written out
/// has its type and is given no bound. `x` holds that type and has the value
/// below it: it is that type when the value is below it, and fails when it
/// is not. The type that was written is what it was either way.
#[test]
fn a_class_that_holds_a_written_type_is_that_type_when_what_is_below_it_is_below_that_type() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [mut_below_shared, shared_below_mut] =
        [(REF_MUT, REF), (REF, REF_MUT)].map(|(below, declared)| {
            let a = ty(&mut store, U8, &[]);
            let ref_a = ty(&mut store, below, &[a]);
            let target = ty(&mut store, U8, &[]);
            let declared = written(&mut store, declared, &[target]);
            let x = store.holding(declared);
            flow(&mut store, ref_a, x);
            (x, declared)
        });

    solve(&mut store, &mut context);

    assert_eq!(value(&store, mut_below_shared.0), Some(REF));
    assert_eq!(value(&store, mut_below_shared.1), Some(REF));
    assert_eq!(
        error(&store, &context, shared_below_mut.0),
        Some(TypeError::NotBelowKnown),
    );
    assert_eq!(value(&store, shared_below_mut.1), Some(REF_MUT));
}

/// `let x: X = v;`, for `X = &Y`, `Y = &mut Z` and `Z = u8`, and for `v` a
/// `&&mut b` and a `&&b`. `X`, `Y` and `Z` have their types and nothing is
/// put below them. `x` holds `X` and has `v` below it; what `v` refers to
/// meets `Y` in a class of its own, which holds `Y`. A `&` there is not
/// below `Y`: that class fails, `x` is a `&` to it, and `Y` is what it was.
#[test]
fn what_is_below_a_class_that_holds_a_written_type_meets_each_part_in_a_class_of_its_own() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [fits, does_not] = [REF_MUT, REF].map(|inner| {
        let z = written(&mut store, U8, &[]);
        let y = written(&mut store, REF_MUT, &[z]);
        let declared = written(&mut store, REF, &[y]);
        let b = ty(&mut store, U8, &[]);
        let to_b = ty(&mut store, inner, &[b]);
        let v = ty(&mut store, REF, &[to_b]);
        let x = store.holding(declared);
        flow(&mut store, v, x);
        (x, declared, y)
    });

    solve(&mut store, &mut context);

    for (x, declared, y) in [fits, does_not] {
        assert_eq!(value(&store, x), Some(REF));
        assert_eq!(value(&store, declared), Some(REF));
        assert_eq!(parts(&store, declared), [store.find(y)]);
        assert_eq!(value(&store, y), Some(REF_MUT));
    }
    let [met] = parts(&store, fits.0)[..] else {
        panic!("a reference has one part");
    };
    assert_ne!(met, store.find(fits.2));
    assert_eq!(known(&store, met), known(&store, fits.2));
    let [met] = parts(&store, does_not.0)[..] else {
        panic!("a reference has one part");
    };
    assert_eq!(error(&store, &context, met), Some(TypeError::NotBelowKnown),);
}

/// `let mut x = &mut a; let mut y = &b; let r = if c { &mut x } else { &mut
/// y };`, with the `&mut y` reaching `r` through `steps` classes: `x` and `y`
/// are what the two `&mut` refer to, so they wait for `r`, which makes them
/// one class. That class is above a `&mut` and a `&` however late it is made.
#[test]
fn classes_made_one_are_decided_from_what_is_below_either_whenever_they_are_made_one() {
    for steps in 0..4 {
        let (mut store, mut context) = (Store::default(), Context::default());
        let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
        let mut_a = ty(&mut store, REF_MUT, &[a]);
        let ref_b = ty(&mut store, REF, &[b]);
        let x = above(&mut store, &[mut_a]);
        let y = above(&mut store, &[ref_b]);
        let to_x = ty(&mut store, REF_MUT, &[x]);
        let to_y = ty(&mut store, REF_MUT, &[y]);
        let late = through(&mut store, to_y, steps);
        above(&mut store, &[to_x, late]);

        solve(&mut store, &mut context);

        assert_eq!(store.find(x), store.find(y), "steps: {steps}");
        assert_eq!(value(&store, x), Some(REF), "steps: {steps}");
    }
}

/// `let t = if c { (p,) } else { (q,) };`, where `p` is a `&mut x`, `q` is a
/// `&mut y` that is known `steps` classes later, `x` is above a `&mut a` and
/// `y` above a `&b`. The part of `t` is above `p` and `q`, and what a `&mut`
/// refers to is one type with what a `&mut` below it refers to: so `x` and
/// `y` wait for that part, and are one class above a `&mut` and a `&`.
#[test]
fn what_the_parts_of_a_type_refer_to_waits_for_the_part_that_is_above_them() {
    for steps in 0..5 {
        let (mut store, mut context) = (Store::default(), Context::default());
        let [a, b] = [(); 2].map(|()| ty(&mut store, U8, &[]));
        let mut_a = ty(&mut store, REF_MUT, &[a]);
        let ref_b = ty(&mut store, REF, &[b]);
        let x = above(&mut store, &[mut_a]);
        let y = above(&mut store, &[ref_b]);
        let to_x = ty(&mut store, REF_MUT, &[x]);
        let to_y = ty(&mut store, REF_MUT, &[y]);
        let p = above(&mut store, &[to_x]);
        let late = through(&mut store, to_y, steps);
        let q = above(&mut store, &[late]);
        let of_p = ty(&mut store, tuple(1), &[p]);
        let of_q = ty(&mut store, tuple(1), &[q]);
        let t = above(&mut store, &[of_p, of_q]);

        solve(&mut store, &mut context);

        let [element] = parts(&store, t)[..] else {
            panic!("the tuple has one part");
        };
        assert_eq!(value(&store, element), Some(REF_MUT), "steps: {steps}");
        assert_eq!(store.find(x), store.find(y), "steps: {steps}");
        assert_eq!(value(&store, x), Some(REF), "steps: {steps}");
    }
}

/// `x` is above `(&mut a,)` and above `(l,)`, where `l` is a `&mut c` that is
/// known `steps` classes later, and `x` is made one with a `(&mut b,)`, for
/// `b: u8`. The part of `x` is above the three `&mut` and makes what they
/// refer to one type: `a` and `c`, which are still to be decided, wait for
/// it and are the `u8` that `b` is.
#[test]
fn what_the_parts_at_a_place_refer_to_waits_for_the_part_above_them() {
    for steps in 0..6 {
        let (mut store, mut context) = (Store::default(), Context::default());
        let [a, c] = [(); 2].map(|()| store.set(Domain::Any));
        let b = ty(&mut store, U8, &[]);
        let p = ty(&mut store, REF_MUT, &[a]);
        let mut_c = ty(&mut store, REF_MUT, &[c]);
        let late = through(&mut store, mut_c, steps);
        let l = above(&mut store, &[late]);
        let of_p = ty(&mut store, tuple(1), &[p]);
        let of_l = ty(&mut store, tuple(1), &[l]);
        let x = above(&mut store, &[of_p, of_l]);
        let z = ty(&mut store, REF_MUT, &[b]);
        let d = ty(&mut store, tuple(1), &[z]);
        make_one(&mut store, x, d);

        solve(&mut store, &mut context);

        assert_eq!(value(&store, z), Some(REF_MUT), "steps: {steps}");
        assert_eq!(store.find(a), store.find(c), "steps: {steps}");
        assert_eq!(value(&store, a), Some(U8), "steps: {steps}");
        assert_eq!(value(&store, b), Some(U8), "steps: {steps}");
        assert_ne!(store.find(a), store.find(b), "steps: {steps}");
    }
}

/// `x` above `(&mut a,)` made one with a `(&mut b,)`, for `b: u8`: the part
/// of `x` is above both `&mut`, which stay what they were, and what a `&mut`
/// refers to is one type with what a `&mut` below it refers to. `a` is that
/// type, and `b`, which has its type, is not changed.
#[test]
fn what_a_mutable_reference_refers_to_is_the_type_that_one_below_it_refers_to() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let a = store.set(Domain::Any);
    let b = ty(&mut store, U8, &[]);
    let p = ty(&mut store, REF_MUT, &[a]);
    let z = ty(&mut store, REF_MUT, &[b]);
    let of_p = ty(&mut store, tuple(1), &[p]);
    let x = above(&mut store, &[of_p]);
    let d = ty(&mut store, tuple(1), &[z]);
    make_one(&mut store, x, d);

    solve(&mut store, &mut context);

    assert_eq!(value(&store, z), Some(REF_MUT));
    assert_eq!(value(&store, p), Some(REF_MUT));
    assert_ne!(store.find(p), store.find(z));
    assert_eq!(known(&store, a), known(&store, b));
    assert_ne!(store.find(a), store.find(b));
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

/// Two classes still to be decided when nothing more can be inferred: each
/// is what a `&mut` refers to, below a class that is above it too, and so
/// waits for a class that waits for it. One has a class below it and the
/// other has been made one with a written type: each has something to be
/// decided from, so neither is taken to be the type of the class it is
/// below.
#[test]
fn a_class_that_something_decides_is_not_made_one_with_the_class_it_is_below() {
    let (mut store, mut context) = (Store::default(), Context::default());
    let [zero, written] = [(); 2].map(|()| ty(&mut store, U8, &[]));
    let [above_a_class, one_with_a_type] = [vec![zero], Vec::new()].map(|below| {
        let held_up = above(&mut store, &below);
        let to_it = ty(&mut store, REF_MUT, &[held_up]);
        above(&mut store, &[to_it, held_up]);
        held_up
    });
    make_one(&mut store, one_with_a_type, written);
    let [r, s] = [above_a_class, one_with_a_type].map(|below| above(&mut store, &[below]));

    solve(&mut store, &mut context);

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

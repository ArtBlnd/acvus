//! Programs, as graphs, and what solving them decides.

mod toy;

use acvus_typeck::solver::{Store, solve};
use toy::{
    Open, Ty, add_candidates, call, flow, is_set, literal, part, pass, ref_slice, ty, value,
};

/// `let r = if c { &mut x } else { &y };`
#[test]
fn two_references_join_at_the_shared_one_and_their_targets_are_one_type() {
    let mut store = Store::default();
    let x = ty(&mut store, Ty::U8, &[]);
    let y = ty(&mut store, Ty::U8, &[]);
    let mut_x = ty(&mut store, Ty::RefMut, &[x]);
    let ref_y = ty(&mut store, Ty::Ref, &[y]);
    let r = store.set(Open);
    flow(&mut store, mut_x, r);
    flow(&mut store, ref_y, r);

    solve(&mut store, &mut ());

    assert_eq!(value(&store, r), Some(Ty::Ref));
    assert_eq!(value(&store, part(&store, r)), Some(Ty::U8));
    assert_eq!(store.find(x), store.find(y));
    assert_eq!(
        value(&store, mut_x),
        Some(Ty::RefMut),
        "the lower bound keeps its own type"
    );
}

/// The same, with `x: u8` and `y: i32`.
#[test]
fn two_references_to_different_types_fail_at_the_target() {
    let mut store = Store::default();
    let x = ty(&mut store, Ty::U8, &[]);
    let y = ty(&mut store, Ty::I32, &[]);
    let mut_x = ty(&mut store, Ty::RefMut, &[x]);
    let ref_y = ty(&mut store, Ty::Ref, &[y]);
    let r = store.set(Open);
    flow(&mut store, mut_x, r);
    flow(&mut store, ref_y, r);

    solve(&mut store, &mut ());

    assert_eq!(value(&store, x), Some(Ty::Fail));
}

/// `take(1)`, for `take(u8)`.
#[test]
fn a_literal_is_the_integer_type_it_is_handed_to() {
    let mut store = Store::default();
    let one = literal(&mut store);
    let param = ty(&mut store, Ty::U8, &[]);
    let site = pass(&mut store, one, param);

    solve(&mut store, &mut ());

    assert_eq!(value(&store, one), Some(Ty::U8));
    assert_eq!(value(&store, site), Some(Ty::U8));
}

/// `let x = 1;`
#[test]
fn a_literal_handed_to_nothing_is_the_default() {
    let mut store = Store::default();
    let one = literal(&mut store);

    solve(&mut store, &mut ());

    assert_eq!(value(&store, one), Some(Ty::I32));
}

/// `let d = panic!(); let c = if x { 0u8 } else { d }; take(d);`, for
/// `take(u8)`.
#[test]
fn the_bottom_type_joins_with_any_type_and_fits_any_parameter() {
    let mut store = Store::default();
    let never = ty(&mut store, Ty::Never, &[]);
    let d = store.set(Open);
    flow(&mut store, never, d);
    let zero = ty(&mut store, Ty::U8, &[]);
    let c = store.set(Open);
    flow(&mut store, zero, c);
    flow(&mut store, d, c);
    let param = ty(&mut store, Ty::U8, &[]);
    let site = pass(&mut store, d, param);

    solve(&mut store, &mut ());

    assert_eq!(value(&store, d), Some(Ty::Never), "`c` gives `d` nothing");
    assert_eq!(value(&store, c), Some(Ty::U8));
    assert_eq!(value(&store, site), Some(Ty::Never));
}

/// `let a; g(&a); h(&a);`, for `g(&[u8])` and `h(&Vec<u8>)`, with the two
/// calls added to the graph in either order.
#[test]
fn an_unknown_type_handed_to_two_parameters_fails_in_either_order() {
    for g_first in [true, false] {
        let mut store = Store::default();
        let a = store.set(Open);
        let call = |store: &mut Store<Open>, to_g: bool| {
            let arg = ty(store, Ty::Ref, &[a]);
            let u8_ = ty(store, Ty::U8, &[]);
            let param = if to_g {
                ref_slice(store, u8_)
            } else {
                let vec = ty(store, Ty::Vec, &[u8_]);
                ty(store, Ty::Ref, &[vec])
            };
            pass(store, arg, param);
        };
        call(&mut store, g_first);
        call(&mut store, !g_first);

        solve(&mut store, &mut ());

        assert_eq!(value(&store, a), Some(Ty::Fail), "g first: {g_first}");
    }
}

/// `let a; g(&a);`, for `g(&[u8])`: with nothing else to say what `a` is,
/// it is what the parameter has in its place.
#[test]
fn an_unknown_type_handed_to_one_parameter_is_what_the_parameter_has() {
    let mut store = Store::default();
    let a = store.set(Open);
    let arg = ty(&mut store, Ty::Ref, &[a]);
    let u8_ = ty(&mut store, Ty::U8, &[]);
    let param = ref_slice(&mut store, u8_);
    pass(&mut store, arg, param);

    solve(&mut store, &mut ());

    assert_eq!(value(&store, a), Some(Ty::Slice));
}

/// `let x1 = 0u8; let x2 = x1; ... let xn = x(n-1);`: each class is asked
/// when the graph is new, and once more when the class below it is decided.
#[test]
fn a_chain_is_solved_by_asking_each_class_twice() {
    let n = 500;
    let mut store = Store::default();
    let mut below = ty(&mut store, Ty::U8, &[]);
    let mut last = below;
    for _ in 0..n {
        last = store.set(Open);
        flow(&mut store, below, last);
        below = last;
    }

    solve(&mut store, &mut ());

    assert_eq!(value(&store, last), Some(Ty::U8));
    assert!(store.asked() <= 2 * n, "asked {} times", store.asked());
}

/// `let x1 = 1; ... let xn = 1;`: classes that have nothing to do with each
/// other are asked once to infer and once to choose.
#[test]
fn classes_that_read_nothing_of_each_other_are_each_asked_twice() {
    let n = 500;
    let mut store = Store::default();
    let literals: Vec<_> = (0..n).map(|_| literal(&mut store)).collect();

    solve(&mut store, &mut ());

    assert!(
        literals
            .iter()
            .all(|class| value(&store, *class) == Some(Ty::I32))
    );
    assert_eq!(store.asked(), 2 * n);
}

/// A solved graph that is given one more literal asks about that literal and
/// about nothing that was solved before.
#[test]
fn solving_again_after_adding_to_a_graph_asks_only_about_what_was_added() {
    let mut store = Store::default();
    let mut below = ty(&mut store, Ty::U8, &[]);
    for _ in 0..100 {
        let next = store.set(Open);
        flow(&mut store, below, next);
        below = next;
    }
    solve(&mut store, &mut ());
    let before = store.asked();

    let one = literal(&mut store);
    solve(&mut store, &mut ());

    assert_eq!(value(&store, one), Some(Ty::I32));
    assert_eq!(store.asked() - before, 2);
}

/// `let mut a; let mut b; a = b; b = a; a = 0u8;`: each flows into the other,
/// so they are one type.
#[test]
fn classes_that_flow_into_one_another_are_one_type() {
    let mut store = Store::default();
    let zero = ty(&mut store, Ty::U8, &[]);
    let a = store.set(Open);
    let b = store.set(Open);
    flow(&mut store, a, b);
    flow(&mut store, b, a);
    flow(&mut store, zero, a);

    solve(&mut store, &mut ());

    assert_eq!(store.find(a), store.find(b));
    assert_eq!(value(&store, b), Some(Ty::U8));
}

/// Two classes that flow into one another and are never decided, because
/// the call below them is not; beside them a class that is decided. When
/// nothing more can be inferred, the classes still to be decided are gone
/// through, once: the class the two are made is not gone through again,
/// since making one class of classes that are below one another leaves none
/// that are.
#[test]
fn the_class_made_of_classes_below_one_another_is_not_gone_through_again() {
    let mut store = Store::default();
    let x = store.set(Open);
    let y = store.set(Open);
    let add = add_candidates(&mut store);
    let held_up = call(&mut store, add, &[x, y]);
    let a = store.set(Open);
    let b = store.set(Open);
    flow(&mut store, a, b);
    flow(&mut store, b, a);
    flow(&mut store, held_up, a);
    let zero = ty(&mut store, Ty::U8, &[]);
    let decided = store.set(Open);
    flow(&mut store, zero, decided);
    let sets = store
        .classes()
        .filter(|class| is_set(&store, *class))
        .count();

    solve(&mut store, &mut ());

    assert_eq!(store.find(a), store.find(b));
    assert_eq!(value(&store, a), None);
    assert_eq!(value(&store, decided), Some(Ty::U8));
    assert_eq!(store.walked(), sets - 1);
}

/// The chain again: every class of it is decided by inferring, so none is
/// left to go through in search of classes that are below one another. A
/// literal that is added is still to be decided when nothing more can be
/// inferred, and is gone through.
#[test]
fn only_classes_that_inferring_leaves_undecided_are_gone_through() {
    let n = 500;
    let mut store = Store::default();
    let mut below = ty(&mut store, Ty::U8, &[]);
    for _ in 0..n {
        let next = store.set(Open);
        flow(&mut store, below, next);
        below = next;
    }

    solve(&mut store, &mut ());
    assert_eq!(store.walked(), 0);

    literal(&mut store);
    solve(&mut store, &mut ());
    assert_eq!(store.walked(), 1);
}

/// A chain of `n` classes that is never decided, because the call at its
/// bottom is not; and at its top a class that is made one with another in
/// each of `k` rounds. The chain is gone through once, when nothing more can
/// be inferred, however many times the bounds of its top changed before
/// that: the chain, the call's result and the call's two arguments.
#[test]
fn what_is_left_undecided_is_gone_through_once_however_often_its_bounds_changed() {
    let (n, k) = (200, 20);
    let mut store = Store::default();
    let x = store.set(Open);
    let y = store.set(Open);
    let add = add_candidates(&mut store);
    let mut below = call(&mut store, add, &[x, y]);
    for _ in 0..n {
        let next = store.set(Open);
        flow(&mut store, below, next);
        below = next;
    }
    let mut top = below;
    for round in 0..k {
        // The reference to `top` reaches the join through `round` classes,
        // so the join makes `top` and `other` one class that many rounds in.
        let other = store.set(Open);
        let mut to_top = ty(&mut store, Ty::RefMut, &[top]);
        for _ in 0..round {
            let next = store.set(Open);
            flow(&mut store, to_top, next);
            to_top = next;
        }
        let to_other = ty(&mut store, Ty::RefMut, &[other]);
        let join = store.set(Open);
        flow(&mut store, to_top, join);
        flow(&mut store, to_other, join);
        top = other;
    }

    solve(&mut store, &mut ());

    assert_eq!(value(&store, top), None);
    assert_eq!(store.walked(), n + 3);
}

/// `let z = v + 1;`, for `v: Vec<u8>`.
#[test]
fn a_call_no_candidate_can_take_fails_at_its_result() {
    let mut store = Store::default();
    let elem = ty(&mut store, Ty::U8, &[]);
    let v = ty(&mut store, Ty::Vec, &[elem]);
    let one = literal(&mut store);
    let add = add_candidates(&mut store);
    let z = call(&mut store, add, &[v, one]);

    solve(&mut store, &mut ());

    assert_eq!(value(&store, z), Some(Ty::Fail));
}

/// `|x, y| x + y`, with nothing known of `x` and `y`: both candidates can
/// take them and nothing chooses between the two. The result and the
/// arguments stay undecided, with the call still between them: that is what
/// the lambda requires of whoever calls it.
#[test]
fn a_call_nothing_decides_is_left_on_the_graph() {
    let mut store = Store::default();
    let x = store.set(Open);
    let y = store.set(Open);
    let add = add_candidates(&mut store);
    let z = call(&mut store, add, &[x, y]);

    solve(&mut store, &mut ());

    assert_eq!(value(&store, z), None);
    assert_eq!(value(&store, x), None);
    assert_eq!(value(&store, y), None);
}

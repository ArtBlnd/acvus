//! Programs, as graphs, and what solving them decides.

mod toy;

use acvus_typeck::solver::{ClassId, Node, Store, solve};
use toy::{Open, Ty, flow, literal, part, pass, ty, value};

/// `class` is above `lower`, which is told nothing of it: `lower` does not
/// take the type of `class` when nothing else decides it.
fn put_below(store: &mut Store<Open>, lower: ClassId, class: ClassId) {
    let node = Node {
        lower_bound: vec![lower],
        upper_bound: Vec::new(),
    };
    store.node(class, node);
}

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

/// `let x1 = 0u8; let x2 = x1; ... let xn = x(n-1);`: each class is asked
/// when the graph is new, and once more when the class below it is decided.
/// The `u8` is asked about once.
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
    assert!(store.asked() <= 2 * n + 1, "asked {} times", store.asked());
}

/// `let x1 = 1; ... let xn = 1;`: a class is asked no more often for the
/// classes it has nothing to do with. What a literal is before it is an
/// integer type is asked about once; the literal is asked when the graph is
/// new, when that is decided, and when nothing more can be inferred.
#[test]
fn a_class_is_asked_no_more_often_for_the_classes_it_reads_nothing_of() {
    let n = 500;
    let mut store = Store::default();
    let literals: Vec<_> = (0..n).map(|_| literal(&mut store)).collect();

    solve(&mut store, &mut ());

    assert!(
        literals
            .iter()
            .all(|class| value(&store, *class) == Some(Ty::I32))
    );
    assert_eq!(store.asked(), 4 * n);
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
    assert_eq!(store.asked() - before, 4);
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
/// the class below them is a parameter; beside them a class that is decided.
/// When nothing more can be inferred, the classes still to be decided are
/// gone through, once: the class the two are made is not gone through again,
/// since making one class of classes that are below one another leaves none
/// that are.
#[test]
fn the_class_made_of_classes_below_one_another_is_not_gone_through_again() {
    let mut store = Store::default();
    let parameter = store.set(Open);
    let a = store.set(Open);
    let b = store.set(Open);
    flow(&mut store, a, b);
    flow(&mut store, b, a);
    put_below(&mut store, parameter, a);
    let zero = ty(&mut store, Ty::U8, &[]);
    let decided = store.set(Open);
    flow(&mut store, zero, decided);

    solve(&mut store, &mut ());

    assert_eq!(store.find(a), store.find(b));
    assert_eq!(value(&store, a), None);
    assert_eq!(value(&store, decided), Some(Ty::U8));
    assert_eq!(store.walked(), 3, "the parameter and the two classes");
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

/// A chain of `n` classes that is never decided, because the class at its
/// bottom is a parameter; and at its top a class that is made one with
/// another in each of `k` rounds. The chain is gone through once, when
/// nothing more can be inferred, however many times the bounds of its top
/// changed before that: the chain and the parameter.
#[test]
fn what_is_left_undecided_is_gone_through_once_however_often_its_bounds_changed() {
    let (n, k) = (200, 20);
    let mut store = Store::default();
    let parameter = store.set(Open);
    let mut below = store.set(Open);
    put_below(&mut store, parameter, below);
    for _ in 1..n {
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
    assert_eq!(store.walked(), n + 1);
}

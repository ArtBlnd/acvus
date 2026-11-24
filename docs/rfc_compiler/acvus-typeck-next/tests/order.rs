//! The axioms of the order (§3): A1 to A4, and those of a domain (§4).

mod common;

use std::collections::BTreeSet;
use std::fmt::Debug;

use acvus_typeck_next::order::{
    Borrow, Constructor, Domain, Head, Members, Semilattice, Vocabulary,
};
use acvus_typeck_next::sample::{Literal, Sample};

fn semilattice_laws<L>(elements: &[L])
where
    L: Semilattice + Clone + PartialEq + Debug,
{
    for a in elements {
        assert_eq!(a.clone().join(a.clone()), *a, "idempotent");
        for b in elements {
            assert_eq!(
                a.clone().join(b.clone()),
                b.clone().join(a.clone()),
                "commutative"
            );
            for c in elements {
                assert_eq!(
                    a.clone().join(b.clone()).join(c.clone()),
                    a.clone().join(b.clone().join(c.clone())),
                    "associative"
                );
            }
        }
    }
}

fn subsets() -> Vec<Members<u8>> {
    (0u8..8)
        .map(|mask| (0u8..3).filter(|bit| mask >> bit & 1 == 1).collect())
        .collect()
}

/// A1, reference: `&mut` is below `&`.
#[test]
fn a1_borrow_is_a_semilattice_with_mut_below_shared() {
    semilattice_laws(&[Borrow::Mut, Borrow::Shared]);
    assert_eq!(Borrow::Mut.join(Borrow::Shared), Borrow::Shared);
    assert_eq!(Borrow::Mut.join(Borrow::Mut), Borrow::Mut);
}

/// A1, object, function value and `Error`: the join is the union.
#[test]
fn a1_members_are_a_semilattice_under_union() {
    semilattice_laws(&subsets());
    let joined = Members::from_iter([1u8]).join(Members::from_iter([2u8]));
    assert_eq!(joined, Members::from_iter([1u8, 2u8]));
}

/// A1, a constructor without a rest: one point.
#[test]
fn a1_a_constructor_without_a_rest_is_one_point() {
    semilattice_laws(&[()]);
}

/// A1: a join of many does not depend on the order they are folded in.
#[test]
fn a1_a_fold_of_joins_is_the_same_in_every_order() {
    let rests = [
        Members::from_iter([0u8]),
        Members::from_iter([1u8]),
        Members::from_iter([1u8, 2u8]),
        Members::from_iter([]),
    ];
    let folds: BTreeSet<Members<u8>> = common::permutations(rests.len())
        .into_iter()
        .filter_map(|order| {
            order
                .into_iter()
                .map(|index| rests[index].clone())
                .reduce(Semilattice::join)
        })
        .collect();
    assert_eq!(folds, BTreeSet::from([Members::from_iter([0u8, 1, 2])]));
}

/// A3: the constructor is the component of a head that the rest does not
/// change, and `!` has none.
#[test]
fn a3_the_constructor_is_a_projection_of_the_head() {
    let constructor = |head: Head<Sample>| head.constructor();
    assert_eq!(
        constructor(Head::Reference(Borrow::Mut)),
        Some(Constructor::Reference)
    );
    assert_eq!(
        constructor(Head::Reference(Borrow::Shared)),
        Some(Constructor::Reference)
    );
    assert_eq!(
        constructor(Head::Object(Members::from_iter(["x"]))),
        Some(Constructor::Object)
    );
    assert_eq!(
        constructor(Head::Object(Members::from_iter([]))),
        Some(Constructor::Object)
    );
    assert_eq!(
        constructor(Head::Point("u8")),
        Some(Constructor::Point("u8"))
    );
    assert_ne!(
        constructor(Head::Point("u8")),
        constructor(Head::Point("Vec"))
    );
    assert_eq!(
        constructor(Head::Enum("Option", Members::from_iter(["Some"]))),
        Some(Constructor::Enum("Option"))
    );
    assert_eq!(
        constructor(Head::Error(Members::from_iter(["Io"]))),
        Some(Constructor::Error)
    );
    assert_eq!(constructor(Head::Never), None);
}

/// A4: the keys are a function of the head, the rest included.
#[test]
fn a4_keys_are_a_function_of_the_head() {
    let keys = |head: Head<Sample>| Sample::keys(&head);
    assert_eq!(
        keys(Head::Reference(Borrow::Mut)),
        BTreeSet::from(["target"])
    );
    assert_eq!(
        keys(Head::Object(Members::from_iter(["x", "y"]))),
        BTreeSet::from(["x", "y"])
    );
    assert_eq!(
        keys(Head::Enum("Option", Members::from_iter(["None", "Some"]))),
        BTreeSet::from(["None", "Some"])
    );
    assert_eq!(keys(Head::Point("u8")), BTreeSet::new());
    assert_eq!(keys(Head::Never), BTreeSet::new());
}

/// The meet of domains is commutative, associative and idempotent, and a
/// head in the meet is in both.
#[test]
fn domain_meet_is_the_intersection() {
    let domains = [Literal::Integer, Literal::Float, Literal::Empty];
    let heads = [
        Head::Point("u8"),
        Head::Point("f64"),
        Head::Point("str"),
        Head::Never,
    ];
    for a in domains {
        assert_eq!(a.meet(a), a);
        for b in domains {
            assert_eq!(a.meet(b), b.meet(a));
            for head in &heads {
                assert_eq!(
                    a.meet(b).contains(head),
                    a.contains(head) && b.contains(head)
                );
            }
            for c in domains {
                assert_eq!(a.meet(b).meet(c), a.meet(b.meet(c)));
            }
        }
    }
    assert!(Literal::Integer.meet(Literal::Float).is_empty());
    assert!(Literal::Integer.contains(&Literal::Integer.fallback()));
}

//! The normal form over the small type system: its join is a semilattice on
//! every mix of generics, heads and bounds, and a join written in any order
//! is one value.

use super::*;
use crate::graph::Graph;
use crate::type_model::tests::{C, R, Small, pair, record, reference, scalar};

type N = Quotient<Small>;

fn name(id: u32) -> Name {
    Name { id, level: 1 }
}

fn generic(id: u32) -> N {
    N::of_name(name(id))
}

/// What is no type: a byte and a wide, joined.
fn error() -> N {
    N::of_layer(scalar(C::U8)).join(&N::of_layer(scalar(C::U16)))
}

/// How many heads met in `error`, and the generics within no type in it.
fn heads_and_unmet(error: &N) -> (usize, Vec<Name>) {
    let broken = error.broken().expect("the error");
    (broken.heads().len(), broken.unmet())
}

fn function(binders: Vec<(Name, ClassId)>, parameter: ClassId, result: ClassId) -> Forall<Small> {
    Forall {
        binders,
        layer: Layer::new(
            C::Fn(1),
            crate::type_model::tests::I::Unit,
            [
                (crate::type_model::tests::P::Param(0), parameter),
                (crate::type_model::tests::P::Result, result),
            ],
        ),
    }
}

/// Types of every kind the normal form has, and of two kinds at once.
fn samples() -> Vec<N> {
    let mut graph = Graph::default();
    let [x, y, z] = [(); 3].map(|()| graph.add());
    let byte = N::of_layer(scalar(C::U8));
    let wide = N::of_layer(scalar(C::U16));
    let mut samples = vec![
        N::never(),
        error(),
        N::error(Reason::NoDefault {
            by: Vars::default(),
        }),
        generic(0),
        generic(1),
        byte.clone(),
        wide,
        N::of_layer(reference(true, x)),
        N::of_layer(reference(false, y)),
        N::of_layer(Layer {
            places: [(
                crate::type_model::tests::P::Referent,
                [x, y].into_iter().collect(),
            )]
            .into_iter()
            .collect(),
            ..reference(false, x)
        }),
        N::of_layer(record(&[("a", x)])),
        N::of_layer(record(&[("a", y), ("b", z)])),
        N::of_layer(pair(x, y)),
        N::of_functions([function(vec![(name(0), x)], x, y)]),
        N::of_functions([function(Vec::new(), y, z)]),
        N::of_layer(function(Vec::new(), x, z).layer),
        N::of_bound(name(0), Domain::Range(R::Byte)),
        N::of_bound(name(0), Domain::Range(R::Wide)),
        N::of_bound(name(0), Domain::Range(R::Int)),
        N::of_bound(name(1), Domain::Range(R::Byte)),
    ];
    let mixed = generic(0)
        .join(&byte)
        .join(&N::of_bound(name(0), Domain::Range(R::Int)));
    samples.push(mixed);
    samples
}

#[test]
fn the_join_of_the_normal_form_is_a_semilattice() {
    let samples = samples();
    let join = |a: &N, b: &N| a.clone().join(b);
    for a in &samples {
        assert_eq!(join(a, a), *a, "idempotence of {a:?}");
        assert_eq!(join(a, &N::never()), *a, "`!` is the unit of {a:?}");
        assert!(join(a, &error()).is_error(), "the error is above {a:?}");
        for b in &samples {
            assert_eq!(join(a, b), join(b, a), "commutativity of {a:?} and {b:?}");
            for c in &samples {
                assert_eq!(
                    join(&join(a, b), c),
                    join(a, &join(b, c)),
                    "associativity of {a:?}, {b:?}, {c:?}"
                );
            }
        }
    }
}

#[test]
fn a_byte_joined_with_a_generic_and_its_bound_is_one_value_in_any_order() {
    let byte = || N::of_layer(scalar(C::U8));
    let bound = || N::of_bound(name(0), Domain::Range(R::Int));
    let orders = [
        byte().join(&generic(0).join(&bound())),
        generic(0).join(&bound()).join(&byte()),
        bound().join(&byte()).join(&generic(0)),
    ];
    for order in &orders {
        assert_eq!(*order, orders[0]);
    }
    assert!(!orders[0].is_error());
}

#[test]
fn what_two_constructors_are_together_is_the_error() {
    let byte = N::of_layer(scalar(C::U8));
    let wide = N::of_layer(scalar(C::U16));
    // Both heads are in it, as they are.
    assert_eq!(heads_and_unmet(&byte.join(&wide)), (2, Vec::new()));
}

#[test]
fn bounds_of_one_generic_are_met_and_are_the_error_where_no_type_meets_them() {
    let at = |domain| N::of_bound(name(0), domain);
    let met = at(Domain::Range(R::Int)).join(&at(Domain::Range(R::Byte)));
    assert_eq!(met, at(Domain::Range(R::Byte)));
    let none = at(Domain::Range(R::Byte)).join(&at(Domain::Range(R::Wide)));
    assert_eq!(heads_and_unmet(&none), (0, vec![name(0)]));
    // Bounds of two generics are kept apart.
    let other = N::of_bound(name(1), Domain::Range(R::Wide));
    assert!(!at(Domain::Range(R::Byte)).join(&other).is_error());
}

#[test]
fn a_function_of_no_generic_is_a_layer_and_joins_place_by_place() {
    let mut graph = Graph::default();
    let [x, y, z] = [(); 3].map(|()| graph.add());
    let written = N::of_layer(function(Vec::new(), x, y).layer);
    assert_eq!(written, N::of_functions([function(Vec::new(), x, y)]));
    // Two functions of no generic are one layer, joined place by place.
    let other = N::of_layer(function(Vec::new(), y, z).layer);
    let both = Layer {
        places: [
            (
                crate::type_model::tests::P::Param(0),
                [x, y].into_iter().collect(),
            ),
            (
                crate::type_model::tests::P::Result,
                [y, z].into_iter().collect(),
            ),
        ]
        .into_iter()
        .collect(),
        ..function(Vec::new(), x, y).layer
    };
    assert_eq!(written.clone().join(&other), N::of_layer(both.clone()));
    // A function of generics is kept beside that layer, in any order.
    let lambda = function(vec![(name(0), z)], z, z);
    let generic = N::of_functions([lambda.clone()]);
    let joined = written.clone().join(&generic).join(&other);
    assert_eq!(joined, other.clone().join(&generic).join(&written));
    let Some((Some(layer), each)) = joined.as_functions() else {
        panic!("functions of generics beside a layer: {joined:?}");
    };
    assert_eq!(*layer, both);
    assert!(each.iter().eq([&lambda]), "the function of generics, once");
    // A function and what is not one, or functions of two arities, are the
    // error.
    let of_two = |joined: N| heads_and_unmet(&joined).0 == 2;
    assert!(of_two(written.clone().join(&N::of_layer(scalar(C::U8)))));
    assert!(of_two(generic.join(&N::of_layer(scalar(C::U8)))));
    let two = Layer::new(
        C::Fn(2),
        crate::type_model::tests::I::Unit,
        [
            (crate::type_model::tests::P::Param(0), x),
            (crate::type_model::tests::P::Param(1), y),
            (crate::type_model::tests::P::Result, z),
        ],
    );
    assert!(of_two(written.join(&N::of_layer(two))));
}

/// `u8`, `u16` with `T0` within the bytes, and `T0` within the wides: two
/// constructors and a generic within no type. Whichever two are joined
/// first, what is no type is the same, with both in it.
#[test]
fn what_is_no_type_is_one_value_in_any_order_with_everything_that_met() {
    let a = || N::of_layer(scalar(C::U8));
    let b = || N::of_layer(scalar(C::U16)).join(&N::of_bound(name(0), Domain::Range(R::Byte)));
    let c = || N::of_bound(name(0), Domain::Range(R::Wide));
    let orders = [
        a().join(&b()).join(&c()),
        a().join(&b().join(&c())),
        c().join(&a()).join(&b()),
        b().join(&c()).join(&a()),
    ];
    for order in &orders {
        assert_eq!(*order, orders[0]);
    }
    assert_eq!(heads_and_unmet(&orders[0]), (2, vec![name(0)]));
}

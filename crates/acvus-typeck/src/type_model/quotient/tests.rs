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
        N::Error,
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
        N::of_bound(name(0), Domain::Within(scalar(C::U8))),
        N::of_bound(name(0), Domain::Within(scalar(C::U16))),
        N::of_bound(name(0), Domain::Range(R::Int)),
        N::of_bound(name(1), Domain::Range(R::Byte)),
    ];
    let mixed = samples[2].clone().join(&byte).join(&samples[17]);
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
        assert_eq!(join(a, &N::Error), N::Error, "the error absorbs {a:?}");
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
    assert_ne!(orders[0], N::Error);
}

#[test]
fn what_two_constructors_are_together_is_the_error() {
    let byte = N::of_layer(scalar(C::U8));
    let wide = N::of_layer(scalar(C::U16));
    assert_eq!(byte.join(&wide), N::Error);
}

#[test]
fn bounds_of_one_generic_are_met_and_are_the_error_where_no_type_meets_them() {
    let at = |domain| N::of_bound(name(0), domain);
    let met = at(Domain::Range(R::Int)).join(&at(Domain::Within(scalar(C::U8))));
    assert_eq!(met, at(Domain::Within(scalar(C::U8))));
    let none = at(Domain::Within(scalar(C::U8))).join(&at(Domain::Within(scalar(C::U16))));
    assert_eq!(none, N::Error);
    // Bounds of two generics are kept apart.
    let other = N::of_bound(name(1), Domain::Within(scalar(C::U16)));
    assert_ne!(at(Domain::Within(scalar(C::U8))).join(&other), N::Error);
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
    assert_eq!(written.clone().join(&N::of_layer(scalar(C::U8))), N::Error);
    assert_eq!(generic.join(&N::of_layer(scalar(C::U8))), N::Error);
    let two = Layer::new(
        C::Fn(2),
        crate::type_model::tests::I::Unit,
        [
            (crate::type_model::tests::P::Param(0), x),
            (crate::type_model::tests::P::Param(1), y),
            (crate::type_model::tests::P::Result, z),
        ],
    );
    assert_eq!(written.join(&N::of_layer(two)), N::Error);
}

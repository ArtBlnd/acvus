//! The normal form over the small type system: its join is a semilattice on
//! every mix of generics and heads, and a join written in any order is one
//! value.

use super::*;
use crate::graph::Graph;
use crate::type_model::tests::{C, R, Small, pair, record, reference, scalar};

type N = Quotient<Small>;

/// Two generics, each named by a variable of its own.
fn names() -> [Name; 2] {
    let mut graph = Graph::default();
    [(); 2].map(|()| Name {
        part: graph.add(),
        level: 1,
    })
}

fn generic(at: usize) -> N {
    N::of_name(names()[at])
}

/// The generic `at` with no part, of `domain`.
fn alone(at: usize, domain: Domain<Small>) -> N {
    N::of_generic(names()[at], domain)
}

/// What is no type: a byte and a wide, joined.
fn error() -> N {
    N::of_layer(scalar(C::U8)).join(&N::of_layer(scalar(C::U16)))
}

/// How many heads met in `error`.
fn heads(error: &N) -> usize {
    error.broken().expect("the error").heads().len()
}

/// A function from `parameter` to `result`, which binds what `binds` is.
fn function(binds: ClassId, parameter: ClassId, result: ClassId) -> Forall<Small> {
    Forall {
        binds: Vars::one(binds),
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

/// An instance of the function `of`, with `pairs`: a variable of the function
/// and the variable of the instance it is.
fn instance(of: ClassId, pairs: &[(ClassId, ClassId)]) -> N {
    N::of_instance(Instance {
        of: Vars::one(of),
        mapping: pairs.iter().copied().collect(),
    })
}

/// The places of both layers, each place with the variables of both.
fn join_of(a: &Layer<Small>, b: &Layer<Small>) -> Layer<Small> {
    let mut places = a.places.clone();
    for (place, vars) in &b.places {
        places.entry(place.clone()).or_default().extend(vars);
    }
    Layer {
        places,
        ..a.clone()
    }
}

/// Types of every kind the normal form has, and of two kinds at once.
fn samples() -> Vec<N> {
    let mut graph = Graph::default();
    let [x, y, z, g, h] = [(); 5].map(|()| graph.add());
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
        N::of_functions([function(g, x, y)]),
        N::of_functions([function(h, y, z)]),
        N::of_layer(function(g, x, z).layer),
        N::of_binds(names()),
        N::of_binds([names()[0]]),
        instance(g, &[]),
        instance(g, &[(x, y)]),
        instance(g, &[(x, z), (y, z)]),
        instance(h, &[(x, y)]),
        alone(0, Domain::Range(R::Byte)),
        alone(0, Domain::Range(R::Wide)),
        alone(0, Domain::Range(R::Int)),
        alone(1, Domain::Range(R::Byte)),
        alone(1, Domain::Any),
    ];
    samples.push(generic(0).join(&byte));
    samples.push(generic(0).join(&generic(1)));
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
fn a_byte_joined_with_generics_is_one_value_in_any_order() {
    let byte = || N::of_layer(scalar(C::U8));
    let orders = [
        byte().join(&generic(0).join(&generic(1))),
        generic(0).join(&generic(1)).join(&byte()),
        generic(1).join(&byte()).join(&generic(0)),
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
    assert_eq!(heads(&byte.join(&wide)), 2);
}

/// A generic with no part is of the domains said of it, met; two of them,
/// or one and a type, are the error with both in it.
#[test]
fn a_generic_with_no_part_is_of_the_domains_said_of_it_met() {
    let int = || alone(0, Domain::Range(R::Int));
    let byte = || alone(0, Domain::Range(R::Byte));
    assert_eq!(int().join(&byte()), byte());
    assert_eq!(
        byte().join(&alone(0, Domain::Range(R::Wide))),
        alone(0, Domain::Empty)
    );
    assert_eq!(heads(&byte().join(&alone(1, Domain::Range(R::Byte)))), 2);
    assert_eq!(heads(&byte().join(&N::of_layer(scalar(C::U8)))), 2);
}

/// Two functions are one: it binds what both do, and its layer is their
/// layers joined place by place. A layer of their constructor is a function
/// that binds nothing.
#[test]
fn two_functions_join_into_one_that_binds_what_both_do() {
    let mut graph = Graph::default();
    let [x, y, z, g, h] = [(); 5].map(|()| graph.add());
    let written = N::of_layer(function(g, x, y).layer);
    // Two layers of functions are one layer, joined place by place.
    let other = N::of_layer(function(g, y, z).layer);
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
        ..function(g, x, y).layer
    };
    assert_eq!(written.clone().join(&other), N::of_layer(both.clone()));
    // Two functions: what both bind, and the layers joined.
    let joined = N::of_functions([function(g, x, y)]).join(&N::of_functions([function(h, y, z)]));
    let Some(forall) = joined.as_function() else {
        panic!("one function: {joined:?}");
    };
    assert_eq!(forall.binds, [g, h].into_iter().collect());
    assert_eq!(forall.layer, both);
    assert_eq!(
        joined,
        N::of_functions([function(h, y, z), function(g, x, y)])
    );
    // A layer of a function's constructor is a function that binds nothing:
    // joined with a function, it is that function with the layers joined,
    // in any order.
    let lambda = function(g, z, z);
    let generic = N::of_functions([lambda.clone()]);
    let joined = written.clone().join(&generic).join(&other);
    assert_eq!(joined, other.clone().join(&generic).join(&written));
    let Some(forall) = joined.as_function() else {
        panic!("a function: {joined:?}");
    };
    assert_eq!(forall.binds, [g].into_iter().collect());
    assert!(
        forall.layer == join_of(&both, &lambda.layer),
        "the layers, joined"
    );
    // What two functions bind is what either does.
    let [first, second] = names();
    assert_eq!(
        N::of_binds([first]).join(&N::of_binds([second])).binds(),
        [first, second]
    );
    // A function and what is not one, or functions of two arities, are the
    // error.
    let of_two = |joined: N| heads(&joined) == 2;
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

/// Two instances are one: of the functions of both, with the pairs of both.
/// Its parts are the functions and the variables of the instance. An
/// instance and anything else are the error with both in it.
#[test]
fn two_instances_join_into_one_of_both_functions_with_the_pairs_of_both() {
    let mut graph = Graph::default();
    let [x, y, z, g, h] = [(); 5].map(|()| graph.add());
    // Of one function: one instance, where a variable of the function is
    // the variables of both.
    let joined = instance(g, &[(x, y)]).join(&instance(g, &[(x, z)]));
    assert_eq!(joined, instance(g, &[(x, z), (x, y)]));
    assert_eq!(joined.parts(), [g, y, z]);
    // Of two functions: of both.
    let joined = instance(g, &[(x, y)]).join(&instance(h, &[(y, z)]));
    let Some(both) = joined.as_instance() else {
        panic!("one instance: {joined:?}");
    };
    assert_eq!(both.of, [g, h].into_iter().collect());
    assert_eq!(both.mapping, [(y, z), (x, y)].into_iter().collect());
    // With a function, or a layer of a function's constructor: the error.
    let of_two = |joined: N| heads(&joined) == 2;
    assert!(of_two(
        instance(g, &[(x, y)]).join(&N::of_functions([function(g, x, y)]))
    ));
    assert!(of_two(
        instance(g, &[(x, y)]).join(&N::of_layer(function(g, x, y).layer))
    ));
}

/// `u8`, `u16` with `T0`, and `T1`: two constructors and two generics.
/// Whichever two are joined first, what is no type is the same, with both
/// heads in it.
#[test]
fn what_is_no_type_is_one_value_in_any_order_with_everything_that_met() {
    let a = || N::of_layer(scalar(C::U8));
    let b = || N::of_layer(scalar(C::U16)).join(&generic(0));
    let c = || generic(1);
    let orders = [
        a().join(&b()).join(&c()),
        a().join(&b().join(&c())),
        c().join(&a()).join(&b()),
        b().join(&c()).join(&a()),
    ];
    for order in &orders {
        assert_eq!(*order, orders[0]);
    }
    assert_eq!(heads(&orders[0]), 2);
}

//! The normal form over the small type system: its join is a semilattice on
//! every mix of generics and heads, and a join written in any order is one
//! value.

use super::*;
use crate::graph::Graph;
use crate::type_model::tests::{C, P, Small, pair, record, reference, scalar};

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

/// The generic `at` with no part, which nothing says what it is one of.
fn alone(at: usize) -> N {
    N::of_generic(names()[at], N::never())
}

/// What is no type: a byte and a wide, joined.
fn error() -> N {
    N::of_layer(scalar(C::U8)).join(&N::of_layer(scalar(C::U16)))
}

/// How many heads met in `error`.
fn heads(error: &N) -> usize {
    error.broken().expect("the error").heads().len()
}

/// A function from `parameter` to `result`, whose generics are what
/// `generics` is.
fn function(generics: ClassId, parameter: ClassId, result: ClassId) -> Forall<Small> {
    Forall {
        level: 1,
        layer: Layer::new(
            C::Fn(1),
            crate::type_model::tests::I::Unit,
            [
                (crate::type_model::tests::P::Param(0), parameter),
                (crate::type_model::tests::P::Result, result),
            ],
        ),
        generics,
    }
}

/// An instance of a function, a byte, whose mapping is what `mapping` is.
fn instance(mapping: ClassId) -> N {
    N::of_instance(Instance {
        mapping: Vars::one(mapping),
        layer: scalar(C::U8),
    })
}

/// One of `each`, or `default`, which is the one it is where nothing says
/// which.
fn either_or<const COUNT: usize>(each: [N; COUNT], default: N) -> N {
    let each = each.into_iter().map(|one| (one, false));
    N::either_marked(each.chain([(default, true)]))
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
                crate::type_model::Holes::of([x, y].map(|id| (id, reference(false, x).index))),
            )]
            .into_iter()
            .collect(),
            ..reference(false, x)
        }),
        N::of_layer(record(&[("a", x)])),
        N::of_layer(record(&[("a", y), ("b", z)])),
        N::of_layer(pair(x, y)),
        N::of_forall(function(g, x, y)),
        N::of_forall(function(h, y, z)),
        N::of_layer(function(g, x, z).layer),
        instance(x),
        instance(y),
        N::of_generics(names().map(|name| (name, N::never())), []),
        N::of_generics([(names()[0], byte.clone())], [names()[1]]),
        N::of_mapping([(x, y)]),
        N::of_mapping([(x, z), (y, z)]),
        alone(0),
        alone(1),
        either_or([N::of_layer(scalar(C::U8))], N::of_layer(scalar(C::U16))),
        either_or([N::of_layer(scalar(C::U16))], N::of_layer(scalar(C::U8))),
        either_or([N::of_layer(scalar(C::Str))], N::of_layer(scalar(C::U8))),
        N::either([N::of_layer(scalar(C::U8)), N::of_layer(scalar(C::U16))]),
        N::either([N::of_layer(scalar(C::U16)), N::of_layer(scalar(C::Str))]),
        N::either([
            N::of_layer(scalar(C::U8)),
            N::of_layer(scalar(C::U16)),
            N::of_layer(scalar(C::Str)),
        ]),
        N::either([
            N::of_layer(reference(false, x)),
            N::of_layer(record(&[("a", y)])),
        ]),
        N::either([N::of_layer(record(&[("a", x)])), N::of_layer(scalar(C::U8))]),
        N::of_generic(
            names()[0],
            N::either([N::of_layer(scalar(C::U8)), N::of_layer(scalar(C::U16))]),
        ),
        N::of_layer(scalar(C::U8)).then([(x, y)]),
        N::of_layer(scalar(C::U8)).then([(y, z)]),
        N::of_layer(scalar(C::U16)).then([(x, z)]),
        N::either([
            N::of_layer(scalar(C::U8)).then([(x, y)]),
            N::of_layer(scalar(C::U16)).then([(x, z)]),
        ]),
    ];
    samples.push(generic(0).join(&byte));
    samples.push(generic(0).join(&generic(1)));
    samples
}

/// Whether `quotient` is one of several, or a generic that is.
fn is_of_several(quotient: &N) -> bool {
    quotient.is_several()
        || quotient
            .as_generic()
            .is_some_and(|(.., either)| either.is_several())
}

/// The join is a semilattice. Where what is one of several is joined, it is
/// one as to what is a type and what is the error; what met in the error is
/// then by the order joined, the case another type left being by which type
/// met first.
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
                let (left, right) = (join(&join(a, b), c), join(a, &join(b, c)));
                if [a, b, c].into_iter().any(is_of_several) && left.is_error() {
                    assert!(right.is_error(), "associativity of {a:?}, {b:?}, {c:?}");
                } else {
                    assert_eq!(left, right, "associativity of {a:?}, {b:?}, {c:?}");
                }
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

/// What is one of several has the case it is by default. A case both of
/// two have is a default where it is one of either; a default that is left
/// no more is none; and where two defaults are left, no one is.
#[test]
fn a_default_is_of_the_cases_both_leave() {
    let of = |constructor: C| N::of_layer(scalar(constructor));
    let literal = || either_or([of(C::U8)], of(C::U16));
    assert_eq!(literal().default_case(), Some(of(C::U16)));
    assert_eq!(N::either([of(C::U8), of(C::U16)]).default_case(), None);
    // With what has no default: the default, as it is.
    let both = literal().join(&N::either([of(C::U8), of(C::U16), of(C::Str)]));
    assert_eq!(both, literal());
    // With what leaves the other case alone: that case.
    assert_eq!(
        literal().join(&N::either([of(C::U8), of(C::Str)])),
        of(C::U8)
    );
    // With what has the other as its default: two defaults, and no one.
    let two = literal().join(&either_or([of(C::U16)], of(C::U8)));
    assert!(two.is_several());
    assert_eq!(two.default_case(), None);
}

/// What holds where a variable is a case is said with the case: joined, the
/// cases that are both, each with what held of either; a case that is left
/// no more says nothing.
#[test]
fn what_holds_of_a_case_is_with_the_case_that_is_left() {
    let mut graph = Graph::default();
    let [x, y, z] = [(); 3].map(|()| graph.add());
    let of = |constructor: C| N::of_layer(scalar(constructor));
    let cases = || N::either([of(C::U8).then([(x, y)]), of(C::U16).then([(x, z)])]);
    // With the one case: that case, and what holds of it alone.
    let byte = cases().join(&of(C::U8));
    assert_eq!(byte, of(C::U8).then([(x, y)]));
    assert_eq!(byte.consequents(), [(x, y)]);
    assert_eq!(byte.without_consequents(), of(C::U8));
    // With neither: the error.
    assert!(cases().join(&of(C::Str)).is_error());
    // What holds of one head twice is both.
    let both = of(C::U8).then([(x, y)]).join(&of(C::U8).then([(y, z)]));
    assert_eq!(both, of(C::U8).then([(x, y), (y, z)]));
    // What holds is of the parts of what it holds of.
    let parts = cases().parts();
    assert!([x, y, z].iter().all(|part| parts.contains(part)));
}

/// A type that is one case `or` another is joined case by case: the cases
/// that are both, the one where one is left, and the error where none is.
#[test]
fn what_is_one_of_several_is_joined_case_by_case() {
    let mut graph = Graph::default();
    let [x, y, z] = [(); 3].map(|()| graph.add());
    let byte = || N::of_layer(scalar(C::U8));
    let wide = || N::of_layer(scalar(C::U16));
    let text = || N::of_layer(scalar(C::Str));
    let either = || N::either([byte(), wide()]);
    assert!(either().is_several());
    assert_eq!(either(), N::either([wide(), byte()]));
    // With one of them: that one. With neither: the error, with what met.
    assert_eq!(either().join(&byte()), byte());
    assert_eq!(heads(&either().join(&text())), 2);
    // With another that is one of several: the cases both have.
    assert_eq!(either().join(&N::either([wide(), text()])), wide());
    assert_eq!(
        N::either([byte(), wide(), text()]).join(&N::either([wide(), text()])),
        N::either([wide(), text()])
    );
    // A case is a type as any is: its index and places are joined as they
    // are. A reference or a record, with a record of another field: the
    // record of both fields, each field with the index of the record it
    // came with, which is no record made of both fields.
    let joined = N::either([
        N::of_layer(reference(false, x)),
        N::of_layer(record(&[("a", y)])),
    ])
    .join(&N::of_layer(record(&[("b", z)])));
    assert_ne!(joined, N::of_layer(record(&[("a", y), ("b", z)])));
    let came_with = |field: &'static str, id| {
        let index = record(&[(field, id)]).index;
        (P::Field(field), Holes::of([(id, index)]))
    };
    let both = Layer {
        places: [came_with("a", y), came_with("b", z)].into_iter().collect(),
        ..record(&[("a", y), ("b", z)])
    };
    assert_eq!(joined, N::of_layer(both));
    // One case that says all that another does adds no case; `!` says
    // nothing, and what is one of it and anything is `!`.
    assert_eq!(
        N::either([
            N::of_layer(record(&[("a", y)])),
            N::of_layer(record(&[("a", y), ("b", z)])),
        ]),
        N::of_layer(record(&[("a", y)]))
    );
    assert!(N::either([byte(), N::never()]).is_never());
    // Its parts are those of each case.
    let parts = N::either([
        N::of_layer(reference(false, x)),
        N::of_layer(record(&[("a", y)])),
    ])
    .parts();
    assert_eq!(parts.len(), 2);
    assert!(parts.contains(&x) && parts.contains(&y));
}

/// A generic with no part that is one of several, joined with what is said
/// of it again: one of the cases both leave, and the error where none is.
#[test]
fn a_generic_that_is_one_of_several_is_one_of_the_cases_both_leave() {
    let name = names()[0];
    let layer = |constructor: C| N::of_layer(scalar(constructor));
    let of = |either: N| N::of_generic(name, either);
    let either = of(N::either([layer(C::U8), layer(C::U16)]));
    assert_eq!(
        either
            .clone()
            .join(&of(N::either([layer(C::U16), layer(C::Str)]))),
        of(layer(C::U16))
    );
    // With what says nothing of which: as it is.
    assert_eq!(either.clone().join(&alone(0)), either);
    // With what is neither: no case, the error.
    assert!(either.join(&of(layer(C::Str))).is_error());
}

/// Two layers that bind nothing are one, joined place by place. A function
/// of generics is joined with nothing: with a layer it is used as, or with
/// another function, it is kept as it is beside what it met, in any order.
#[test]
fn a_function_of_generics_is_kept_as_it_is_beside_what_it_met() {
    let mut graph = Graph::default();
    let [x, y, z, g, h] = [(); 5].map(|()| graph.add());
    let written = N::of_layer(function(g, x, y).layer);
    // Two layers of functions are one layer, joined place by place.
    let other = N::of_layer(function(g, y, z).layer);
    let both = Layer {
        places: [
            (
                crate::type_model::tests::P::Param(0),
                crate::type_model::Holes::of([x, y].map(|id| (id, function(g, x, y).layer.index))),
            ),
            (
                crate::type_model::tests::P::Result,
                crate::type_model::Holes::of([y, z].map(|id| (id, function(g, x, y).layer.index))),
            ),
        ]
        .into_iter()
        .collect(),
        ..function(g, x, y).layer
    };
    assert_eq!(written.clone().join(&other), N::of_layer(both.clone()));
    // Two functions of generics: each as it is, and nothing they are used
    // as. One joined with itself is itself.
    let (first, second) = (function(g, x, y), function(h, y, z));
    let joined = N::of_forall(first.clone()).join(&N::of_forall(second.clone()));
    assert_eq!(
        joined,
        N::of_forall(second.clone()).join(&N::of_forall(first.clone()))
    );
    let Some((schemes, None)) = joined.as_met() else {
        panic!("two functions that met: {joined:?}");
    };
    assert!(schemes.len() == 2 && schemes.contains(&first) && schemes.contains(&second));
    assert_eq!(
        N::of_forall(first.clone()).join(&N::of_forall(first.clone())),
        N::of_forall(first)
    );
    // A function of generics with the layers it is used as: the function as
    // it is, and the layers joined, in any order.
    let lambda = function(g, z, z);
    let generic = N::of_forall(lambda.clone());
    let joined = written.clone().join(&generic).join(&other);
    assert_eq!(joined, other.clone().join(&generic).join(&written));
    let Some((schemes, Some(used))) = joined.as_met() else {
        panic!("a function and what it is used as: {joined:?}");
    };
    assert!(schemes.len() == 1 && schemes[0] == lambda);
    assert_eq!(*used, both);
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

/// Two instances are one, with the mappings of both: its parts are the
/// variables that are its mappings. An instance is a layer: with a layer of
/// its constructor it is the instance still, and with what is of another it
/// is the error with both in it.
#[test]
fn two_instances_join_into_one_with_the_mappings_of_both() {
    let mut graph = Graph::default();
    let [x, y, g] = [(); 3].map(|()| graph.add());
    let joined = instance(x).join(&instance(y));
    let Some(both) = joined.as_instance() else {
        panic!("one instance: {joined:?}");
    };
    assert_eq!(both.mapping, [x, y].into_iter().collect());
    assert_eq!(joined.parts(), [x, y]);
    // With a layer of its constructor: the instance, as it is.
    assert_eq!(instance(x).join(&N::of_layer(scalar(C::U8))), instance(x));
    // With a function, or a layer, of another constructor: the error.
    let of_two = |joined: N| heads(&joined) == 2;
    assert!(of_two(instance(x).join(&N::of_forall(function(g, x, y)))));
    assert!(of_two(
        instance(x).join(&N::of_layer(function(g, x, y).layer))
    ));
}

/// The generics in two types are those in either, each bound one with what
/// it is one of, and so are the pairs of two mappings: what the parts of a
/// function and of an instance are.
#[test]
fn generics_and_mappings_are_joined_as_sets() {
    let mut graph = Graph::default();
    let [x, y, z] = [(); 3].map(|()| graph.add());
    let [first, second] = names();
    let byte = || N::of_layer(scalar(C::U8));
    let joined = N::of_generics([(first, byte())], []).join(&N::of_generics([], [second]));
    assert_eq!(
        joined.as_generics(),
        Some((vec![(first, byte())], vec![second]))
    );
    let joined = N::of_mapping([(x, y)]).join(&N::of_mapping([(x, z)]));
    assert_eq!(joined.as_mapping(), Some(vec![(x, y), (x, z)]));
    // The variables a mapping has for the generics are its parts.
    assert_eq!(joined.parts(), [y, z]);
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

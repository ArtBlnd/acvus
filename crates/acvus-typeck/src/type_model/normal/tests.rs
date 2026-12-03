//! The normal form over the small type system: its join is a semilattice on
//! every mix of atoms, heads and predicates, and a join written in any order
//! is one value.

use super::atom::{Output, Projection};
use super::*;
use crate::graph::Graph;
use crate::type_model::tests::{C, R, Small, pair, record, reference, scalar};

type N = Normal<Small>;

fn name(id: u32) -> Name {
    Name { id, level: 1 }
}

fn generic(id: u32) -> N {
    N::name(name(id))
}

fn projection(site: u32, output: Output, reads: Vec<(usize, N)>) -> Atom<Small> {
    Atom::Projection(Projection::new(Site(site), output, reads))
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
    let byte = N::layer(scalar(C::U8));
    let wide = N::layer(scalar(C::U16));
    let mut samples = vec![
        N::never(),
        N::Error,
        generic(0),
        generic(1),
        N::atom(projection(0, Output::Result, vec![(0, generic(0))])),
        N::atom(projection(0, Output::At(1), vec![(0, generic(0))])),
        byte.clone(),
        wide,
        N::layer(reference(true, x)),
        N::layer(reference(false, y)),
        N::layer(Layer {
            places: [(
                crate::type_model::tests::P::Referent,
                [x, y].into_iter().collect(),
            )]
            .into_iter()
            .collect(),
            ..reference(false, x)
        }),
        N::layer(record(&[("a", x)])),
        N::layer(record(&[("a", y), ("b", z)])),
        N::layer(pair(x, y)),
        N::functions([function(vec![(name(0), x)], x, y)]),
        N::functions([function(Vec::new(), y, z)]),
        N::layer(function(Vec::new(), y, z).layer),
        N::bound(Atom::Name(name(0)), Domain::Within(scalar(C::U8))),
        N::bound(Atom::Name(name(0)), Domain::Within(scalar(C::U16))),
        N::bound(Atom::Name(name(0)), Domain::Range(R::Int)),
        N::clause(Site(0), 0, Argument::Own),
        N::clause(Site(0), 0, Argument::Type(generic(0))),
        N::clause(Site(0), 1, Argument::Type(byte)),
    ];
    let mixed = samples[2].clone().join(&samples[6]).join(&samples[20]);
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
fn a_byte_joined_with_a_generic_and_a_clause_is_one_value_in_any_order() {
    let byte = || N::layer(scalar(C::U8));
    let clause = || N::clause(Site(3), 0, Argument::Type(generic(0)));
    let orders = [
        byte().join(&generic(0).join(&clause())),
        generic(0).join(&clause()).join(&byte()),
        clause().join(&byte()).join(&generic(0)),
    ];
    for order in &orders {
        assert_eq!(*order, orders[0]);
    }
    assert_ne!(orders[0], N::Error);
}

#[test]
fn what_two_constructors_are_together_is_the_error() {
    let byte = N::layer(scalar(C::U8));
    let wide = N::layer(scalar(C::U16));
    assert_eq!(byte.join(&wide), N::Error);
}

#[test]
fn bounds_of_one_generic_are_met_and_are_the_error_where_no_type_meets_them() {
    let at = |domain| N::bound(Atom::Name(name(0)), domain);
    let met = at(Domain::Range(R::Int)).join(&at(Domain::Within(scalar(C::U8))));
    assert_eq!(met, at(Domain::Within(scalar(C::U8))));
    let none = at(Domain::Within(scalar(C::U8))).join(&at(Domain::Within(scalar(C::U16))));
    assert_eq!(none, N::Error);
    // Bounds of two generics are kept apart.
    let other = N::bound(Atom::Name(name(1)), Domain::Within(scalar(C::U16)));
    assert_ne!(at(Domain::Within(scalar(C::U8))).join(&other), N::Error);
}

#[test]
fn the_arguments_of_one_call_are_gathered_by_position() {
    let first = N::clause(Site(0), 0, Argument::Type(generic(0)));
    let second = N::clause(Site(0), 1, Argument::Type(generic(1)));
    let other_call = N::clause(Site(1), 0, Argument::Type(generic(0)));
    let both = first.clone().join(&second);
    assert_eq!(both.clone().join(&first), both);
    assert_ne!(both, first.join(&other_call));
}

#[test]
fn a_predicate_on_the_own_type_is_given_the_atoms_and_the_head_once_resolved() {
    let placed = N::clause(Site(0), 0, Argument::Own).join(&generic(0));
    let resolved = placed.resolve();
    let own = generic(0);
    let expected = N::clause(Site(0), 0, Argument::Type(own)).join(&generic(0));
    assert_eq!(resolved, expected);
}

#[test]
fn a_layer_of_a_function_is_the_set_of_one_signature_and_joins_as_a_set() {
    let mut graph = Graph::default();
    let [x, y, z] = [(); 3].map(|()| graph.add());
    let written = N::layer(function(Vec::new(), x, y).layer);
    assert_eq!(written, N::functions([function(Vec::new(), x, y)]));
    // Two written functions are the set of both, not one signature joined
    // place by place.
    let other = N::layer(function(Vec::new(), y, z).layer);
    assert_eq!(
        written.clone().join(&other),
        N::functions([function(Vec::new(), x, y), function(Vec::new(), y, z)])
    );
    // A written function and a function of generics join as a set.
    let lambda = N::functions([function(vec![(name(0), z)], z, z)]);
    assert_ne!(written.clone().join(&lambda), N::Error);
    // A function and what is not one are the error.
    assert_eq!(written.join(&N::layer(scalar(C::U8))), N::Error);
}

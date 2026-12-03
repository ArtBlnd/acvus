//! The normal form of what is joined below a variable: so that a join of
//! any types, generics, what where clauses give, and what is required of
//! them, is one value however it was joined, and no join is a case of its
//! own.
//!
//! A type is the error, or three things: its atoms (generics, and what a
//! where clause gives where what it reads does not yet say), its head (`!`,
//! one layer, or a set of functions), and its predicates (a bound of an
//! atom, what each call by name takes). The join of two is the union of the
//! atoms, the join of the heads, and the predicates gathered key by key; it
//! is the error where the heads are of two constructors or a bound is met by
//! no type.
//!
//! Each of the three is a join-semilattice: a union of sets, a separated sum
//! of constructors with the error above them, a map whose values are met or
//! gathered key by key. Their product is one, and the types that are the
//! error are closed upward in it, so that making them one is a homomorphism.
//! So the join is commutative, associative and idempotent, and two joins of
//! the same types in any order are the same value: the normal form is one.
//!
//! What is the variable's own type in a predicate ([`Argument::Own`]) is
//! given where the variable is decided, before its type is joined into any
//! other: within one variable it is one type, and nothing else.

mod atom;
mod head;
mod predicate;
mod set;
#[cfg(test)]
mod tests;

use std::fmt;

pub(in crate::type_model) use atom::{Atom, Site};
pub(in crate::type_model) use head::Head;
pub(in crate::type_model) use predicate::{Argument, Predicates};
pub(in crate::type_model) use set::Set;

use super::*;

/// What is joined below a variable, in its normal form.
pub(in crate::type_model) enum Normal<S>
where
    S: TypeSystem,
{
    /// Above every type: what two constructors are together, or what is
    /// bounded by no type.
    Error,
    Is(Form<S>),
}

/// A type that is not the error.
pub(in crate::type_model) struct Form<S>
where
    S: TypeSystem,
{
    atoms: Set<Atom<S>>,
    head: Head<S>,
    predicates: Predicates<S>,
}

impl<S> Normal<S>
where
    S: TypeSystem,
{
    /// `!`: below every type.
    pub(in crate::type_model) fn never() -> Self {
        Self::of(Set::new(), Head::Bottom, Predicates::none())
    }

    pub(in crate::type_model) fn atom(atom: Atom<S>) -> Self {
        Self::of(Set::one(atom), Head::Bottom, Predicates::none())
    }

    pub(in crate::type_model) fn name(name: Name) -> Self {
        Self::atom(Atom::Name(name))
    }

    /// One layer: of a function's constructor, the set of that one
    /// signature, of no generic.
    pub(in crate::type_model) fn layer(layer: Layer<S>) -> Self {
        if layer.constructor.is_function() {
            return Self::functions([Forall {
                binders: Vec::new(),
                layer,
            }]);
        }
        Self::of(Set::new(), Head::Layer(layer), Predicates::none())
    }

    /// The set of `each`: the error where two are of two constructors.
    pub(in crate::type_model) fn functions<I>(each: I) -> Self
    where
        I: IntoIterator<Item = Forall<S>>,
    {
        let mut made = Self::never();
        for forall in each {
            let one = Self::of(
                Set::new(),
                Head::Functions(Set::one(forall)),
                Predicates::none(),
            );
            made = made.join(&one);
        }
        made
    }

    /// That `atom` is within `domain`.
    pub(in crate::type_model) fn bound(atom: Atom<S>, domain: Domain<S>) -> Self {
        Self::of(Set::new(), Head::Bottom, Predicates::bound(atom, domain))
    }

    /// That the call at `site` takes `argument` at `position`.
    pub(in crate::type_model) fn clause(
        site: Site,
        position: usize,
        argument: Argument<S>,
    ) -> Self {
        Self::of(
            Set::new(),
            Head::Bottom,
            Predicates::clause(site, position, argument),
        )
    }

    /// The type of these three: the error where a bound is met by no type.
    fn of(atoms: Set<Atom<S>>, head: Head<S>, predicates: Predicates<S>) -> Self {
        if predicates.is_empty_bound() {
            return Self::Error;
        }
        Self::Is(Form {
            atoms,
            head,
            predicates,
        })
    }

    /// The least type above both.
    pub(in crate::type_model) fn join(self, other: &Self) -> Self {
        let (Self::Is(a), Self::Is(b)) = (self, other) else {
            return Self::Error;
        };
        let Some(head) = a.head.join(&b.head) else {
            return Self::Error;
        };
        Self::of(
            a.atoms.union(&b.atoms),
            head,
            a.predicates.join(&b.predicates),
        )
    }

    /// The type with the variable's own type given where a predicate speaks
    /// of it: its atoms and its head, without its predicates.
    pub(in crate::type_model) fn resolve(self) -> Self {
        let Self::Is(form) = self else {
            return Self::Error;
        };
        let own = Self::of(form.atoms.clone(), form.head.clone(), Predicates::none());
        Self::of(form.atoms, form.head, form.predicates.resolve(&own))
    }
}

impl<S> Clone for Normal<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Error => Self::Error,
            Self::Is(form) => Self::Is(Form {
                atoms: form.atoms.clone(),
                head: form.head.clone(),
                predicates: form.predicates.clone(),
            }),
        }
    }
}

impl<S> PartialEq for Normal<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Error, Self::Error) => true,
            (Self::Is(a), Self::Is(b)) => {
                a.atoms == b.atoms && a.head == b.head && a.predicates == b.predicates
            }
            _ => false,
        }
    }
}

impl<S> fmt::Debug for Normal<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Error => f.write_str("Error"),
            Self::Is(form) => f
                .debug_struct("Normal")
                .field("atoms", &form.atoms)
                .field("head", &form.head)
                .field("predicates", &form.predicates)
                .finish(),
        }
    }
}

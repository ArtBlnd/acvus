//! The bounds of a normal form: what each generic of it is within, one
//! domain for each, met where two are said.

use std::fmt;

use super::*;

/// What each generic is within (`T ≤ D`), each generic once.
pub struct Bounds<S>
where
    S: TypeSystem,
{
    of: Vec<(Name, Domain<S>)>,
}

impl<S> Bounds<S>
where
    S: TypeSystem,
{
    pub(super) fn none() -> Self {
        Self { of: Vec::new() }
    }

    /// That `name` is within `domain`: nothing, where it is within any
    /// type.
    pub(super) fn one(name: Name, domain: Domain<S>) -> Self {
        if domain == Domain::Any {
            return Self::none();
        }
        Self {
            of: vec![(name, domain)],
        }
    }

    /// What `name` is within, where anything is said.
    pub(super) fn of(&self, name: Name) -> Option<&Domain<S>> {
        self.of
            .iter()
            .find(|(of, _)| *of == name)
            .map(|(_, domain)| domain)
    }

    /// Both, each generic once: the domains of one generic met.
    pub(super) fn join(mut self, other: &Self) -> Self {
        for (name, domain) in &other.of {
            match self.of.iter_mut().find(|(of, _)| of == name) {
                Some((_, met)) => {
                    let taken = std::mem::replace(met, Domain::Any);
                    *met = meet_of(taken, domain);
                }
                None => self.of.push((*name, domain.clone())),
            }
        }
        self
    }

    /// The generics that are within no type.
    pub(super) fn empty(&self) -> Vec<Name> {
        self.of
            .iter()
            .filter(|(_, domain)| *domain == Domain::Empty)
            .map(|(name, _)| *name)
            .collect()
    }

    /// Whether a generic is within no type: the type is the error.
    pub(super) fn is_empty_bound(&self) -> bool {
        self.of.iter().any(|(_, domain)| *domain == Domain::Empty)
    }
}

impl<S> Clone for Bounds<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            of: self.of.clone(),
        }
    }
}

impl<S> PartialEq for Bounds<S>
where
    S: TypeSystem,
{
    /// Equal where each generic of either is in the other within an equal
    /// domain.
    fn eq(&self, other: &Self) -> bool {
        self.of.len() == other.of.len()
            && self.of.iter().all(|(name, domain)| {
                other
                    .of
                    .iter()
                    .any(|(of, within)| of == name && within == domain)
            })
    }
}

impl<S> fmt::Debug for Bounds<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.of.iter().map(|(name, domain)| (name, domain)))
            .finish()
    }
}

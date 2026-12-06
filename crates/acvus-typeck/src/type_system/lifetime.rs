//! Lifetimes: how long what a reference lends is lent, as the loans it may
//! be of.

use std::collections::BTreeSet;

use crate::system::Constructor;

/// The constructor of lifetimes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Lifetime;

/// A loan: what one lend makes, told from every other (a brand). A lowerer
/// numbers the lends of a program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Origin(pub u32);

/// The loans a lifetime may be of. A lifetime of none lends nothing of the
/// program: what a string literal is.
///
/// Two lifetimes that meet are of the loans of either: the join is the
/// loans of both, and the meet those they share, as a record's fields are.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Origins(pub BTreeSet<Origin>);

/// A lifetime has no place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Nowhere {}

impl Constructor for Lifetime {
    type Index = Origins;
    type Place = Nowhere;

    fn join(&self, a: &Origins, b: &Origins) -> Origins {
        Origins(&a.0 | &b.0)
    }

    fn meet(&self, a: &Origins, b: &Origins) -> Origins {
        Origins(&a.0 & &b.0)
    }

    fn is_invariant(&self, _: &Origins, _: &Origins, place: &Nowhere) -> bool {
        match *place {}
    }
}

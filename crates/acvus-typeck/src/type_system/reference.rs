//! References: `&T` and `&mut T`.

use crate::system::{Constructor, Variance};

/// The constructor of references.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Reference;

/// Whether a reference is exclusive: `&mut T`.
///
/// A shared reference is above an exclusive one: where an exclusive and a
/// shared one meet, what both are is shared. So the join is exclusive only
/// where both are, and the meet where either is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Exclusive(pub bool);

/// What a reference is to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Referent;

impl Constructor for Reference {
    type Index = Exclusive;
    type Place = Referent;

    fn join(&self, a: &Exclusive, b: &Exclusive) -> Exclusive {
        Exclusive(a.0 && b.0)
    }

    fn meet(&self, a: &Exclusive, b: &Exclusive) -> Exclusive {
        Exclusive(a.0 || b.0)
    }

    /// What an exclusive reference is to is written through it, so two of
    /// them are to one type; a shared one is read alone.
    fn variance(&self, index: &Exclusive, _: &Referent) -> Variance {
        match index.0 {
            true => Variance::Invariant,
            false => Variance::Covariant,
        }
    }

    /// A reference is a layer of the stack an adjustment takes off or puts
    /// on: a receiver is seen below its references.
    fn stacked(&self, _: &Exclusive) -> Option<Referent> {
        Some(Referent)
    }
}

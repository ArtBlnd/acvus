//! References: `&T` and `&mut T`, each of a lifetime.

use crate::system::Constructor;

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

/// A place of a reference: what it is to, and how long that is lent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Part {
    Referent,
    Lifetime,
}

impl Constructor for Reference {
    type Index = Exclusive;
    type Place = Part;

    fn join(&self, a: &Exclusive, b: &Exclusive) -> Exclusive {
        Exclusive(a.0 && b.0)
    }

    fn meet(&self, a: &Exclusive, b: &Exclusive) -> Exclusive {
        Exclusive(a.0 || b.0)
    }

    /// What an exclusive reference is to is written through it, so it is
    /// held fixed: where either of the two is exclusive, what they are to is
    /// one type. What a shared one is to is read alone, and varies with it.
    /// The lifetime of either varies with it: a reference that is lent
    /// longer goes where one that is lent shorter does.
    fn is_invariant(&self, lower: &Exclusive, upper: &Exclusive, place: &Part) -> bool {
        match place {
            Part::Referent => lower.0 || upper.0,
            Part::Lifetime => false,
        }
    }

    /// A reference is a layer of the stack an adjustment takes off or puts
    /// on: a receiver is seen below its references.
    fn stacked(&self, _: &Exclusive) -> Option<Part> {
        Some(Part::Referent)
    }
}

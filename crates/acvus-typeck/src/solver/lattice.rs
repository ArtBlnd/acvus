//! Join and meet: the semilattice operations of a [`TypeModel`].

use crate::model::{Draw, TypeModel};

/// Join-semilattice operation on [`TypeModel::Quotient`].
///
/// `self` is the accumulated join so far and is consumed; `other` is read.
///
/// # Laws
///
/// Up to the names of freshly drawn variables, for every `a`, `b`, and `c`:
///
/// - `a.join(&b)` equals `b.join(&a)` (commutativity);
/// - `a.join(&b).join(&c)` equals `a.join(&b.join(&c))` (associativity);
/// - `a.join(&a)` equals `a` (idempotence).
pub trait SemiLatticeJoin<M>
where
    M: TypeModel,
{
    /// Returns the least upper bound of `self` and `other`.
    #[must_use]
    fn join<D>(self, other: &Self, draw: &mut D, context: &M::Context) -> Self
    where
        D: Draw<M>;
}

/// Meet-semilattice operation on [`TypeModel::Domain`].
///
/// `self` is the accumulated meet so far and is consumed; `other` is read.
///
/// # Laws
///
/// Up to the names of freshly drawn variables, for every `a`, `b`, and `c`:
///
/// - `a.meet(&b)` equals `b.meet(&a)` (commutativity);
/// - `a.meet(&b).meet(&c)` equals `a.meet(&b.meet(&c))` (associativity);
/// - `a.meet(&a)` equals `a` (idempotence).
pub trait SemiLatticeMeet<M>
where
    M: TypeModel,
{
    /// Returns the greatest lower bound of `self` and `other`.
    #[must_use]
    fn meet<D>(self, other: &Self, draw: &mut D, context: &M::Context) -> Self
    where
        D: Draw<M>;
}

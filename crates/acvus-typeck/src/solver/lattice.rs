//! Join and meet: the semilattice operations of a [`TypeModel`].
//!
//! Neither draws: what is joined or met is a value of the quotients or
//! domains given, and nothing of the graph. What relates the parts of a
//! joined quotient is drawn where the variable it is below is decided
//! ([`TypeModel::connect`]).

use crate::model::TypeModel;

/// Join-semilattice operation on [`TypeModel::Quotient`].
///
/// `self` is the accumulated join so far and is consumed; `other` is read.
///
/// # Laws
///
/// For every `a`, `b`, and `c`:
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
    fn join(self, other: &Self, context: &M::Context) -> Self;
}

/// Meet-semilattice operation on [`TypeModel::Domain`].
///
/// `self` is the accumulated meet so far and is consumed; `other` is read.
///
/// # Laws
///
/// For every `a`, `b`, and `c`:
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
    fn meet(self, other: &Self, context: &M::Context) -> Self;
}

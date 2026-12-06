//! Action (extern-fn §3): what a call's update of a place is. That an
//! assignment keeps the later value is the language's, so it is never
//! declared.

use acvus_utils::QualifiedRef;

use super::Place;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Action {
    /// The declaration is a combine (extern-fn §3): an associative
    /// operation on `S`, value shaped `fn(S, S) -> S` or update shaped
    /// `fn(&mut S, S)`, one meaning `s = f(s, p)`. Its laws are stated here
    /// only; an update names it and reads them here.
    Combine(Combine),
    Update(Update),
    /// A call's update of `place` is the inverse of `other`'s update of the
    /// same place: one after the other leaves the place as it was.
    InverseOf { place: Place, other: QualifiedRef },
    /// The declaration, of type `fn(&T, &T) -> int`, is a total order on
    /// `T`: the sign of its answer compares its two arguments, and equal
    /// values are one value. It yields the combines that keep the least
    /// and the greatest of two `T`s.
    TotalOrder,
}

/// A combine's laws: an identity, a declared `fn() -> S`, where one is
/// stated; commutative or not; and an absorbing element, a declared
/// `fn() -> S` the combine returns whatever the other operand, where one
/// is stated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Combine {
    pub identity: Option<QualifiedRef>,
    pub commutative: bool,
    pub absorbing: Option<QualifiedRef>,
}

/// A call's update of `place` is the action of `combine`, a declaration
/// stating `Action::Combine`, whose laws it reads there.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Update {
    pub place: Place,
    pub combine: QualifiedRef,
}

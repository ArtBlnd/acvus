//! `Option<T>` and `Result<T, E>`: enums of the language whose variants are
//! fixed.

use crate::system::Constructor;

/// An enum whose variants are fixed. Each is a constructor of its own, of
/// one index: it is not one of more variants where it meets another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Closed {
    /// `Some(T)` or `None`.
    Option,
    /// `Ok(T)` or `Err(E)`.
    Result,
}

/// A variant that holds something: its place is what it holds. `None` holds
/// nothing, and is no place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Holding {
    Some,
    Ok,
    Err,
}

impl Constructor for Closed {
    type Index = ();
    type Place = Holding;

    fn join(&self, (): &(), (): &()) {}

    fn meet(&self, (): &(), (): &()) {}

    /// What a variant holds is a hole of the enum: what is there is related
    /// as the bound between the two says.
    fn is_invariant(&self, (): &(), (): &(), _: &Holding) -> bool {
        false
    }
}

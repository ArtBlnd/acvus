//! Functions: `fn(A, B) -> R`.

use crate::system::{Constructor, Variance};

/// The constructor of functions of this many parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Function(pub usize);

/// A place of a function: a parameter, by where it is, or what it gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Signature {
    Parameter(usize),
    Result,
}

impl Constructor for Function {
    type Index = ();
    type Place = Signature;

    fn join(&self, (): &(), (): &()) {}

    fn meet(&self, (): &(), (): &()) {}

    /// Two functions that are one type take and give one type each: what a
    /// function is used as is an instance of it, and no join of two.
    fn variance(&self, (): &(), _: &Signature) -> Variance {
        Variance::Invariant
    }
}

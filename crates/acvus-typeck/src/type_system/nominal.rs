//! Types by name: a struct, an enum, a type from outside, each with the
//! types it is at.

use crate::system::{Constructor, Variance};

/// The constructor of a type that is declared by name: `P` of `struct P<T>`,
/// `Option`, a type from outside as `Vec`. Which declaration it is is a
/// number that whoever draws the program gives each: the type system knows
/// no declaration.
///
/// Its places are the types it is at, `T` of `P<T>`, and nothing of what it
/// is declared with: a field, a method and a variant are functions that are
/// declared of it, chosen by it where a function is several.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Nominal(pub u32);

/// A type a nominal type is at, by where it is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Argument(pub usize);

impl Constructor for Nominal {
    type Index = ();
    type Place = Argument;

    fn join(&self, (): &(), (): &()) {}

    fn meet(&self, (): &(), (): &()) {}

    /// Two of one name are one type where they are at one type each: what a
    /// declaration does with a type it is at is not read.
    fn variance(&self, (): &(), _: &Argument) -> Variance {
        Variance::Invariant
    }
}

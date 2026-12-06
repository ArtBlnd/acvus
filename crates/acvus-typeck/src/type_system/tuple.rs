//! Tuples: `(A, B)`, and `()` of no element.

use crate::system::{Constructor, Variance};

/// The constructor of tuples of this many elements: two of other lengths
/// are two constructors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Tuple(pub usize);

/// An element of a tuple, by where it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Element(pub usize);

impl Constructor for Tuple {
    type Index = ();
    type Place = Element;

    fn join(&self, (): &(), (): &()) {}

    fn meet(&self, (): &(), (): &()) {}

    fn variance(&self, (): &(), _: &Element) -> Variance {
        Variance::Covariant
    }
}

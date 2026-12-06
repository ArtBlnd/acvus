//! Tuples: `(A, B)`, and `()` of no element.

use crate::system::Constructor;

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

    /// An element is a hole of the tuple: what is there is related as the
    /// bound between the tuples says. Tuples of two lengths have no element
    /// in common to relate: they are two constructors.
    fn is_invariant(&self, (): &(), (): &(), _: &Element) -> bool {
        false
    }
}

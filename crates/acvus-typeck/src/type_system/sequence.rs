//! Arrays and slices: `[T; n]` and `[T]`.

use crate::system::Constructor;

/// The constructor of arrays of a length, or of slices. An array of another
/// length is another constructor, and so is a slice: a list written `[a, b]`
/// is an array of two.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Sequence {
    /// `[T; n]`.
    Array(u128),
    /// `[T]`.
    Slice,
}

/// What each element of a sequence is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Item;

impl Constructor for Sequence {
    type Index = ();
    type Place = Item;

    fn join(&self, (): &(), (): &()) {}

    fn meet(&self, (): &(), (): &()) {}

    /// An item is a hole of the sequence: what is there is related as the
    /// bound between the sequences says.
    fn is_invariant(&self, (): &(), (): &(), _: &Item) -> bool {
        false
    }
}

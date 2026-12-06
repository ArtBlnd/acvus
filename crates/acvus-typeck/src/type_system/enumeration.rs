//! Enums with no name: `A(T) | B(U)`, as the language writes them where
//! values of variants meet.

use std::collections::BTreeSet;

use acvus_utils::Astr;

use crate::system::Constructor;

/// The constructor of enums.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Enum;

/// The names of the variants of an enum, ordered by their text: a variant's
/// tag is its place in that order.
///
/// Two enums that meet are an enum of the variants of either: the join is
/// the names of both, and the meet those they share. An enum of more
/// variants is above one of fewer.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Variants(pub BTreeSet<Astr>);

/// A variant of an enum, by its name: its place is what the variant holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Variant(pub Astr);

impl Constructor for Enum {
    type Index = Variants;
    type Place = Variant;

    fn join(&self, a: &Variants, b: &Variants) -> Variants {
        Variants(&a.0 | &b.0)
    }

    fn meet(&self, a: &Variants, b: &Variants) -> Variants {
        Variants(&a.0 & &b.0)
    }

    /// What a variant holds is a hole of the enum: what is there is related
    /// as the bound between the enums says.
    fn is_invariant(&self, _: &Variants, _: &Variants, _: &Variant) -> bool {
        false
    }
}

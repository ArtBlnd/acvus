//! Equivalence classes: what is recorded of one, and what one is decided as.
//!
//! Each field is one row of *Equivalence classes* in
//! `docs/transparency-constraint-type-system.md`, and is here by the definition
//! or the obligation it names. A row that relates the class to another class,
//! its lower bounds that are classes, its upper bounds and its parts, is no
//! field: it is an edge between the two, which whoever holds the classes keeps.
//!
//! What the text gives that is of no class yet is recorded and decided as a
//! class is, in a record and a decision of its own: a projection whose operand
//! is not decided is of the operand or of its target, and which is told by the
//! operand's head (*Adjustments*).

use std::collections::{BTreeMap, BTreeSet};

use super::ItemId;
use super::adjustment::{Adjustments, Subtyping};
use super::domain::Domain;
use super::refusal::Cause;
use super::ty::{PartKey, Shape};

/// What registered something, kept so that a refusal names it (*Constraints*,
/// O22).
pub type Items = BTreeSet<ItemId>;

/// A head: a type's constructor and its members (*Types*). Each part is a class
/// of its own, so a head holds none.
pub type Head = Shape<()>;

/// What is recorded of a class before it is decided. Solving only adds to it
/// (O4).
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct Record {
    /// The constructor and members of each type the text writes into the class
    /// (*Lower bounds*, "what the text writes"), each a lower bound of it.
    pub written: BTreeMap<Head, Items>,
    /// Every domain registered in the class (*Domains*). Its domain is their
    /// intersection (O8).
    pub domains: BTreeMap<Domain, Items>,
    /// The parts and members the projections on the class require its type to
    /// have (*Structural constraints*). The head decided has each (O7).
    pub required: BTreeMap<PartKey, Items>,
    /// Of a projection and not of a class: the key it names, where it is no
    /// Deref. It is of its operand's target where the operand is a reference,
    /// and of its operand otherwise (*Adjustments*, the auto-deref).
    pub projections: BTreeMap<PartKey, Items>,
}

/// What a class is decided as: its head, decided once (O4).
///
/// Classes decided apart and then found to be one have every head they were
/// decided as. A class of one head is decided, and a class of several is
/// refused by them (O22), as is a class of none when solving ends (O21).
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct Decision {
    /// Each head, with what decided it.
    pub heads: BTreeMap<Head, Items>,
    /// Each cause the class is refused by, with what registered the constraints
    /// it fails on (O22).
    pub refused: BTreeMap<Cause, Items>,
    /// The coercions the lower bounds of the class take to reach its head,
    /// each with what registered those lower bounds (O10, O24).
    pub coerced: BTreeMap<Subtyping, Items>,
    /// Of a projection: the adjustments it takes (O24).
    pub adjusted: Adjustments,
}

impl Decision {
    /// The head, where the class has one and no other.
    pub fn head(&self) -> Option<&Head> {
        let mut heads = self.heads.keys();
        let head = heads.next()?;
        heads.next().is_none().then_some(head)
    }
}

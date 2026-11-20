//! Equivalence classes: what is recorded of one, and what one is decided as.
//!
//! Each field is one row of *Equivalence classes* in
//! `docs/transparency-constraint-type-system.md`, and is here by the definition
//! or the obligation it names. A row that relates the class to another class,
//! its lower bounds that are classes, its upper bounds and its parts, is no
//! field: it is an edge between the two, which whoever holds the classes keeps.
//!
//! What the text gives that is of no class is recorded and decided as a class
//! is, in a record and a decision of its own:
//!
//! - whether the values of a class are owned or borrowed, which is told before
//!   the head of the class is, and by less;
//! - a projection or a lend, which is of its operand or of its operand's
//!   target, by whether the operand is borrowed (*Adjustments*, O23);
//! - a type given a class as an upper bound, which the class is to reach once
//!   it is decided (O2, O9);
//! - a use of several candidates, which is decided as one of them (O15), and
//!   what it gives the classes of its common part until then (O14);
//! - a call on a receiver, which is the call of its receiver as written, of
//!   its `&mut` or of its `&` (*Adjustments*).

use std::collections::{BTreeMap, BTreeSet};

use super::{ItemId, Name};
use super::adjustment::{Adjustments, Subtyping};
use super::domain::Domain;
use super::refusal::Cause;
use super::ty::{Mutability, PartKey, Shape, Ty};

/// What registered something, kept so that a refusal names it (*Constraints*,
/// O22).
pub type Items = BTreeSet<ItemId>;

/// A head: a type's constructor and its members (*Types*). Each part is a class
/// of its own, so a head holds none.
pub type Head = Shape<()>;

/// Whether a value is owned or borrowed. It is all a reference means besides
/// whether it is shared: there is no pointer and no address (`ANSWERS.md`,
/// reference).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Held {
    Owned,
    Borrowed,
}

/// A candidate of a use: the signature one declared function writes (O13).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Candidate {
    pub parameters: Vec<Ty>,
    pub result: Ty,
}

/// Where a type is given a class as its upper bound (*Upper bounds*).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Reached {
    /// At a boundary (O2): the class reaches the type by one change.
    Boundary,
    /// At a boundary of a use not yet decided, where the type is the common
    /// part's parameter (O14): the class reaches it as at a boundary, for the
    /// parts below to correspond. What the change is, is recorded where the
    /// class is given the parameter of the candidate the use is decided as.
    Common,
    /// At a part (O9): the two are equal, as no change is made at a part.
    Part,
}

/// What is recorded of a class before it is decided. Solving only adds to it
/// (O4).
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct Record {
    /// The constructor and members of each type the text writes into the class
    /// (*Lower bounds*, "what the text writes"), each a lower bound of it.
    pub written: BTreeMap<Head, Items>,
    /// The head a signature or a context type writes the class with: the class
    /// is external, and has that head whatever enters it (O13).
    pub given: BTreeMap<Head, Items>,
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
    /// Of a lend and not of a class: the mutability it writes, `&` or `&mut`.
    /// Its target is its operand's type with the references above it taken
    /// off (O23).
    pub lends: BTreeMap<Mutability, Items>,
    /// Of what tells whether the values of a class are owned or borrowed, and
    /// not of a class: each thing that tells it, a type the text writes or a
    /// Deref.
    pub held: BTreeMap<Held, Items>,
    /// Of a type given a class as its upper bound, and not of a class: the
    /// type, and where it is given. Once the class is decided it reaches the
    /// type or is refused, and the parts below correspond (O9).
    pub reaches: BTreeMap<(Reached, Ty), Items>,
    /// Of a use of several candidates, and not of a class: its candidates
    /// (O13, O15).
    pub uses: BTreeMap<Vec<Candidate>, Items>,
    /// Of what a use not yet decided gives a class of its common part, and not
    /// of a class: each head a candidate writes in that class's place, and
    /// none, which is every head, where a candidate writes a hole there
    /// (*Upper bounds*).
    pub offers: BTreeMap<Option<Head>, Items>,
    /// The uses of whose common part the class is a class that were not
    /// decided when solving ended: the class has no head (O21).
    pub unresolved: Items,
    /// Of a call on a receiver, and not of a class: the candidates of the
    /// function called, whose first parameter the receiver is passed to
    /// (*Adjustments*). With them, whether the receiver is borrowed, once that
    /// is told: its class node, which the adjustment is taken by, is then its
    /// head, or its mutability and its target's head.
    pub receives: BTreeMap<(Vec<Candidate>, Option<bool>), Items>,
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
    /// each with what registered those lower bounds (O10, O24). Of a type
    /// given at a boundary: the coercions the class takes to reach it (O11).
    pub coerced: BTreeMap<Subtyping, Items>,
    /// Of a type given at a boundary: the conversions called there, in their
    /// order (O12).
    pub called: BTreeMap<ItemId, Vec<Name>>,
    /// Of a projection or a call on a receiver: the adjustments it takes
    /// (O24).
    pub adjusted: Adjustments,
    /// Of what tells whether the values of a class are owned or borrowed:
    /// which they are. A class told both is refused (O22).
    pub held: BTreeMap<Held, Items>,
    /// Of what a use not yet decided gives: the heads it gives.
    pub offers: BTreeMap<Option<Head>, Items>,
    /// Of a use of several candidates: the candidate it is decided as, by its
    /// place among them (O15).
    pub chose: BTreeMap<ItemId, usize>,
}

impl Decision {
    /// The head, where the class has one and no other.
    pub fn head(&self) -> Option<&Head> {
        let mut heads = self.heads.keys();
        let head = heads.next()?;
        heads.next().is_none().then_some(head)
    }
}

//! Equivalence classes: what is recorded of one, and what one is decided as.
//!
//! Each field is one row of *Equivalence classes* in
//! `docs/transparency-constraint-type-system.md`, and is here by the definition
//! or the obligation it names. A row that relates the class to another class,
//! its lower bounds that are classes, its upper bounds and its parts, is no
//! field: it is an edge between the two, which whoever holds the classes keeps.
//!
//! What the text gives that is of no class is recorded and decided as a class
//! is, in a record and a decision of its own kind ([`Record`], [`Kind`]):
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

/// What is recorded of a class before it is decided: the constraints registered
/// in it (*Constraints*). Solving only adds to it (O4).
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub struct Constraints {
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
    /// The uses of whose common part the class is a class that were not
    /// decided as a candidate: the class has no head (O21).
    pub unresolved: Items,
}

/// What is recorded of one node before it is decided, by the kind of thing the
/// node is. A node is of one kind from where it is made, and is made one only
/// with nodes of its kind.
#[derive(Clone, Default, PartialEq, Eq, Debug)]
pub enum Record {
    /// Nothing: what a node has until something is recorded of it, and what a
    /// node decided before is taken again with where nothing more was.
    #[default]
    Nothing,
    Class(Constraints),
    /// What tells whether the values of a class are owned or borrowed: each
    /// thing that tells it, a type the text writes or a Deref.
    Holding(BTreeMap<Held, Items>),
    /// A projection that is no Deref: the key it names. It is of its operand's
    /// target where the operand is a reference, and of its operand otherwise
    /// (*Adjustments*, the auto-deref).
    Projection { key: PartKey, by: Items },
    /// A lend: the mutability it writes, `&` or `&mut`. Its target is its
    /// operand's type with the references above it taken off (O23).
    Lend { mutability: Mutability, by: Items },
    /// A type given a class as its upper bound, and where it is given. Once
    /// the class is decided it reaches the type or is refused, and the parts
    /// below correspond (O9).
    Given { reached: Reached, ty: Ty, by: Items },
    /// A use of several candidates (O13, O15).
    Use { candidates: Vec<Candidate>, by: Items },
    /// What a use not yet decided gives a class of its common part: each head
    /// a candidate writes in that class's place, and none, which is every
    /// head, where a candidate writes a hole there (*Upper bounds*).
    Offer(BTreeMap<Option<Head>, Items>),
    /// A call on a receiver: the candidates of the function called, whose
    /// first parameter the receiver is passed to (*Adjustments*). It is told
    /// whether its receiver is borrowed.
    Call { candidates: Vec<Candidate>, by: Items },
    /// A call on a receiver that was told whether its receiver is `borrowed`.
    /// The receiver's class node is then its head, or its mutability and its
    /// target's head, and the call takes its adjustment by it.
    Taking { candidates: Vec<Candidate>, borrowed: bool, by: Items },
}

/// What a node is decided as, once (O4).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Decision {
    /// Each cause it is refused by, with what registered the constraints it
    /// fails on (O22).
    pub refused: BTreeMap<Cause, Items>,
    pub kind: Kind,
}

/// What a node of each kind is decided as. The kinds are those of [`Record`].
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Classes decided apart and then found to be one have every head they
    /// were decided as. A class of one head is decided, and a class of several
    /// is refused by them (O22), as is a class of none when solving ends (O21).
    Class {
        /// Each head, with what decided it.
        heads: BTreeMap<Head, Items>,
        /// The coercions the lower bounds of the class take to reach its head,
        /// each with what registered those lower bounds (O10, O24).
        coerced: BTreeMap<Subtyping, Items>,
    },
    /// Whether the values of the class are owned or borrowed. A class told
    /// both is refused (O22).
    Holding { held: BTreeMap<Held, Items> },
    /// The adjustments the projection takes (O24).
    Projection { adjusted: Adjustments },
    Lend,
    /// The coercions the class takes to reach the type (O11), and the
    /// conversions called there, in their order (O12).
    Given {
        coerced: BTreeMap<Subtyping, Items>,
        called: BTreeMap<ItemId, Vec<Name>>,
    },
    /// The candidate the use is decided as, by its place among them (O15).
    Use { chose: BTreeMap<ItemId, usize> },
    /// The heads the offer gives.
    Offer { heads: BTreeMap<Option<Head>, Items> },
    Call,
    /// The adjustment the call takes at its receiver (O24).
    Taking { adjusted: Adjustments },
}

impl Decision {
    /// A decision that nothing refuses.
    pub fn of(kind: Kind) -> Self {
        Self {
            refused: BTreeMap::new(),
            kind,
        }
    }

    /// A decision refused by `cause`.
    pub fn refused_by(kind: Kind, cause: Cause, by: Items) -> Self {
        Self {
            refused: BTreeMap::from([(cause, by)]),
            kind,
        }
    }

    /// The heads a class is decided as, or none of what is no class.
    pub fn heads(&self) -> Option<&BTreeMap<Head, Items>> {
        match &self.kind {
            Kind::Class { heads, .. } => Some(heads),
            _ => None,
        }
    }

    /// The head, where this is of a class that has one and no other.
    pub fn head(&self) -> Option<&Head> {
        let mut heads = self.heads()?.keys();
        let head = heads.next()?;
        heads.next().is_none().then_some(head)
    }

    /// Whether the values are owned or borrowed, or none of what does not tell
    /// that.
    pub fn held(&self) -> Option<&BTreeMap<Held, Items>> {
        match &self.kind {
            Kind::Holding { held } => Some(held),
            _ => None,
        }
    }

    /// The heads an offer gives, or none of what is no offer.
    pub fn offered(&self) -> Option<&BTreeMap<Option<Head>, Items>> {
        match &self.kind {
            Kind::Offer { heads } => Some(heads),
            _ => None,
        }
    }
}

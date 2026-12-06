//! The facts a declaration states beyond its signature, in their four kinds
//! (extern-fn §3): Access, Action, Source and Relation, and how its calls
//! end. Each kind's forms are exactly the ledger's, and a form is added only
//! there. What a form means is read in one place per kind (D82): Access by
//! `passes::analysis::Loans`, Relation by `passes::domain::affine`.
//!
//! Whoever declares the facts holds each well formed at the signature of
//! the declaration it is stated on: they are taken here as they are given.

mod access;
mod action;
mod relation;
mod source;

pub use access::{Access, Mode, Stored, Touch};
pub use action::{Action, Combine, Update};
pub use relation::{Atom, Before, Comparison, Relation, Subject, Term};
pub use source::{Source, Step, Stream};

/// A parameter's storage whole, or one element of it. A parameter is
/// numbered as a call's arguments are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub param: usize,
    pub element: Option<Element>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Element {
    /// The entry at the key parameter this numbers.
    Key(usize),
    /// The element at the `u64` parameter this numbers.
    Index(usize),
}

/// What a declaration states beyond its signature, trusted absolutely
/// (extern-fn §3-4): the declared facts in their four kinds, and how a call
/// ends.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DeclaredFacts {
    pub access: Box<[Access]>,
    pub action: Box<[Action]>,
    pub source: Box<[Source]>,
    pub relations: Box<[Relation]>,
    pub ends: Ends,
}

/// How the call's own code ends, for every call of a declaration
/// (extern-fn §4). Work the call runs, a closure argument or work a value
/// it is given holds, ends and traps as that work does, so a call returns
/// where its own code returns and that work does, and is total where both
/// are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Ends {
    /// Nothing is stated: the call's own code may return, trap, or never
    /// end.
    #[default]
    Unstated,
    /// The call's own code returns or traps.
    Returns,
    /// The call's own code returns a value and never traps.
    Total,
}

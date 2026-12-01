//! What a class is: one type, or the failure of what is in it to be one.

use super::{Axiom, BrandId, Exact, Indexed, Mutability, ScopeId, TypeDomain};
use crate::ClassId;

/// What a type is made with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Constructor {
    Exact(Exact),
    Indexed(Indexed),
    /// `!`, the type of what never comes to be a value: what a class is that
    /// nothing but never is in. It is the empty type, and adds nothing to a
    /// class: with anything else, the class is that.
    Never,
}

impl Constructor {
    /// Whether the structure of a type goes on through this constructor.
    pub fn is_structural(self) -> bool {
        match self {
            Constructor::Exact(exact) => exact.is_structural(),
            Constructor::Indexed(indexed) => indexed.is_structural(),
            Constructor::Never => false,
        }
    }

    /// The mutability of the reference this is, if it is one.
    pub fn as_reference(self) -> Option<Mutability> {
        match self {
            Constructor::Indexed(Indexed::Ref(mutability)) => Some(mutability),
            Constructor::Exact(_) | Constructor::Indexed(_) | Constructor::Never => None,
        }
    }
}

/// What a generic is bound by. Each bound is of the generic itself: a class
/// says that the generic is that class.
///
/// The bounds of a set are in the order of their priority, the first before
/// the others.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Bound {
    /// The generic is this class.
    Class(ClassId),
    /// All of these hold.
    And(Vec<Bound>),
    /// One of these holds.
    Or(Vec<Bound>),
}

/// What a class is: one type, a generic, or the failure of what is in it to
/// be one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Quotient {
    /// The one type the class is, and what made its ids that type: the
    /// axioms that were said of the class, in the order they were said. With
    /// none, every id of the class is that type as it is.
    Type {
        constructor: Constructor,
        by: Vec<Axiom>,
    },
    /// The class is a generic: a hole that was decided. It is no type that is
    /// below it: it is itself, and what is below it is what it is bound by.
    ///
    /// It has no value, as a metavariable has none, and `domain` is what is
    /// known of it: a hole, or a literal that was in the class with the
    /// hole. Whatever it is instantiated to is of that domain.
    Generic { domain: TypeDomain, bound: Bound },
    /// The class is not one type. Nothing that came into it is left out:
    /// every constructor that met in it, every axiom said of it, and each
    /// thing that did not hold of it, once. What is refused stays refused,
    /// and what comes into the class after is added.
    Refused {
        refusals: Vec<Refusal>,
        met: Vec<Constructor>,
        by: Vec<Axiom>,
    },
}

impl Quotient {
    /// A class that is not one type, for `refusals`: `met` are the
    /// constructors that met in it, and `by` what was said of it.
    pub(super) fn refused(refusals: Vec<Refusal>, met: Vec<Constructor>, by: Vec<Axiom>) -> Self {
        Quotient::Refused { refusals, met, by }
    }

    /// The constructor of the type the class is, where it is one.
    pub fn constructor(&self) -> Option<Constructor> {
        match self {
            Quotient::Type { constructor, .. } => Some(*constructor),
            Quotient::Generic { .. } | Quotient::Refused { .. } => None,
        }
    }

    /// Whether the class is never: the empty type, which adds nothing to
    /// what it meets and binds nothing.
    pub fn is_never(&self) -> bool {
        self.constructor() == Some(Constructor::Never)
    }

    /// Every constructor that came into the class: the one it is, or all
    /// that met in it where it is refused.
    pub fn met(&self) -> &[Constructor] {
        match self {
            Quotient::Type { constructor, .. } => std::slice::from_ref(constructor),
            Quotient::Generic { .. } => &[],
            Quotient::Refused { met, .. } => met,
        }
    }

    /// The axioms that were said of the class.
    pub fn by(&self) -> &[Axiom] {
        match self {
            Quotient::Type { by, .. } | Quotient::Refused { by, .. } => by,
            Quotient::Generic { .. } => &[],
        }
    }

    /// What did not hold of the class: nothing, where it is one type.
    pub fn refusals(&self) -> &[Refusal] {
        match self {
            Quotient::Type { .. } | Quotient::Generic { .. } => &[],
            Quotient::Refused { refusals, .. } => refusals,
        }
    }
}

/// One thing that did not hold of a class. Each is of one decision, and says
/// what that decision found: none says what the program did wrong.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Refusal {
    /// These constructors met as they are, and are not one.
    Mismatch(Vec<Constructor>),
    /// A join was said of the class, and these among it are no references.
    NotAReference(Vec<Constructor>),
    /// No candidate of the call that gives the class is a function that
    /// takes its arguments.
    NoCandidate,
    /// A literal is in the class, and cannot be `constructor`.
    Literal {
        literal: TypeDomain,
        constructor: Constructor,
    },
    /// An integer literal and a float literal are in the class.
    Literals,
    /// A place of `scope` has come to hold `brand`, which is made in a scope
    /// that `scope` is not within.
    Escapes { brand: BrandId, scope: ScopeId },
}

impl From<Constructor> for Quotient {
    fn from(constructor: Constructor) -> Self {
        Quotient::Type {
            constructor,
            by: Vec::new(),
        }
    }
}

impl From<Exact> for Quotient {
    fn from(exact: Exact) -> Self {
        Constructor::Exact(exact).into()
    }
}

impl From<Indexed> for Quotient {
    fn from(indexed: Indexed) -> Self {
        Constructor::Indexed(indexed).into()
    }
}

//! What a class is: one type, or the failure of what is in it to be one.

use super::{Axiom, BrandId, Constraint, Exact, Indexed, Mutability, ScopeId, TypeDomain};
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

/// What a class is: one type, or the failure of what is in it to be one.
///
/// A function is a type like any other: `Fn` of its parameters and its
/// result, with what it requires. It is instantiated only where it is used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Quotient {
    /// The one type the class is, and what made its ids that type: the
    /// axioms that were said of the class, in the order they were said. With
    /// none, every id of the class is that type as it is.
    Type {
        constructor: Constructor,
        by: Vec<Axiom>,
        /// What the type requires where it is used, and of which holes: it
        /// is said of a function, and is empty of anything else. Types that
        /// meet keep what each of them requires.
        requires: Where,
    },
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

/// What a function requires where it is applied: its `where` clauses, and the
/// holes they and its parameters and its result are of.
///
/// The holes are every class of the function that had no value and was
/// nothing but holes when the function was made. Each application has a copy
/// of each, and of nothing else: what else has no value is written outside
/// the function, and is one for every application. They are said once, and
/// not found out again by whoever applies the function.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct Where {
    pub holes: Vec<ClassId>,
    pub constraints: Vec<Constraint>,
}

impl Quotient {
    /// A class that is not one type, for `refusals`: `met` are the
    /// constructors that met in it, and nothing was said of it.
    pub(super) fn refused(refusals: Vec<Refusal>, met: Vec<Constructor>) -> Self {
        Quotient::Refused {
            refusals,
            met,
            by: Vec::new(),
        }
    }

    /// What the type requires where it is used: nothing, of what is no
    /// function.
    pub fn requires(&self) -> Option<&Where> {
        match self {
            Quotient::Type { requires, .. } => Some(requires),
            Quotient::Refused { .. } => None,
        }
    }

    /// The constructor of the type the class is, where it is one.
    pub fn constructor(&self) -> Option<Constructor> {
        match self {
            Quotient::Type { constructor, .. } => Some(*constructor),
            Quotient::Refused { .. } => None,
        }
    }

    /// Every constructor that came into the class: the one it is, or all
    /// that met in it where it is refused.
    pub fn met(&self) -> &[Constructor] {
        match self {
            Quotient::Type { constructor, .. } => std::slice::from_ref(constructor),
            Quotient::Refused { met, .. } => met,
        }
    }

    /// The axioms that were said of the class.
    pub fn by(&self) -> &[Axiom] {
        match self {
            Quotient::Type { by, .. } | Quotient::Refused { by, .. } => by,
        }
    }

    /// What did not hold of the class: nothing, where it is one type.
    pub fn refusals(&self) -> &[Refusal] {
        match self {
            Quotient::Type { .. } => &[],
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
    /// What is above said the class is `wanted`, and these were in it.
    NotWanted {
        wanted: Constructor,
        found: Vec<Constructor>,
    },
    /// A literal is in the class, and cannot be `constructor`.
    Literal {
        literal: TypeDomain,
        constructor: Constructor,
    },
    /// An integer literal and a float literal are in the class.
    Literals,
    /// Everything known of the arguments speaks against every function.
    NoCandidate,
    /// Everything of the arguments is known, and more than one function
    /// takes them.
    Ambiguous,
    /// A place of `scope` has come to hold `brand`, which is made in a scope
    /// that `scope` is not within.
    Escapes { brand: BrandId, scope: ScopeId },
}

impl From<Constructor> for Quotient {
    fn from(constructor: Constructor) -> Self {
        Quotient::Type {
            constructor,
            by: Vec::new(),
            requires: Where::default(),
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

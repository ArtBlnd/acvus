//! What a function requires where it is applied: its `where` clauses.
//!
//! A clause is one thing a use in the body of the function was to make and
//! could not, for a parameter of the function is in it. It is kept as the use
//! had it, with nothing left out: [`Clause`]. What is checked where the
//! function is applied is that clause brought down to what is to hold:
//! [`Holds`]. The two differ, and only the first is kept.

use crate::ClassId;

/// One `where` clause of a function: what one use in its body requires.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Clause {
    /// The use that left it: where in the body the requirement is from.
    pub from: ClassId,
    /// What that use was to make, as it had it.
    pub asks: Asks,
}

/// What a use was to make.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Asks {
    /// One of `candidates`, the first that takes them, takes `arguments`
    /// and gives `result`. An argument or the result that is a hole is
    /// written as that hole.
    Call {
        candidates: Vec<ClassId>,
        arguments: Vec<ClassId>,
        result: ClassId,
    },
}

/// What is to hold, as a clause is checked.
///
/// What an [`Asks`] comes to: a call is one of its candidates, and a
/// candidate is each argument being what the parameter in its place is, and
/// the result what the function gives.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Holds {
    /// The two classes are one type.
    Eq(ClassId, ClassId),
    /// All of these hold.
    And(Vec<Holds>),
    /// One of these holds: the first that does.
    Or(Vec<Holds>),
}

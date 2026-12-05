//! Why a variable is the error, where a check or a rule says so.

use super::*;

/// Why a variable is the error, where a check or a rule says so, and the
/// variables it is the error by. What does not join has no reason here: it
/// is the error with what met in it ([`Broken`]).
///
/// A reason of a check is made with nothing known of what it is by, and is
/// said that where the variable is decided, which is where the variables
/// are at hand. A reason of what a `gather` reads is by the variable read,
/// which the `gather` is given.
#[derive(Debug, Clone, PartialEq)]
pub enum Reason {
    /// What is below the variable is not within what is met above it. By the
    /// variables that are below it.
    OutOfDomain { by: Vars },
    /// A generic of a lambda deeper than the variable is below it. By the
    /// variables that are below it.
    GenericEscapesLevel { name: Name, by: Vars },
    /// Nothing is within everything met above the variable. By the
    /// variables it is one type with.
    EmptyDomain { by: Vars },
    /// Nothing says what the variable is, and what is met above it has no
    /// default. By the variables it is one type with.
    NoDefault { by: Vars },
    /// A rule does not hold of the type it reads. By the variable it reads.
    RuleDoesNotHold { by: Vars },
    /// A variable the variable is made of is the error already. By those
    /// variables.
    Propagated { by: Vars },
}

impl Reason {
    /// This reason by `by`. A rule that does not hold, and what is
    /// propagated, are by what they were made with: they are made where the
    /// variable is at hand.
    pub(in crate::type_model) fn by(&self, by: &Vars) -> Self {
        let by = by.clone();
        match self {
            Self::OutOfDomain { .. } => Self::OutOfDomain { by },
            Self::GenericEscapesLevel { name, .. } => Self::GenericEscapesLevel { name: *name, by },
            Self::EmptyDomain { .. } => Self::EmptyDomain { by },
            Self::NoDefault { .. } => Self::NoDefault { by },
            Self::RuleDoesNotHold { .. } | Self::Propagated { .. } => self.clone(),
        }
    }
}

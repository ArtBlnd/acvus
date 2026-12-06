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
    /// A generic of a lambda deeper than the variable is below it. By the
    /// variables that are below it.
    GenericEscapesLevel { name: Name, by: Vars },
    /// Nothing says which of several the variable is, and no one of them is
    /// the default. By the variables it is one type with.
    NoDefault { by: Vars },
    /// A rule does not hold of the type it reads. By the variable it reads.
    RuleDoesNotHold { by: Vars },
    /// A variable the variable is made of is the error already. By those
    /// variables.
    Propagated { by: Vars },
    /// What is above the variable says what it is, nothing being below it,
    /// and no type is below all of it: layers of two constructors are above
    /// it. By the variables above it.
    NoCandidate { by: Vars },
    /// The variable is below a decided type, and is not below it: what goes
    /// where that type is taken is more than it. By the decided variable.
    Exceeds { by: Vars },
    /// The variable is one type with a decided type, below and above it, and
    /// is another. By the decided variable.
    Differs { by: Vars },
    /// What the variable would be has the variable itself as a part, by way
    /// of what is decided: no type has itself as a part. By the part of it
    /// the way back is by.
    Cyclic { by: Vars },
}

impl Reason {
    /// This reason by `by`. A rule that does not hold, and what is
    /// propagated, are by what they were made with: they are made where the
    /// variable is at hand.
    pub(in crate::type_model) fn by(&self, by: &Vars) -> Self {
        let by = by.clone();
        match self {
            Self::GenericEscapesLevel { name, .. } => Self::GenericEscapesLevel { name: *name, by },
            Self::NoDefault { .. } => Self::NoDefault { by },
            Self::RuleDoesNotHold { .. }
            | Self::Propagated { .. }
            | Self::NoCandidate { .. }
            | Self::Exceeds { .. }
            | Self::Differs { .. }
            | Self::Cyclic { .. } => self.clone(),
        }
    }
}

//! What an `apply` and a `settle` edge carry.

use std::collections::BTreeMap;
use std::fmt;

use super::*;

/// How far in a `settle` edge waits for a variable to be decided, and where
/// it is settled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Demand {
    /// What is below the stack of the variable. A layer of a stack (a
    /// reference) whose place below is covariant is gone through, to the
    /// variable at that place; what is no such layer is where it is settled
    /// (`Constructor::stacked`).
    BelowStack,
}

/// What an `apply` edge makes of the layer below it.
pub enum Mapping<S>
where
    S: TypeSystem,
{
    /// What is below crosses as it is.
    Identity,
    /// A rule of the type system reads the layer.
    Rule {
        rule: RuleOf<S>,
        operands: BTreeMap<OperandOf<S>, ClassId>,
    },
    /// Nothing: the variable it is to is decided after the one it is from
    /// is, and that is all it says.
    After,
}

impl<S> Clone for Mapping<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Identity => Self::Identity,
            Self::Rule { rule, operands } => Self::Rule {
                rule: rule.clone(),
                operands: operands.clone(),
            },
            Self::After => Self::After,
        }
    }
}

impl<S> fmt::Debug for Mapping<S>
where
    S: TypeSystem,
    RuleOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Identity => f.write_str("Identity"),
            Self::Rule { rule, .. } => f.debug_tuple("Rule").field(rule).finish(),
            Self::After => f.write_str("After"),
        }
    }
}

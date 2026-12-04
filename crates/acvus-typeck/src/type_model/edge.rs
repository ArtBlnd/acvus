//! What an `apply` and an `expect` edge carry.

use std::collections::BTreeMap;
use std::fmt;

use super::*;

/// What an `expect` edge makes of the type above it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Demand {
    /// What is below is decided after what is above. Nothing of what is
    /// above is said of it yet but that what is below `!` is `!`.
    Identity,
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
    /// A where clause being chosen: the layer below is the next variable
    /// it reads.
    Evaluate(Evaluation<S>),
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
            Self::Evaluate(evaluation) => Self::Evaluate(evaluation.clone()),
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
            Self::Evaluate(evaluation) => f
                .debug_struct("Evaluate")
                .field("to", &evaluation.to())
                .finish(),
        }
    }
}

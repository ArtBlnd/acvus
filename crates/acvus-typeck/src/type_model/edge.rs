//! What a `gather` and a `settle` edge carry.

use std::collections::BTreeMap;
use std::fmt;

use super::*;

/// How far in a `settle` edge waits for a variable to be decided, and where
/// it is settled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Demand {
    /// What is below the stack of the variable: each layer of a stack (a
    /// reference, shared or exclusive) is gone through to the variable at the
    /// place below it (`Constructor::stacked`), and what is no such layer is
    /// where it is settled.
    BelowStack,
}

/// What a `gather` edge makes of the variable it reads.
pub enum Mapping<S>
where
    S: TypeSystem,
{
    /// What is below crosses as it is.
    Identity,
    /// The generics of this level in what is below, placed below what the
    /// edge is onto: those in what each variable read is, and, by an edge
    /// more, those in what their parts are. It reads the variables of a
    /// function's layer, and so gives the generics the function binds, once
    /// its type is all decided.
    Generics { level: u32 },
    /// A function opened: what is below is its generics. Each is a fresh
    /// variable within what the generic is within, and each place of
    /// `layer`, the function's, is taken with them onto the variable at that
    /// place of `taken`, the instance.
    Instance { layer: Layer<S>, taken: Layer<S> },
    /// What is below crosses with each of these generics as the variable
    /// beside it: the variable is bound below what the edge is onto. The
    /// variables wait with it, as each is onto: nothing is said of one
    /// until every place it is at is taken.
    Substituted { names: Vec<(Name, ClassId)> },
    /// A rule of the type system reads the layer.
    Rule {
        rule: RuleOf<S>,
        operands: BTreeMap<OperandOf<S>, ClassId>,
    },
}

impl<S> Clone for Mapping<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Identity => Self::Identity,
            Self::Generics { level } => Self::Generics { level: *level },
            Self::Instance { layer, taken } => Self::Instance {
                layer: layer.clone(),
                taken: taken.clone(),
            },
            Self::Substituted { names } => Self::Substituted {
                names: names.clone(),
            },
            Self::Rule { rule, operands } => Self::Rule {
                rule: rule.clone(),
                operands: operands.clone(),
            },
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
            Self::Generics { .. } => f.write_str("Generics"),
            Self::Instance { .. } => f.write_str("Instance"),
            Self::Substituted { .. } => f.write_str("Substituted"),
            Self::Rule { rule, .. } => f.debug_tuple("Rule").field(rule).finish(),
        }
    }
}

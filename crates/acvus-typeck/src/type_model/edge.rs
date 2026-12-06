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
    /// What the variable binds: where it is a function, each variable of
    /// what it binds ([`Forall::binds`]) is waited for, and it is settled at
    /// the variable itself. What is no function binds nothing, and is
    /// settled at once.
    Binds,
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
    /// its type is all decided: `found` is those of what is read so far, and
    /// they are placed once nothing is left to read. A generic placed
    /// before that would wait, by its part, for what waits for it.
    Generics { level: u32, found: Vec<Name> },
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
            Self::Generics { level, found } => Self::Generics {
                level: *level,
                found: found.clone(),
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
            Self::Rule { rule, .. } => f.debug_tuple("Rule").field(rule).finish(),
        }
    }
}

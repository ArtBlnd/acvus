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
    /// its type is all decided: `found` is those of what is read so far, and
    /// they are placed once nothing is left to read. A generic placed
    /// before that would wait, by its part, for what waits for it.
    Generics { level: u32, found: Vec<Name> },
    /// What a function binds is read, and the instance of it is placed
    /// below what the edge is onto: of the function, with a fresh variable
    /// for each generic it binds, which is within what the generic is
    /// ([`Within`](Self::Within)).
    Names,
    /// What is below is the part of a generic: what the generic is within
    /// is placed on what the edge is onto, the variable an instance has for
    /// it.
    Within,
    /// What is below is taken onto what the edge is onto, a place of an
    /// instance: a layer with parts of its own, each taken so; a generic of
    /// a lambda shallower than `level`, which the function does not bind, as
    /// it is; and a generic of `level` or deeper by what its part is
    /// ([`Substitute`](Self::Substitute)). `instance` is the variable that
    /// is the instance.
    Take { level: u32, instance: ClassId },
    /// What is below is the part of a generic of the function, and the
    /// instance: where the part is the generic itself, the variable the
    /// instance has for it is bound below what the edge is onto; where it is
    /// a type, that is taken as any is.
    Substitute { level: u32, instance: ClassId },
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
            Self::Names => Self::Names,
            Self::Within => Self::Within,
            Self::Take { level, instance } => Self::Take {
                level: *level,
                instance: *instance,
            },
            Self::Substitute { level, instance } => Self::Substitute {
                level: *level,
                instance: *instance,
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
            Self::Names => f.write_str("Names"),
            Self::Within => f.write_str("Within"),
            Self::Take { .. } => f.write_str("Take"),
            Self::Substitute { .. } => f.write_str("Substitute"),
            Self::Rule { rule, .. } => f.debug_tuple("Rule").field(rule).finish(),
        }
    }
}

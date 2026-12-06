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
    /// The type of a function of the lambda `level` deep is read, and the
    /// generics in it are placed below what the edge is onto, the variable
    /// that is the function's generics, once nothing of the type is left to
    /// read: those of `level` or deeper `bound`, and the shallower `free`.
    /// It reads the variables at the places of the function, and by an edge
    /// more what their parts are; `bound` and `free` are those of what is
    /// read so far.
    Generics {
        level: u32,
        bound: Vec<Name>,
        free: Vec<Name>,
    },
    /// What is below is the generics of a function: the mapping of an
    /// instance of it is placed below what the edge is onto, a fresh
    /// variable for each generic the function binds, which what the generic
    /// is within is placed on ([`Within`](Self::Within)).
    Names { level: u32 },
    /// What is below is the part of a generic, and `mapping`, the variable
    /// that is the mapping of an instance: what the generic is within is
    /// placed on what the edge is onto, the variable the instance has for
    /// it. The cases it is one of are taken as a place is: their places are
    /// the instance's own.
    Within { level: u32, mapping: ClassId },
    /// What is below is taken onto what the edge is onto, a place of an
    /// instance: a layer with parts of its own, each taken so; a generic of
    /// a lambda shallower than `level`, which the function does not bind, as
    /// it is; a generic of `level` or deeper by what its part is
    /// ([`Substitute`](Self::Substitute)); and a function by what is in its
    /// type ([`Inside`](Self::Inside)). `mapping` is the variable that is
    /// the mapping of the instance.
    Take { level: u32, mapping: ClassId },
    /// What is below is the part of a generic of the function, and
    /// `mapping`: where the part is the generic itself, the variable the
    /// mapping has for it is bound below what the edge is onto; where it is
    /// a type, that is taken as any is.
    Substitute { level: u32, mapping: ClassId },
    /// What is below is a function at a place of the function that is
    /// opened, the generics of it, and `mapping`. It is taken whole or not
    /// at all: where a generic of the opened one is free in it, it is opened
    /// with it, its layer taken and each generic it binds anew too; where
    /// none is, it is as it is.
    Inside { level: u32, mapping: ClassId },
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
            Self::Generics { level, bound, free } => Self::Generics {
                level: *level,
                bound: bound.clone(),
                free: free.clone(),
            },
            Self::Names { level } => Self::Names { level: *level },
            Self::Within { level, mapping } => Self::Within {
                level: *level,
                mapping: *mapping,
            },
            Self::Take { level, mapping } => Self::Take {
                level: *level,
                mapping: *mapping,
            },
            Self::Substitute { level, mapping } => Self::Substitute {
                level: *level,
                mapping: *mapping,
            },
            Self::Inside { level, mapping } => Self::Inside {
                level: *level,
                mapping: *mapping,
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
            Self::Names { .. } => f.write_str("Names"),
            Self::Within { .. } => f.write_str("Within"),
            Self::Take { .. } => f.write_str("Take"),
            Self::Substitute { .. } => f.write_str("Substitute"),
            Self::Inside { .. } => f.write_str("Inside"),
            Self::Rule { rule, .. } => f.debug_tuple("Rule").field(rule).finish(),
        }
    }
}

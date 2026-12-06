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
    /// The type of a function is read, and the function is placed below
    /// what the edge is onto once nothing of it is left to read: `layer`,
    /// with the generics in its type, those of `level` or deeper `bound` and
    /// the shallower `free`. It reads the variables of the layer, and by an
    /// edge more what their parts are; `bound` and `free` are those of what
    /// is read so far.
    ///
    /// So a function is a type once its type is decided, and not before: it
    /// says of itself what generics are in it.
    Function {
        level: u32,
        layer: Layer<S>,
        bound: Vec<Name>,
        free: Vec<Name>,
    },
    /// What is below is the part of a generic: what the generic is within
    /// is placed on what the edge is onto, the variable an instance has for
    /// it. The cases it is one of are taken as a place is, with `level` and
    /// `mapping`: their places are the instance's own.
    Within {
        level: u32,
        mapping: Vec<(ClassId, ClassId)>,
    },
    /// What is below is taken onto what the edge is onto, a place of an
    /// instance: a layer with parts of its own, each taken so; a generic of
    /// a lambda shallower than `level`, which the function does not bind, as
    /// it is; and a generic of `level` or deeper by what its part is
    /// ([`Substitute`](Self::Substitute)). `mapping` is the instance's: the
    /// part of each generic it has anew, and the variable it has for it.
    Take {
        level: u32,
        mapping: Vec<(ClassId, ClassId)>,
    },
    /// What is below is the part of a generic of the function: where it is
    /// the generic itself, the variable `mapping` has for it is bound below
    /// what the edge is onto; where it is a type, that is taken as any is.
    Substitute {
        level: u32,
        mapping: Vec<(ClassId, ClassId)>,
    },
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
            Self::Function {
                level,
                layer,
                bound,
                free,
            } => Self::Function {
                level: *level,
                layer: layer.clone(),
                bound: bound.clone(),
                free: free.clone(),
            },
            Self::Within { level, mapping } => Self::Within {
                level: *level,
                mapping: mapping.clone(),
            },
            Self::Take { level, mapping } => Self::Take {
                level: *level,
                mapping: mapping.clone(),
            },
            Self::Substitute { level, mapping } => Self::Substitute {
                level: *level,
                mapping: mapping.clone(),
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
            Self::Function { .. } => f.write_str("Function"),
            Self::Within { .. } => f.write_str("Within"),
            Self::Take { .. } => f.write_str("Take"),
            Self::Substitute { .. } => f.write_str("Substitute"),
            Self::Rule { rule, .. } => f.debug_tuple("Rule").field(rule).finish(),
        }
    }
}

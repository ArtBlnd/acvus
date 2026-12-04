//! What a `gather` and a `settle` edge carry.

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

/// What a `gather` edge makes of the variable it reads.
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
    /// The signature of a function is made of the variables of its body, all
    /// decided: the function is `layer`, a variable of the signature at each
    /// place, and `binders` are its generics, each with the variable of the
    /// signature that is of it.
    ///
    /// The variable of the signature of a generic is what the variables of
    /// the body that are of the generic are, joined; the variable at the
    /// result, `gives.1`, is what the body gives, the `gives.0`-th variable
    /// read. The function is below the first variable the edge is onto.
    Signature {
        binders: Vec<(Name, ClassId)>,
        layer: Layer<S>,
        gives: (usize, ClassId),
    },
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
            Self::Signature {
                binders,
                layer,
                gives,
            } => Self::Signature {
                binders: binders.clone(),
                layer: layer.clone(),
                gives: *gives,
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
            Self::Rule { rule, .. } => f.debug_tuple("Rule").field(rule).finish(),
            Self::Signature { binders, .. } => f
                .debug_struct("Signature")
                .field("binders", binders)
                .finish(),
        }
    }
}

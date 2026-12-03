//! What an `apply` and an `expect` edge carry.

use std::fmt;

use super::*;

/// A use of a function of generics: each generic it binds stands for the
/// variable that is given where its parameter is taken (`σ`), and `to` is
/// the variable of the use that the edge is to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Instance {
    pub sigma: Vec<(Name, ClassId)>,
    pub to: ClassId,
}

impl Instance {
    pub(super) fn of(&self, name: Name) -> Option<ClassId> {
        self.sigma
            .iter()
            .find(|(bound, _)| *bound == name)
            .map(|(_, given)| *given)
    }

    pub(super) fn to(&self, to: ClassId) -> Self {
        Self {
            sigma: self.sigma.clone(),
            to,
        }
    }
}

/// What an `expect` edge makes of the type above it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Demand {
    /// What is above bounds as it is.
    Identity,
    /// What is above is taken at a use of a function of generics.
    Instance(Instance),
}

/// What an `apply` edge makes of the layer below it.
pub enum Mapping<S>
where
    S: TypeSystem,
{
    /// What is below crosses as it is.
    Identity,
    /// A rule of the type system reads the layer.
    Rule(RuleOf<S>),
    /// What is below is taken at a use of a function of generics.
    Instance(Instance),
    /// What a group of a function of generics is, said to the `k` of a use
    /// of it, which copies it.
    Copy(CopyOf),
    /// Nothing: the variable it is to is decided after the one it is from
    /// is, and that is all it says.
    After,
    /// What a use gives, from its `k`: the copy of what the function gives
    /// (`of`), where that is of a generic, below `to`.
    ResultOf { of: ClassId, to: ClassId },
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
            Self::Rule(rule) => Self::Rule(rule.clone()),
            Self::Instance(instance) => Self::Instance(instance.clone()),
            Self::Copy(copy) => Self::Copy(copy.clone()),
            Self::After => Self::After,
            Self::ResultOf { of, to } => Self::ResultOf { of: *of, to: *to },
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
            Self::Rule(rule) => f.debug_tuple("Rule").field(rule).finish(),
            Self::Instance(instance) => f.debug_tuple("Instance").field(instance).finish(),
            Self::Copy(copy) => f.debug_tuple("Copy").field(copy).finish(),
            Self::After => f.write_str("After"),
            Self::ResultOf { of, to } => f
                .debug_struct("ResultOf")
                .field("of", of)
                .field("to", to)
                .finish(),
            Self::Evaluate(evaluation) => f
                .debug_struct("Evaluate")
                .field("to", &evaluation.to())
                .finish(),
        }
    }
}

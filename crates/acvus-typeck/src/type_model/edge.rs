//! What a `gather` and a `settle` edge carry.

use std::collections::BTreeMap;
use std::fmt;

use super::*;

/// How far in a `settle` edge waits for a variable to be decided, and what
/// it is settled at.
pub enum Demand<S>
where
    S: TypeSystem,
{
    /// What is below the stack of the variable: each layer of a stack (a
    /// reference, shared or exclusive) is gone through to the variable at the
    /// place below it (`Constructor::stacked`), and what is no such layer is
    /// one type with what the edge is onto ([`Mapping::Unify`]).
    BelowStack,
    /// What the first variable a `settle` edge is from is changed by where
    /// it passes into the second, a type that is written: itself where it
    /// passes as it is, and otherwise the one of the rest, candidates,
    /// functions, that goes from it, at `parameter`, to what is written, at
    /// `result`, used, its result what the edge is onto
    /// ([`change`](super::change)).
    ///
    /// The second is a variable of its own, what is written below it and
    /// bound to nothing: the position the type is written at is above what
    /// the edge is onto, so it is of the component that waits for the edge,
    /// and a settle from it would wait for itself.
    Change {
        parameter: PlaceOf<S>,
        result: PlaceOf<S>,
    },
}

impl<S> Clone for Demand<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::BelowStack => Self::BelowStack,
            Self::Change { parameter, result } => Self::Change {
                parameter: parameter.clone(),
                result: result.clone(),
            },
        }
    }
}

impl<S> fmt::Debug for Demand<S>
where
    S: TypeSystem,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BelowStack => f.write_str("BelowStack"),
            Self::Change { .. } => f.write_str("Change"),
        }
    }
}

/// What a `gather` edge makes of the variable it reads.
pub enum Mapping<S>
where
    S: TypeSystem,
{
    /// What is read crosses as it is, and flows to what the edge is onto:
    /// what it is, with places of its own, each a copy of the place it stands
    /// for ([`Copy`](Self::Copy)), is below that.
    Identity,
    /// A place of what crosses, read: what the edge is onto is a copy of it
    /// of the phase it is taken to, one type with it. What it is, with places
    /// of its own, each so too, is below the copy, and what is read, which
    /// is decided, is above it.
    Copy,
    /// A lambda ended: the type of its function, of the lambda `level` deep,
    /// is generalized. The generics in it are placed below what the edge is
    /// onto, the variable that is the function's generics, once nothing of
    /// the type is left to read: those of `level` or deeper are what it
    /// binds, each with what it is one of, and the shallower are free in it.
    ///
    /// It reads the variables at the places of the function, and by an edge
    /// more what their parts are; `bound` and `free` are those of what is
    /// read so far. What a callback is given of a variable is the name of
    /// its class and not the variable drawn, so what was read cannot be told
    /// from what is to be read by the variables: it is kept here.
    Generalize {
        level: u32,
        bound: Vec<(Name, Quotient<S>)>,
        free: Vec<Name>,
    },
    /// A function is used: what is below, a variable of the type of the
    /// function, is in the instance what the edge is onto. `level` is how
    /// deep the lambda of the function is, `mapping` the variable that is
    /// the mapping of the instance, and `drawn` how deep the lambda the use
    /// is drawn in is, where that is said: each variable the instance makes
    /// is a variable of that lambda, as one a lowerer draws there is.
    ///
    /// What is read says what it is in the instance:
    ///
    /// - a layer: a layer with places of the instance's own, each
    ///   instantiated so;
    /// - a generic of a lambda the function is in: itself;
    /// - a generic the function binds: the variable the mapping has for it;
    /// - a function: opened with this one where a generic this one binds is
    ///   free in it, and itself otherwise;
    /// - the generics of the function: the mapping, a fresh variable for
    ///   each generic bound, with what the generic is one of.
    ///
    /// What needs the mapping is read again with it; the rest is in the
    /// instance as soon as it is decided.
    Instantiate {
        level: u32,
        mapping: ClassId,
        drawn: Option<u32>,
    },
    /// What is read is one type with what the edge is onto: what a `settle`
    /// of [`Demand::BelowStack`] is settled at.
    Unify,
    /// What is read is below what the edge is onto: a value that passes as
    /// it is where a [`Demand::Change`] asks what changes it.
    Below,
    /// What a value is changed by, read with the candidate that it fits: the
    /// candidate is used, the value below its parameter at `parameter`, and
    /// its result at `result` below what the edge is onto
    /// ([`change::drawn`](super::change::drawn)).
    Change {
        parameter: PlaceOf<S>,
        result: PlaceOf<S>,
    },
    /// No one of the candidates read fits the value: what the edge is onto
    /// is the error that there is no candidate, by them.
    NoCandidate,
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
            Self::Copy => Self::Copy,
            Self::Unify => Self::Unify,
            Self::Below => Self::Below,
            Self::Change { parameter, result } => Self::Change {
                parameter: parameter.clone(),
                result: result.clone(),
            },
            Self::NoCandidate => Self::NoCandidate,
            Self::Generalize { level, bound, free } => Self::Generalize {
                level: *level,
                bound: bound.clone(),
                free: free.clone(),
            },
            Self::Instantiate {
                level,
                mapping,
                drawn,
            } => Self::Instantiate {
                level: *level,
                mapping: *mapping,
                drawn: *drawn,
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
            Self::Copy => f.write_str("Copy"),
            Self::Unify => f.write_str("Unify"),
            Self::Below => f.write_str("Below"),
            Self::Change { .. } => f.write_str("Change"),
            Self::NoCandidate => f.write_str("NoCandidate"),
            Self::Generalize { .. } => f.write_str("Generalize"),
            Self::Instantiate { .. } => f.write_str("Instantiate"),
            Self::Rule { rule, .. } => f.debug_tuple("Rule").field(rule).finish(),
        }
    }
}

//! The single quotient a solved equivalence class takes: a type, a decision,
//! or an error.

use super::{AdjustmentId, AppliedId, CandidateId, ErrorId, TypeHead};

/// The quotient of one equivalence class in the Acvus type model.
///
/// Every class takes at most one quotient: a type constructor ([`TypeHead`]),
/// a boundary transformation decision ([`AdjustmentId`]), a signature/overload
/// application decision ([`AppliedId`]), or an error ([`ErrorId`]).
///
/// Detailed decision and error payloads live in append-only tables on
/// [`super::Context`], keeping `Quotient` small and `Copy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Quotient {
    /// A monotype constructor head (part of the separated-sum join-semilattice).
    Type(TypeHead),
    /// A resolved sequence of boundary transformations (`Deref`, `Autoref`,
    /// `Coercion`, `Casting`, error wrapping) for the lowerer to emit into IR.
    /// Any instantiated generic casting type arguments are stored in the
    /// class's `parts`.
    Adjustment(AdjustmentId),
    /// A resolved signature/overload application: the selected candidate and
    /// per-argument adjustments. Any instantiated type arguments of the
    /// candidate are stored in the class's `parts`.
    Applied(AppliedId),
    /// An absorbing failure quotient naming a detailed [`super::ErrorRecord`]
    /// in [`super::Context`].
    Error(ErrorId),
}

impl Quotient {
    /// The inner [`TypeHead`] if this quotient is a type.
    pub fn as_type(self) -> Option<TypeHead> {
        match self {
            Quotient::Type(head) => Some(head),
            Quotient::Adjustment(_) | Quotient::Applied(_) | Quotient::Error(_) => None,
        }
    }

    /// The inner [`ErrorId`] if this quotient is an error.
    pub fn as_error(self) -> Option<ErrorId> {
        match self {
            Quotient::Error(id) => Some(id),
            Quotient::Type(_) | Quotient::Adjustment(_) | Quotient::Applied(_) => None,
        }
    }
}

/// The resolved decision for a signature/overload application vertex, stored
/// in [`super::Context`] and referenced by [`AppliedId`].
///
/// The vertex's `parts` slice is laid out as:
/// - `parts[..type_arg_count]`: the candidate's instantiated type arguments;
/// - `parts[type_arg_count..]`: instantiated type arguments of every
///   [`super::Step::Casting`] step across `adjustments`, in order.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Applied {
    /// Which candidate signature was selected.
    pub candidate: CandidateId,
    /// Number of leading entries in the vertex's `parts` that belong to the
    /// candidate's own type parameters.
    pub type_arg_count: usize,
    /// The adjustment applied to each argument, in argument order.
    pub adjustments: Box<[AdjustmentId]>,
}

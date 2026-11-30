//! Where clauses emitted by `instantiate` into `decide`, together with
//! zero-cost `Copy` provenance for detailed diagnostics.

use acvus_utils::QualifiedRef;

use super::{AdjustmentId, AppliedId, CandidateId, ErrorId, TypeHead};
use crate::ClassId;

/// Why a [`WhereClause`] or deferred requirement was produced.
///
/// Every field is `Copy`, so attaching provenance to every `WhereClause` costs
/// no heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WhereOrigin {
    /// Emitted by an `Adapt` boundary vertex.
    Adapt { vertex: ClassId },
    /// Emitted by a one-way `Detach` (`as _`) vertex.
    Detach { vertex: ClassId, source: ClassId },
    /// Emitted by an `Apply` vertex for a specific candidate.
    Apply {
        vertex: ClassId,
        candidate: Option<CandidateId>,
        name: Option<QualifiedRef>,
    },
    /// Emitted while discharging a `where` clause declared on or lifted from a
    /// candidate signature.
    Requirement {
        vertex: ClassId,
        owner: CandidateId,
        owner_name: Option<QualifiedRef>,
        requirement_label: Option<QualifiedRef>,
    },
}

/// What `instantiate` asserts of an equivalence class, handed to `decide`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WhereClause {
    pub origin: WhereOrigin,
    pub kind: WhereClauseKind,
}

impl WhereClause {
    pub fn same(origin: WhereOrigin) -> Self {
        Self {
            origin,
            kind: WhereClauseKind::Same,
        }
    }

    pub fn head(origin: WhereOrigin, head: TypeHead, parts: Vec<ClassId>) -> Self {
        Self {
            origin,
            kind: WhereClauseKind::Type(head, parts),
        }
    }

    pub fn adjustment(origin: WhereOrigin, adjustment: AdjustmentId, parts: Vec<ClassId>) -> Self {
        Self {
            origin,
            kind: WhereClauseKind::ResolveAdjustment(adjustment, parts),
        }
    }

    pub fn applied(origin: WhereOrigin, applied: AppliedId, parts: Vec<ClassId>) -> Self {
        Self {
            origin,
            kind: WhereClauseKind::ResolveApplied(applied, parts),
        }
    }

    pub fn fail(origin: WhereOrigin, error: ErrorId) -> Self {
        Self {
            origin,
            kind: WhereClauseKind::Fail(error),
        }
    }
}

/// The payload of a [`WhereClause`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WhereClauseKind {
    /// Only unifies the classes in `Same`; asserts no constructor head.
    Same,
    /// Asserts that the class has constructor `TypeHead` with `parts`.
    Type(TypeHead, Vec<ClassId>),
    /// Records a resolved boundary transformation as the class's quotient.
    ResolveAdjustment(AdjustmentId, Vec<ClassId>),
    /// Records a resolved candidate application as the class's quotient.
    ResolveApplied(AppliedId, Vec<ClassId>),
    /// Records an error quotient produced during instantiation.
    Fail(ErrorId),
}

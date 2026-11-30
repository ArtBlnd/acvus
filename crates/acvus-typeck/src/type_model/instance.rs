//! Per-instance solving state for `Adapt`, `Detach`, and `Apply` (shared
//! uniformly between main applications and instantiated `where` requirements).

use acvus_utils::QualifiedRef;

use super::casting::CastStepMatch;
use super::{AdaptCursor, AdaptPolicy, AppliedId, CandidateId, SigId, Step, TypeBinding};
use crate::ClassId;

/// A pending constraint exposed via [`crate::Read::waiting`] so lambda
/// `generalize` can lift unresolved body constraints into `where` clauses.
///
/// Stores `Copy` [`SigId`] references rather than cloning candidate trees.
#[derive(Debug, Clone)]
pub(crate) enum PendingConstraint {
    Apply {
        vertex: ClassId,
        sigs: Box<[SigId]>,
        args: Box<[(ClassId, AdaptPolicy)]>,
        ret: ClassId,
    },
    Adapt {
        vertex: ClassId,
        src: ClassId,
        dst: ClassId,
        policy: AdaptPolicy,
    },
}

impl PendingConstraint {
    pub(crate) fn vertex(&self) -> ClassId {
        match self {
            PendingConstraint::Apply { vertex, .. } | PendingConstraint::Adapt { vertex, .. } => {
                *vertex
            }
        }
    }

    pub(crate) fn output_class(&self) -> ClassId {
        match self {
            PendingConstraint::Apply { ret, .. } => *ret,
            PendingConstraint::Adapt { dst, .. } => *dst,
        }
    }
}

/// Contiguous slice of `holes` owned by one task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HoleSlice {
    pub(crate) start: usize,
    pub(crate) len: usize,
}

/// Cached result of selecting a single candidate within an [`ApplyTask`].
#[derive(Debug, Clone)]
pub(crate) struct ChosenCandidate {
    /// Which `(sig_id, index_within_sig)` was selected.
    pub(crate) sig: SigId,
    pub(crate) index_in_sig: usize,
    pub(crate) candidate_id: CandidateId,
    pub(crate) candidate_name: Option<QualifiedRef>,
    pub(crate) type_param_holes: HoleSlice,
    pub(crate) aux_holes: HoleSlice,
    pub(crate) arg_matches: Vec<(Vec<Step>, Vec<CastStepMatch>, Vec<TypeBinding>)>,
}

/// Unified state machine for both a top-level `Apply` vertex and an
/// instantiated `WhereRequirement::Apply`.
#[derive(Debug, Clone)]
pub(crate) struct ApplyTask {
    pub(crate) label: Option<QualifiedRef>,
    pub(crate) sigs: Box<[SigId]>,
    pub(crate) args: Box<[(ClassId, AdaptPolicy)]>,
    pub(crate) ret: ClassId,
    pub(crate) cursors: Vec<AdaptCursor>,
    pub(crate) chosen: Option<ChosenCandidate>,
    pub(crate) emitted: bool,
    pub(crate) pending_applied: Option<(AppliedId, Vec<ClassId>)>,
}

impl ApplyTask {
    pub(crate) fn new(
        label: Option<QualifiedRef>,
        sigs: Box<[SigId]>,
        args: Box<[(ClassId, AdaptPolicy)]>,
        ret: ClassId,
    ) -> Self {
        let cursors = args.iter().map(|(a, _)| AdaptCursor::new(*a)).collect();
        Self {
            label,
            sigs,
            args,
            ret,
            cursors,
            chosen: None,
            emitted: false,
            pending_applied: None,
        }
    }
}

/// Unified state machine for both a top-level `Adapt` vertex and an
/// instantiated `WhereRequirement::Adapt`.
#[derive(Debug, Clone)]
pub(crate) struct AdaptTask {
    pub(crate) src: ClassId,
    pub(crate) dst: ClassId,
    pub(crate) policy: AdaptPolicy,
    pub(crate) cursor: AdaptCursor,
    pub(crate) holes_alloc: Option<HoleSlice>,
    pub(crate) done: bool,
}

impl AdaptTask {
    pub(crate) fn new(src: ClassId, dst: ClassId, policy: AdaptPolicy) -> Self {
        Self {
            src,
            dst,
            policy,
            cursor: AdaptCursor::new(src),
            holes_alloc: None,
            done: false,
        }
    }
}

/// An instantiated `where` requirement being discharged inside an `Apply`.
#[derive(Debug, Clone)]
pub(crate) enum ActiveReq {
    Apply(ApplyTask),
    Adapt(AdaptTask),
}

/// State carried across `instantiate` calls for one graph class.
#[derive(Debug, Clone, Default)]
pub struct Instance {
    pub(crate) kind: InstanceKind,
    pub(crate) pending: Option<PendingConstraint>,
}

#[derive(Debug, Clone, Default)]
pub(crate) enum InstanceKind {
    #[default]
    Uninit,
    Adapt(AdaptTask),
    Detach,
    Apply {
        main: ApplyTask,
        requirements: Vec<ActiveReq>,
        next_hole: usize,
        discharged_keys: Vec<(Option<QualifiedRef>, Vec<ClassId>)>,
    },
}

impl Instance {
    pub(crate) fn pending_constraint(&self) -> Option<&PendingConstraint> {
        self.pending.as_ref()
    }
}

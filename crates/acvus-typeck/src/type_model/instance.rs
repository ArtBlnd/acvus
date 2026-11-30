//! Per-instance solving state for `Adapt`, `Detach`, and `Apply` (shared
//! uniformly between main applications and instantiated `where` requirements).

use acvus_utils::QualifiedRef;

use super::casting::CastStepMatch;
use super::{
    AdaptCursor, AdaptPolicy, AppliedId, CandidateId, SigId, Step, TypeBinding, TypeDomain,
};
use crate::ClassId;

/// A constraint a task holds open: one it has not decided. A lambda's
/// `generalize` finds those of its body through [`crate::Read::waiting`] and
/// makes each a `where` requirement of the lambda.
///
/// It borrows from the task that holds it, and there is no other record of
/// what is open: see [`Instance::open_constraints`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum OpenConstraint<'a> {
    Apply {
        label: Option<QualifiedRef>,
        sigs: &'a [SigId],
        args: &'a [(ClassId, AdaptPolicy)],
        ret: ClassId,
    },
    Adapt {
        src: ClassId,
        dst: ClassId,
        policy: AdaptPolicy,
    },
}

impl OpenConstraint<'_> {
    /// Every class the constraint is about.
    pub(crate) fn classes(&self) -> Vec<ClassId> {
        match *self {
            OpenConstraint::Apply { args, ret, .. } => {
                args.iter().map(|(arg, _)| *arg).chain([ret]).collect()
            }
            OpenConstraint::Adapt { src, dst, .. } => vec![src, dst],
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

    /// Whether no candidate is taken yet.
    pub(crate) fn is_open(&self) -> bool {
        self.chosen.is_none() && !self.emitted
    }

    /// Whether a candidate is taken and what follows from it is not said
    /// yet: the task asked for ids, and is asked again at once.
    pub(crate) fn is_emitting(&self) -> bool {
        self.chosen.is_some() && !self.emitted
    }

    fn open(&self) -> Option<OpenConstraint<'_>> {
        self.is_open().then_some(OpenConstraint::Apply {
            label: self.label,
            sigs: &self.sigs,
            args: &self.args,
            ret: self.ret,
        })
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

    /// Whether no way from `src` to `dst` is taken yet.
    pub(crate) fn is_open(&self) -> bool {
        !self.done && self.holes_alloc.is_none()
    }

    /// Whether a way is taken and what follows from it is not said yet: the
    /// task asked for ids, and is asked again at once.
    pub(crate) fn is_emitting(&self) -> bool {
        !self.done && self.holes_alloc.is_some()
    }

    fn open(&self) -> Option<OpenConstraint<'_>> {
        self.is_open().then_some(OpenConstraint::Adapt {
            src: self.src,
            dst: self.dst,
            policy: self.policy,
        })
    }
}

/// An instantiated `where` requirement being discharged inside an `Apply`.
#[derive(Debug, Clone)]
pub(crate) enum ActiveReq {
    Apply(ApplyTask),
    Adapt(AdaptTask),
}

impl ActiveReq {
    fn open(&self) -> Option<OpenConstraint<'_>> {
        match self {
            ActiveReq::Apply(task) => task.open(),
            ActiveReq::Adapt(task) => task.open(),
        }
    }

    fn is_emitting(&self) -> bool {
        match self {
            ActiveReq::Apply(task) => task.is_emitting(),
            ActiveReq::Adapt(task) => task.is_emitting(),
        }
    }
}

/// State carried across `instantiate` calls for one graph class: the tasks
/// of the class, and nothing that is derived from them.
#[derive(Debug, Clone, Default)]
pub struct Instance {
    pub(crate) kind: InstanceKind,
    /// The domain of each id the tasks have taken for themselves, handed over
    /// or not, in the order they are asked for.
    pub(crate) taken: Vec<TypeDomain>,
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
        discharged_keys: Vec<(Option<QualifiedRef>, Vec<ClassId>)>,
    },
}

impl Instance {
    /// The tasks of this instance: the one its vertex is, and the
    /// requirements it has taken on.
    fn tasks(&self) -> (Option<&AdaptTask>, Option<&ApplyTask>, &[ActiveReq]) {
        match &self.kind {
            InstanceKind::Uninit | InstanceKind::Detach => (None, None, &[]),
            InstanceKind::Adapt(task) => (Some(task), None, &[]),
            InstanceKind::Apply {
                main,
                requirements,
                discharged_keys: _,
            } => (None, Some(main), requirements),
        }
    }

    /// Every constraint this instance holds open: that of its own vertex,
    /// and each requirement it has taken on. They are read off the tasks, so
    /// a task that is open is among them whatever the instance last answered.
    pub(crate) fn open_constraints(&self) -> impl Iterator<Item = OpenConstraint<'_>> {
        let (adapt, apply, requirements) = self.tasks();
        let own = adapt
            .and_then(AdaptTask::open)
            .or(apply.and_then(ApplyTask::open));
        own.into_iter()
            .chain(requirements.iter().filter_map(ActiveReq::open))
    }

    /// Whether a task of this instance has asked for ids it has not been
    /// handed yet.
    pub(crate) fn is_emitting(&self) -> bool {
        let (adapt, apply, requirements) = self.tasks();
        adapt.is_some_and(AdaptTask::is_emitting)
            || apply.is_some_and(ApplyTask::is_emitting)
            || requirements.iter().any(ActiveReq::is_emitting)
    }
}

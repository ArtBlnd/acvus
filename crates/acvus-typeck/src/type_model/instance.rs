//! What a vertex is of what is below it: the rule the program wrote it as,
//! and how far that has been brought. The tasks are shared between a vertex
//! and the `where` requirements an application takes on.

use acvus_utils::QualifiedRef;

use super::casting::CastStepMatch;
use super::{
    AdaptCursor, AdaptPolicy, AppliedId, CandidateId, OpenId, ScopeId, SigId, Step, TypeBinding,
    TypeDomain,
};
use crate::{ClassId, Read};

/// A constraint a task holds open: one it has not decided. Where the task
/// is written in the body of a lambda and its instance is made with the
/// constraint still open, the signature of its vertex names it, the lambda
/// above takes it, and it is a `where` requirement of the lambda.
///
/// It is read off the task that holds it: see
/// [`Instance::open_constraints`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum OpenConstraint {
    Apply {
        label: Option<QualifiedRef>,
        sigs: Box<[SigId]>,
        args: Box<[(ClassId, AdaptPolicy)]>,
        ret: ClassId,
    },
    Adapt {
        src: ClassId,
        dst: ClassId,
        policy: AdaptPolicy,
    },
}

impl OpenConstraint {
    /// Every class the constraint is about.
    pub(crate) fn classes(&self) -> Vec<ClassId> {
        match self {
            OpenConstraint::Apply { args, ret, .. } => {
                args.iter().map(|(arg, _)| *arg).chain([*ret]).collect()
            }
            OpenConstraint::Adapt { src, dst, .. } => vec![*src, *dst],
        }
    }

    /// The constraint, with each class it is about by its name: two that are
    /// of the same classes are then equal.
    pub(crate) fn found<'g, R>(&self, read: &mut R) -> Self
    where
        R: Read<'g, super::Acvus>,
    {
        match self {
            OpenConstraint::Apply {
                label,
                sigs,
                args,
                ret,
            } => OpenConstraint::Apply {
                label: *label,
                sigs: sigs.clone(),
                args: args
                    .iter()
                    .map(|(arg, policy)| (read.find(*arg), *policy))
                    .collect(),
                ret: read.find(*ret),
            },
            OpenConstraint::Adapt { src, dst, policy } => OpenConstraint::Adapt {
                src: read.find(*src),
                dst: read.find(*dst),
                policy: *policy,
            },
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

    fn open(&self) -> Option<OpenConstraint> {
        self.is_open().then(|| OpenConstraint::Apply {
            label: self.label,
            sigs: self.sigs.clone(),
            args: self.args.clone(),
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

    fn open(&self) -> Option<OpenConstraint> {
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
    fn open(&self) -> Option<OpenConstraint> {
        match self {
            ActiveReq::Apply(task) => task.open(),
            ActiveReq::Adapt(task) => task.open(),
        }
    }
}

/// What a vertex is of what is below it. Whoever builds the graph makes it,
/// as the rule the vertex is written as: there is none that is of no rule.
/// It is carried across `instantiate` calls with how far the rule has been
/// brought, and with nothing that is derived from that.
#[derive(Debug, Clone)]
pub struct Instance {
    pub(crate) kind: InstanceKind,
    /// The domain of each id the tasks have taken for themselves, handed over
    /// or not, in the order they are asked for.
    pub(crate) taken: Vec<TypeDomain>,
}

/// The rule a vertex is written as.
#[derive(Debug, Clone)]
pub(crate) enum InstanceKind {
    /// A value enters a place. `scope` is the scope it is written in: an id
    /// it asks for is of that scope.
    Adapt { task: AdaptTask, scope: ScopeId },
    /// `as _`: what is below is copied.
    Detach,
    /// What is below is applied to arguments. `scope` is as of `Adapt`.
    Apply {
        main: ApplyTask,
        requirements: Vec<ActiveReq>,
        discharged_keys: Vec<(Option<QualifiedRef>, Vec<ClassId>)>,
        scope: ScopeId,
    },
    /// Values are put below: each is one type with the vertex.
    Place,
    /// A lambda whose body is the scope `body`. `lifted` is what the
    /// vertices below hold open, as their signatures name it.
    Lambda { body: ScopeId, lifted: Vec<OpenId> },
}

impl Instance {
    fn of(kind: InstanceKind) -> Self {
        Self {
            kind,
            taken: Vec::new(),
        }
    }

    /// `src` enters `dst` by `policy`, written in `scope`.
    pub fn adapt(scope: ScopeId, src: ClassId, dst: ClassId, policy: AdaptPolicy) -> Self {
        let task = AdaptTask::new(src, dst, policy);
        Self::of(InstanceKind::Adapt { task, scope })
    }

    /// `as _` of what is put below the vertex.
    pub fn detach() -> Self {
        Self::of(InstanceKind::Detach)
    }

    /// What is put below the vertex is applied to `args` and returns `ret`,
    /// written in `scope`.
    pub fn apply<A>(scope: ScopeId, args: A, ret: ClassId) -> Self
    where
        A: IntoIterator<Item = (ClassId, AdaptPolicy)>,
    {
        let main = ApplyTask::new(None, Box::new([]), args.into_iter().collect(), ret);
        Self::of(InstanceKind::Apply {
            main,
            requirements: Vec::new(),
            discharged_keys: Vec::new(),
            scope,
        })
    }

    /// The values put below the vertex are one type with it.
    pub fn place() -> Self {
        Self::of(InstanceKind::Place)
    }

    /// A lambda whose body is `body`: it generalizes what is of `body`.
    pub fn lambda(body: ScopeId) -> Self {
        let lifted = Vec::new();
        Self::of(InstanceKind::Lambda { body, lifted })
    }

    /// The tasks of this instance: the one its vertex is, and the
    /// requirements it has taken on.
    fn tasks(&self) -> (Option<&AdaptTask>, Option<&ApplyTask>, &[ActiveReq]) {
        match &self.kind {
            InstanceKind::Detach | InstanceKind::Place | InstanceKind::Lambda { .. } => {
                (None, None, &[])
            }
            InstanceKind::Adapt { task, scope: _ } => (Some(task), None, &[]),
            InstanceKind::Apply {
                main,
                requirements,
                discharged_keys: _,
                scope: _,
            } => (None, Some(main), requirements),
        }
    }

    /// Every constraint this instance holds open: that of its own vertex,
    /// and each requirement it has taken on. They are read off the tasks, so
    /// a task that is open is among them whatever the instance last answered.
    pub(crate) fn open_constraints(&self) -> impl Iterator<Item = OpenConstraint> + '_ {
        let (adapt, apply, requirements) = self.tasks();
        let own = adapt
            .and_then(AdaptTask::open)
            .or(apply.and_then(ApplyTask::open));
        own.into_iter()
            .chain(requirements.iter().filter_map(ActiveReq::open))
    }
}

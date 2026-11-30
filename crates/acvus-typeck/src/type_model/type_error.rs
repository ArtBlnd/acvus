//! Detailed error records capturing every input, `WhereClause`, candidate
//! evaluation, and causal chain involved in a type-checking failure.

use acvus_utils::QualifiedRef;

use super::{
    AdaptPolicy, AdjustmentId, CandidateId, CastId, ErrorId, Grade, Quotient, Step, Template,
    TypeDomain, TypeHead, WhereClause, WhereOrigin,
};
use crate::{ClassId, Stage};

/// One error entry stored immutably in [`super::Context`] under an [`ErrorId`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ErrorRecord {
    /// The solver stage at which the failure occurred.
    pub stage: Stage,
    /// The structured failure and all evidence that led to it.
    pub kind: TypeError,
}

/// Snapshot of a single type input participating in a failed `decide`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeEvidence {
    pub head: TypeHead,
    pub parts: Box<[ClassId]>,
    /// Present when this type input came from the `where_clause` handed to `decide`.
    pub from_where: Option<WhereOrigin>,
}

/// Snapshot of a class observed during `instantiate` when an adaptation,
/// candidate selection, or `where` requirement failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassSnapshot {
    pub class: ClassId,
    pub quotient: Option<Quotient>,
    pub parts: Box<[ClassId]>,
    pub domains: Box<[TypeDomain]>,
}

/// One attempted adaptation path (either successful or failed) recorded inside
/// [`TypeError::AdjustmentFailed`] or [`CandidateArgReport`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AdjustmentAttempt {
    pub steps: Box<[Step]>,
    pub outcome: AttemptOutcome,
}

/// Whether an adaptation attempt matched or why it failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttemptOutcome {
    Matched { grade: Grade },
    Rejected(MismatchReason),
}

/// Why a concrete adaptation or template match was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MismatchReason {
    /// Source and target heads are incompatible and no enabled step bridges them.
    IncompatibleHeads { source: TypeHead, target: TypeHead },
    /// Constructor arities differed.
    ArityMismatch { expected: usize, actual: usize },
    /// Target expected a field/variant or smaller/larger name set not satisfied by source.
    NameSetMismatch { source: TypeHead, target: TypeHead },
    /// Source domain cannot accept the required target head.
    DomainIncompatible {
        domains: Box<[TypeDomain]>,
        target: TypeHead,
    },
    /// The same signature type parameter bound to incompatible heads across arguments.
    ParamConflict {
        param: usize,
        first: TypeHead,
        second: TypeHead,
    },
    /// Multiple distinct casting chains bridged the same source and target.
    AmbiguousCasting { chains: Box<[Box<[CastId]>]> },
    /// Source remained undecided at fixpoint when a concrete head was required.
    UndecidedSource,
    /// Upstream input already carried an error quotient.
    PropagatedError(ErrorId),
}

/// Per-argument evaluation report for a candidate signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateArgReport {
    pub arg_index: usize,
    pub argument: ClassSnapshot,
    pub expected: Template,
    pub policy: AdaptPolicy,
    pub result: CandidateArgResult,
}

/// Outcome of matching one argument against a candidate's parameter template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CandidateArgResult {
    Matched {
        grade: Grade,
        adjustment: AdjustmentId,
    },
    Ambiguous {
        attempts: Box<[AdjustmentAttempt]>,
    },
    Failed {
        attempts: Box<[AdjustmentAttempt]>,
    },
    Waiting,
}

/// Full evaluation report of one candidate inside [`TypeError::CandidateFailed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CandidateReport {
    pub candidate: CandidateId,
    pub name: Option<QualifiedRef>,
    pub arity_mismatch: Option<(usize, usize)>,
    pub args: Box<[CandidateArgReport]>,
    pub param_conflict: Option<MismatchReason>,
    /// Overall match grade if every argument matched without conflict.
    pub overall_grade: Option<Grade>,
}

/// Why candidate selection failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectionFailure {
    NoMatchingCandidate,
    AmbiguousCandidates,
}

/// Why a type-checking rule failed, carrying every input that entered the
/// failing decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeError {
    /// `decide`: two or more type inputs in an equivalence class have no least
    /// upper bound (or mismatched part arity).
    ConstructorConflict {
        types: Box<[TypeEvidence]>,
        domains: Box<[TypeDomain]>,
        where_clause: Option<WhereClause>,
    },

    /// `decide`: domain constraints have an empty intersection, or the joined
    /// type lies outside the intersected domain (e.g., integer literal unified
    /// with `str`, or existential brand escaping its lexical scope).
    DomainViolation {
        domains: Box<[TypeDomain]>,
        found: Option<TypeEvidence>,
        where_clause: Option<WhereClause>,
    },

    /// `decide` (at fixpoint): a class with no value has a domain without a
    /// valid default type (e.g., an out-of-`i32`-range literal or unresolved brand).
    Undecided {
        domains: Box<[TypeDomain]>,
        where_clause: Option<WhereClause>,
    },

    /// `decide`: incompatible quotient kinds (e.g., a type and a decision, or
    /// two distinct decision quotients) met in the same equivalence class.
    KindConflict {
        quotients: Box<[Quotient]>,
        where_clause: Option<WhereClause>,
    },

    /// `instantiate`: a boundary adaptation failed (zero or multiple ambiguous
    /// adaptation paths under the boundary's [`AdaptPolicy`]).
    AdjustmentFailed {
        source: ClassSnapshot,
        target: ClassSnapshot,
        policy: AdaptPolicy,
        attempts: Box<[AdjustmentAttempt]>,
        from_where: Option<WhereOrigin>,
    },

    /// `instantiate`: signature/overload selection found zero matching
    /// candidates or could not uniquely disambiguate the best candidates.
    CandidateFailed {
        reason: SelectionFailure,
        arguments: Box<[ClassSnapshot]>,
        candidates: Box<[CandidateReport]>,
        defaulted_args: Box<[(usize, TypeHead)]>,
        from_where: Option<WhereOrigin>,
    },

    /// `instantiate`: a `where` requirement declared on or lifted from a
    /// signature failed when instantiated at a use site.
    WhereUnsatisfied {
        origin: WhereOrigin,
        instantiated_args: Box<[ClassSnapshot]>,
        cause: ErrorId,
    },

    /// `decide`: two or more classes that had already failed independently were
    /// unified; every constituent error is retained without order dependence.
    Merged(Box<[ErrorId]>),
}

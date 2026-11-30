//! Boundary adaptation primitives (`Deref`, `Autoref`, `Coercion`, `Casting`,
//! and error wrapping) and the incremental head-peeling matching engine.
//!
//! Normal matching allocates no diagnostic structures; detailed
//! [`AdjustmentAttempt`] records are only collected when a caller explicitly
//! passes `Some(&mut attempts)` on an error path.

use acvus_utils::Astr;

use super::casting::{CastSearch, CastStepMatch, find_casting_chains_from_class};
use super::{
    AdjustmentAttempt, AttemptOutcome, CastId, Context, Domain, EffectiveDomain, ErrorId, Exact,
    Indexed, MismatchReason, Mutability, Quotient, Template, TypeHead, TypeSlot,
};
use crate::{ClassId, Node, Read, Stage};

/// A built-in language coercion step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Coercion {
    MutToShared,
    Never,
    ArrayToSlice(Mutability),
    ObjectNarrow,
    EnumWiden,
    ErrorWiden,
}

/// One atomic IR-emittable transformation step recorded in an adjustment
/// quotient.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Step {
    Deref,
    Autoref(Mutability),
    Coercion(Coercion),
    Casting { cast: CastId, type_args: usize },
    WrapErrorVariant(Astr),
    WrapAnonymousError,
}

/// Conversion grade ordered from least preferred (`Casting`) to most preferred
/// (`Identity`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Grade {
    Casting,
    Coercion,
    Identity,
}

/// Which transformation primitives a boundary permits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AdaptPolicy {
    pub deref: bool,
    pub autoref: bool,
    pub coercion: bool,
    pub casting: bool,
    pub error_wrap: bool,
}

impl AdaptPolicy {
    pub const EXACT: Self = Self {
        deref: false,
        autoref: false,
        coercion: false,
        casting: false,
        error_wrap: false,
    };

    pub const COERCE: Self = Self {
        deref: false,
        autoref: false,
        coercion: true,
        casting: false,
        error_wrap: false,
    };

    pub const CAST: Self = Self {
        deref: false,
        autoref: false,
        coercion: true,
        casting: true,
        error_wrap: false,
    };

    pub const DEREF: Self = Self {
        deref: true,
        autoref: false,
        coercion: false,
        casting: false,
        error_wrap: false,
    };

    pub const ADJUST: Self = Self {
        deref: true,
        autoref: true,
        coercion: true,
        casting: true,
        error_wrap: false,
    };

    pub const ERROR_WRAP: Self = Self {
        deref: false,
        autoref: false,
        coercion: false,
        casting: false,
        error_wrap: true,
    };
}

/// Incremental peeling cursor saved across `Pending` polls so `&&&&T` resumes
/// at the exact reference layer where it stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdaptCursor {
    pub cur: ClassId,
    pub derefs: usize,
}

impl AdaptCursor {
    pub const fn new(src: ClassId) -> Self {
        Self {
            cur: src,
            derefs: 0,
        }
    }
}

/// A structural constraint emitted by matching a source against a target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TypeBinding {
    /// Unify two existing graph classes.
    Same(ClassId, ClassId),
    /// Assert constructor `head` with `parts` directly on `class` (so `decide`
    /// joins into existing heads, e.g., unioning `ErrorVariants`).
    ConstrainHead(ClassId, TypeHead, Vec<ClassId>),
    /// Unify two [`Template`] trees once candidate parameter holes are allocated.
    Unify(Template, Template),
}

/// Successful match produced by the adaptation engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchedAdaptation {
    pub grade: Grade,
    pub steps: Vec<Step>,
    pub cast_steps: Vec<CastStepMatch>,
    pub bindings: Vec<TypeBinding>,
}

/// Result of attempting to adapt a source class toward a target template.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatchOutcome {
    Waiting,
    Matched(MatchedAdaptation),
    Ambiguous,
    Failed,
    Error(ErrorId),
}

/// Stack-backed cycle guard avoiding heap allocation for shallow deref chains.
struct SmallVisited {
    inline: [Option<ClassId>; 8],
    len: usize,
    overflow: Vec<ClassId>,
}

impl SmallVisited {
    fn new() -> Self {
        Self {
            inline: [None; 8],
            len: 0,
            overflow: Vec::new(),
        }
    }

    fn insert(&mut self, id: ClassId) -> bool {
        for slot in &self.inline[..self.len] {
            if *slot == Some(id) {
                return false;
            }
        }
        if self.overflow.contains(&id) {
            return false;
        }
        if self.len < self.inline.len() {
            self.inline[self.len] = Some(id);
            self.len += 1;
        } else {
            self.overflow.push(id);
        }
        true
    }
}

/// Single-pass stack inspection of a class's domain nodes (zero heap allocations).
pub(crate) struct ClassDomainInfo {
    pub(crate) effective: Option<EffectiveDomain>,
    pub(crate) is_detach: bool,
}

pub(crate) fn inspect_class_domains<'g, R>(
    read: &mut R,
    id: ClassId,
    context: &Context,
) -> ClassDomainInfo
where
    R: Read<'g, super::Acvus>,
{
    let mut effective = Some(EffectiveDomain::default());
    let mut is_detach = false;
    for held in read.nodes(id) {
        match held.node {
            Node::Domain(Domain::Type(slot)) => {
                effective = effective.and_then(|eff| eff.intersect_with(*slot, context));
            }
            Node::Domain(Domain::Detach(scope)) => {
                is_detach = true;
                effective = effective.map(|eff| eff.place(*scope, context));
            }
            _ => {}
        }
    }
    ClassDomainInfo {
        effective,
        is_detach,
    }
}

/// Diagnostic-only helper collecting every [`TypeSlot`] of the class of `id`.
pub(crate) fn collect_type_domains<'g, R>(read: &mut R, id: ClassId) -> Vec<TypeSlot>
where
    R: Read<'g, super::Acvus>,
{
    read.nodes(id)
        .filter_map(|held| match held.node {
            Node::Domain(domain) => domain.as_type_slot(),
            Node::Value(_) => None,
        })
        .collect()
}

/// Whether the class of `id` is a parameter: see
/// [`EffectiveDomain::is_parameter`].
pub(crate) fn is_parameter<'g, R>(read: &mut R, id: ClassId, context: &Context) -> bool
where
    R: Read<'g, super::Acvus>,
{
    let info = inspect_class_domains(read, id, context);
    info.effective.is_some_and(EffectiveDomain::is_parameter)
}

/// Whether another constructor can coerce into `target` (derived directly from
/// the built-in coercion rules).
fn has_coercion_from_other_head(target: TypeHead) -> bool {
    matches!(
        target,
        TypeHead::Exact(Exact::Slice)
            | TypeHead::Indexed(
                Indexed::Ref(Mutability::Shared)
                    | Indexed::Object(_)
                    | Indexed::Enum(_, _)
                    | Indexed::ErrorVariants(_)
            )
    )
}

/// Materializes a [`Template`] snapshot of a graph class down to `max_depth`.
fn materialize_class<'g, R>(
    read: &mut R,
    id: ClassId,
    max_depth: usize,
) -> Result<Option<Template>, ErrorId>
where
    R: Read<'g, super::Acvus>,
{
    if max_depth == 0 {
        return Ok(Some(Template::Class(read.find(id))));
    }
    match read.quotient(id) {
        None => Ok(None),
        Some((Quotient::Error(err), _)) => Err(*err),
        Some((Quotient::Type(head), parts)) => {
            let head = *head;
            let parts: Vec<ClassId> = parts.to_vec();
            if parts.is_empty() || max_depth == 1 {
                let children = parts
                    .into_iter()
                    .map(|p| Template::Class(read.find(p)))
                    .collect();
                return Ok(Some(Template::Head(head, children)));
            }
            let mut children = Vec::with_capacity(parts.len());
            for part in parts {
                match materialize_class(read, part, max_depth - 1)? {
                    Some(tmpl) => children.push(tmpl),
                    None => children.push(Template::Class(read.find(part))),
                }
            }
            Ok(Some(Template::Head(head, children.into())))
        }
        Some((Quotient::Adjustment(_) | Quotient::Applied(_), _)) => {
            Ok(Some(Template::Class(read.find(id))))
        }
    }
}

/// Builds a shallow [`Template`] view of a target graph class `dst`.
pub(crate) fn target_from_class<'g, R>(read: &mut R, dst: ClassId) -> Result<Template, ErrorId>
where
    R: Read<'g, super::Acvus>,
{
    Ok(materialize_class(read, dst, 2)?.unwrap_or_else(|| Template::Class(read.find(dst))))
}

/// Core incremental matching engine: adapts `cursor` toward `target` under
/// `policy`. Passes `attempts: None` on the hot path so zero diagnostic objects
/// are allocated unless a failure is being diagnosed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn match_adaptation<'g, R>(
    cursor: &mut AdaptCursor,
    target: &Template,
    dst_class: Option<ClassId>,
    policy: AdaptPolicy,
    override_source_head: Option<TypeHead>,
    read: &mut R,
    stage: Stage,
    context: &mut Context,
    attempts: Option<&mut Vec<AdjustmentAttempt>>,
) -> MatchOutcome
where
    R: Read<'g, super::Acvus>,
{
    if policy.error_wrap {
        return match_error_wrap(
            cursor.cur, target, dst_class, read, stage, context, attempts,
        );
    }
    match_adaptation_readonly(
        cursor,
        target,
        policy,
        override_source_head,
        read,
        stage,
        context,
        attempts,
    )
}

/// Read-only matching path for non-`error_wrap` policies: borrows [`Context`]
/// immutably so callers can match directly against `&context.candidates(sig)[i]`
/// without cloning parameter [`Template`]s.
#[allow(clippy::too_many_arguments)]
pub(crate) fn match_adaptation_readonly<'g, R>(
    cursor: &mut AdaptCursor,
    target: &Template,
    policy: AdaptPolicy,
    override_source_head: Option<TypeHead>,
    read: &mut R,
    stage: Stage,
    context: &Context,
    mut attempts: Option<&mut Vec<AdjustmentAttempt>>,
) -> MatchOutcome
where
    R: Read<'g, super::Acvus>,
{
    debug_assert!(!policy.error_wrap, "error_wrap requires &mut Context");

    let mut visited = SmallVisited::new();

    loop {
        let cur = read.find(cursor.cur);
        if !visited.insert(cur) {
            if let Some(log) = attempts.as_deref_mut() {
                log.push(AdjustmentAttempt {
                    steps: vec![Step::Deref; cursor.derefs].into(),
                    outcome: AttemptOutcome::Rejected(MismatchReason::UndecidedSource),
                });
            }
            return MatchOutcome::Failed;
        }

        let source_head: Option<(TypeHead, Vec<ClassId>)> = match read.quotient(cur) {
            Some((Quotient::Error(err), _)) => return MatchOutcome::Error(*err),
            Some((Quotient::Type(head), parts)) => Some((*head, parts.to_vec())),
            Some((Quotient::Adjustment(_) | Quotient::Applied(_), _)) => None,
            None => override_source_head.map(|head| (head, Vec::new())),
        };

        let Some((src_head, src_parts)) = source_head else {
            return match_undecided_source(
                cur,
                cursor.derefs,
                target,
                policy,
                read,
                stage,
                context,
                attempts,
            );
        };

        // Never (`!`) coerces to any target without further peeling.
        if src_head == TypeHead::Bottom {
            if policy.coercion {
                let mut steps = vec![Step::Deref; cursor.derefs];
                steps.push(Step::Coercion(Coercion::Never));
                return MatchOutcome::Matched(MatchedAdaptation {
                    grade: Grade::Coercion,
                    steps,
                    cast_steps: Vec::new(),
                    bindings: Vec::new(),
                });
            }
            if matches!(
                target,
                Template::Head(TypeHead::Bottom, _) | Template::Param(_) | Template::Class(_)
            ) {
                return finish_identity(cur, cursor.derefs, target);
            }
        }

        // Stepwise peeling for `&&&&T` when `policy.deref` is enabled.
        if policy.deref
            && src_head.is_ref()
            && let [inner] = src_parts.as_slice()
        {
            match should_peel_ref(*inner, target, read) {
                PeelDecision::Wait => return MatchOutcome::Waiting,
                PeelDecision::Peel => {
                    cursor.cur = *inner;
                    cursor.derefs += 1;
                    continue;
                }
                PeelDecision::Error(err) => return MatchOutcome::Error(err),
                PeelDecision::Stop => {}
            }
        }

        // Direct match at the current peeled layer (Identity -> Coercion -> Casting).
        match try_match_at_layer(
            cur,
            src_head,
            &src_parts,
            cursor.derefs,
            None,
            target,
            policy,
            read,
            context,
            attempts.as_deref_mut(),
        ) {
            LayerResult::Matched(matched) => return MatchOutcome::Matched(matched),
            LayerResult::Waiting => return MatchOutcome::Waiting,
            LayerResult::Ambiguous => return MatchOutcome::Ambiguous,
            LayerResult::Error(err) => return MatchOutcome::Error(err),
            LayerResult::NoMatch => {}
        }

        // Autoref (`&mut cur` vs `&cur`): pick strictly higher conversion grade,
        // breaking ties by `Mut > Shared`.
        if policy.autoref && !src_head.is_ref() {
            let mut best: Option<MatchedAdaptation> = None;
            let mut any_waiting = false;
            let mut any_ambiguous = false;
            for mutability in [Mutability::Mut, Mutability::Shared] {
                let ref_head = TypeHead::Indexed(Indexed::Ref(mutability));
                match try_match_at_layer(
                    cur,
                    ref_head,
                    &[cur],
                    cursor.derefs,
                    Some(mutability),
                    target,
                    policy,
                    read,
                    context,
                    attempts.as_deref_mut(),
                ) {
                    LayerResult::Matched(matched) => {
                        if best.as_ref().is_none_or(|prev| matched.grade > prev.grade) {
                            best = Some(matched);
                        }
                    }
                    LayerResult::Waiting => any_waiting = true,
                    LayerResult::Ambiguous => any_ambiguous = true,
                    LayerResult::Error(err) => return MatchOutcome::Error(err),
                    LayerResult::NoMatch => {}
                }
            }
            if let Some(matched) = best {
                return MatchOutcome::Matched(matched);
            }
            if any_waiting {
                return MatchOutcome::Waiting;
            }
            if any_ambiguous {
                return MatchOutcome::Ambiguous;
            }
        }

        // Fallback peel if `deref` is enabled and nothing matched at this layer.
        if policy.deref
            && src_head.is_ref()
            && let [inner] = src_parts.as_slice()
        {
            cursor.cur = *inner;
            cursor.derefs += 1;
            continue;
        }

        return MatchOutcome::Failed;
    }
}

enum PeelDecision {
    Peel,
    Stop,
    Wait,
    Error(ErrorId),
}

fn should_peel_ref<'g, R>(inner: ClassId, target: &Template, read: &mut R) -> PeelDecision
where
    R: Read<'g, super::Acvus>,
{
    let Template::Head(target_head, target_parts) = target else {
        return PeelDecision::Stop;
    };
    if !target_head.is_ref() {
        return PeelDecision::Peel;
    }
    let target_inner_is_plain = matches!(
        target_parts.first(),
        Some(Template::Head(child_head, _)) if !child_head.is_ref()
    );
    if !target_inner_is_plain {
        return PeelDecision::Stop;
    }
    match read.quotient(inner) {
        None => PeelDecision::Wait,
        Some((Quotient::Error(err), _)) => PeelDecision::Error(*err),
        Some((Quotient::Type(inner_head), _)) if inner_head.is_ref() => PeelDecision::Peel,
        Some(_) => PeelDecision::Stop,
    }
}

#[allow(clippy::too_many_arguments)]
fn match_undecided_source<'g, R>(
    cur: ClassId,
    derefs: usize,
    target: &Template,
    policy: AdaptPolicy,
    read: &mut R,
    stage: Stage,
    context: &Context,
    mut attempts: Option<&mut Vec<AdjustmentAttempt>>,
) -> MatchOutcome
where
    R: Read<'g, super::Acvus>,
{
    let info = inspect_class_domains(read, cur, context);

    // A `Detach` (`as _`) vertex with no quotient yet must wait for its
    // upstream value rather than absorbing an upper bound backwards.
    if info.is_detach {
        return MatchOutcome::Waiting;
    }

    let is_param = info.effective.is_some_and(EffectiveDomain::is_parameter);
    let target_head_opt = match target {
        Template::Head(head, _) => Some(*head),
        Template::Param(_) | Template::Class(_) => None,
    };

    // Fast rejection when `cur`'s domain already rules out `target_head` and no
    // `deref`/`autoref`/`casting` can bridge them.
    if let Some(target_head) = target_head_opt
        && let Some(eff) = info.effective
        && !policy.deref
        && !policy.autoref
        && !eff.accepts(target_head, context)
        && !(policy.casting && context.castings().has_casting_to(target_head))
    {
        if let Some(log) = attempts.as_deref_mut() {
            log.push(AdjustmentAttempt {
                steps: vec![Step::Deref; derefs].into(),
                outcome: AttemptOutcome::Rejected(MismatchReason::DomainIncompatible {
                    domains: collect_type_domains(read, cur).into(),
                    target: target_head,
                }),
            });
        }
        return MatchOutcome::Failed;
    }

    let head_sensitive = match target_head_opt {
        Some(target_head) => {
            (policy.deref
                && (target_head.is_ref()
                    || matches!(target_head, TypeHead::Indexed(Indexed::Object(_)))))
                || (policy.autoref && target_head.is_ref())
                || (policy.casting && context.castings().has_casting_to(target_head))
        }
        None => policy.deref && !matches!(target, Template::Param(_)),
    };

    if head_sensitive {
        if stage == Stage::Infer || is_param {
            return MatchOutcome::Waiting;
        }
        if let Some(target_head) = target_head_opt
            && info
                .effective
                .is_some_and(|eff| eff.accepts(target_head, context))
            && !target_head.is_ref()
        {
            return finish_identity(cur, derefs, target);
        }
        return MatchOutcome::Waiting;
    }

    // Parameters stay pending against concrete heads or non-parameter captured
    // targets so lambda `generalize` can lift the constraint into `where`.
    let target_is_captured_non_param = matches!(
        target,
        Template::Class(dst) if !is_parameter(read, *dst, context)
    );
    if is_param && (target_head_opt.is_some() || target_is_captured_non_param) {
        return MatchOutcome::Waiting;
    }

    if let Some(target_head) = target_head_opt
        && !info
            .effective
            .is_some_and(|eff| eff.accepts(target_head, context))
    {
        if let Some(log) = attempts {
            log.push(AdjustmentAttempt {
                steps: vec![Step::Deref; derefs].into(),
                outcome: AttemptOutcome::Rejected(MismatchReason::DomainIncompatible {
                    domains: collect_type_domains(read, cur).into(),
                    target: target_head,
                }),
            });
        }
        return MatchOutcome::Failed;
    }

    finish_identity(cur, derefs, target)
}

fn finish_identity(cur: ClassId, derefs: usize, target: &Template) -> MatchOutcome {
    let binding = match target {
        Template::Class(dst) => TypeBinding::Same(cur, *dst),
        Template::Param(_) | Template::Head(_, _) => {
            TypeBinding::Unify(Template::Class(cur), target.clone())
        }
    };
    MatchOutcome::Matched(MatchedAdaptation {
        grade: Grade::Identity,
        steps: vec![Step::Deref; derefs],
        cast_steps: Vec::new(),
        bindings: vec![binding],
    })
}

enum LayerResult {
    Matched(MatchedAdaptation),
    Waiting,
    Ambiguous,
    Error(ErrorId),
    NoMatch,
}

#[allow(clippy::too_many_arguments)]
fn try_match_at_layer<'g, R>(
    cur: ClassId,
    src_head: TypeHead,
    src_parts: &[ClassId],
    derefs: usize,
    autoref: Option<Mutability>,
    target: &Template,
    policy: AdaptPolicy,
    read: &mut R,
    context: &Context,
    mut attempts: Option<&mut Vec<AdjustmentAttempt>>,
) -> LayerResult
where
    R: Read<'g, super::Acvus>,
{
    let build_steps = |extra: &[Step]| -> Vec<Step> {
        let mut steps = Vec::with_capacity(derefs + usize::from(autoref.is_some()) + extra.len());
        steps.resize(derefs, Step::Deref);
        if let Some(m) = autoref {
            steps.push(Step::Autoref(m));
        }
        steps.extend_from_slice(extra);
        steps
    };

    match target {
        Template::Param(index) => {
            let sym = match autoref {
                Some(m) => Template::Head(
                    TypeHead::Indexed(Indexed::Ref(m)),
                    Box::new([Template::Class(cur)]),
                ),
                None => Template::Class(cur),
            };
            LayerResult::Matched(MatchedAdaptation {
                grade: Grade::Identity,
                steps: build_steps(&[]),
                cast_steps: Vec::new(),
                bindings: vec![TypeBinding::Unify(Template::Param(*index), sym)],
            })
        }
        Template::Class(dst) => {
            let binding = match autoref {
                Some(m) => {
                    TypeBinding::ConstrainHead(*dst, TypeHead::Indexed(Indexed::Ref(m)), vec![cur])
                }
                None => TypeBinding::Same(cur, *dst),
            };
            LayerResult::Matched(MatchedAdaptation {
                grade: Grade::Identity,
                steps: build_steps(&[]),
                cast_steps: Vec::new(),
                bindings: vec![binding],
            })
        }
        Template::Head(target_head, target_parts) => {
            // 1. Exact identity head match.
            if src_head == *target_head && src_parts.len() == target_parts.len() {
                let outer_may_transform = (policy.coercion && src_head.is_ref())
                    || (policy.casting && context.castings().has_casting_to(*target_head));
                let mut bindings = Vec::new();
                match match_children(
                    src_parts,
                    target_parts,
                    outer_may_transform,
                    read,
                    context,
                    &mut bindings,
                ) {
                    ChildStep::Ok => {
                        return LayerResult::Matched(MatchedAdaptation {
                            grade: Grade::Identity,
                            steps: build_steps(&[]),
                            cast_steps: Vec::new(),
                            bindings,
                        });
                    }
                    ChildStep::Waiting => return LayerResult::Waiting,
                    ChildStep::Error(err) => return LayerResult::Error(err),
                    ChildStep::Failed(reason) => {
                        if let Some(log) = attempts.as_deref_mut() {
                            log.push(AdjustmentAttempt {
                                steps: build_steps(&[]).into(),
                                outcome: AttemptOutcome::Rejected(reason),
                            });
                        }
                    }
                }
            }

            // 2. Built-in coercions.
            if policy.coercion {
                match try_coercion(
                    src_head,
                    src_parts,
                    *target_head,
                    target_parts,
                    &build_steps,
                    read,
                    context,
                ) {
                    CoercionResult::Matched(matched) => return LayerResult::Matched(matched),
                    CoercionResult::Waiting => return LayerResult::Waiting,
                    CoercionResult::Error(err) => return LayerResult::Error(err),
                    CoercionResult::None => {}
                }
            }

            // 3. Declared castings (O(1)-indexed simple-path search binding type
            //    parameters directly to original graph classes).
            if policy.casting && !context.castings().is_empty() {
                let chains = match find_casting_chains_from_class(
                    cur, src_head, src_parts, autoref, target, read, context,
                ) {
                    CastSearch::Waiting => return LayerResult::Waiting,
                    CastSearch::Error(err) => return LayerResult::Error(err),
                    CastSearch::Found(chains) => chains,
                };
                match chains.as_slice() {
                    [] => {}
                    [only] => {
                        let mut extra = Vec::with_capacity(
                            usize::from(only.leading_mut_to_shared) + only.steps.len(),
                        );
                        if only.leading_mut_to_shared {
                            extra.push(Step::Coercion(Coercion::MutToShared));
                        }
                        for step in &only.steps {
                            extra.push(Step::Casting {
                                cast: step.cast,
                                type_args: step.type_args.len(),
                            });
                        }
                        return LayerResult::Matched(MatchedAdaptation {
                            grade: Grade::Casting,
                            steps: build_steps(&extra),
                            cast_steps: only.steps.clone(),
                            bindings: vec![TypeBinding::Unify(only.result.clone(), target.clone())],
                        });
                    }
                    many => {
                        if let Some(log) = attempts.as_deref_mut() {
                            for chain in many {
                                let mut extra = Vec::new();
                                if chain.leading_mut_to_shared {
                                    extra.push(Step::Coercion(Coercion::MutToShared));
                                }
                                for step in &chain.steps {
                                    extra.push(Step::Casting {
                                        cast: step.cast,
                                        type_args: step.type_args.len(),
                                    });
                                }
                                log.push(AdjustmentAttempt {
                                    steps: build_steps(&extra).into(),
                                    outcome: AttemptOutcome::Matched {
                                        grade: Grade::Casting,
                                    },
                                });
                            }
                        }
                        return LayerResult::Ambiguous;
                    }
                }
            }

            if let Some(log) = attempts {
                log.push(AdjustmentAttempt {
                    steps: build_steps(&[]).into(),
                    outcome: AttemptOutcome::Rejected(MismatchReason::IncompatibleHeads {
                        source: src_head,
                        target: *target_head,
                    }),
                });
            }
            LayerResult::NoMatch
        }
    }
}

enum ChildStep {
    Ok,
    Waiting,
    Failed(MismatchReason),
    Error(ErrorId),
}

fn match_children<'g, R>(
    src_parts: &[ClassId],
    target_parts: &[Template],
    outer_may_transform: bool,
    read: &mut R,
    context: &Context,
    bindings: &mut Vec<TypeBinding>,
) -> ChildStep
where
    R: Read<'g, super::Acvus>,
{
    for (src_part, target_part) in src_parts.iter().zip(target_parts) {
        match match_class_to_template(
            *src_part,
            target_part,
            outer_may_transform,
            read,
            context,
            bindings,
        ) {
            ChildStep::Ok => {}
            other => return other,
        }
    }
    ChildStep::Ok
}

fn match_class_to_template<'g, R>(
    src: ClassId,
    target: &Template,
    outer_may_transform: bool,
    read: &mut R,
    context: &Context,
    bindings: &mut Vec<TypeBinding>,
) -> ChildStep
where
    R: Read<'g, super::Acvus>,
{
    match target {
        Template::Param(index) => {
            bindings.push(TypeBinding::Unify(
                Template::Param(*index),
                Template::Class(src),
            ));
            ChildStep::Ok
        }
        Template::Class(dst) => {
            if is_parameter(read, src, context) && !is_parameter(read, *dst, context) {
                return ChildStep::Waiting;
            }
            bindings.push(TypeBinding::Same(src, *dst));
            ChildStep::Ok
        }
        Template::Head(target_head, target_parts) => match read.quotient(src) {
            None => {
                let info = inspect_class_domains(read, src, context);
                let is_param = info.effective.is_some_and(EffectiveDomain::is_parameter);
                if info.is_detach
                    || is_param
                    || (outer_may_transform && has_coercion_from_other_head(*target_head))
                {
                    return ChildStep::Waiting;
                }
                if !info
                    .effective
                    .is_some_and(|eff| eff.accepts(*target_head, context))
                {
                    return ChildStep::Failed(MismatchReason::DomainIncompatible {
                        domains: collect_type_domains(read, src).into(),
                        target: *target_head,
                    });
                }
                bindings.push(TypeBinding::Unify(Template::Class(src), target.clone()));
                ChildStep::Ok
            }
            Some((Quotient::Error(err), _)) => ChildStep::Error(*err),
            Some((Quotient::Type(src_head), src_parts)) => {
                let src_head = *src_head;
                let src_parts: Vec<ClassId> = src_parts.to_vec();
                if src_head == TypeHead::Bottom {
                    return ChildStep::Ok;
                }
                if src_head != *target_head {
                    return ChildStep::Failed(MismatchReason::IncompatibleHeads {
                        source: src_head,
                        target: *target_head,
                    });
                }
                if src_parts.len() != target_parts.len() {
                    return ChildStep::Failed(MismatchReason::ArityMismatch {
                        expected: target_parts.len(),
                        actual: src_parts.len(),
                    });
                }
                match_children(&src_parts, target_parts, false, read, context, bindings)
            }
            Some((Quotient::Adjustment(_) | Quotient::Applied(_), _)) => {
                ChildStep::Failed(MismatchReason::UndecidedSource)
            }
        },
    }
}

enum CoercionResult {
    Matched(MatchedAdaptation),
    Waiting,
    Error(ErrorId),
    None,
}

#[allow(clippy::too_many_arguments)]
fn try_coercion<'g, R, F>(
    src_head: TypeHead,
    src_parts: &[ClassId],
    target_head: TypeHead,
    target_parts: &[Template],
    build_steps: &F,
    read: &mut R,
    context: &Context,
) -> CoercionResult
where
    R: Read<'g, super::Acvus>,
    F: Fn(&[Step]) -> Vec<Step>,
{
    match (src_head, target_head) {
        (TypeHead::Indexed(Indexed::Ref(src_mut)), TypeHead::Indexed(Indexed::Ref(target_mut))) => {
            if src_mut == Mutability::Shared && target_mut == Mutability::Mut {
                return CoercionResult::None;
            }
            let ([src_inner], [target_inner]) = (src_parts, target_parts) else {
                return CoercionResult::None;
            };
            let mut_step = (src_mut == Mutability::Mut && target_mut == Mutability::Shared)
                .then_some(Step::Coercion(Coercion::MutToShared));

            // Array-to-slice unsizing: `&[T; n] -> &[T]`, `&mut [T; n] -> &mut [T]` / `&[T]`.
            if let Template::Head(TypeHead::Exact(Exact::Slice), slice_parts) = target_inner
                && let [slice_elem] = slice_parts.as_ref()
            {
                match read.quotient(*src_inner) {
                    None => return CoercionResult::Waiting,
                    Some((Quotient::Error(err), _)) => return CoercionResult::Error(*err),
                    Some((Quotient::Type(TypeHead::Exact(Exact::Array(_))), arr_parts)) => {
                        let [arr_elem] = arr_parts else {
                            return CoercionResult::None;
                        };
                        let arr_elem = *arr_elem;
                        let mut extra = Vec::with_capacity(2);
                        if let Some(step) = mut_step {
                            extra.push(step);
                        }
                        extra.push(Step::Coercion(Coercion::ArrayToSlice(target_mut)));
                        let mut bindings = Vec::new();
                        return match match_class_to_template(
                            arr_elem,
                            slice_elem,
                            false,
                            read,
                            context,
                            &mut bindings,
                        ) {
                            ChildStep::Ok => CoercionResult::Matched(MatchedAdaptation {
                                grade: Grade::Coercion,
                                steps: build_steps(&extra),
                                cast_steps: Vec::new(),
                                bindings,
                            }),
                            ChildStep::Waiting => CoercionResult::Waiting,
                            ChildStep::Error(err) => CoercionResult::Error(err),
                            ChildStep::Failed(_) => CoercionResult::None,
                        };
                    }
                    Some(_) => {}
                }
            }

            if let Some(step) = mut_step {
                let mut bindings = Vec::new();
                return match match_class_to_template(
                    *src_inner,
                    target_inner,
                    false,
                    read,
                    context,
                    &mut bindings,
                ) {
                    ChildStep::Ok => CoercionResult::Matched(MatchedAdaptation {
                        grade: Grade::Coercion,
                        steps: build_steps(&[step]),
                        cast_steps: Vec::new(),
                        bindings,
                    }),
                    ChildStep::Waiting => CoercionResult::Waiting,
                    ChildStep::Error(err) => CoercionResult::Error(err),
                    ChildStep::Failed(_) => CoercionResult::None,
                };
            }
            CoercionResult::None
        }

        // Name-set coercions: ObjectNarrow (sup -> sub), EnumWiden / ErrorWiden (sub -> sup).
        (
            TypeHead::Indexed(Indexed::Object(src_set)),
            TypeHead::Indexed(Indexed::Object(target_set)),
        ) if src_set != target_set && context.is_subset(target_set, src_set) => {
            try_name_set_coercion(
                src_set,
                src_parts,
                target_set,
                target_parts,
                true,
                Coercion::ObjectNarrow,
                build_steps,
                read,
                context,
            )
        }
        (
            TypeHead::Indexed(Indexed::Enum(src_name, src_set)),
            TypeHead::Indexed(Indexed::Enum(target_name, target_set)),
        ) if src_name == target_name
            && src_set != target_set
            && context.is_subset(src_set, target_set) =>
        {
            try_name_set_coercion(
                src_set,
                src_parts,
                target_set,
                target_parts,
                false,
                Coercion::EnumWiden,
                build_steps,
                read,
                context,
            )
        }
        (
            TypeHead::Indexed(Indexed::ErrorVariants(src_set)),
            TypeHead::Indexed(Indexed::ErrorVariants(target_set)),
        ) if src_set != target_set && context.is_subset(src_set, target_set) => {
            try_name_set_coercion(
                src_set,
                src_parts,
                target_set,
                target_parts,
                false,
                Coercion::ErrorWiden,
                build_steps,
                read,
                context,
            )
        }
        _ => CoercionResult::None,
    }
}

/// Shared matcher for `ObjectNarrow`, `EnumWiden`, and `ErrorWiden`.
#[allow(clippy::too_many_arguments)]
fn try_name_set_coercion<'g, R, F>(
    src_set: super::NameSetId,
    src_parts: &[ClassId],
    target_set: super::NameSetId,
    target_parts: &[Template],
    narrow: bool,
    coercion: Coercion,
    build_steps: &F,
    read: &mut R,
    context: &Context,
) -> CoercionResult
where
    R: Read<'g, super::Acvus>,
    F: Fn(&[Step]) -> Vec<Step>,
{
    let (src_names, target_names) = (context.names(src_set), context.names(target_set));
    let mut bindings = Vec::new();
    if narrow {
        for (name, target_part) in target_names.iter().zip(target_parts) {
            let Ok(src_idx) = src_names.binary_search(name) else {
                return CoercionResult::None;
            };
            match match_class_to_template(
                src_parts[src_idx],
                target_part,
                false,
                read,
                context,
                &mut bindings,
            ) {
                ChildStep::Ok => {}
                ChildStep::Waiting => return CoercionResult::Waiting,
                ChildStep::Error(err) => return CoercionResult::Error(err),
                ChildStep::Failed(_) => return CoercionResult::None,
            }
        }
    } else {
        for (name, src_part) in src_names.iter().zip(src_parts) {
            let Ok(target_idx) = target_names.binary_search(name) else {
                return CoercionResult::None;
            };
            match match_class_to_template(
                *src_part,
                &target_parts[target_idx],
                false,
                read,
                context,
                &mut bindings,
            ) {
                ChildStep::Ok => {}
                ChildStep::Waiting => return CoercionResult::Waiting,
                ChildStep::Error(err) => return CoercionResult::Error(err),
                ChildStep::Failed(_) => return CoercionResult::None,
            }
        }
    }
    CoercionResult::Matched(MatchedAdaptation {
        grade: Grade::Coercion,
        steps: build_steps(&[Step::Coercion(coercion)]),
        cast_steps: Vec::new(),
        bindings,
    })
}

/// Error-wrapping adaptation (`?`): maps `src` into `ErrorVariants` (nominal
/// types), pass-through (`ErrorVariants` / `!`), or `Exact::Error` (anonymous).
fn match_error_wrap<'g, R>(
    src: ClassId,
    target: &Template,
    dst_class: Option<ClassId>,
    read: &mut R,
    stage: Stage,
    context: &mut Context,
    mut attempts: Option<&mut Vec<AdjustmentAttempt>>,
) -> MatchOutcome
where
    R: Read<'g, super::Acvus>,
{
    let src = read.find(src);
    let head = match read.quotient(src) {
        Some((Quotient::Error(err), _)) => return MatchOutcome::Error(*err),
        Some((Quotient::Type(head), _)) => *head,
        Some((Quotient::Adjustment(_) | Quotient::Applied(_), _)) => {
            if let Some(log) = attempts.as_deref_mut() {
                log.push(AdjustmentAttempt {
                    steps: Box::new([]),
                    outcome: AttemptOutcome::Rejected(MismatchReason::UndecidedSource),
                });
            }
            return MatchOutcome::Failed;
        }
        None => {
            if stage == Stage::Infer || is_parameter(read, src, context) {
                return MatchOutcome::Waiting;
            }
            if let Some(log) = attempts {
                log.push(AdjustmentAttempt {
                    steps: Box::new([]),
                    outcome: AttemptOutcome::Rejected(MismatchReason::UndecidedSource),
                });
            }
            return MatchOutcome::Failed;
        }
    };

    if head == TypeHead::Bottom {
        return MatchOutcome::Matched(MatchedAdaptation {
            grade: Grade::Coercion,
            steps: vec![Step::Coercion(Coercion::Never)],
            cast_steps: Vec::new(),
            bindings: Vec::new(),
        });
    }

    if matches!(head, TypeHead::Indexed(Indexed::ErrorVariants(_))) {
        let binding = match dst_class {
            Some(dst) => TypeBinding::Same(src, dst),
            None => TypeBinding::Unify(Template::Class(src), target.clone()),
        };
        return MatchOutcome::Matched(MatchedAdaptation {
            grade: Grade::Identity,
            steps: Vec::new(),
            cast_steps: Vec::new(),
            bindings: vec![binding],
        });
    }

    let (wrapped_head, step) = match head.nominal_name() {
        Some(qref) => {
            let set = context.name_set([qref.name]);
            (
                TypeHead::Indexed(Indexed::ErrorVariants(set)),
                Step::WrapErrorVariant(qref.name),
            )
        }
        None => (TypeHead::Exact(Exact::Error), Step::WrapAnonymousError),
    };

    let binding = match dst_class {
        Some(dst) => TypeBinding::ConstrainHead(dst, wrapped_head, vec![src]),
        None => TypeBinding::Unify(
            Template::Head(wrapped_head, Box::new([Template::Class(src)])),
            target.clone(),
        ),
    };

    MatchOutcome::Matched(MatchedAdaptation {
        grade: Grade::Coercion,
        steps: vec![step],
        cast_steps: Vec::new(),
        bindings: vec![binding],
    })
}

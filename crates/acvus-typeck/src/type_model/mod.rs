//! The Acvus type system, built on top of [`crate::Solver`] via [`TypeModel`].
//!
//! No syntactic concepts (`call`, `receiver`, `method`, `let`, `if`, `return`)
//! exist here: the AST builder lowers syntactic contexts into pure type-domain
//! vertices, declared signature sets, boundary adaptations (`Adapt`), one-way
//! detachments (`Detach`, for `as _`), and signature/overload applications
//! (`Apply`).
//!
//! A lexical scope is the program's too. Whoever builds the graph names each
//! scope ([`ScopeId`]), says which it is directly within, and gives every
//! vertex the scope it is written in. The model makes no scope, and asks only
//! which is within which.

mod adapt;
mod casting;
mod context;
mod domain;
mod exact;
mod head;
mod indexed;
mod instance;
mod quotient;
mod signature;
mod type_error;
mod type_graph;
mod where_clause;

use std::collections::{HashMap, HashSet};

pub use adapt::{AdaptCursor, AdaptPolicy, Coercion, Grade, MatchOutcome, Step, TypeBinding};
pub use casting::{CastDecl, CastId, CastingTable, CastingTableBuilder};
pub use context::{
    AdjustmentId, AppliedId, BrandId, Context, ErrorId, NameSetId, OpenId, ScopeId, SigId,
};
pub use domain::{Domain, EffectiveDomain, EffectiveKind, IntRange, TypeDomain, TypeSlot};
pub use exact::{Exact, Scalar};
pub use head::{JoinError, TypeHead};
pub use indexed::{Indexed, Mutability};
pub use instance::Instance;
pub use quotient::{Applied, Quotient};
pub use signature::{Candidate, CandidateId, Signature, Template, WhereRequirement};
pub use type_error::{
    AdjustmentAttempt, AttemptOutcome, CandidateArgReport, CandidateArgResult, CandidateReport,
    ClassSnapshot, ErrorRecord, MismatchReason, SelectionFailure, TypeError, TypeEvidence,
};
pub use type_graph::{Resolved, TypeGraph};
pub use where_clause::{WhereClause, WhereClauseKind, WhereOrigin};

use adapt::{
    AtFixpoint, MatchedAdaptation, collect_type_domains, inspect_class_domains, is_parameter,
    match_adaptation, match_adaptation_readonly, target_from_class,
};
use casting::CastStepMatch;
use instance::{
    ActiveReq, AdaptTask, ApplyTask, ChosenCandidate, HoleSlice, InstanceKind, OpenConstraint,
};

use crate::{
    ClassId, Decided, Generalized, Held, Instantiated, Node, Read, Same, Stage, TypeModel,
};

/// The Acvus [`TypeModel`] implementation.
pub struct Acvus;

impl TypeModel for Acvus {
    type Domain = Domain;
    type Quotient = Quotient;
    type Signature = Signature;
    type Instance = Instance;
    type WhereClause = WhereClause;
    type Context = Context;

    fn decide<'g, N>(
        nodes: N,
        where_clause: Option<Self::WhereClause>,
        stage: Stage,
        context: &mut Self::Context,
    ) -> Option<Decided<Self::Quotient>>
    where
        N: Iterator<Item = Held<'g, Self>>,
        Self: 'g,
    {
        decide_class(nodes, where_clause, stage, context)
    }

    fn instantiate<'g, S, R>(
        so_far: Self::Instance,
        signatures: S,
        holes: &[ClassId],
        read: &mut R,
        stage: Stage,
        context: &mut Self::Context,
    ) -> Instantiated<Self>
    where
        S: Iterator<Item = (ClassId, &'g Self::Signature)>,
        R: Read<'g, Self>,
        Self: 'g,
    {
        instantiate_class(so_far, signatures, holes, read, stage, context)
    }

    fn generalize<'g, I, R>(
        so_far: Self::Signature,
        instances: I,
        read: &mut R,
        stage: Stage,
        context: &mut Self::Context,
    ) -> Generalized<Self::Signature>
    where
        I: Iterator<Item = &'g Self::Instance>,
        R: Read<'g, Self>,
        Self: 'g,
    {
        generalize_class(so_far, instances, read, stage, context)
    }
}

// ============================================================================
// 1. decide (borrowing fast path; error payloads allocated only on failure)
// ============================================================================

fn decide_class<'g, N>(
    nodes: N,
    where_clause: Option<WhereClause>,
    stage: Stage,
    context: &mut Context,
) -> Option<Decided<Quotient>>
where
    N: Iterator<Item = Held<'g, Acvus>>,
{
    let mut errors: Vec<ErrorId> = Vec::new();
    let mut type_entries: Vec<(TypeHead, &[ClassId], Option<WhereOrigin>)> = Vec::new();
    let mut decisions: Vec<(Quotient, &[ClassId])> = Vec::new();
    let mut effective = Some(EffectiveDomain::default());
    let mut raw_domains: Vec<TypeSlot> = Vec::new();
    let mut has_task_domain = false;

    for Held { node, parts } in nodes {
        match node {
            Node::Value(Quotient::Error(err)) => errors.push(*err),
            Node::Value(Quotient::Type(head)) => type_entries.push((*head, parts, None)),
            Node::Value(q @ (Quotient::Adjustment(_) | Quotient::Applied(_))) => {
                decisions.push((*q, parts));
            }
            Node::Domain(Domain::Type(slot)) => {
                effective = effective.and_then(|e| e.intersect_with(*slot, context));
                if slot.domain != TypeDomain::Any || slot.is_parameter {
                    raw_domains.push(*slot);
                }
            }
            Node::Domain(Domain::Detach(scope)) => {
                effective = effective.map(|e| e.place(*scope, context));
                has_task_domain = true;
            }
            Node::Domain(Domain::Declared(_) | Domain::Decision) => {
                has_task_domain = true;
            }
        }
    }

    if let Some(ref clause) = where_clause {
        match &clause.kind {
            WhereClauseKind::Same => {}
            WhereClauseKind::Type(head, parts) => {
                type_entries.push((*head, parts.as_slice(), Some(clause.origin)));
            }
            WhereClauseKind::ResolveAdjustment(id, parts) => {
                decisions.push((Quotient::Adjustment(*id), parts.as_slice()));
            }
            WhereClauseKind::ResolveApplied(id, parts) => {
                decisions.push((Quotient::Applied(*id), parts.as_slice()));
            }
            WhereClauseKind::Fail(err) => errors.push(*err),
        }
    }

    // 1. Error absorption (order-independent merge).
    if !errors.is_empty() {
        let merged = context.merge_errors(stage, &errors);
        return Some(Decided {
            quotient: Quotient::Error(merged),
            parts: Vec::new(),
        });
    }

    // 2. Decision quotients (`Adjustment` / `Applied`).
    if !decisions.is_empty() {
        if !type_entries.is_empty() {
            let mut quotients: Vec<Quotient> = decisions.iter().map(|(q, _)| *q).collect();
            quotients.extend(type_entries.iter().map(|(h, _, _)| Quotient::Type(*h)));
            let err = context.record_error(
                stage,
                TypeError::KindConflict {
                    quotients: quotients.into(),
                    where_clause,
                },
            );
            return Some(Decided {
                quotient: Quotient::Error(err),
                parts: Vec::new(),
            });
        }
        let (first_q, first_parts) = decisions[0];
        if !decisions
            .iter()
            .all(|(q, parts)| *q == first_q && parts.len() == first_parts.len())
        {
            let quotients: Box<[Quotient]> = decisions.iter().map(|(q, _)| *q).collect();
            let err = context.record_error(
                stage,
                TypeError::KindConflict {
                    quotients,
                    where_clause,
                },
            );
            return Some(Decided {
                quotient: Quotient::Error(err),
                parts: Vec::new(),
            });
        }
        let merged_parts = if decisions.len() == 1 {
            first_parts.iter().copied().map(Same::from).collect()
        } else {
            let mut buckets: Vec<Vec<ClassId>> = vec![Vec::new(); first_parts.len()];
            for (_, parts) in &decisions {
                for (bucket, part) in buckets.iter_mut().zip(*parts) {
                    bucket.push(*part);
                }
            }
            buckets
                .into_iter()
                .map(|b| Same::of(b).expect("non-empty"))
                .collect()
        };
        return Some(Decided {
            quotient: first_q,
            parts: merged_parts,
        });
    }

    // 3. Domain intersection violation.
    let Some(effective) = effective else {
        let found = type_entries
            .first()
            .map(|(head, parts, from_where)| TypeEvidence {
                head: *head,
                parts: (*parts).into(),
                from_where: *from_where,
            });
        let err = context.record_error(
            stage,
            TypeError::DomainViolation {
                domains: raw_domains.into(),
                found,
                where_clause,
            },
        );
        return Some(Decided {
            quotient: Quotient::Error(err),
            parts: Vec::new(),
        });
    };

    // 4. The type inputs are one type when they are one head: a quotient is
    // never another value later. What flows into a place is joined by the
    // instance of the place, which says the one head.
    if !type_entries.is_empty() {
        let (head, first_parts, _) = type_entries[0];
        let valid_arity = match head {
            TypeHead::Bottom => first_parts.is_empty(),
            TypeHead::Exact(e) => e.fixed_arity().is_none_or(|n| n == first_parts.len()),
            TypeHead::Indexed(Indexed::Ref(_)) => first_parts.len() == 1,
            TypeHead::Indexed(i) => i
                .name_set()
                .is_none_or(|s| context.names(s).len() == first_parts.len()),
        };
        let others = &type_entries[1..];
        let is_one_head = others
            .iter()
            .all(|(other, parts, _)| *other == head && parts.len() == first_parts.len());
        let one_type = if !is_one_head {
            Err(JoinError::DifferentConstructors)
        } else if !valid_arity {
            Err(JoinError::ArityMismatch)
        } else {
            // One head has its parts at the same places: each place is one class.
            let lined_up = first_parts.iter().enumerate().map(|(at, first)| Same {
                first: *first,
                rest: others.iter().map(|(_, parts, _)| parts[at]).collect(),
            });
            Ok((head, lined_up.collect::<Vec<Same>>()))
        };

        return match one_type {
            Ok((head, parts)) if effective.accepts(head, context) => Some(Decided {
                quotient: Quotient::Type(head),
                parts,
            }),
            Ok((head, parts)) => {
                let err = context.record_error(
                    stage,
                    TypeError::DomainViolation {
                        domains: raw_domains.into(),
                        found: Some(TypeEvidence {
                            head,
                            parts: parts.iter().map(|s| s.first).collect(),
                            from_where: where_clause.as_ref().map(|w| w.origin),
                        }),
                        where_clause,
                    },
                );
                Some(Decided {
                    quotient: Quotient::Error(err),
                    parts: Vec::new(),
                })
            }
            Err(_) => {
                let types: Box<[TypeEvidence]> = type_entries
                    .iter()
                    .map(|(head, parts, from_where)| TypeEvidence {
                        head: *head,
                        parts: (*parts).into(),
                        from_where: *from_where,
                    })
                    .collect();
                let err = context.record_error(
                    stage,
                    TypeError::ConstructorConflict {
                        types,
                        domains: raw_domains.into(),
                        where_clause,
                    },
                );
                Some(Decided {
                    quotient: Quotient::Error(err),
                    parts: Vec::new(),
                })
            }
        };
    }

    // 5. Fixpoint defaults for valueless type classes.
    if stage == Stage::Fixpoint && !has_task_domain {
        if let Some(default_head) = effective.default_head() {
            return Some(Decided {
                quotient: Quotient::Type(default_head),
                parts: Vec::new(),
            });
        }
        if !effective.is_parameter()
            && matches!(
                effective.kind,
                EffectiveKind::Integer(_) | EffectiveKind::Brand
            )
        {
            let err = context.record_error(
                stage,
                TypeError::Undecided {
                    domains: raw_domains.into(),
                    where_clause,
                },
            );
            return Some(Decided {
                quotient: Quotient::Error(err),
                parts: Vec::new(),
            });
        }
    }

    None
}

// ============================================================================
// 2. generalize
// ============================================================================

/// The signature of the class that is asked about.
///
/// A declared vertex is its candidates. A function type is generalized: where
/// it is a lambda, which its instance says, over what is of the body, with
/// what the vertices below it hold open. Any other class is itself, or, where
/// an instance of it is made with a constraint still open, what that holds
/// open: for the lambda above.
fn generalize_class<'g, I, R>(
    _so_far: Signature,
    instances: I,
    read: &mut R,
    _stage: Stage,
    context: &mut Context,
) -> Generalized<Signature>
where
    I: Iterator<Item = &'g Instance>,
    R: Read<'g, Acvus>,
{
    let class = read.class();
    let (mut open, mut lifted, mut body) = (Vec::new(), Vec::new(), None);
    for instance in instances {
        open.extend(instance.open_constraints());
        if let InstanceKind::Lambda {
            body: of,
            lifted: held,
        } = &instance.kind
        {
            body = Some(*of);
            lifted.extend(held.iter().copied());
        }
    }
    let declared = read.nodes(class).find_map(|held| match held.node {
        Node::Domain(Domain::Declared(sig_id)) => Some(*sig_id),
        _ => None,
    });
    if let Some(sig_id) = declared {
        return Generalized::Ready(Signature::Candidates(sig_id));
    }
    let signature = match read.quotient(class) {
        Some((Quotient::Type(TypeHead::Exact(Exact::Fn(_))), fn_parts)) => {
            let fn_parts: Vec<ClassId> = fn_parts.to_vec();
            let held = lifted.iter().flat_map(|id| context.open(*id));
            let held: Vec<OpenConstraint> = held.cloned().collect();
            let candidate = generalize_lambda(class, &fn_parts, body, held, read, context);
            Signature::Candidates(context.add_candidates([candidate]))
        }
        _ if open.is_empty() => Signature::Value(class),
        _ => Signature::Open(context.add_open(open)),
    };
    Generalized::Ready(signature)
}

/// Whether the class of `id` is `body`'s own: it has no quotient, and is of
/// `body` or of a scope within it. What is written outside the body, or is
/// one class with something that is, is not.
fn is_own<'g, R>(read: &mut R, id: ClassId, body: ScopeId, context: &Context) -> bool
where
    R: Read<'g, Acvus>,
{
    if read.quotient(id).is_some() {
        return false;
    }
    let scope = inspect_class_domains(read, id, context)
        .effective
        .and_then(EffectiveDomain::scope);
    scope.is_some_and(|scope| context.scope_contains(body, scope))
}

/// Makes a [`Candidate`] of the function type `fn_class`, a lambda whose body
/// is `body` where it is one.
///
/// A lambda generalizes what is its body's own ([`is_own`]) among what its
/// type reaches and what the constraints it takes on are about: those of
/// `held`, which the vertices below it hold open, that are about a class it
/// generalizes, each a [`WhereRequirement`]. Everything else a requirement
/// is about is captured, and is the one class for every use. A function type
/// that is the lambda of no body generalizes nothing.
fn generalize_lambda<'g, R>(
    fn_class: ClassId,
    fn_parts: &[ClassId],
    body: Option<ScopeId>,
    held: Vec<OpenConstraint>,
    read: &mut R,
    context: &Context,
) -> Candidate
where
    R: Read<'g, Acvus>,
{
    let mut generalized: Vec<ClassId> = Vec::new();
    let mut gen_index: HashMap<ClassId, usize> = HashMap::new();

    // Takes what is the body's own among what `roots` reach.
    let take = |roots: &[ClassId],
                read: &mut R,
                generalized: &mut Vec<ClassId>,
                gen_index: &mut HashMap<ClassId, usize>| {
        let Some(body) = body else {
            return;
        };
        for class in reach(read, roots) {
            if !gen_index.contains_key(&class) && is_own(read, class, body, context) {
                gen_index.insert(class, generalized.len());
                generalized.push(class);
            }
        }
    };
    take(fn_parts, read, &mut generalized, &mut gen_index);

    // A constraint that is about a class that is generalized is taken on,
    // and what it is about is generalized in turn, until none is left that
    // is. Two that are of the same classes are one.
    let mut seen: HashSet<OpenConstraint> = HashSet::new();
    let mut held: Vec<OpenConstraint> = held
        .into_iter()
        .map(|constraint| constraint.found(read))
        .filter(|constraint| seen.insert(constraint.clone()))
        .collect();
    let mut lifted: Vec<OpenConstraint> = Vec::new();
    loop {
        let mut next = None;
        for (at, constraint) in held.iter().enumerate() {
            let about = reach(read, &constraint.classes());
            if about.iter().any(|class| gen_index.contains_key(class)) {
                next = Some(at);
                break;
            }
        }
        let Some(at) = next else {
            break;
        };
        let constraint = held.swap_remove(at);
        take(
            &constraint.classes(),
            read,
            &mut generalized,
            &mut gen_index,
        );
        lifted.push(constraint);
    }

    // A use has a class of its own for each class that is generalized, made
    // with what that class may be.
    let type_params: Box<[TypeDomain]> = generalized
        .iter()
        .map(|class| {
            let effective = inspect_class_domains(read, *class, context).effective;
            effective.map_or(TypeDomain::Any, |effective| effective.kind.domain())
        })
        .collect();

    let (ret_class, param_classes) = fn_parts
        .split_last()
        .expect("Exact::Fn always has at least a return part");

    let params: Box<[Template]> = param_classes
        .iter()
        .map(|p| class_to_template(*p, &gen_index, read, &mut HashSet::new()))
        .collect();
    let ret = class_to_template(*ret_class, &gen_index, read, &mut HashSet::new());

    let where_clauses: Box<[WhereRequirement]> = lifted
        .into_iter()
        .map(|constraint| match constraint {
            OpenConstraint::Apply {
                label,
                sigs,
                args,
                ret,
            } => WhereRequirement::Apply {
                label,
                candidates: sigs,
                args: args
                    .iter()
                    .map(|(arg, policy)| {
                        (
                            class_to_template(*arg, &gen_index, read, &mut HashSet::new()),
                            *policy,
                        )
                    })
                    .collect(),
                ret: class_to_template(ret, &gen_index, read, &mut HashSet::new()),
            },
            OpenConstraint::Adapt { src, dst, policy } => WhereRequirement::Adapt {
                src: class_to_template(src, &gen_index, read, &mut HashSet::new()),
                dst: class_to_template(dst, &gen_index, read, &mut HashSet::new()),
                policy,
            },
        })
        .collect();

    Candidate {
        id: CandidateId(u32::try_from(fn_class.index()).expect("class id fits in u32")),
        name: None,
        type_params,
        params,
        ret,
        where_clauses,
    }
}

fn reach<'g, R>(read: &mut R, roots: &[ClassId]) -> Vec<ClassId>
where
    R: Read<'g, Acvus>,
{
    let mut reached = Vec::new();
    let mut seen = HashSet::new();
    let mut stack: Vec<ClassId> = roots.iter().rev().copied().collect();
    while let Some(id) = stack.pop() {
        let class = read.find(id);
        if !seen.insert(class) {
            continue;
        }
        reached.push(class);
        if let Some((Quotient::Type(_), parts)) = read.quotient(class) {
            let parts: Vec<ClassId> = parts.to_vec();
            stack.extend(parts.into_iter().rev());
        }
    }
    reached
}

fn class_to_template<'g, R>(
    id: ClassId,
    gen_index: &HashMap<ClassId, usize>,
    read: &mut R,
    visiting: &mut HashSet<ClassId>,
) -> Template
where
    R: Read<'g, Acvus>,
{
    let class = read.find(id);
    if let Some(&index) = gen_index.get(&class) {
        return Template::Param(index);
    }
    if !visiting.insert(class) {
        return Template::Class(class);
    }
    let result = match read.quotient(class) {
        Some((Quotient::Type(head), parts)) => {
            let head = *head;
            let parts: Vec<ClassId> = parts.to_vec();
            let children: Box<[Template]> = parts
                .iter()
                .map(|part| class_to_template(*part, gen_index, read, visiting))
                .collect();
            if children.iter().any(Template::has_param) {
                Template::Head(head, children)
            } else {
                Template::Class(class)
            }
        }
        _ => Template::Class(class),
    };
    visiting.remove(&class);
    result
}

// ============================================================================
// 3. instantiate (unified `AdaptTask`, single-node `Detach`, unified `ApplyTask`)
// ============================================================================

fn instantiate_class<'g, S, R>(
    mut instance: Instance,
    signatures: S,
    holes: &[ClassId],
    read: &mut R,
    stage: Stage,
    context: &mut Context,
) -> Instantiated<Acvus>
where
    S: Iterator<Item = (ClassId, &'g Signature)>,
    R: Read<'g, Acvus>,
{
    let me = read.class();
    let signatures: Vec<(ClassId, &'g Signature)> = signatures.collect();
    let signatures = signatures.into_iter();
    match instance.kind {
        InstanceKind::Adapt {
            ref mut task,
            scope,
        } => {
            let dst = task.dst;
            let origin = WhereOrigin::Adapt { vertex: me };
            let mut holes = Holes::new(holes, &mut instance.taken, scope);
            let mut where_clauses = Vec::new();
            let step = step_adapt_task(
                task,
                Some(me),
                origin,
                None,
                &mut holes,
                &mut where_clauses,
                read,
                stage,
                context,
            );
            let asked = holes.into_asked();
            match step {
                TaskStep::Done => Instantiated::Ready {
                    so_far: instance,
                    where_clauses,
                },
                TaskStep::Waiting => waiting(instance, asked, where_clauses, read, stage, context),
                TaskStep::Failed(err) => {
                    where_clauses.push((me.into(), WhereClause::fail(origin, err)));
                    where_clauses.push((dst.into(), WhereClause::fail(origin, err)));
                    Instantiated::Ready {
                        so_far: instance,
                        where_clauses,
                    }
                }
            }
        }
        InstanceKind::Detach => instantiate_detach(instance, me, signatures, read, stage),
        InstanceKind::Apply { .. } => {
            let sig_ids: Box<[SigId]> = signatures
                .filter_map(|(_, sig)| match sig {
                    Signature::Candidates(id) => Some(*id),
                    Signature::Value(_) | Signature::Open(_) => None,
                })
                .collect();
            instantiate_apply(instance, me, sig_ids, holes, read, stage, context)
        }
        InstanceKind::Place => {
            let origin = WhereOrigin::Adapt { vertex: me };
            let mut where_clauses = Vec::new();
            let mut heads: Vec<(TypeHead, &'g [ClassId])> = Vec::new();
            for (_, signature) in signatures {
                let Signature::Value(lower) = signature else {
                    continue;
                };
                match read.quotient(*lower) {
                    Some((Quotient::Type(head), parts)) => heads.push((*head, parts)),
                    Some((Quotient::Error(err), _)) => {
                        where_clauses.push((me.into(), WhereClause::fail(origin, *err)));
                    }
                    // While inferring, what has no value may yet have one.
                    None if stage == Stage::Infer => {
                        return Instantiated::Pending {
                            so_far: instance,
                            holes: Vec::new(),
                            where_clauses: Vec::new(),
                        };
                    }
                    // What has none by the fixpoint is one type with the
                    // place.
                    Some((Quotient::Adjustment(_) | Quotient::Applied(_), _)) | None => {
                        let same = Same {
                            first: me,
                            rest: vec![*lower],
                        };
                        where_clauses.push((same, WhereClause::same(origin)));
                    }
                }
            }
            // The place is the join of the values below it, all at once: each
            // keeps its own head.
            match TypeHead::join_with_parts(&heads, context) {
                Ok(_) if heads.is_empty() => {}
                Ok((head, parts)) => {
                    let firsts = parts.iter().map(|same| same.first).collect();
                    where_clauses.push((me.into(), WhereClause::head(origin, head, firsts)));
                    let lined_up = parts.into_iter().filter(|same| !same.rest.is_empty());
                    where_clauses.extend(lined_up.map(|same| (same, WhereClause::same(origin))));
                }
                // No head is above them all: the place is said to be each,
                // and fails to be one type, with all of them recorded.
                Err(_) => {
                    let each = heads.iter().map(|(head, parts)| {
                        (me.into(), WhereClause::head(origin, *head, parts.to_vec()))
                    });
                    where_clauses.extend(each);
                }
            }
            Instantiated::Ready {
                so_far: instance,
                where_clauses,
            }
        }
        InstanceKind::Lambda {
            lifted: ref mut held,
            ..
        } => {
            // A lambda takes what the vertices of its body hold open.
            *held = signatures
                .filter_map(|(_, signature)| match signature {
                    Signature::Open(open) => Some(*open),
                    Signature::Value(_) | Signature::Candidates(_) => None,
                })
                .collect();
            Instantiated::Ready {
                so_far: instance,
                where_clauses: Vec::new(),
            }
        }
    }
}

/// What a vertex whose task waits answers.
///
/// A constraint that is about a parameter is not decided in the body the
/// parameter is of: it is a requirement of the lambda. So once inferring is
/// at a fixpoint, an instance that holds such a constraint open is made with
/// it open: the signature of its vertex names it, and the lambda above takes
/// it. Any other instance that waits is not ready.
fn waiting<'g, R>(
    instance: Instance,
    asked: Vec<Domain>,
    where_clauses: Vec<(Same, WhereClause)>,
    read: &mut R,
    stage: Stage,
    context: &Context,
) -> Instantiated<Acvus>
where
    R: Read<'g, Acvus>,
{
    let is_of_parameter = |constraint: OpenConstraint, read: &mut R| {
        let about = reach(read, &constraint.classes());
        about
            .iter()
            .any(|class| is_parameter(read, *class, context))
    };
    let is_open_on_parameter = stage != Stage::Infer
        && asked.is_empty()
        && instance
            .open_constraints()
            .any(|constraint| is_of_parameter(constraint, read));
    if is_open_on_parameter {
        Instantiated::Ready {
            so_far: instance,
            where_clauses,
        }
    } else {
        Instantiated::Pending {
            so_far: instance,
            holes: asked,
            where_clauses,
        }
    }
}

/// Single-node `as _` detachment: copies the settled head and parts of the
/// upstream `Signature::Value(src)` directly onto `me` without unifying `src`
/// and `me` (blocking upper-bound back-propagation into `src`).
fn instantiate_detach<'g, S, R>(
    instance: Instance,
    me: ClassId,
    signatures: S,
    read: &mut R,
    stage: Stage,
) -> Instantiated<Acvus>
where
    S: Iterator<Item = (ClassId, &'g Signature)>,
    R: Read<'g, Acvus>,
{
    let Some(src) = signatures
        .filter_map(|(_, sig)| match sig {
            Signature::Value(class) => Some(*class),
            _ => None,
        })
        .next()
    else {
        return Instantiated::Ready {
            so_far: instance,
            where_clauses: Vec::new(),
        };
    };

    let origin = WhereOrigin::Detach {
        vertex: me,
        source: src,
    };

    match read.quotient(src) {
        Some((Quotient::Error(err), _)) => Instantiated::Ready {
            so_far: instance,
            where_clauses: vec![(me.into(), WhereClause::fail(origin, *err))],
        },
        Some((Quotient::Type(head), parts)) => {
            let (head, parts) = (*head, parts.to_vec());
            Instantiated::Ready {
                so_far: instance,
                where_clauses: vec![(me.into(), WhereClause::head(origin, head, parts))],
            }
        }
        // A source that has no value may yet have one: a literal takes its
        // default once the instances have nothing more to answer. At the
        // last fixpoint there is nothing to copy, and the two are one class.
        None if stage != Stage::AtLastFixpoint => Instantiated::Pending {
            so_far: instance,
            holes: Vec::new(),
            where_clauses: Vec::new(),
        },
        None => Instantiated::Ready {
            so_far: instance,
            where_clauses: vec![(
                Same {
                    first: me,
                    rest: vec![src],
                },
                WhereClause::same(origin),
            )],
        },
        Some((Quotient::Adjustment(_) | Quotient::Applied(_), _)) => Instantiated::Ready {
            so_far: instance,
            where_clauses: Vec::new(),
        },
    }
}

#[allow(clippy::too_many_arguments)]
fn instantiate_apply<'g, R>(
    mut instance: Instance,
    me: ClassId,
    sig_ids: Box<[SigId]>,
    holes: &[ClassId],
    read: &mut R,
    stage: Stage,
    context: &mut Context,
) -> Instantiated<Acvus>
where
    R: Read<'g, Acvus>,
{
    let InstanceKind::Apply {
        ref mut main,
        ref mut requirements,
        ref mut discharged_keys,
        scope,
    } = instance.kind
    else {
        unreachable!("what is instantiated as an application is written as one");
    };

    // Until a candidate is taken, the candidates are those below now.
    if main.chosen.is_none() && main.sigs != sig_ids {
        main.sigs = sig_ids;
    }

    let mut where_clauses: Vec<(Same, WhereClause)> = Vec::new();
    let mut holes = Holes::new(holes, &mut instance.taken, scope);
    let mut spawned: Vec<ActiveReq> = Vec::new();

    // Step 1: Main application task.
    let main_origin = WhereOrigin::Apply {
        vertex: me,
        candidate: main.chosen.as_ref().map(|c| c.candidate_id),
        name: main.chosen.as_ref().and_then(|c| c.candidate_name),
    };
    match step_apply_task(
        main,
        true,
        main_origin,
        None,
        &mut holes,
        &mut where_clauses,
        &mut spawned,
        read,
        stage,
        context,
    ) {
        TaskStep::Waiting => {
            let asked = holes.into_asked();
            return waiting(instance, asked, where_clauses, read, stage, context);
        }
        TaskStep::Failed(err) => {
            where_clauses.push((me.into(), WhereClause::fail(main_origin, err)));
            where_clauses.push((main.ret.into(), WhereClause::fail(main_origin, err)));
            return Instantiated::Ready {
                so_far: instance,
                where_clauses,
            };
        }
        TaskStep::Done => {}
    }

    // Step 2: Discharge the `where` requirements taken on in an earlier
    // answer, using the exact same `step_apply_task` / `step_adapt_task`
    // functions. One that is taken on in this answer is not among them: what
    // this answer says of the classes it is about is not in the graph yet.
    let chosen = main.chosen.as_ref().expect("main done implies chosen");
    let owner_id = chosen.candidate_id;
    let owner_name = chosen.candidate_name;
    let apply_origin = WhereOrigin::Apply {
        vertex: me,
        candidate: Some(owner_id),
        name: owner_name,
    };

    let mut any_waiting = false;
    let mut req_failure: Option<ErrorId> = None;

    for req in requirements.iter_mut() {
        match req {
            ActiveReq::Apply(task) => {
                if task.emitted {
                    continue;
                }
                let req_origin = WhereOrigin::Requirement {
                    vertex: me,
                    owner: owner_id,
                    owner_name,
                    requirement_label: task.label,
                };
                let key = (
                    task.label,
                    task.args.iter().map(|(a, _)| read.find(*a)).collect(),
                );
                if task.chosen.is_none() && discharged_keys.contains(&key) {
                    task.emitted = true;
                    continue;
                }
                match step_apply_task(
                    task,
                    false,
                    req_origin,
                    Some(req_origin),
                    &mut holes,
                    &mut where_clauses,
                    &mut spawned,
                    read,
                    stage,
                    context,
                ) {
                    TaskStep::Done => {
                        if !discharged_keys.contains(&key) {
                            discharged_keys.push(key);
                        }
                    }
                    TaskStep::Waiting => any_waiting = true,
                    TaskStep::Failed(cause) => {
                        let snaps: Box<[ClassSnapshot]> = task
                            .args
                            .iter()
                            .map(|(a, _)| snapshot_class(read, *a))
                            .collect();
                        let err = context.record_error(
                            stage,
                            TypeError::WhereUnsatisfied {
                                origin: req_origin,
                                instantiated_args: snaps,
                                cause,
                            },
                        );
                        req_failure = Some(err);
                        break;
                    }
                }
            }
            ActiveReq::Adapt(task) => {
                if task.done {
                    continue;
                }
                let req_origin = WhereOrigin::Requirement {
                    vertex: me,
                    owner: owner_id,
                    owner_name,
                    requirement_label: None,
                };
                match step_adapt_task(
                    task,
                    None,
                    req_origin,
                    Some(req_origin),
                    &mut holes,
                    &mut where_clauses,
                    read,
                    stage,
                    context,
                ) {
                    TaskStep::Done => {}
                    TaskStep::Waiting => any_waiting = true,
                    TaskStep::Failed(cause) => {
                        let err = context.record_error(
                            stage,
                            TypeError::WhereUnsatisfied {
                                origin: req_origin,
                                instantiated_args: Box::new([snapshot_class(read, task.src)]),
                                cause,
                            },
                        );
                        req_failure = Some(err);
                        break;
                    }
                }
            }
        }
    }

    if !spawned.is_empty() {
        requirements.extend(spawned);
        any_waiting = true;
    }

    if let Some(err) = req_failure {
        where_clauses.push((me.into(), WhereClause::fail(apply_origin, err)));
        where_clauses.push((main.ret.into(), WhereClause::fail(apply_origin, err)));
        return Instantiated::Ready {
            so_far: instance,
            where_clauses,
        };
    }

    let asked = holes.into_asked();
    if any_waiting || !asked.is_empty() {
        return waiting(instance, asked, where_clauses, read, stage, context);
    }

    if let Some((applied_id, applied_parts)) = main.pending_applied.take() {
        where_clauses.push((
            me.into(),
            WhereClause::applied(apply_origin, applied_id, applied_parts),
        ));
    }
    Instantiated::Ready {
        so_far: instance,
        where_clauses,
    }
}

// ============================================================================
// 4. Unified task steppers (`step_adapt_task`, `step_apply_task`)
// ============================================================================

/// What an instance does about a head that is absent. The engine answers
/// that a head is absent, and what holds if it still is at a fixpoint; this
/// is the one place the stage says what comes of that.
enum OnAbsent {
    /// It may yet come.
    Wait,
    /// Inferring is at a fixpoint, and a rule says what holds.
    Take(MatchedAdaptation),
    /// It is the last fixpoint, and no rule says what holds.
    Refuse,
}

fn on_absent<'g, R>(
    at_fixpoint: Option<AtFixpoint>,
    stage: Stage,
    read: &mut R,
    context: &Context,
) -> OnAbsent
where
    R: Read<'g, Acvus>,
{
    if stage == Stage::Infer {
        return OnAbsent::Wait;
    }
    match at_fixpoint {
        Some(AtFixpoint { class, holds }) if takes_at_fixpoint(read, class, context) => {
            OnAbsent::Take(holds)
        }
        _ if stage == Stage::AtLastFixpoint => OnAbsent::Refuse,
        _ => OnAbsent::Wait,
    }
}

/// Whether a rule of the fixpoint may say what the class of `id`, which has
/// no head, is. It may not of a parameter, which each use says, nor of a
/// detachment, which its source says.
fn takes_at_fixpoint<'g, R>(read: &mut R, id: ClassId, context: &Context) -> bool
where
    R: Read<'g, Acvus>,
{
    let info = inspect_class_domains(read, id, context);
    !info.is_detach && !info.effective.is_some_and(EffectiveDomain::is_parameter)
}

enum TaskStep {
    Done,
    Waiting,
    Failed(ErrorId),
}

#[allow(clippy::too_many_arguments)]
fn step_adapt_task<'g, R>(
    task: &mut AdaptTask,
    record_on: Option<ClassId>,
    origin: WhereOrigin,
    from_where: Option<WhereOrigin>,
    holes: &mut Holes<'_>,
    where_clauses: &mut Vec<(Same, WhereClause)>,
    read: &mut R,
    stage: Stage,
    context: &mut Context,
) -> TaskStep
where
    R: Read<'g, Acvus>,
{
    if task.done {
        return TaskStep::Done;
    }
    let target = match target_from_class(read, task.dst) {
        Ok(tmpl) => tmpl,
        Err(err) => return TaskStep::Failed(err),
    };

    let answered = match_adaptation(
        &mut task.cursor,
        &target,
        Some(task.dst),
        task.policy,
        None,
        read,
        context,
        None,
    );
    let matched = match answered {
        MatchOutcome::Matched(matched) => Some(matched),
        MatchOutcome::Absent(at_fixpoint) => match on_absent(at_fixpoint, stage, read, context) {
            OnAbsent::Wait => return TaskStep::Waiting,
            OnAbsent::Take(holds) => Some(holds),
            OnAbsent::Refuse => None,
        },
        MatchOutcome::Error(err) => return TaskStep::Failed(err),
        MatchOutcome::Ambiguous | MatchOutcome::Failed => None,
    };
    let Some(matched) = matched else {
        // Asked once more, for what was tried (cold path only).
        let mut attempts = Vec::new();
        let mut diag_cursor = AdaptCursor::new(task.src);
        let again = match_adaptation(
            &mut diag_cursor,
            &target,
            Some(task.dst),
            task.policy,
            None,
            read,
            context,
            Some(&mut attempts),
        );
        if let MatchOutcome::Absent(_) = again {
            attempts.push(AdjustmentAttempt {
                steps: Box::new([]),
                outcome: AttemptOutcome::Rejected(MismatchReason::UndecidedSource),
            });
        }
        {
            let err = context.record_error(
                stage,
                TypeError::AdjustmentFailed {
                    source: snapshot_class(read, task.src),
                    target: snapshot_class(read, task.dst),
                    policy: task.policy,
                    attempts: attempts.into(),
                    from_where,
                },
            );
            return TaskStep::Failed(err);
        }
    };
    {
        {
            let needed =
                count_binding_holes(&matched.bindings) + count_cast_arg_holes(&matched.cast_steps);
            let slice = *task.holes_alloc.get_or_insert_with(|| holes.take(needed));
            if !holes.are_handed(slice.start + slice.len) {
                return TaskStep::Waiting;
            }
            let holes = holes.handed;
            let mut cursor = slice.start;
            let cast_parts = emit_cast_arg_classes(
                &matched.cast_steps,
                holes,
                &mut cursor,
                origin,
                where_clauses,
            );
            emit_bindings(
                &matched.bindings,
                &[],
                holes,
                &mut cursor,
                origin,
                where_clauses,
            );
            if let Some(vertex) = record_on {
                let adj_id = context.intern_adjustment(matched.steps);
                where_clauses.push((
                    vertex.into(),
                    WhereClause::adjustment(origin, adj_id, cast_parts),
                ));
            }
            task.done = true;
            TaskStep::Done
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn step_apply_task<'g, R>(
    task: &mut ApplyTask,
    record_applied: bool,
    origin: WhereOrigin,
    from_where: Option<WhereOrigin>,
    holes: &mut Holes<'_>,
    where_clauses: &mut Vec<(Same, WhereClause)>,
    spawned: &mut Vec<ActiveReq>,
    read: &mut R,
    stage: Stage,
    context: &mut Context,
) -> TaskStep
where
    R: Read<'g, Acvus>,
{
    if task.emitted {
        return TaskStep::Done;
    }

    if task.chosen.is_none() {
        match select_candidate(
            &task.sigs,
            &task.args,
            &mut task.cursors,
            from_where,
            read,
            stage,
            context,
        ) {
            SelectOutcome::Waiting => return TaskStep::Waiting,
            SelectOutcome::Error(err) => return TaskStep::Failed(err),
            SelectOutcome::Chosen(choice) => {
                let cand = &context.candidates(choice.sig)[choice.index_in_sig];
                let type_param_holes = holes.take_each(cand.type_params.iter().copied());

                let mut aux_len = cand.ret.count_inner_head_nodes();
                for (_, cast_steps, bindings) in &choice.arg_matches {
                    aux_len += count_cast_arg_holes(cast_steps) + count_binding_holes(bindings);
                }
                for req in &cand.where_clauses {
                    aux_len += req.count_head_nodes();
                }
                let aux_holes = holes.take(aux_len);

                task.chosen = Some(ChosenCandidate {
                    sig: choice.sig,
                    index_in_sig: choice.index_in_sig,
                    candidate_id: cand.id,
                    candidate_name: cand.name,
                    type_param_holes,
                    aux_holes,
                    arg_matches: choice.arg_matches,
                });
            }
        }
    }

    let chosen = task.chosen.as_ref().expect("chosen above");
    let needed_end = chosen.aux_holes.start + chosen.aux_holes.len;
    if !holes.are_handed(needed_end) {
        return TaskStep::Waiting;
    }
    let holes = holes.handed;

    let emit_origin = match origin {
        WhereOrigin::Apply { vertex, .. } => WhereOrigin::Apply {
            vertex,
            candidate: Some(chosen.candidate_id),
            name: chosen.candidate_name,
        },
        other => other,
    };

    let param_holes = &holes[chosen.type_param_holes.start
        ..chosen.type_param_holes.start + chosen.type_param_holes.len];
    let mut aux_cursor = chosen.aux_holes.start;

    let mut adj_ids = Vec::with_capacity(chosen.arg_matches.len());
    let mut applied_parts: Vec<ClassId> = if record_applied {
        param_holes.to_vec()
    } else {
        Vec::new()
    };

    for (steps, cast_steps, bindings) in &chosen.arg_matches {
        let cast_parts = emit_cast_arg_classes(
            cast_steps,
            holes,
            &mut aux_cursor,
            emit_origin,
            where_clauses,
        );
        if record_applied {
            applied_parts.extend(cast_parts);
            adj_ids.push(context.intern_adjustment(steps.iter().copied()));
        }
        emit_bindings(
            bindings,
            param_holes,
            holes,
            &mut aux_cursor,
            emit_origin,
            where_clauses,
        );
    }

    // Clone only the selected candidate's `ret` and `where_clauses` (the rest of
    // the overload set is never cloned).
    let (cand_ret, cand_reqs) = {
        let cand = &context.candidates(chosen.sig)[chosen.index_in_sig];
        (cand.ret.clone(), cand.where_clauses.clone())
    };
    emit_template_into_class(
        &cand_ret,
        task.ret,
        param_holes,
        holes,
        &mut aux_cursor,
        emit_origin,
        where_clauses,
    );

    if record_applied {
        let applied_id = context.record_applied(Applied {
            candidate: chosen.candidate_id,
            type_arg_count: param_holes.len(),
            adjustments: adj_ids.into(),
        });
        task.pending_applied = Some((applied_id, applied_parts));
    }

    for req in &cand_reqs {
        spawned.push(instantiate_requirement(
            req,
            param_holes,
            holes,
            &mut aux_cursor,
            emit_origin,
            where_clauses,
        ));
    }

    task.emitted = true;
    TaskStep::Done
}

/// The ids an instance asks for: those it has been handed, and those it asks
/// for with this answer.
///
/// Every id a vertex asks for is of the scope the vertex is written in. So
/// there is one way to ask for one, and it names the scope.
struct Holes<'a> {
    /// The ids handed over so far, in the order they were asked for.
    handed: &'a [ClassId],
    /// The domain of each id the tasks of the instance have taken for
    /// themselves, handed over or not, in the order they are asked for.
    taken: &'a mut Vec<TypeDomain>,
    /// What is asked for with this answer.
    asked: Vec<Domain>,
    scope: ScopeId,
}

impl<'a> Holes<'a> {
    fn new(handed: &'a [ClassId], taken: &'a mut Vec<TypeDomain>, scope: ScopeId) -> Self {
        Self {
            handed,
            taken,
            asked: Vec::new(),
            scope,
        }
    }

    /// Takes the next `len` ids for one task, each to be any type.
    fn take(&mut self, len: usize) -> HoleSlice {
        self.take_each(std::iter::repeat_n(TypeDomain::Any, len))
    }

    /// Takes the next ids for one task, one for each of `domains`, each to
    /// be made with its domain.
    fn take_each<I>(&mut self, domains: I) -> HoleSlice
    where
        I: IntoIterator<Item = TypeDomain>,
    {
        let start = self.taken.len();
        self.taken.extend(domains);
        HoleSlice {
            start,
            len: self.taken.len() - start,
        }
    }

    /// Whether every id before `end` has been handed over. Those that have
    /// not are asked for.
    fn are_handed(&mut self, end: usize) -> bool {
        if self.handed.len() >= end {
            return true;
        }
        debug_assert!(
            end <= self.taken.len(),
            "an id is taken before it is asked for"
        );
        let already = self.handed.len() + self.asked.len();
        if end > already {
            let scope = self.scope;
            let wanted = self.taken[already..end].iter();
            self.asked
                .extend(wanted.map(|domain| Domain::of(*domain, scope)));
        }
        false
    }

    /// What is asked for with this answer.
    fn into_asked(self) -> Vec<Domain> {
        self.asked
    }
}

// ============================================================================
// 5. Candidate selection (zero-report happy path, full diagnostics on failure)
// ============================================================================

struct ChosenInfo {
    sig: SigId,
    index_in_sig: usize,
    arg_matches: Vec<(Vec<Step>, Vec<CastStepMatch>, Vec<TypeBinding>)>,
}

enum SelectOutcome {
    Waiting,
    Chosen(ChosenInfo),
    Error(ErrorId),
}

struct MatchedCandidate {
    sig: SigId,
    index_in_sig: usize,
    grades: Vec<Grade>,
    arg_matches: Vec<(Vec<Step>, Vec<CastStepMatch>, Vec<TypeBinding>)>,
}

struct FastEval {
    matched: Vec<MatchedCandidate>,
    any_waiting: bool,
    upstream_error: Option<ErrorId>,
}

#[allow(clippy::too_many_arguments)]
fn select_candidate<'g, R>(
    sigs: &[SigId],
    args: &[(ClassId, AdaptPolicy)],
    cursors: &mut [AdaptCursor],
    from_where: Option<WhereOrigin>,
    read: &mut R,
    stage: Stage,
    context: &mut Context,
) -> SelectOutcome
where
    R: Read<'g, Acvus>,
{
    let total_candidates: usize = sigs.iter().map(|s| context.candidates(*s).len()).sum();
    if total_candidates == 0 {
        let err = record_candidate_failure(
            SelectionFailure::NoMatchingCandidate,
            sigs,
            args,
            &[],
            from_where,
            read,
            stage,
            context,
        );
        return SelectOutcome::Error(err);
    }

    let use_cursors = total_candidates == 1;
    let eval = evaluate_fast(
        sigs,
        args,
        use_cursors.then_some(cursors),
        &[],
        read,
        stage,
        context,
    );

    if let Some(err) = eval.upstream_error {
        return SelectOutcome::Error(err);
    }

    let has_param_arg = args.iter().any(|(a, _)| is_parameter(read, *a, context));
    if eval.any_waiting {
        if stage == Stage::Infer || has_param_arg {
            return SelectOutcome::Waiting;
        }
        let defaults = collect_numeric_defaults(args, read, context);
        if defaults.is_empty() {
            if eval.matched.is_empty() {
                return SelectOutcome::Waiting;
            }
        } else {
            return select_with_defaults(sigs, args, &defaults, from_where, read, stage, context);
        }
    }

    let best = best_candidates(&eval.matched);
    match best.as_slice() {
        [only] => SelectOutcome::Chosen(ChosenInfo {
            sig: only.sig,
            index_in_sig: only.index_in_sig,
            arg_matches: only.arg_matches.clone(),
        }),
        [] => {
            let err = record_candidate_failure(
                SelectionFailure::NoMatchingCandidate,
                sigs,
                args,
                &[],
                from_where,
                read,
                stage,
                context,
            );
            SelectOutcome::Error(err)
        }
        _ => {
            if has_param_arg {
                return SelectOutcome::Waiting;
            }
            if stage == Stage::Fixpoint {
                let defaults = collect_numeric_defaults(args, read, context);
                if !defaults.is_empty() {
                    return select_with_defaults(
                        sigs, args, &defaults, from_where, read, stage, context,
                    );
                }
            }
            if stage == Stage::Infer && args.iter().any(|(a, _)| read.quotient(*a).is_none()) {
                return SelectOutcome::Waiting;
            }
            let err = record_candidate_failure(
                SelectionFailure::AmbiguousCandidates,
                sigs,
                args,
                &[],
                from_where,
                read,
                stage,
                context,
            );
            SelectOutcome::Error(err)
        }
    }
}

fn select_with_defaults<'g, R>(
    sigs: &[SigId],
    args: &[(ClassId, AdaptPolicy)],
    defaults: &[(usize, TypeHead)],
    from_where: Option<WhereOrigin>,
    read: &mut R,
    stage: Stage,
    context: &mut Context,
) -> SelectOutcome
where
    R: Read<'g, Acvus>,
{
    let eval = evaluate_fast(sigs, args, None, defaults, read, stage, context);
    if let Some(err) = eval.upstream_error {
        return SelectOutcome::Error(err);
    }
    let best = best_candidates(&eval.matched);
    match best.as_slice() {
        [only] => SelectOutcome::Chosen(ChosenInfo {
            sig: only.sig,
            index_in_sig: only.index_in_sig,
            arg_matches: only.arg_matches.clone(),
        }),
        [] => SelectOutcome::Error(record_candidate_failure(
            SelectionFailure::NoMatchingCandidate,
            sigs,
            args,
            defaults,
            from_where,
            read,
            stage,
            context,
        )),
        _ => SelectOutcome::Error(record_candidate_failure(
            SelectionFailure::AmbiguousCandidates,
            sigs,
            args,
            defaults,
            from_where,
            read,
            stage,
            context,
        )),
    }
}

/// Fast-path candidate evaluator: allocates zero [`CandidateReport`],
/// [`ClassSnapshot`], or [`AdjustmentAttempt`] objects.
fn evaluate_fast<'g, R>(
    sigs: &[SigId],
    args: &[(ClassId, AdaptPolicy)],
    mut shared_cursors: Option<&mut [AdaptCursor]>,
    overrides: &[(usize, TypeHead)],
    read: &mut R,
    stage: Stage,
    context: &mut Context,
) -> FastEval
where
    R: Read<'g, Acvus>,
{
    let mut matched = Vec::new();
    let mut any_waiting = false;

    for &sig in sigs {
        let len = context.candidates(sig).len();
        for index_in_sig in 0..len {
            let param_count = context.candidates(sig)[index_in_sig].params.len();
            if param_count != args.len() {
                continue;
            }
            let mut grades = Vec::with_capacity(args.len());
            let mut arg_matches = Vec::with_capacity(args.len());
            let mut cand_waiting = false;
            let mut cand_failed = false;

            for (arg_idx, (arg_class, policy)) in args.iter().enumerate() {
                let override_head = overrides
                    .iter()
                    .find_map(|(i, h)| (*i == arg_idx).then_some(*h));
                let mut local_cursor = AdaptCursor::new(*arg_class);
                let cursor = match shared_cursors.as_deref_mut() {
                    Some(slice) => &mut slice[arg_idx],
                    None => &mut local_cursor,
                };

                let outcome = if policy.error_wrap {
                    let param_tmpl = context.candidates(sig)[index_in_sig].params[arg_idx].clone();
                    match_adaptation(
                        cursor,
                        &param_tmpl,
                        None,
                        *policy,
                        override_head,
                        read,
                        context,
                        None,
                    )
                } else {
                    let param_tmpl = &context.candidates(sig)[index_in_sig].params[arg_idx];
                    match_adaptation_readonly(
                        cursor,
                        param_tmpl,
                        *policy,
                        override_head,
                        read,
                        context,
                        None,
                    )
                };
                let outcome = match outcome {
                    MatchOutcome::Absent(at_fixpoint) => {
                        match on_absent(at_fixpoint, stage, read, context) {
                            OnAbsent::Take(holds) => MatchOutcome::Matched(holds),
                            OnAbsent::Wait | OnAbsent::Refuse => MatchOutcome::Absent(None),
                        }
                    }
                    answered => answered,
                };

                match outcome {
                    MatchOutcome::Error(err) => {
                        return FastEval {
                            matched: Vec::new(),
                            any_waiting: false,
                            upstream_error: Some(err),
                        };
                    }
                    MatchOutcome::Absent(_) => cand_waiting = true,
                    MatchOutcome::Matched(m) => {
                        grades.push(m.grade);
                        arg_matches.push((m.steps, m.cast_steps, m.bindings));
                    }
                    MatchOutcome::Ambiguous | MatchOutcome::Failed => {
                        cand_failed = true;
                        break;
                    }
                }
            }

            if !cand_failed && !cand_waiting {
                if check_param_consistency(&arg_matches, read, context).is_some() {
                    cand_failed = true;
                } else {
                    matched.push(MatchedCandidate {
                        sig,
                        index_in_sig,
                        grades,
                        arg_matches,
                    });
                }
            }
            if cand_waiting && !cand_failed {
                any_waiting = true;
            }
        }
    }

    FastEval {
        matched,
        any_waiting,
        upstream_error: None,
    }
}

/// Cold-path diagnostic builder: invoked only after candidate selection has
/// failed, producing full per-candidate and per-argument reports.
#[allow(clippy::too_many_arguments)]
fn record_candidate_failure<'g, R>(
    reason: SelectionFailure,
    sigs: &[SigId],
    args: &[(ClassId, AdaptPolicy)],
    overrides: &[(usize, TypeHead)],
    from_where: Option<WhereOrigin>,
    read: &mut R,
    stage: Stage,
    context: &mut Context,
) -> ErrorId
where
    R: Read<'g, Acvus>,
{
    let arg_snaps: Box<[ClassSnapshot]> =
        args.iter().map(|(a, _)| snapshot_class(read, *a)).collect();
    let mut reports = Vec::new();

    for &sig in sigs {
        let len = context.candidates(sig).len();
        for index_in_sig in 0..len {
            let (cand_id, cand_name, param_count) = {
                let c = &context.candidates(sig)[index_in_sig];
                (c.id, c.name, c.params.len())
            };
            if param_count != args.len() {
                reports.push(CandidateReport {
                    candidate: cand_id,
                    name: cand_name,
                    arity_mismatch: Some((param_count, args.len())),
                    args: Box::new([]),
                    param_conflict: None,
                    overall_grade: None,
                });
                continue;
            }

            let mut arg_reports = Vec::with_capacity(args.len());
            let mut grades = Vec::with_capacity(args.len());
            let mut arg_matches = Vec::with_capacity(args.len());
            let mut cand_failed = false;
            let mut cand_waiting = false;

            for (arg_idx, (arg_class, policy)) in args.iter().enumerate() {
                let param_tmpl = context.candidates(sig)[index_in_sig].params[arg_idx].clone();
                let override_head = overrides
                    .iter()
                    .find_map(|(i, h)| (*i == arg_idx).then_some(*h));
                let mut cursor = AdaptCursor::new(*arg_class);
                let mut attempts = Vec::new();
                let outcome = match_adaptation(
                    &mut cursor,
                    &param_tmpl,
                    None,
                    *policy,
                    override_head,
                    read,
                    context,
                    Some(&mut attempts),
                );
                let result = match outcome {
                    MatchOutcome::Absent(_) => {
                        cand_waiting = true;
                        CandidateArgResult::Waiting
                    }
                    MatchOutcome::Matched(m) => {
                        let adj_id = context.intern_adjustment(m.steps.iter().copied());
                        grades.push(m.grade);
                        arg_matches.push((m.steps, m.cast_steps, m.bindings));
                        CandidateArgResult::Matched {
                            grade: m.grade,
                            adjustment: adj_id,
                        }
                    }
                    MatchOutcome::Ambiguous => {
                        cand_failed = true;
                        CandidateArgResult::Ambiguous {
                            attempts: attempts.into(),
                        }
                    }
                    MatchOutcome::Failed => {
                        cand_failed = true;
                        CandidateArgResult::Failed {
                            attempts: attempts.into(),
                        }
                    }
                    MatchOutcome::Error(err) => {
                        cand_failed = true;
                        CandidateArgResult::Failed {
                            attempts: Box::new([AdjustmentAttempt {
                                steps: Box::new([]),
                                outcome: AttemptOutcome::Rejected(MismatchReason::PropagatedError(
                                    err,
                                )),
                            }]),
                        }
                    }
                };
                arg_reports.push(CandidateArgReport {
                    arg_index: arg_idx,
                    argument: arg_snaps[arg_idx].clone(),
                    expected: param_tmpl,
                    policy: *policy,
                    result,
                });
            }

            let param_conflict = if !cand_failed && !cand_waiting {
                check_param_consistency(&arg_matches, read, context)
            } else {
                None
            };
            if param_conflict.is_some() {
                cand_failed = true;
            }
            let overall_grade = (!cand_failed && !cand_waiting)
                .then(|| grades.iter().copied().min().unwrap_or(Grade::Identity));

            reports.push(CandidateReport {
                candidate: cand_id,
                name: cand_name,
                arity_mismatch: None,
                args: arg_reports.into(),
                param_conflict,
                overall_grade,
            });
        }
    }

    context.record_error(
        stage,
        TypeError::CandidateFailed {
            reason,
            arguments: arg_snaps,
            candidates: reports.into(),
            defaulted_args: overrides.into(),
            from_where,
        },
    )
}

fn collect_numeric_defaults<'g, R>(
    args: &[(ClassId, AdaptPolicy)],
    read: &mut R,
    context: &Context,
) -> Vec<(usize, TypeHead)>
where
    R: Read<'g, Acvus>,
{
    let mut defaults = Vec::new();
    for (idx, (arg, _)) in args.iter().enumerate() {
        if read.quotient(*arg).is_some() {
            continue;
        }
        let info = inspect_class_domains(read, *arg, context);
        if let Some(eff) = info.effective
            && let Some(head) = eff.default_head()
        {
            defaults.push((idx, head));
        }
    }
    defaults
}

fn check_param_consistency<'g, R>(
    arg_matches: &[(Vec<Step>, Vec<CastStepMatch>, Vec<TypeBinding>)],
    read: &mut R,
    context: &mut Context,
) -> Option<MismatchReason>
where
    R: Read<'g, Acvus>,
{
    let mut bound_heads: HashMap<usize, TypeHead> = HashMap::new();
    for (_, _, bindings) in arg_matches {
        for binding in bindings {
            let TypeBinding::Unify(lhs, rhs) = binding else {
                continue;
            };
            let (param, other) = match (lhs, rhs) {
                (Template::Param(p), o) | (o, Template::Param(p)) => (*p, o),
                _ => continue,
            };
            let head_opt = match other {
                Template::Class(class) => match read.quotient(*class) {
                    Some((Quotient::Type(head), _)) => Some(*head),
                    _ => None,
                },
                Template::Head(head, _) => Some(*head),
                Template::Param(_) => None,
            };
            let Some(head) = head_opt else {
                continue;
            };
            match bound_heads.get(&param).copied() {
                None => {
                    bound_heads.insert(param, head);
                }
                Some(prev) => match prev.join(head, context) {
                    Ok(joined) => {
                        bound_heads.insert(param, joined);
                    }
                    Err(_) => {
                        return Some(MismatchReason::ParamConflict {
                            param,
                            first: prev,
                            second: head,
                        });
                    }
                },
            }
        }
    }
    None
}

fn best_candidates(matched: &[MatchedCandidate]) -> Vec<&MatchedCandidate> {
    if matched.len() <= 1 {
        return matched.iter().collect();
    }
    let arg_count = matched[0].grades.len();
    let max_per_arg: Vec<Grade> = (0..arg_count)
        .map(|i| {
            matched
                .iter()
                .map(|c| c.grades[i])
                .max()
                .unwrap_or(Grade::Identity)
        })
        .collect();

    let all_best: Vec<&MatchedCandidate> = matched
        .iter()
        .filter(|c| c.grades.iter().zip(&max_per_arg).all(|(g, m)| g == m))
        .collect();

    if !all_best.is_empty() {
        all_best
    } else {
        matched.iter().collect()
    }
}

// ============================================================================
// 6. Single-representation `Template` materialization helpers
// ============================================================================

fn snapshot_class<'g, R>(read: &mut R, id: ClassId) -> ClassSnapshot
where
    R: Read<'g, Acvus>,
{
    let class = read.find(id);
    let (quotient, parts): (Option<Quotient>, Box<[ClassId]>) = match read.quotient(class) {
        Some((q, p)) => (Some(*q), p.to_vec().into()),
        None => (None, Box::new([])),
    };
    ClassSnapshot {
        class,
        quotient,
        parts,
        domains: collect_type_domains(read, class).into(),
    }
}

fn count_cast_arg_holes(cast_steps: &[CastStepMatch]) -> usize {
    cast_steps
        .iter()
        .flat_map(|step| step.type_args.iter())
        .map(Template::count_head_nodes)
        .sum()
}

fn count_unify_holes(lhs: &Template, rhs: &Template) -> usize {
    match (lhs, rhs) {
        (Template::Class(_) | Template::Param(_), other)
        | (other, Template::Class(_) | Template::Param(_)) => other.count_inner_head_nodes(),
        (Template::Head(_, lhs_parts), Template::Head(_, rhs_parts)) => lhs_parts
            .iter()
            .zip(rhs_parts.iter())
            .map(|(l, r)| count_unify_holes(l, r))
            .sum(),
    }
}

fn count_binding_holes(bindings: &[TypeBinding]) -> usize {
    bindings
        .iter()
        .map(|binding| match binding {
            TypeBinding::Same(_, _) | TypeBinding::ConstrainHead(_, _, _) => 0,
            TypeBinding::Unify(lhs, rhs) => count_unify_holes(lhs, rhs),
        })
        .sum()
}

fn materialize_template(
    template: &Template,
    param_holes: &[ClassId],
    holes: &[ClassId],
    cursor: &mut usize,
    origin: WhereOrigin,
    where_clauses: &mut Vec<(Same, WhereClause)>,
) -> ClassId {
    match template {
        Template::Param(index) => param_holes[*index],
        Template::Class(class) => *class,
        Template::Head(head, parts) => {
            let class = holes[*cursor];
            *cursor += 1;
            let part_classes: Vec<ClassId> = parts
                .iter()
                .map(|p| materialize_template(p, param_holes, holes, cursor, origin, where_clauses))
                .collect();
            where_clauses.push((class.into(), WhereClause::head(origin, *head, part_classes)));
            class
        }
    }
}

fn emit_template_into_class(
    template: &Template,
    target: ClassId,
    param_holes: &[ClassId],
    holes: &[ClassId],
    cursor: &mut usize,
    origin: WhereOrigin,
    where_clauses: &mut Vec<(Same, WhereClause)>,
) {
    match template {
        Template::Param(index) => where_clauses.push((
            Same {
                first: target,
                rest: vec![param_holes[*index]],
            },
            WhereClause::same(origin),
        )),
        Template::Class(class) => where_clauses.push((
            Same {
                first: target,
                rest: vec![*class],
            },
            WhereClause::same(origin),
        )),
        Template::Head(head, parts) => {
            let part_classes: Vec<ClassId> = parts
                .iter()
                .map(|p| materialize_template(p, param_holes, holes, cursor, origin, where_clauses))
                .collect();
            where_clauses.push((
                target.into(),
                WhereClause::head(origin, *head, part_classes),
            ));
        }
    }
}

fn emit_unify_templates(
    lhs: &Template,
    rhs: &Template,
    param_holes: &[ClassId],
    holes: &[ClassId],
    cursor: &mut usize,
    origin: WhereOrigin,
    where_clauses: &mut Vec<(Same, WhereClause)>,
) {
    match (lhs, rhs) {
        (Template::Class(a), other) | (other, Template::Class(a)) => {
            emit_template_into_class(other, *a, param_holes, holes, cursor, origin, where_clauses);
        }
        (Template::Param(index), other) | (other, Template::Param(index)) => {
            emit_template_into_class(
                other,
                param_holes[*index],
                param_holes,
                holes,
                cursor,
                origin,
                where_clauses,
            );
        }
        (Template::Head(_, lhs_parts), Template::Head(_, rhs_parts)) => {
            for (l, r) in lhs_parts.iter().zip(rhs_parts.iter()) {
                emit_unify_templates(l, r, param_holes, holes, cursor, origin, where_clauses);
            }
        }
    }
}

fn emit_cast_arg_classes(
    cast_steps: &[CastStepMatch],
    holes: &[ClassId],
    cursor: &mut usize,
    origin: WhereOrigin,
    where_clauses: &mut Vec<(Same, WhereClause)>,
) -> Vec<ClassId> {
    cast_steps
        .iter()
        .flat_map(|step| step.type_args.iter())
        .map(|arg| materialize_template(arg, &[], holes, cursor, origin, where_clauses))
        .collect()
}

fn emit_bindings(
    bindings: &[TypeBinding],
    param_holes: &[ClassId],
    holes: &[ClassId],
    cursor: &mut usize,
    origin: WhereOrigin,
    where_clauses: &mut Vec<(Same, WhereClause)>,
) {
    for binding in bindings {
        match binding {
            TypeBinding::Same(a, b) => where_clauses.push((
                Same {
                    first: *a,
                    rest: vec![*b],
                },
                WhereClause::same(origin),
            )),
            TypeBinding::ConstrainHead(class, head, parts) => {
                where_clauses.push((
                    (*class).into(),
                    WhereClause::head(origin, *head, parts.clone()),
                ));
            }
            TypeBinding::Unify(lhs, rhs) => {
                emit_unify_templates(lhs, rhs, param_holes, holes, cursor, origin, where_clauses);
            }
        }
    }
}

fn instantiate_requirement(
    req: &WhereRequirement,
    param_holes: &[ClassId],
    holes: &[ClassId],
    cursor: &mut usize,
    origin: WhereOrigin,
    where_clauses: &mut Vec<(Same, WhereClause)>,
) -> ActiveReq {
    match req {
        WhereRequirement::Apply {
            label,
            candidates,
            args,
            ret,
        } => {
            let inst_args: Box<[(ClassId, AdaptPolicy)]> = args
                .iter()
                .map(|(tmpl, policy)| {
                    (
                        materialize_template(
                            tmpl,
                            param_holes,
                            holes,
                            cursor,
                            origin,
                            where_clauses,
                        ),
                        *policy,
                    )
                })
                .collect();
            let inst_ret =
                materialize_template(ret, param_holes, holes, cursor, origin, where_clauses);
            ActiveReq::Apply(ApplyTask::new(
                *label,
                candidates.clone(),
                inst_args,
                inst_ret,
            ))
        }
        WhereRequirement::Adapt { src, dst, policy } => {
            let inst_src =
                materialize_template(src, param_holes, holes, cursor, origin, where_clauses);
            let inst_dst =
                materialize_template(dst, param_holes, holes, cursor, origin, where_clauses);
            ActiveReq::Adapt(AdaptTask::new(inst_src, inst_dst, *policy))
        }
    }
}

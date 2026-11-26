//! Dimension 3 candidate selection (`B7`), grade selection (`B8`), declared
//! conversion execution (`B2`), and variance-guided argument effect wiring (`S5`).

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::domain::VertexKind;
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::{Constructor, Head, Mutability, PartKey, Type, Variance};
use crate::primitive::{Name, OriginId};
use crate::store::id::Arena;
use crate::store::scheduler::DepScheduler;
use crate::theory::boundary::coercion::{
    BuiltinCoercion, ConversionGrade, apply_builtin_coercion, build_slice_coercion_signature,
    direct_constructors_hold,
};
use crate::theory::boundary::conversion::{
    LeadingCoercion, PType, arg_ptype_for_param, best_partial_grade, find_conversion_paths,
    ptype_from_sig_type, settled_ptype_of_vertex,
};
use crate::theory::core::{
    CompleteState, ConstraintGraph, GuardSpec, TaskId, VertexDecision, VertexId, eff,
};
use crate::theory::poly::decl::CandidateId;
use crate::theory::poly::where_check::schedule_where_checks;
use crate::theory::solve::{ExtRuleKind, Solver};

/// Closed interval `[min, max]` of achievable [`ConversionGrade`]s (`B7-3`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct GradeInterval {
    pub min: ConversionGrade,
    pub max: ConversionGrade,
}

impl GradeInterval {
    pub const fn exact(g: ConversionGrade) -> Self {
        Self { min: g, max: g }
    }
}

/// Outcome of comparing feasible candidates across argument grade intervals (`B7-3`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DominatorOutcome<Id> {
    NoneFeasible,
    Selected(Id),
    Ambiguous,
    NeedsRefinement,
}

/// Selects the unique candidate that strictly dominates all other feasible candidates (`B7-3`).
pub fn select_unique_dominator<Id>(
    num_args: usize,
    feasible: &[(Id, Vec<GradeInterval>)],
) -> DominatorOutcome<Id>
where
    Id: Copy + Eq,
{
    if feasible.is_empty() {
        return DominatorOutcome::NoneFeasible;
    }
    if feasible.len() == 1 {
        return DominatorOutcome::Selected(feasible[0].0);
    }

    for (idx, &(cid, ref ivs)) in feasible.iter().enumerate() {
        let dominates_all = feasible.iter().enumerate().all(|(other_idx, (_, o_ivs))| {
            if idx == other_idx {
                return true;
            }
            let ge_all = (0..num_args).all(|j| ivs[j].min >= o_ivs[j].max);
            let gt_some = (0..num_args).any(|j| ivs[j].min > o_ivs[j].max);
            ge_all && gt_some
        });
        if dominates_all {
            return DominatorOutcome::Selected(cid);
        }
    }

    let any_could_dominate = feasible.iter().enumerate().any(|(idx, (_, ivs))| {
        feasible.iter().enumerate().all(|(other_idx, (_, o_ivs))| {
            if idx == other_idx {
                return true;
            }
            let can_ge_all = (0..num_args).all(|j| ivs[j].max >= o_ivs[j].min);
            let can_gt_some = (0..num_args).any(|j| ivs[j].max > o_ivs[j].min);
            can_ge_all && can_gt_some
        })
    });

    let any_wide_interval = feasible
        .iter()
        .any(|(_, ivs)| ivs.iter().any(|iv| iv.min < iv.max));

    if any_could_dominate && any_wide_interval {
        DominatorOutcome::NeedsRefinement
    } else {
        DominatorOutcome::Ambiguous
    }
}

/// Emits a free or qualified associated call (`func(args)` or `Owner::func(args)`).
pub fn emit_free_call(
    solver: &mut Solver<'_>,
    assoc_type: Option<Name>,
    func: Name,
    args: &[VertexId],
    result: VertexId,
    origin: OriginId,
) {
    let prev_named = solver.current_ctx.in_named_call;
    solver.current_ctx.in_named_call = true;

    let matching_name: Vec<CandidateId> = solver
        .env
        .candidates
        .iter()
        .filter_map(|(cid, cand)| {
            let owner_ok = match &assoc_type {
                Some(owner) => cand.assoc_type.as_ref() == Some(owner),
                None => true,
            };
            (owner_ok && cand.name == func).then_some(cid)
        })
        .collect();

    let cands: Vec<CandidateId> = matching_name
        .iter()
        .copied()
        .filter(|&cid| solver.env.candidates.get(cid).params.len() == args.len())
        .collect();

    if cands.is_empty() {
        solver.graph.fail_call_result(result);
        let on_rigid = args.iter().any(|&a| solver.arg_names_rigid(a));
        let mut causes = BTreeSet::from([origin]);
        for cid in matching_name {
            causes.insert(solver.env.candidates.get(cid).origin);
        }
        solver.emit_contextual_refusal(
            Refusal {
                kind: RefusalKind::AmbiguousAlternative,
                site: origin,
                causes,
                detail: format!("no candidate `{func}` accepting {} arguments (B7)", args.len()),
            },
            on_rigid,
        );
        solver.current_ctx.in_named_call = prev_named;
        return;
    }

    emit_resolved_call_set(solver, &cands, args, result, origin);
    solver.current_ctx.in_named_call = prev_named;
}

/// Emits either direct `B8` instantiation (`cands.len() == 1`) or `B7` `CandidateSelect`.
pub fn emit_resolved_call_set(
    solver: &mut Solver<'_>,
    cands: &[CandidateId],
    args: &[VertexId],
    result: VertexId,
    origin: OriginId,
) {
    if cands.is_empty() {
        solver.graph.fail_call_result(result);
        let on_rigid = args.iter().any(|&a| solver.arg_names_rigid(a));
        solver.emit_contextual_refusal(
            Refusal {
                kind: RefusalKind::AmbiguousAlternative,
                site: origin,
                causes: BTreeSet::from([origin]),
                detail: "empty candidate set at call (B7)".to_owned(),
            },
            on_rigid,
        );
        return;
    }

    if let Some(ref mut list) = solver.recording_ext_rules
        && cands.iter().any(|c| solver.shared_candidates.contains_key(c))
    {
        list.push(ExtRuleKind::CandidateSelect {
            candidates: cands.to_vec(),
            args: args.to_vec(),
            result: solver.graph.find_vertex(result),
            origin,
        });
        return;
    }

    if cands.len() == 1 {
        apply_selected_candidate(solver, cands[0], args, result, origin);
        return;
    }

    if let Some(ref mut list) = solver.recording_ext_rules {
        list.push(ExtRuleKind::CandidateSelect {
            candidates: cands.to_vec(),
            args: args.to_vec(),
            result: solver.graph.find_vertex(result),
            origin,
        });
        return;
    }

    let mut read_tasks = Vec::new();
    for &cid in cands {
        let cand = solver.env.candidates.get(cid);
        let tp_set: BTreeSet<Name> = cand.type_params.iter().cloned().collect();
        for (&arg, pty) in args.iter().zip(&cand.params) {
            collect_written_ctor_tasks_pat(solver.graph, arg, pty, &tp_set, &mut read_tasks);
        }
    }
    read_tasks.sort();
    read_tasks.dedup();

    let result = solver.graph.find_vertex(result);
    let task = solver.register_ext_rule(
        ExtRuleKind::CandidateSelect {
            candidates: cands.to_vec(),
            args: args.to_vec(),
            result,
            origin,
        },
        &read_tasks,
        GuardSpec::default(),
    );

    for &cid in cands {
        if let Some((sparams, sret)) = solver.shared_candidates.get(&cid).cloned() {
            for (&arg, sp) in args.iter().zip(sparams) {
                wire_arg_for_param_vertex(solver, Some(arg), sp, true, &mut Vec::new(), false, task);
            }
            wire_arg_for_param_vertex(solver, Some(sret), result, true, &mut Vec::new(), false, task);
            continue;
        }
        let cand = solver.env.candidates.get(cid).clone();
        let tp_set: BTreeSet<Name> = cand.type_params.iter().cloned().collect();
        for (&arg, pty) in args.iter().zip(&cand.params) {
            wire_arg_for_param_ty(
                solver,
                Some(arg),
                pty,
                &tp_set,
                &cand.brand_params,
                false,
                task,
            );
        }
    }
    for &arg in args {
        wire_conversions_on_arg(solver, arg, task);
    }
    solver.graph.reach_effect(result, eff::LOWER | eff::CLASS, task);
}

/// Executes or partially evaluates `B7` (`CandidateSelect` + `S9-2`).
pub fn run_candidate_select(
    solver: &mut Solver<'_>,
    task: TaskId,
    candidates: Vec<CandidateId>,
    args: Vec<VertexId>,
    result: VertexId,
    origin: OriginId,
    in_scc: Option<&BTreeSet<TaskId>>,
) -> bool {
    let mut absorbed = false;
    let mut ctor_deps = Vec::new();
    let mut by_ctor: Vec<(CandidateId, Option<Vec<ConversionGrade>>, Vec<bool>)> =
        Vec::with_capacity(candidates.len());

    for &cid in &candidates {
        let cand = solver.env.candidates.get(cid).clone();
        let tp_set: BTreeSet<Name> = cand.type_params.iter().cloned().collect();
        let mut vars = BTreeMap::new();
        let mut brands = BTreeMap::new();
        let mut next_fresh = 0u32;
        let mut settled_flags = Vec::with_capacity(args.len());
        let mut grades = Vec::with_capacity(args.len());
        let mut all_ok = cand.params.len() == args.len();

        for (pty, &arg) in cand.params.iter().zip(&args) {
            let before = ctor_deps.len();
            let pp = ptype_from_sig_type(
                pty,
                &tp_set,
                &cand.brand_params,
                &mut vars,
                &mut brands,
                &mut next_fresh,
            );
            let ap = arg_ptype_for_param(
                solver.graph,
                arg,
                &pp,
                false,
                in_scc,
                &mut ctor_deps,
                &mut absorbed,
            );
            settled_flags.push(ctor_deps.len() == before);
            if let Some(g) = best_partial_grade(&solver.env.conversions, &ap, &pp) {
                grades.push(g);
            } else {
                all_ok = false;
            }
        }
        by_ctor.push((cid, all_ok.then_some(grades), settled_flags));
    }

    if absorbed {
        return true;
    }
    if in_scc.is_none() && defer_open_tasks(&mut solver.graph.scheduler, task, ctor_deps) {
        return false;
    }

    // Check if any unsettled arguments remain (under `S9-2`).
    let any_open = by_ctor
        .iter()
        .any(|(_, gs, settled)| gs.is_some() && settled.contains(&false));

    let live_cids: Vec<CandidateId> = by_ctor
        .iter()
        .filter_map(|(cid, gs, _)| gs.is_some().then_some(*cid))
        .collect();

    if live_cids.is_empty() {
        if in_scc.is_some() && any_open {
            return false;
        }
        solver.graph.fail_call_result(result);
        emit_ambiguous_candidates_refusal(solver, &candidates, &[], &args, origin);
        return true;
    }
    if live_cids.len() == 1 && !any_open {
        apply_selected_candidate(solver, live_cids[0], &args, result, origin);
        return true;
    }

    if any_open {
        // `S9-2`: Check if one live candidate strictly dominates all other live
        // candidates on already-settled arguments (`Direct/Coercion` > `Conversion`).
        let coarse = |g: ConversionGrade| u8::from(g != ConversionGrade::Conversion);
        let live_rows: Vec<_> = by_ctor
            .iter()
            .filter_map(|(cid, gs, sf)| gs.as_ref().map(|g| (*cid, g, sf)))
            .collect();
        for (i, &(cid, ga, sa)) in live_rows.iter().enumerate() {
            let dom = live_rows.iter().enumerate().all(|(j, &(_, gb, sb))| {
                if i == j {
                    return true;
                }
                let ge_all = ga.iter().zip(gb).all(|(&x, &y)| coarse(x) >= coarse(y));
                let gt_settled = ga
                    .iter()
                    .zip(gb)
                    .zip(sa.iter().zip(sb))
                    .any(|((&x, &y), (&sx, &sy))| sx && sy && coarse(x) > coarse(y));
                ge_all && gt_settled
            });
            if dom {
                apply_selected_candidate(solver, cid, &args, result, origin);
                return true;
            }
        }
        return false;
    }

    // `B7-3` Stage 1: Compare by constructor-level coarsened grades (`Conversion` vs `>= Coercion`).
    let coarsen = |g: ConversionGrade| {
        if g == ConversionGrade::Exact {
            ConversionGrade::Coercion
        } else {
            g
        }
    };
    let coarse_feasible: Vec<(CandidateId, Vec<GradeInterval>)> = by_ctor
        .iter()
        .filter_map(|(cid, gs, _)| {
            let gvec = gs.as_ref()?;
            Some((
                *cid,
                gvec.iter()
                    .map(|&g| GradeInterval::exact(coarsen(g)))
                    .collect(),
            ))
        })
        .collect();

    if let DominatorOutcome::Selected(chosen) =
        select_unique_dominator(args.len(), &coarse_feasible)
    {
        apply_selected_candidate(solver, chosen, &args, result, origin);
        return true;
    }

    // Keep only maximal candidates from constructor-level comparison (`B7-3`).
    let tied_cids: Vec<CandidateId> = coarse_feasible
        .iter()
        .filter(|&&(cid_a, ref iv_a)| {
            !coarse_feasible.iter().any(|&(cid_b, ref iv_b)| {
                cid_a != cid_b
                    && (0..args.len()).all(|k| iv_b[k].min >= iv_a[k].max)
                    && (0..args.len()).any(|k| iv_b[k].min > iv_a[k].max)
            })
        })
        .map(|&(cid, _)| cid)
        .collect();

    // `B7-3` Stage 2: Read `Decision` where `Exact` vs `Coercion` splits.
    let mut dec_deps = Vec::new();
    let mut by_dec: Vec<(CandidateId, Vec<GradeInterval>)> = Vec::new();
    for &cid in &tied_cids {
        let cand = solver.env.candidates.get(cid).clone();
        let tp_set: BTreeSet<Name> = cand.type_params.iter().cloned().collect();
        let mut vars = BTreeMap::new();
        let mut brands = BTreeMap::new();
        let mut next_fresh = 0u32;
        let mut ivs = Vec::with_capacity(args.len());
        let mut ok = true;
        for (pty, &arg) in cand.params.iter().zip(&args) {
            let pp = ptype_from_sig_type(
                pty,
                &tp_set,
                &cand.brand_params,
                &mut vars,
                &mut brands,
                &mut next_fresh,
            );
            let ap = arg_ptype_for_param(
                solver.graph,
                arg,
                &pp,
                true,
                in_scc,
                &mut dec_deps,
                &mut absorbed,
            );
            if let Some(g) = best_partial_grade(&solver.env.conversions, &ap, &pp) {
                ivs.push(GradeInterval::exact(g));
            } else {
                ok = false;
            }
        }
        if ok {
            by_dec.push((cid, ivs));
        }
    }

    if absorbed {
        return true;
    }
    if !dec_deps.is_empty() {
        if in_scc.is_some() {
            return false;
        }
        if defer_open_tasks(&mut solver.graph.scheduler, task, dec_deps) {
            return false;
        }
    }

    match select_unique_dominator(args.len(), &by_dec) {
        DominatorOutcome::Selected(chosen) => {
            apply_selected_candidate(solver, chosen, &args, result, origin);
            true
        }
        DominatorOutcome::NoneFeasible
        | DominatorOutcome::Ambiguous
        | DominatorOutcome::NeedsRefinement => {
            if in_scc.is_some() {
                return false;
            }
            let fallback: Vec<(CandidateId, Vec<GradeInterval>)> = if by_dec.is_empty() {
                tied_cids.iter().map(|&c| (c, Vec::new())).collect()
            } else {
                by_dec
            };
            solver.graph.fail_call_result(result);
            emit_ambiguous_candidates_refusal(solver, &candidates, &fallback, &args, origin);
            true
        }
    }
}

fn emit_ambiguous_candidates_refusal(
    solver: &mut Solver<'_>,
    all_candidates: &[CandidateId],
    feasible: &[(CandidateId, Vec<GradeInterval>)],
    args: &[VertexId],
    origin: OriginId,
) {
    let on_rigid = args.iter().any(|&a| solver.arg_names_rigid(a));
    let mut causes = BTreeSet::from([origin]);
    for &a in args {
        let r = solver.graph.find_vertex(a);
        causes.insert(solver.graph.vertices.get(r).primary_origin);
    }
    if feasible.is_empty() {
        for &cid in all_candidates {
            causes.insert(solver.env.candidates.get(cid).origin);
        }
    } else {
        for &(cid, _) in feasible {
            causes.insert(solver.env.candidates.get(cid).origin);
        }
    }
    solver.emit_contextual_refusal(
        Refusal {
            kind: RefusalKind::AmbiguousAlternative,
            site: origin,
            causes,
            detail: if feasible.is_empty() {
                "no candidate signature matches argument constructors and domains (B7)".to_owned()
            } else {
                "multiple candidate signatures tie or disagree across arguments (B7-3)".to_owned()
            },
        },
        on_rigid,
    );
}

/// Instantiates a selected [`CandidateId`], sharing `(params, ret)` when `cid`
/// belongs to the active recursive binding group (`P5`).
pub fn apply_selected_candidate(
    solver: &mut Solver<'_>,
    cid: CandidateId,
    args: &[VertexId],
    result: VertexId,
    origin: OriginId,
) {
    if let Some((sparams, sret)) = solver.shared_candidates.get(&cid).cloned() {
        for (&arg, sp) in args.iter().zip(sparams) {
            solver.emit_value_to_target(arg, sp, origin);
        }
        solver.emit_value_to_target(sret, result, origin);
        return;
    }

    let cand = solver.env.candidates.get(cid).clone();
    let call_scope = solver
        .graph
        .vertices
        .get(solver.graph.find_vertex(result))
        .scope;
    let mut tp_map = BTreeMap::new();
    let mut unused_infers = Vec::new();

    for tp in &cand.type_params {
        if !cand.brand_params.contains(tp) {
            let v = solver
                .graph
                .new_vertex(call_scope, VertexKind::TypeVertex, origin);
            tp_map.insert(tp.clone(), v);
        }
    }

    let mut param_vs = Vec::with_capacity(cand.params.len());
    for pty in &cand.params {
        let pv = solver.graph.instantiate_type(
            pty,
            call_scope,
            origin,
            &mut tp_map,
            &cand.brand_params,
            &mut unused_infers,
        );
        param_vs.push(pv);
    }
    let ret_v = solver.graph.instantiate_type(
        &cand.result,
        call_scope,
        origin,
        &mut tp_map,
        &cand.brand_params,
        &mut unused_infers,
    );

    for (&arg, pv) in args.iter().zip(param_vs) {
        solver.emit_value_to_target(arg, pv, origin);
    }
    solver.emit_value_to_target(ret_v, result, origin);

    if !cand.where_reqs.is_empty() {
        schedule_where_checks(solver, &cand.where_reqs, &tp_map, origin);
    }
}

/// Emits `B8` connection from argument `arg_raw` to head-written parameter `param_raw`.
pub fn emit_arg_to_param(
    solver: &mut Solver<'_>,
    arg_raw: VertexId,
    param_raw: VertexId,
    origin: OriginId,
) {
    if solver.graph.own_head(param_raw).is_none() {
        solver.target_connect(arg_raw, param_raw, origin);
        return;
    }
    if let Some(ref mut list) = solver.recording_ext_rules {
        list.push(ExtRuleKind::ArgGradeSelect {
            arg: arg_raw,
            param: param_raw,
            origin,
        });
        return;
    }

    let prev_boundary = solver.current_ctx.boundary;
    solver.current_ctx.boundary = Some((arg_raw, param_raw));

    let mut read_tasks = Vec::new();
    collect_written_ctor_tasks_vertex(
        solver.graph,
        arg_raw,
        param_raw,
        &mut Vec::new(),
        &mut read_tasks,
    );
    read_tasks.sort();
    read_tasks.dedup();

    let task = solver.register_ext_rule(
        ExtRuleKind::ArgGradeSelect {
            arg: arg_raw,
            param: param_raw,
            origin,
        },
        &read_tasks,
        GuardSpec::default(),
    );
    wire_arg_for_param_vertex(
        solver,
        Some(arg_raw),
        param_raw,
        true,
        &mut Vec::new(),
        false,
        task,
    );
    wire_conversions_on_arg(solver, arg_raw, task);

    solver.current_ctx.boundary = prev_boundary;
}

/// Executes or partially evaluates `B8-2` (`ArgGradeSelect`).
pub fn run_arg_grade_select(
    solver: &mut Solver<'_>,
    exec: (TaskId, Option<&BTreeSet<TaskId>>),
    arg_raw: VertexId,
    param_raw: VertexId,
    origin: OriginId,
) -> bool {
    let (task, in_scc) = exec;

    let mut absorbed = false;
    let mut slices = Vec::new();
    let direct = direct_constructors_hold(
        solver.graph,
        arg_raw,
        param_raw,
        false,
        in_scc,
        &mut absorbed,
        &mut slices,
        &mut Vec::new(),
    );
    if absorbed {
        return true;
    }

    if direct.is_none() && in_scc.is_none() {
        let mut needed_ctors = Vec::new();
        collect_written_ctor_tasks_vertex(
            solver.graph,
            arg_raw,
            param_raw,
            &mut Vec::new(),
            &mut needed_ctors,
        );
        if defer_open_tasks(&mut solver.graph.scheduler, task, needed_ctors) {
            return false;
        }
    }

    match direct {
        Some(true) | None => {
            solver.graph.settled_slices.extend(slices);
            solver.record_param_upper(arg_raw, param_raw, origin);
            true
        }
        Some(false) => {
            schedule_declared_conversion(solver, arg_raw, param_raw, origin);
            true
        }
    }
}

fn schedule_declared_conversion(
    solver: &mut Solver<'_>,
    arg_raw: VertexId,
    param_raw: VertexId,
    origin: OriginId,
) {
    let comp_task = solver.graph.ensure_complete_task(arg_raw);
    let task = solver.register_ext_rule(
        ExtRuleKind::DeclaredConversion {
            arg: arg_raw,
            param: param_raw,
            origin,
        },
        &[comp_task],
        GuardSpec::default(),
    );
    wire_arg_for_param_vertex(solver, None, param_raw, true, &mut Vec::new(), false, task);
    wire_conversions_on_arg(solver, arg_raw, task);
}

/// Executes or partially evaluates `B2` (`DeclaredConversion` + `S9-2`).
pub fn run_declared_conversion(
    solver: &mut Solver<'_>,
    exec: (TaskId, Option<&BTreeSet<TaskId>>),
    arg_raw: VertexId,
    param_raw: VertexId,
    origin: OriginId,
) -> bool {
    let (task, in_scc) = exec;
    let arg = solver.graph.find_vertex(arg_raw);
    let param = solver.graph.find_vertex(param_raw);
    let comp_task = solver.graph.ensure_complete_task(arg);

    let full_done = solver.graph.scheduler.is_done(comp_task)
        && in_scc.is_none_or(|s| !s.contains(&comp_task));

    if !full_done && in_scc.is_none() {
        solver.graph.scheduler.add_dep(task, comp_task);
        solver.graph.scheduler.requeue_open(&[task]);
        return false;
    }

    if full_done && solver.graph.vertices.get(arg).complete == CompleteState::Failed {
        return true;
    }
    if matches!(solver.graph.vertices.get(arg).decision, VertexDecision::Failed) {
        return true;
    }

    let mut absorbed = false;
    let arg_term = settled_ptype_of_vertex(solver.graph, arg, in_scc, &mut absorbed);
    if absorbed {
        return true;
    }
    let param_term = written_ptype_of_vertex(solver.graph, param_raw, &mut Vec::new());
    let scheme_arity = match solver.graph.vertices.get(arg).decision {
        VertexDecision::Decided {
            head: Head::Scheme(ref cs),
            ..
        } => cs.iter().next().map(|&cid| solver.closures.arity(cid)),
        _ => None,
    };

    let mut paths =
        find_conversion_paths(&solver.env.conversions, &arg_term, &param_term, scheme_arity);

    if paths.len() == 1 {
        if matches!(
            paths[0].leading,
            Some(LeadingCoercion::Slice {
                mutability: None,
                ..
            })
        ) {
            return false;
        }
        let chosen = paths.remove(0);
        instantiate_conversion_path(solver, arg_raw, param_raw, chosen, origin);
        return true;
    }

    if paths.len() > 1 && !full_done && !arg_term.is_ground() {
        return false;
    }

    let on_rigid = solver.current_ctx.in_named_call && solver.arg_is_decided_rigid(arg);
    let mut causes = BTreeSet::from([
        origin,
        solver.graph.vertices.get(arg).primary_origin,
        solver.graph.vertices.get(param).primary_origin,
    ]);
    for origins in solver.graph.vertices.get(param).written_heads.values() {
        causes.extend(origins.iter().copied());
    }
    for path in &paths {
        for &cid in &path.steps {
            causes.insert(solver.env.conversions.get(cid).origin);
        }
    }
    solver.emit_contextual_refusal(
        Refusal {
            kind: RefusalKind::Unassignable,
            site: origin,
            causes,
            detail: if paths.is_empty() {
                "no declared conversion path from argument to parameter (B2, B8-2)".to_owned()
            } else {
                format!(
                    "multiple competing declared conversion paths ({}) (B2-2)",
                    paths.len()
                )
            },
        },
        on_rigid,
    );
    true
}

fn instantiate_conversion_path(
    solver: &mut Solver<'_>,
    arg_raw: VertexId,
    param_raw: VertexId,
    path: crate::theory::boundary::conversion::ConversionPath,
    origin: OriginId,
) {
    let scope = solver
        .graph
        .vertices
        .get(solver.graph.find_vertex(param_raw))
        .scope;
    let mut at = arg_raw;

    if let Some(leading) = path.leading {
        match leading {
            LeadingCoercion::Shared => {
                let to = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
                solver
                    .graph
                    .write_head(to, Head::Ref(Mutability::Shared), origin);
                apply_builtin_coercion(solver, at, to, BuiltinCoercion::RefMutToShared, origin);
                at = to;
            }
            LeadingCoercion::Slice { len, mutability } => {
                let m = mutability.expect("mutability settled before Slice conversion");
                let (from, to) =
                    build_slice_coercion_signature(solver.graph, len, m, scope, origin);
                solver.record_param_upper(at, from, origin);
                at = to;
            }
            LeadingCoercion::Fn(arity) => {
                let fn_v = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
                solver.graph.write_head(fn_v, Head::Fn(arity), origin);
                solver.record_param_upper(at, fn_v, origin);
                at = fn_v;
            }
            LeadingCoercion::Index(head) => {
                let coerced_v = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
                solver.graph.write_head(coerced_v, head, origin);
                solver.record_param_upper(at, coerced_v, origin);
                at = coerced_v;
            }
        }
    }

    for cid in path.steps {
        let conv = solver.env.conversions.get(cid).clone();
        let mut tp_map = BTreeMap::new();
        let mut unused_infers = Vec::new();
        for tp in &conv.type_params {
            if !conv.brand_params.contains(tp) {
                let v = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
                tp_map.insert(tp.clone(), v);
            }
        }
        let from_v = solver.graph.instantiate_type(
            &conv.param,
            scope,
            origin,
            &mut tp_map,
            &conv.brand_params,
            &mut unused_infers,
        );
        let to_v = solver.graph.instantiate_type(
            &conv.result,
            scope,
            origin,
            &mut tp_map,
            &conv.brand_params,
            &mut unused_infers,
        );
        solver.record_param_upper(at, from_v, origin);
        if !conv.where_reqs.is_empty() {
            schedule_where_checks(solver, &conv.where_reqs, &tp_map, origin);
        }
        at = to_v;
    }

    solver.record_param_upper(at, param_raw, origin);
}

fn written_ptype_of_vertex(
    graph: &ConstraintGraph,
    p_raw: VertexId,
    above: &mut Vec<VertexId>,
) -> PType {
    let Some(head) = graph
        .own_head(p_raw)
        .filter(|_| !above.contains(&p_raw))
        .cloned()
    else {
        return PType::Any(Vec::new());
    };
    if graph.own_clash(p_raw) {
        return PType::Any(Vec::new());
    }
    above.push(p_raw);
    let children = head
        .parts()
        .into_iter()
        .filter_map(|k| {
            let c = graph.own_child(p_raw, &k)?;
            Some((k, written_ptype_of_vertex(graph, c, above)))
        })
        .collect();
    above.pop();
    PType::node(&head, children, false)
}

pub fn collect_written_ctor_tasks_pat(
    graph: &ConstraintGraph,
    arg_raw: VertexId,
    pat: &Type,
    param_tps: &BTreeSet<Name>,
    out: &mut Vec<TaskId>,
) {
    if matches!(pat, Type::Infer) {
        return;
    }
    if let Type::Param(name) = pat
        && param_tps.contains(name)
    {
        return;
    }
    let Some(hp) = pat.head() else {
        return;
    };
    let arg = graph.find_vertex(arg_raw);
    let lc = graph.find_lower_class(arg);
    out.push(graph.lower_classes.get(lc).constructor_task);

    for key in hp.parts() {
        if let (Some(&child_a), Some(child_pat)) =
            (graph.vertices.get(arg).children.get(&key), pat.child(&key))
        {
            collect_written_ctor_tasks_pat(graph, child_a, child_pat, param_tps, out);
        }
    }
}

pub fn collect_written_ctor_tasks_vertex(
    graph: &ConstraintGraph,
    arg_raw: VertexId,
    param_raw: VertexId,
    above: &mut Vec<VertexId>,
    out: &mut Vec<TaskId>,
) {
    let Some(head_p) = graph
        .own_head(param_raw)
        .filter(|_| !above.contains(&param_raw))
        .cloned()
    else {
        return;
    };
    let arg = graph.find_vertex(arg_raw);
    let lc = graph.find_lower_class(arg);
    out.push(graph.lower_classes.get(lc).constructor_task);

    above.push(param_raw);
    for key in head_p.parts() {
        if let Some(child_p) = graph.own_child(param_raw, &key)
            && graph.own_head(child_p).is_some()
            && let Some(&child_a) = graph.vertices.get(arg).children.get(&key)
        {
            collect_written_ctor_tasks_vertex(graph, child_a, child_p, above, out);
        }
    }
    above.pop();
}

// --- Unified Variance-Guided Effect Wiring (`S5-1`, `S5-3`, `T4`, `P4`) ---

fn mark_conv_aware(
    graph: &mut ConstraintGraph,
    v: VertexId,
    flags: u8,
    converting: bool,
    task: TaskId,
) {
    let effective = if converting && (flags & (eff::LOWER | eff::MERGE | eff::UPPER)) != 0 {
        eff::UPPER | (flags & eff::CLASS)
    } else {
        flags
    };
    graph.mark_effect(v, effective, task);
}

fn reach_conv_aware(
    graph: &mut ConstraintGraph,
    v_raw: VertexId,
    root_flags: u8,
    converting: bool,
    task: TaskId,
) {
    if !converting {
        graph.reach_effect(v_raw, root_flags, task);
        return;
    }
    let root = graph.find_vertex(v_raw);
    mark_conv_aware(graph, root, root_flags, true, task);
    graph.guard_subtree_upper(root, task);
    let mut visited = BTreeSet::from([root]);
    let mut stack: Vec<VertexId> = graph
        .vertices
        .get(root)
        .children
        .values()
        .map(|&c| graph.find_vertex(c))
        .collect();
    while let Some(d) = stack.pop() {
        if !visited.insert(d) {
            continue;
        }
        mark_conv_aware(graph, d, eff::ANY, true, task);
        let kids: Vec<VertexId> = graph
            .vertices
            .get(d)
            .children
            .values()
            .map(|&c| graph.find_vertex(c))
            .collect();
        stack.extend(kids);
    }
}

pub fn register_p4_passed(solver: &mut Solver<'_>, root_raw: VertexId, task: TaskId) {
    if solver.recording_ext_rules.is_some() {
        return;
    }
    let root = solver.graph.find_vertex(root_raw);
    let mut visited = BTreeSet::new();
    let mut stack = vec![root];
    while let Some(v) = stack.pop() {
        if !visited.insert(v) {
            continue;
        }
        if solver.graph.vertices.get(v).domain.kind == VertexKind::SchemeVertex {
            let lc = solver.graph.find_lower_class(v);
            solver.register_p4_consumer(lc, task);
        }
        let kids: Vec<VertexId> = solver
            .graph
            .vertices
            .get(v)
            .children
            .values()
            .map(|&c| solver.graph.find_vertex(c))
            .collect();
        stack.extend(kids);
    }
}

/// Variance-guided `S5-1`/`S5-3`/`P4` effect wiring of `arg` against signature `ty`.
pub fn wire_arg_for_param_ty(
    solver: &mut Solver<'_>,
    arg_opt: Option<VertexId>,
    ty: &Type,
    tp_set: &BTreeSet<Name>,
    brand_params: &BTreeSet<Name>,
    converting: bool,
    task: TaskId,
) {
    if matches!(ty, Type::Infer) || matches!(ty, Type::Param(n) if tp_set.contains(n)) {
        if let Some(a) = arg_opt {
            reach_conv_aware(solver.graph, a, eff::UPPER | eff::CLASS, converting, task);
            if !converting {
                register_p4_passed(solver, a, task);
            }
        }
        return;
    }
    let head = if let Type::Param(n) = ty
        && brand_params.contains(n)
    {
        Some(Head::Brand(Arena::<crate::primitive::BrandId, ()>::id_at(0)))
    } else {
        ty.head()
    };
    let Some(head) = head else {
        return;
    };
    if let Some(a) = arg_opt {
        mark_conv_aware(solver.graph, a, eff::UPPER, converting, task);
        if !converting
            && matches!(head, Head::Fn(_))
            && solver.graph.vertices.get(solver.graph.find_vertex(a)).domain.kind
                == VertexKind::SchemeVertex
        {
            let lc = solver.graph.find_lower_class(a);
            solver.register_p4_consumer(lc, task);
        }
    }
    for key in head.parts() {
        let ak = arg_opt.and_then(|a| {
            let ar = solver.graph.find_vertex(a);
            solver.graph.vertices.get(ar).children.get(&key).copied()
        });
        if ak.is_none()
            && let Some(a) = arg_opt
        {
            solver.graph.guard_subtree_upper(a, task);
            if !converting && head.variance(&key) == Variance::Invariant {
                solver.graph.guard_subtree_lower(a, task);
            }
        }
        match head.variance(&key) {
            Variance::Covariant => {
                let sub_ty = ty.child(&key).unwrap_or(&Type::Infer);
                wire_arg_for_param_ty(solver, ak, sub_ty, tp_set, brand_params, converting, task);
            }
            Variance::Invariant => {
                if let Some(ak_v) = ak {
                    reach_conv_aware(solver.graph, ak_v, eff::ANY, converting, task);
                }
            }
        }
    }
}

/// Variance-guided `S5-1`/`S5-3`/`P4` effect wiring of `arg` against an instantiated `param_raw` vertex.
pub fn wire_arg_for_param_vertex(
    solver: &mut Solver<'_>,
    arg_opt: Option<VertexId>,
    param_raw: VertexId,
    is_own_param: bool,
    above: &mut Vec<VertexId>,
    converting: bool,
    task: TaskId,
) {
    let param = solver.graph.find_vertex(param_raw);
    let head_opt = if !is_own_param || above.contains(&param_raw) {
        None
    } else {
        solver.graph.own_head(param_raw).cloned()
    };
    let Some(head) = head_opt else {
        let instantiates =
            solver.graph.vertices.get(param).domain.kind == VertexKind::TypeVertex;
        if let Some(a) = arg_opt {
            reach_conv_aware(solver.graph, a, eff::UPPER | eff::CLASS, converting, task);
            if !converting && instantiates {
                register_p4_passed(solver, a, task);
            }
        }
        let writes_fn = arg_opt.is_some_and(|a| {
            let ar = solver.graph.find_vertex(a);
            instantiates
                && solver.graph.vertices.get(ar).domain.kind == VertexKind::SchemeVertex
                && !matches!(
                    solver.graph.constructor_of(ar),
                    crate::theory::core::ConstructorState::None
                        | crate::theory::core::ConstructorState::Some(_)
                )
        });
        let p_flags = eff::LOWER | eff::CLASS | if writes_fn { eff::MERGE } else { 0 };
        reach_conv_aware(solver.graph, param, p_flags, converting, task);
        return;
    };

    if let Some(a) = arg_opt {
        mark_conv_aware(solver.graph, a, eff::UPPER, converting, task);
        if !converting
            && matches!(head, Head::Fn(_))
            && solver.graph.vertices.get(solver.graph.find_vertex(a)).domain.kind
                == VertexKind::SchemeVertex
        {
            let lc = solver.graph.find_lower_class(a);
            solver.register_p4_consumer(lc, task);
        }
    }
    above.push(param_raw);
    for key in head.parts() {
        let ak = arg_opt.and_then(|a| {
            let ar = solver.graph.find_vertex(a);
            solver.graph.vertices.get(ar).children.get(&key).copied()
        });
        if ak.is_none()
            && let Some(a) = arg_opt
        {
            solver.graph.guard_subtree_upper(a, task);
            if !converting && head.variance(&key) == Variance::Invariant {
                solver.graph.guard_subtree_lower(a, task);
            }
        }
        let (pk_opt, child_is_own) = match solver.graph.own_child(param_raw, &key) {
            Some(own_c) => (Some(own_c), true),
            None => (solver.graph.vertices.get(param).children.get(&key).copied(), false),
        };
        match head.variance(&key) {
            Variance::Covariant => {
                if let Some(pk_v) = pk_opt {
                    wire_arg_for_param_vertex(
                        solver,
                        ak,
                        pk_v,
                        child_is_own,
                        above,
                        converting,
                        task,
                    );
                } else if let Some(ak_v) = ak {
                    reach_conv_aware(solver.graph, ak_v, eff::UPPER | eff::CLASS, converting, task);
                    if !converting {
                        register_p4_passed(solver, ak_v, task);
                    }
                }
            }
            Variance::Invariant => {
                for mv in ak.into_iter().chain(pk_opt) {
                    reach_conv_aware(solver.graph, mv, eff::ANY, converting, task);
                }
            }
        }
    }
    above.pop();
}

/// Wires effects that any eligible `B2` conversion could have on `arg` (`effects::conversions`).
pub fn wire_conversions_on_arg(solver: &mut Solver<'_>, arg_raw: VertexId, task: TaskId) {
    let arg = solver.graph.find_vertex(arg_raw);
    let convs: Vec<_> = solver
        .env
        .conversions
        .iter()
        .map(|(_, c)| c.clone())
        .collect();
    for conv in convs {
        let tp_set: BTreeSet<Name> = conv.type_params.iter().cloned().collect();
        wire_arg_for_param_ty(
            solver,
            Some(arg),
            &conv.param,
            &tp_set,
            &conv.brand_params,
            true,
            task,
        );
        match &conv.param {
            Type::Ref(kind, target) => {
                let Some(&below_raw) = solver.graph.vertices.get(arg).children.get(&PartKey::Target)
                else {
                    continue;
                };
                let below = solver.graph.find_vertex(below_raw);
                let already_shared = solver
                    .graph
                    .vertices
                    .get(arg)
                    .written_heads
                    .contains_key(&Head::Ref(Mutability::Shared));
                if *kind == Mutability::Shared && !already_shared {
                    mark_conv_aware(solver.graph, below, eff::MERGE, true, task);
                }
                if matches!(target.as_ref(), Type::Slice(_)) {
                    match kind {
                        Mutability::Exclusive => {
                            reach_conv_aware(solver.graph, below, eff::ANY, true, task);
                        }
                        Mutability::Shared => {
                            mark_conv_aware(solver.graph, below, eff::UPPER, true, task);
                            if let Some(&elem) =
                                solver.graph.vertices.get(below).children.get(&PartKey::Elem)
                            {
                                reach_conv_aware(
                                    solver.graph,
                                    elem,
                                    eff::UPPER | eff::CLASS,
                                    true,
                                    task,
                                );
                            }
                        }
                    }
                }
            }
            Type::Object(_) | Type::VariantError(_) | Type::Enum(_, _) => {
                if let Some(hp) = conv.param.head()
                    && matches!(
                        hp.constructor(),
                        Some(Constructor::Object | Constructor::VariantError | Constructor::Enum(_))
                    )
                {
                    let existing_kids: Vec<VertexId> = hp
                        .parts()
                        .into_iter()
                        .filter_map(|k| solver.graph.vertices.get(arg).children.get(&k).copied())
                        .collect();
                    for ck in existing_kids {
                        reach_conv_aware(solver.graph, ck, eff::UPPER | eff::CLASS, true, task);
                    }
                }
            }
            _ => {}
        }
    }
}

pub(crate) fn defer_open_tasks(
    scheduler: &mut DepScheduler<TaskId>,
    task: TaskId,
    deps: Vec<TaskId>,
) -> bool {
    let canon_task = scheduler.find(task);
    let mut added = false;
    for raw_dep in deps {
        let dep = scheduler.find(raw_dep);
        if dep != canon_task && !scheduler.is_done(dep) {
            scheduler.add_dep(canon_task, dep);
            added = true;
        }
    }
    if added {
        scheduler.requeue_open(&[canon_task]);
    }
    added
}

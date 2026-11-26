//! Dimension 4 monomorphization of `TypeVertex` (`P1-1`, `P1-2`, `P1-3`),
//! polymorphic target connection, and value/scheme call dispatch (`P3`).

use std::collections::BTreeSet;

use crate::primitive::domain::VertexKind;
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::{Constructor, Head, PartKey};
use crate::primitive::{ClosureId, OriginId};
use crate::theory::boundary::call::{
    emit_arg_to_param, register_p4_passed, wire_conversions_on_arg,
};
use crate::theory::core::{
    ConstructorState, GuardSpec, TaskId, VertexDecision, VertexId, eff,
};
use crate::theory::poly::scheme::instantiate_closure_for_call;
use crate::theory::solve::{ExtRuleKind, Solver};

/// Full `대상 연결(source, target)` across Dimensions 2, 3, and 4 (`§1.2`, `B8`, `P1-1`).
pub fn connect_to_target(
    solver: &mut Solver<'_>,
    source_raw: VertexId,
    target_raw: VertexId,
    allow_conversions: bool,
    origin: OriginId,
) {
    if let Some(ref mut list) = solver.recording_ext_rules {
        list.push(ExtRuleKind::Connect {
            source: source_raw,
            target: target_raw,
            allow_conversions,
            origin,
        });
        return;
    }
    let source = solver.graph.find_vertex(source_raw);
    let target = solver.graph.find_vertex(target_raw);
    if source == target {
        return;
    }

    let asks_p1 = solver.asks_p1(source_raw, target_raw);

    let open_scheme_check = asks_p1
        && solver.graph.vertices.get(source).written_heads.is_empty()
        && solver.graph.vertices.get(source).domain.is_unconstrained_entries()
        && solver.graph.constructor_of(source) == ConstructorState::Undecided;

    if open_scheme_check {
        let src_lc = solver.graph.find_lower_class(source);
        let ctor_task = solver.graph.lower_classes.get(src_lc).constructor_task;
        let task = solver.register_ext_rule(
            ExtRuleKind::MonomorphConnect {
                source: source_raw,
                target: target_raw,
                allow_conversions,
                origin,
            },
            &[ctor_task],
            GuardSpec::default(),
        );
        if allow_conversions {
            wire_conversions_on_arg(solver, source_raw, task);
        }
        solver
            .graph
            .reach_effect(source_raw, eff::UPPER | eff::CLASS, task);
        solver
            .graph
            .reach_effect(target_raw, eff::LOWER | eff::CLASS | eff::MERGE, task);
        register_p4_passed(solver, source_raw, task);
        return;
    }

    if asks_p1 {
        for n in scheme_arities_of(solver, source_raw) {
            solver.write_p1_fn_head(target_raw, n, origin);
        }
    }

    connect_now(solver, source_raw, target_raw, allow_conversions, origin);
}

fn connect_now(
    solver: &mut Solver<'_>,
    source_raw: VertexId,
    target_raw: VertexId,
    allow_conversions: bool,
    origin: OriginId,
) {
    if solver.graph.find_vertex(source_raw) == solver.graph.find_vertex(target_raw) {
        return;
    }
    if solver.graph.own_head(target_raw).is_none() {
        solver.graph.record_general_lower(source_raw, target_raw, origin);
    } else if allow_conversions {
        emit_arg_to_param(solver, source_raw, target_raw, origin);
    } else {
        solver.record_param_upper(source_raw, target_raw, origin);
    }
}

pub(crate) fn scheme_arities_of(solver: &Solver<'_>, source_raw: VertexId) -> BTreeSet<usize> {
    let source = solver.graph.find_vertex(source_raw);
    let mut arities = BTreeSet::new();
    for h in solver.graph.vertices.get(source).written_heads.keys() {
        if let Head::Scheme(cs) = h {
            for &cid in cs {
                arities.insert(solver.closures.arity(cid));
            }
        }
    }
    if arities.is_empty()
        && solver.graph.constructor_of(source) != ConstructorState::Some(Constructor::Scheme)
    {
        return arities;
    }
    let lc = solver.graph.find_lower_class(source);
    for &m_raw in &solver.graph.lower_classes.get(lc).members {
        let m = solver.graph.find_vertex(m_raw);
        for h in solver.graph.vertices.get(m).written_heads.keys() {
            if let Head::Scheme(cs) = h {
                for &cid in cs {
                    arities.insert(solver.closures.arity(cid));
                }
            }
        }
        if let VertexDecision::Decided {
            head: Head::Scheme(ref cs),
            ..
        } = solver.graph.vertices.get(m).decision
        {
            for &cid in cs {
                arities.insert(solver.closures.arity(cid));
            }
        }
    }
    for &(inp_raw, _) in &solver.graph.lower_classes.get(lc).as_underscore_inputs {
        let inp = solver.graph.find_vertex(inp_raw);
        if let VertexDecision::Decided {
            head: Head::Scheme(ref cs),
            ..
        } = solver.graph.vertices.get(inp).decision
        {
            for &cid in cs {
                arities.insert(solver.closures.arity(cid));
            }
        }
    }
    arities
}

/// Polymorphic `대상 연결(source, target)` without declared conversions (`§1.2`, `S8`).
pub fn target_connect(
    solver: &mut Solver<'_>,
    source: VertexId,
    target: VertexId,
    origin: OriginId,
) {
    connect_to_target(solver, source, target, false, origin);
}

/// Executes or partially evaluates `MonomorphConnect` (`Rule::Pass`, `P1-1`, `S9-2`).
pub fn run_monomorph_connect(
    solver: &mut Solver<'_>,
    task: TaskId,
    source_raw: VertexId,
    target_raw: VertexId,
    allow_conversions: bool,
    origin: OriginId,
    in_scc: Option<&BTreeSet<TaskId>>,
) -> bool {
    let source = solver.graph.find_vertex(source_raw);
    let target = solver.graph.find_vertex(target_raw);
    if source == target {
        return true;
    }
    let src_lc = solver.graph.find_lower_class(source);
    let ctor_task = solver
        .graph
        .scheduler
        .find(solver.graph.lower_classes.get(src_lc).constructor_task);

    let ctor = solver.graph.ctor_for_rule(source, in_scc);
    let is_scheme = match ctor {
        ConstructorState::Undecided => {
            if in_scc.is_some() {
                false
            } else {
                solver.graph.scheduler.add_dep(task, ctor_task);
                solver.graph.scheduler.requeue_open(&[task]);
                return false;
            }
        }
        ConstructorState::Conflict | ConstructorState::Failed => {
            return true;
        }
        ConstructorState::Some(Constructor::Scheme) => true,
        ConstructorState::None | ConstructorState::Some(_) => false,
    };

    if is_scheme {
        for n in scheme_arities_of(solver, source) {
            solver.write_p1_fn_head(target_raw, n, origin);
        }
    } else if in_scc.is_none() && solver.graph.own_head(target_raw).is_none() {
        // Wait for any sibling `MonomorphConnect` that can still write `Fn` on `target_raw` (`G3`).
        let other_writers = solver.pending_monomorph_writers_for(target_raw, task);
        if crate::theory::boundary::call::defer_open_tasks(
            &mut solver.graph.scheduler,
            task,
            other_writers,
        ) {
            return false;
        }
    }

    connect_now(solver, source_raw, target_raw, allow_conversions, origin);
    true
}

/// Instantiates every closure in `closures` at most once per `(closure, fn_upper)` (`P1-2`).
pub fn instantiate_scheme_into_fn_upper(
    solver: &mut Solver<'_>,
    closures: &BTreeSet<ClosureId>,
    fn_upper_raw: VertexId,
    expected_arity: usize,
    origin: OriginId,
) {
    let fn_upper = solver.graph.find_vertex(fn_upper_raw);
    let fn_params: Vec<VertexId> = (0..expected_arity)
        .map(|i| solver.graph.ensure_child(fn_upper, PartKey::Param(i), origin))
        .collect();
    let fn_ret = solver
        .graph
        .ensure_child(fn_upper, PartKey::Result, origin);

    for &cid in closures {
        if solver
            .closures
            .instantiated_fn_uppers
            .insert((cid, fn_upper))
        {
            instantiate_closure_for_call(solver, cid, &fn_params, fn_ret, origin);
        }
    }
}

/// Emits a call `callee(args)` on a value expression (`P1-1`, `P1-3`, `P3`).
pub fn emit_value_call(
    solver: &mut Solver<'_>,
    callee_raw: VertexId,
    args: Vec<VertexId>,
    result_raw: VertexId,
    origin: OriginId,
) {
    if let Some(ref mut list) = solver.recording_ext_rules {
        list.push(ExtRuleKind::CalleeApply {
            callee: callee_raw,
            args,
            result: result_raw,
            origin,
        });
        return;
    }

    if solver.is_unwritten_for_p1(callee_raw) {
        solver.write_p1_fn_head(callee_raw, args.len(), origin);
    }

    if solver.placing_depth > 0 {
        solver.deferred_calls.push((
            callee_raw,
            args,
            result_raw,
            origin,
            solver.current_ctx.clone(),
        ));
        return;
    }

    finish_value_call(solver, callee_raw, args, result_raw, origin);
}

pub(crate) fn finish_value_call(
    solver: &mut Solver<'_>,
    callee_raw: VertexId,
    args: Vec<VertexId>,
    result_raw: VertexId,
    origin: OriginId,
) {
    let arity = args.len();
    if solver.is_unwritten_for_p1(callee_raw) {
        solver.write_p1_fn_head(callee_raw, arity, origin);
    }

    let callee = solver.graph.find_vertex(callee_raw);
    // `P1-3`: A `TypeVertex` with unique syntactic `Head::Fn(arity)` connects immediately.
    if solver.graph.vertices.get(callee).domain.kind == VertexKind::TypeVertex
        && !solver.graph.own_clash(callee_raw)
        && solver.graph.own_head(callee_raw) == Some(&Head::Fn(arity))
    {
        connect_direct_fn_call(solver, callee_raw, &args, result_raw, origin);
        return;
    }

    let callee_lc = solver.graph.find_lower_class(callee);
    let ctor_task = solver.graph.lower_classes.get(callee_lc).constructor_task;

    let task = solver.register_ext_rule(
        ExtRuleKind::CalleeApply {
            callee: callee_raw,
            args: args.clone(),
            result: result_raw,
            origin,
        },
        &[ctor_task],
        GuardSpec::default(),
    );

    for &arg in &args {
        solver.graph.reach_effect(arg, eff::UPPER | eff::CLASS, task);
        wire_conversions_on_arg(solver, arg, task);
        register_p4_passed(solver, arg, task);
    }
    solver
        .graph
        .reach_effect(result_raw, eff::LOWER | eff::CLASS, task);

    if solver.graph.constructor_of(callee) == ConstructorState::Undecided
        && !solver.graph.vertices.get(callee).has_explicit_head
    {
        let writes = solver.graph.vertices.get(callee).domain.kind == VertexKind::TypeVertex;
        if !writes {
            solver
                .graph
                .vertices
                .get_mut(callee)
                .callee_apply_guards
                .push(task);
        }
        solver.graph.mark_effect(
            callee,
            if writes {
                eff::CLASS | eff::MERGE
            } else {
                eff::CLASS
            },
            task,
        );
    }
    solver.graph.guard_subtree_lower(callee, task);
    solver.graph.guard_subtree_upper(callee, task);
    if solver.graph.vertices.get(callee).domain.kind == VertexKind::SchemeVertex {
        solver.register_p4_consumer(callee_lc, task);
    }
}

/// Executes `CalleeApply` (`Rule::Apply`, `P1-1`, `P1-3`, `P3`, `S9-2`).
pub fn run_callee_apply(
    solver: &mut Solver<'_>,
    exec: (TaskId, Option<&BTreeSet<TaskId>>),
    callee_raw: VertexId,
    args: Vec<VertexId>,
    result_raw: VertexId,
    origin: OriginId,
) -> bool {
    let (task, in_scc) = exec;
    let callee = solver.graph.find_vertex(callee_raw);
    let callee_lc = solver.graph.find_lower_class(callee);
    let ctor_task = solver
        .graph
        .scheduler
        .find(solver.graph.lower_classes.get(callee_lc).constructor_task);

    let open_type = solver.is_unwritten_for_p1(callee_raw);

    let ctor = match solver.graph.ctor_for_rule(callee, in_scc) {
        ConstructorState::Undecided if in_scc.is_some() && open_type => ConstructorState::None,
        ConstructorState::Undecided => {
            if in_scc.is_none() {
                solver.graph.scheduler.add_dep(task, ctor_task);
                solver.graph.scheduler.requeue_open(&[task]);
            }
            return false;
        }
        ConstructorState::Conflict | ConstructorState::Failed => return true,
        other => other,
    };

    match ctor {
        ConstructorState::Some(Constructor::Fn(n)) => {
            if n != args.len() {
                solver.graph.fail_call_result(result_raw);
                solver.emit_contextual_refusal(
                    Refusal {
                        kind: RefusalKind::Unassignable,
                        site: origin,
                        causes: BTreeSet::from([
                            origin,
                            solver.graph.vertices.get(callee).primary_origin,
                        ]),
                        detail: format!("`Fn` expects {n} arguments, got {} (P1-3)", args.len()),
                    },
                    false,
                );
                return true;
            }
            connect_direct_fn_call(solver, callee_raw, &args, result_raw, origin);
            true
        }
        ConstructorState::None if open_type => {
            solver.write_p1_fn_head(callee_raw, args.len(), origin);
            connect_direct_fn_call(solver, callee_raw, &args, result_raw, origin);
            true
        }
        ConstructorState::Some(Constructor::Scheme) => {
            schedule_scheme_instantiate(solver, callee_raw, args, result_raw, origin);
            true
        }
        _ => {
            solver.graph.fail_call_result(result_raw);
            solver.emit_contextual_refusal(
                Refusal {
                    kind: RefusalKind::AmbiguousAlternative,
                    site: origin,
                    causes: BTreeSet::from([
                        origin,
                        solver.graph.vertices.get(callee).primary_origin,
                    ]),
                    detail: "callee value is neither `Fn` nor a polymorphic scheme (P1-3, P3)"
                        .to_owned(),
                },
                false,
            );
            true
        }
    }
}

fn schedule_scheme_instantiate(
    solver: &mut Solver<'_>,
    callee: VertexId,
    args: Vec<VertexId>,
    result: VertexId,
    origin: OriginId,
) {
    let callee_dec = solver.graph.vertices.get(callee).decision_task;
    let task = solver.register_ext_rule(
        ExtRuleKind::SchemeInstantiate {
            callee,
            args: args.clone(),
            result,
            origin,
        },
        &[callee_dec],
        GuardSpec::default(),
    );
    for &arg in &args {
        solver.graph.reach_effect(arg, eff::UPPER | eff::CLASS, task);
        wire_conversions_on_arg(solver, arg, task);
        register_p4_passed(solver, arg, task);
    }
    solver.graph.reach_effect(result, eff::LOWER | eff::CLASS, task);
    let callee_lc = solver.graph.find_lower_class(callee);
    solver.register_p4_consumer(callee_lc, task);
}

/// Executes `SchemeInstantiate` (`Rule::Instantiate`, `P3`).
pub fn run_scheme_instantiate(
    solver: &mut Solver<'_>,
    exec: (TaskId, Option<&BTreeSet<TaskId>>),
    callee_raw: VertexId,
    args: Vec<VertexId>,
    result: VertexId,
    origin: OriginId,
) -> bool {
    let (task, in_scc) = exec;
    let callee = solver.graph.find_vertex(callee_raw);
    let callee_dec = solver
        .graph
        .scheduler
        .find(solver.graph.vertices.get(callee).decision_task);

    if let Some(scc_set) = in_scc {
        if scc_set.contains(&callee_dec) || !solver.graph.scheduler.is_done(callee_dec) {
            return false;
        }
    } else if matches!(
        solver.graph.vertices.get(callee).decision,
        VertexDecision::Undecided
    ) {
        solver.graph.scheduler.add_dep(task, callee_dec);
        solver.graph.scheduler.requeue_open(&[task]);
        return false;
    }

    match solver.graph.vertices.get(callee).decision.clone() {
        VertexDecision::Undecided => false,
        VertexDecision::Decided {
            head: Head::Scheme(cs),
            ..
        } => {
            for cid in cs {
                instantiate_closure_for_call(solver, cid, &args, result, origin);
            }
            true
        }
        _ => true,
    }
}

fn connect_direct_fn_call(
    solver: &mut Solver<'_>,
    fn_v: VertexId,
    args: &[VertexId],
    result: VertexId,
    origin: OriginId,
) {
    for (i, &arg) in args.iter().enumerate() {
        let param_v = solver.graph.ensure_child(fn_v, PartKey::Param(i), origin);
        solver.emit_value_to_target(arg, param_v, origin);
    }
    let ret_v = solver.graph.ensure_child(fn_v, PartKey::Result, origin);
    solver.emit_value_to_target(ret_v, result, origin);
}

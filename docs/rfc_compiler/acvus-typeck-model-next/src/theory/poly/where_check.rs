//! Dimension 4 call-site and struct-construction `where` requirement
//! verification (`P10`, `R1`).

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::domain::VertexKind;
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::Type;
use crate::primitive::{Name, OriginId};
use crate::store::id::Arena;
use crate::theory::boundary::call::emit_free_call;
use crate::theory::core::{CompleteState, ConstraintGraph, GuardSpec, TaskId, VertexId};
use crate::theory::poly::decl::WhereReqSig;
use crate::theory::poly::scheme::ClosureStore;
use crate::theory::solve::{ExtRuleKind, Solver};

/// Canonical key `(function_name, concrete_arg_types)` for `P10` memoization.
pub type ReqKey = (Name, Vec<Type>);

/// Recorded call sites and parent requirements standing on a checked [`ReqKey`] (`P10`).
#[derive(Clone, Default, Debug)]
pub struct CheckedRequirement {
    pub stands: Vec<(Option<ReqKey>, OriginId, OriginId)>,
}

/// Schedules `P10` `where` requirement checks for `where_reqs` using `tp_map`.
pub fn schedule_where_checks(
    solver: &mut Solver<'_>,
    where_reqs: &[WhereReqSig],
    tp_map: &BTreeMap<Name, VertexId>,
    call_origin: OriginId,
) {
    let scope = solver.graph.scopes.root();
    let empty_brands = BTreeSet::new();
    for req in where_reqs {
        let mut local_tps = tp_map.clone();
        let mut unused_infers = Vec::new();
        let arg_vertices: Vec<VertexId> = req
            .args
            .iter()
            .map(|arg_ty| {
                solver.graph.instantiate_type(
                    arg_ty,
                    scope,
                    req.origin,
                    &mut local_tps,
                    &empty_brands,
                    &mut unused_infers,
                )
            })
            .collect();
        register_where_check_rule(solver, req.clone(), arg_vertices, call_origin);
    }
}

/// Registers a single `P10` `WhereCheck` rule over instantiated argument vertices.
pub fn register_where_check_rule(
    solver: &mut Solver<'_>,
    req: WhereReqSig,
    arg_vertices: Vec<VertexId>,
    call_origin: OriginId,
) {
    if let Some(ref mut list) = solver.recording_ext_rules {
        list.push(ExtRuleKind::WhereCheck {
            req,
            arg_vertices,
            call_origin,
        });
        return;
    }
    let mut read_tasks: Vec<TaskId> = arg_vertices
        .iter()
        .map(|&v| solver.graph.ensure_complete_task(v))
        .collect();
    read_tasks.sort();
    read_tasks.dedup();

    solver.register_ext_rule(
        ExtRuleKind::WhereCheck {
            req,
            arg_vertices,
            call_origin,
        },
        &read_tasks,
        GuardSpec::default(),
    );
}

/// Executes `P10` (`WhereCheck`) once all argument vertices are `Complete`.
pub fn run_where_check(
    solver: &mut Solver<'_>,
    task: TaskId,
    req: WhereReqSig,
    arg_vertices: Vec<VertexId>,
    call_origin: OriginId,
    in_scc: Option<&BTreeSet<TaskId>>,
) -> bool {
    let mut pending_comps = Vec::new();
    for &v in &arg_vertices {
        let comp = solver.graph.ensure_complete_task(v);
        if let Some(scc_set) = in_scc {
            if scc_set.contains(&comp) || !solver.graph.scheduler.is_done(comp) {
                return false;
            }
        } else if !solver.graph.scheduler.is_done(comp) {
            pending_comps.push(comp);
        }
    }
    if !pending_comps.is_empty() {
        for ct in pending_comps {
            solver.graph.scheduler.add_dep(task, ct);
        }
        solver.graph.scheduler.requeue_open(&[task]);
        return false;
    }

    let mut concrete_args = Vec::with_capacity(arg_vertices.len());
    for v_raw in arg_vertices {
        let v = solver.graph.find_vertex(v_raw);
        if solver.graph.vertices.get(v).complete == CompleteState::Failed {
            return true;
        }
        let Some(ty) = solver.graph.read_type(v) else {
            return true;
        };
        concrete_args.push(ty);
    }

    let key: ReqKey = (req.func.clone(), concrete_args);
    let parent_req = solver.current_ctx.req.clone();
    let is_first = {
        let checked = solver
            .closures
            .checked_requirements
            .entry(key.clone())
            .or_default();
        checked.stands.push((parent_req, call_origin, req.origin));
        checked.stands.len() == 1
    };

    if is_first {
        let check_orig =
            Arena::<OriginId, ()>::id_at(1_000_000 + solver.closures.checked_requirements.len());
        solver
            .closures
            .synthetic_req_origins
            .insert(check_orig, key.clone());
        let scope = solver.graph.scopes.root();
        let empty_brands = BTreeSet::new();
        let fresh_args: Vec<VertexId> = key
            .1
            .iter()
            .map(|ty| {
                let mut tps = BTreeMap::new();
                let mut infers = Vec::new();
                solver.graph.instantiate_type(
                    ty,
                    scope,
                    check_orig,
                    &mut tps,
                    &empty_brands,
                    &mut infers,
                )
            })
            .collect();
        let result = solver
            .graph
            .new_vertex(scope, VertexKind::SchemeVertex, check_orig);

        let prev_ctx = solver.current_ctx.clone();
        solver.current_ctx.req = Some(key);
        solver.current_ctx.boundary = None;
        emit_free_call(solver, None, req.func, &fresh_args, result, check_orig);
        solver.current_ctx = prev_ctx;
    }
    true
}

/// Converts any internal failures inside `WhereCheck` subgraphs into unmet
/// requirements and emits `UnsatisfiedRequirement` at every root call site (`P10`, `R1`).
pub fn flush_unmet_requirements(closures: &mut ClosureStore, graph: &mut ConstraintGraph) {
    if closures.checked_requirements.is_empty() {
        return;
    }

    graph.refusals.retain(|r| {
        if let Some(key) = closures.synthetic_req_origins.get(&r.site) {
            closures.unmet_requirements.insert(key.clone());
            return false;
        }
        for c in &r.causes {
            if let Some(key) = closures.synthetic_req_origins.get(c) {
                closures.unmet_requirements.insert(key.clone());
                return false;
            }
        }
        true
    });

    if closures.unmet_requirements.is_empty() {
        return;
    }

    fn collect_unmet_origins(
        closures: &ClosureStore,
        key: &ReqKey,
        req_origin: OriginId,
        above: &mut Vec<ReqKey>,
    ) -> Vec<OriginId> {
        if closures.unmet_requirements.contains(key) {
            return vec![req_origin];
        }
        if above.contains(key) {
            return Vec::new();
        }
        above.push(key.clone());
        let mut out = Vec::new();
        for (below, checked) in &closures.checked_requirements {
            for &(ref under, _, sub_req_orig) in &checked.stands {
                if under.as_ref() == Some(key) {
                    out.extend(collect_unmet_origins(closures, below, sub_req_orig, above));
                }
            }
        }
        above.pop();
        out
    }

    for (key, checked) in &closures.checked_requirements {
        for &(ref under, call_origin, req_origin) in &checked.stands {
            if under.is_some() {
                continue;
            }
            let unmet_origins =
                collect_unmet_origins(closures, key, req_origin, &mut Vec::new());
            for uorig in unmet_origins {
                graph.emit_refusal(Refusal {
                    kind: RefusalKind::UnsatisfiedRequirement,
                    site: call_origin,
                    causes: BTreeSet::from([call_origin, uorig]),
                    detail: format!("unsatisfied `where` requirement `{}` (P10)", key.0),
                });
            }
        }
    }
}

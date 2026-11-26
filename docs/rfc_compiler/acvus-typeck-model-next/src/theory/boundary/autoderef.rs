//! Dimension 3 `e?` error propagation (`B5`), field auto-dereference (`B6`),
//! and method receiver reference adjustment (`B6`).

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::domain::{DomainState, VertexKind};
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::scope::Scopes;
use crate::primitive::ty::{Constructor, Head, Mutability, PartKey, Type, VariantOf};
use crate::primitive::{Name, OriginId};
use crate::theory::boundary::call::{
    wire_arg_for_param_ty, wire_arg_for_param_vertex, wire_conversions_on_arg,
};
use crate::theory::core::{ConstructorState, GuardSpec, TaskId, VertexId, eff};
use crate::theory::solve::{ExtRuleKind, Solver};

/// Ordered alternatives of `B6` method receiver adjustment.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ReceiverAdj {
    AsIs,
    RefMut,
    RefShared,
}

/// Emits `B5` constraints for `operand?` returning into `return_target`.
pub fn emit_try_error(
    solver: &mut Solver<'_>,
    operand: VertexId,
    expr_vertex: VertexId,
    return_target: VertexId,
    origin: OriginId,
) {
    let scope = solver
        .graph
        .vertices
        .get(solver.graph.find_vertex(expr_vertex))
        .scope;
    let ok_v = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
    let err_v = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);

    let res_upper = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
    solver.graph.link_parent_child(
        res_upper,
        PartKey::Payload(VariantOf::Result, Name::new("Ok")),
        ok_v,
        origin,
    );
    solver.graph.link_parent_child(
        res_upper,
        PartKey::Payload(VariantOf::Result, Name::new("Err")),
        err_v,
        origin,
    );
    solver.graph.write_head(res_upper, Head::Result, origin);

    solver.record_param_upper(operand, res_upper, origin);
    solver.graph.record_general_lower(ok_v, expr_vertex, origin);

    register_try_error_rule(solver, err_v, return_target, origin);
}

/// Registers the `B5` conditional rule on `err_v_raw` and `return_target` (`S5-3`).
pub fn register_try_error_rule(
    solver: &mut Solver<'_>,
    err_v_raw: VertexId,
    return_target: VertexId,
    origin: OriginId,
) {
    let err_v = solver.graph.find_vertex(err_v_raw);
    if let Some(ref mut list) = solver.recording_ext_rules {
        list.push(ExtRuleKind::TryError {
            err_v,
            return_target,
            origin,
        });
        return;
    }
    let err_lc = solver.graph.find_lower_class(err_v);
    let ctor_task = solver.graph.lower_classes.get(err_lc).constructor_task;

    let err_written = solver.graph.own_head(return_target) == Some(&Head::Result)
        && solver
            .graph
            .own_child(
                return_target,
                &PartKey::Payload(VariantOf::Result, Name::new("Err")),
            )
            .is_some_and(|e| solver.graph.own_head(e).is_some());

    let task = solver.register_ext_rule(
        ExtRuleKind::TryError {
            err_v,
            return_target,
            origin,
        },
        &[ctor_task],
        GuardSpec::default(),
    );

    let err_flags = if err_written {
        eff::UPPER
    } else {
        eff::UPPER | eff::CLASS
    };
    solver.graph.reach_effect(err_v, err_flags, task);
    wire_arg_for_param_vertex(solver, None, return_target, true, &mut Vec::new(), false, task);
}

/// Executes or partially evaluates `B5` (`TryError`).
pub fn run_try_error(
    solver: &mut Solver<'_>,
    task: TaskId,
    err_v_raw: VertexId,
    return_target: VertexId,
    origin: OriginId,
    in_scc: Option<&BTreeSet<TaskId>>,
) -> bool {
    let err_v = solver.graph.find_vertex(err_v_raw);
    let err_lc = solver.graph.find_lower_class(err_v);
    let ctor_task = solver
        .graph
        .scheduler
        .find(solver.graph.lower_classes.get(err_lc).constructor_task);

    let ctor = solver.graph.ctor_for_rule(err_v, in_scc);
    if ctor == ConstructorState::Undecided {
        if in_scc.is_none() {
            solver.graph.scheduler.add_dep(task, ctor_task);
            solver.graph.scheduler.requeue_open(&[task]);
        }
        return false;
    }

    match ctor {
        ConstructorState::Failed | ConstructorState::Conflict => true,
        ConstructorState::Undecided => false,
        ConstructorState::None => {
            let causes = BTreeSet::from([origin, solver.graph.vertices.get(err_v).primary_origin]);
            solver.emit_contextual_refusal(
                Refusal {
                    kind: RefusalKind::AmbiguousAlternative,
                    site: origin,
                    causes,
                    detail: "`?` error vertex has no constructor source (B5-4)".to_owned(),
                },
                false,
            );
            true
        }
        ConstructorState::Some(ctor) => {
            let scope = solver.graph.vertices.get(err_v).scope;
            let wrapped_err = match ctor {
                Constructor::Enum(n)
                | Constructor::Struct(n, _)
                | Constructor::Extern { name: n, .. } => {
                    let w = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
                    solver.graph.link_parent_child(
                        w,
                        PartKey::Payload(VariantOf::VariantError, n.clone()),
                        err_v,
                        origin,
                    );
                    solver.graph.write_head(
                        w,
                        Head::VariantError(BTreeSet::from([n])),
                        origin,
                    );
                    w
                }
                Constructor::VariantError => err_v,
                _ => {
                    let w = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
                    solver
                        .graph
                        .link_parent_child(w, PartKey::Arg(0), err_v, origin);
                    solver.graph.write_head(w, Head::AnonError, origin);
                    w
                }
            };

            let unwritten_ok = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
            let ret_res = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
            solver.graph.link_parent_child(
                ret_res,
                PartKey::Payload(VariantOf::Result, Name::new("Ok")),
                unwritten_ok,
                origin,
            );
            solver.graph.link_parent_child(
                ret_res,
                PartKey::Payload(VariantOf::Result, Name::new("Err")),
                wrapped_err,
                origin,
            );
            solver.graph.write_head(ret_res, Head::Result, origin);

            solver.emit_value_to_target(ret_res, return_target, origin);
            true
        }
    }
}

/// Emits unified `B6` field place resolution (`x.f` -> `place: TypeVertex`),
/// with optional `B3-1` assignment `(value, assign_origin)` applied once `place` resolves.
pub fn emit_field_access(
    solver: &mut Solver<'_>,
    base_raw: VertexId,
    field: Name,
    place: VertexId,
    assign: Option<(VertexId, OriginId)>,
    enclosing_struct: Option<Name>,
    origin: OriginId,
) {
    let base = solver.graph.find_vertex(base_raw);
    solver.graph.demand_type_vertex(place);
    if let Some(ref mut list) = solver.recording_ext_rules {
        list.push(ExtRuleKind::FieldAccess {
            base,
            field,
            place,
            assign,
            enclosing_struct,
            origin,
        });
        return;
    }
    let base_lc = solver.graph.find_lower_class(base);
    let ctor_task = solver.graph.lower_classes.get(base_lc).constructor_task;

    let task = solver.register_ext_rule(
        ExtRuleKind::FieldAccess {
            base,
            field,
            place,
            assign,
            enclosing_struct,
            origin,
        },
        &[ctor_task],
        GuardSpec::default(),
    );

    let mut at = Some(base);
    let mut seen = BTreeSet::new();
    while let Some(v) = at.map(|x| solver.graph.find_vertex(x)) {
        if !seen.insert(v) {
            break;
        }
        solver.graph.mark_effect(v, eff::UPPER, task);
        let non_target_kids: Vec<VertexId> = solver
            .graph
            .vertices
            .get(v)
            .children
            .iter()
            .filter_map(|(k, &c)| (*k != PartKey::Target).then_some(c))
            .collect();
        for c in non_target_kids {
            solver.graph.reach_effect(c, eff::ANY, task);
        }
        let v_lc = solver.graph.find_lower_class(v);
        if !solver
            .graph
            .lower_classes
            .get(v_lc)
            .sources
            .contains_key(&Constructor::Ref)
        {
            solver.graph.guard_subtree_lower(v, task);
            solver.graph.guard_subtree_upper(v, task);
        }
        at = solver
            .graph
            .vertices
            .get(v)
            .children
            .get(&PartKey::Target)
            .copied();
    }
    solver.graph.reach_effect(place, eff::ANY, task);
    if let Some((val_v, _)) = assign {
        solver.graph.reach_effect(val_v, eff::UPPER | eff::CLASS, task);
        wire_conversions_on_arg(solver, val_v, task);
        crate::theory::boundary::call::register_p4_passed(solver, val_v, task);
    }
}

/// Executes or partially evaluates `B6` (`FieldAccess`).
#[allow(clippy::too_many_arguments)]
pub fn run_field_access(
    solver: &mut Solver<'_>,
    exec: (TaskId, Option<&BTreeSet<TaskId>>),
    base_raw: VertexId,
    field: Name,
    place: VertexId,
    assign: Option<(VertexId, OriginId)>,
    enclosing_struct: Option<Name>,
    origin: OriginId,
) -> bool {
    let (task, in_scc) = exec;
    let base = solver.graph.find_vertex(base_raw);
    let base_lc = solver.graph.find_lower_class(base);
    let ctor_task = solver
        .graph
        .scheduler
        .find(solver.graph.lower_classes.get(base_lc).constructor_task);

    let state = solver.graph.ctor_for_rule(base, in_scc);
    if state == ConstructorState::Undecided {
        if in_scc.is_some() {
            if !solver
                .graph
                .vertices
                .get(base)
                .domain
                .admits_constructor(&Constructor::Ref, &solver.graph.scopes)
            {
                resolve_non_ref_field_access(
                    solver,
                    base,
                    &ConstructorState::None,
                    field,
                    place,
                    assign,
                    enclosing_struct,
                    origin,
                );
                return true;
            }
            return false;
        }
        solver.graph.scheduler.add_dep(task, ctor_task);
        solver.graph.scheduler.requeue_open(&[task]);
        return false;
    }

    match state {
        ConstructorState::Failed | ConstructorState::Conflict => true,
        ConstructorState::Undecided => false,
        ConstructorState::Some(Constructor::Ref) => {
            let deref_v = solver.graph.ensure_child(base, PartKey::Target, origin);
            emit_field_access(solver, deref_v, field, place, assign, enclosing_struct, origin);
            true
        }
        other_state => {
            resolve_non_ref_field_access(
                solver,
                base,
                &other_state,
                field,
                place,
                assign,
                enclosing_struct,
                origin,
            );
            true
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_non_ref_field_access(
    solver: &mut Solver<'_>,
    base: VertexId,
    state: &ConstructorState,
    field: Name,
    place: VertexId,
    assign: Option<(VertexId, OriginId)>,
    enclosing_struct: Option<Name>,
    origin: OriginId,
) {
    if let ConstructorState::Some(Constructor::Struct(sname, _)) = state
        && enclosing_struct.as_ref() == Some(sname)
        && let Some(sdecl) = solver.env.structs.get(sname).cloned()
        && let Some(fty) = sdecl.fields.get(&field).cloned()
    {
        let scope = solver.graph.vertices.get(base).scope;
        let mut tp_map = BTreeMap::new();
        let empty_brands = BTreeSet::new();
        let mut unused_infers = Vec::new();
        for (i, tp) in sdecl.type_params.iter().enumerate() {
            let base_arg = solver.graph.ensure_child(base, PartKey::Arg(i), origin);
            tp_map.insert(tp.clone(), base_arg);
        }
        let field_v = solver.graph.instantiate_type(
            &fty,
            scope,
            origin,
            &mut tp_map,
            &empty_brands,
            &mut unused_infers,
        );
        solver.graph.same_text(field_v, place, origin);
    } else {
        let scope = solver.graph.vertices.get(base).scope;
        let obj_upper = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
        solver.graph.write_head(
            obj_upper,
            Head::Object(BTreeSet::from([field.clone()])),
            origin,
        );
        let _ = solver
            .graph
            .ensure_child(obj_upper, PartKey::Field(field.clone()), origin);
        solver.record_param_upper(base, obj_upper, origin);
        let base_field = solver.graph.ensure_child(base, PartKey::Field(field), origin);
        solver.graph.unite_vertices(base_field, place, origin);
    }

    if let Some((val_v, assign_orig)) = assign {
        solver.emit_value_to_target(val_v, place, assign_orig);
    }
}

/// Emits `B6` method receiver reference adjustment (`receiver.method(args)`).
/// `receiver_place` is the place vertex borrowed when `&`/`&mut` is added;
/// `receiver_val` is the value passed when `AsIs` is chosen (`receiver_place == receiver_val` for places).
pub fn emit_method_call(
    solver: &mut Solver<'_>,
    receiver_place_raw: VertexId,
    receiver_val_raw: VertexId,
    method: Name,
    args: Vec<VertexId>,
    result_raw: VertexId,
    origin: OriginId,
) {
    let receiver_place = solver.graph.find_vertex(receiver_place_raw);
    let receiver_val = solver.graph.find_vertex(receiver_val_raw);
    let result = solver.graph.find_vertex(result_raw);
    if let Some(ref mut list) = solver.recording_ext_rules {
        list.push(ExtRuleKind::MethodCall {
            receiver_place,
            receiver_val,
            method,
            args,
            result,
            origin,
        });
        return;
    }
    let recv_lc = solver.graph.find_lower_class(receiver_place);
    let ctor_task = solver.graph.lower_classes.get(recv_lc).constructor_task;

    let prev_named = solver.current_ctx.in_named_call;
    solver.current_ctx.in_named_call = true;

    let task = solver.register_ext_rule(
        ExtRuleKind::MethodCall {
            receiver_place,
            receiver_val,
            method: method.clone(),
            args: args.clone(),
            result,
            origin,
        },
        &[ctor_task],
        GuardSpec::default(),
    );

    let total_arity = 1 + args.len();
    let matching_cands: Vec<_> = solver
        .env
        .candidates
        .iter()
        .filter_map(|(cid, c)| (c.name == method && c.params.len() == total_arity).then_some(cid))
        .collect();

    for cid in matching_cands {
        if let Some((sparams, sret)) = solver.shared_candidates.get(&cid).cloned() {
            let p0 = sparams[0];
            wire_arg_for_param_vertex(
                solver,
                Some(receiver_place),
                p0,
                true,
                &mut Vec::new(),
                false,
                task,
            );
            wire_arg_for_param_vertex(
                solver,
                Some(receiver_val),
                p0,
                true,
                &mut Vec::new(),
                false,
                task,
            );
            let p0_head = solver.graph.own_head(p0).cloned();
            match p0_head {
                Some(Head::Ref(Mutability::Exclusive)) => {
                    solver.graph.reach_effect(receiver_place, eff::ANY, task);
                }
                Some(Head::Ref(Mutability::Shared)) => {
                    if let Some(tgt) = solver.graph.own_child(p0, &PartKey::Target) {
                        wire_arg_for_param_vertex(
                            solver,
                            Some(receiver_place),
                            tgt,
                            true,
                            &mut Vec::new(),
                            false,
                            task,
                        );
                    }
                    solver.graph.mark_effect(receiver_place, eff::MERGE, task);
                }
                _ => {}
            }
            for (&arg, &sp) in args.iter().zip(&sparams[1..]) {
                wire_arg_for_param_vertex(solver, Some(arg), sp, true, &mut Vec::new(), false, task);
            }
            wire_arg_for_param_vertex(solver, Some(sret), result, true, &mut Vec::new(), false, task);
            continue;
        }

        let cand = solver.env.candidates.get(cid).clone();
        let tp_set: BTreeSet<Name> = cand.type_params.iter().cloned().collect();
        let first_ty = &cand.params[0];
        wire_arg_for_param_ty(
            solver,
            Some(receiver_place),
            first_ty,
            &tp_set,
            &cand.brand_params,
            false,
            task,
        );
        wire_arg_for_param_ty(
            solver,
            Some(receiver_val),
            first_ty,
            &tp_set,
            &cand.brand_params,
            false,
            task,
        );
        match first_ty {
            Type::Ref(Mutability::Exclusive, _) => {
                solver.graph.reach_effect(receiver_place, eff::ANY, task);
            }
            Type::Ref(Mutability::Shared, inner) => {
                wire_arg_for_param_ty(
                    solver,
                    Some(receiver_place),
                    inner,
                    &tp_set,
                    &cand.brand_params,
                    false,
                    task,
                );
                solver.graph.mark_effect(receiver_place, eff::MERGE, task);
            }
            _ => {}
        }
        for (&arg, pty) in args.iter().zip(&cand.params[1..]) {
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

    for &v in args.iter().chain([&receiver_place, &receiver_val]) {
        wire_conversions_on_arg(solver, v, task);
    }
    solver.graph.reach_effect(result, eff::LOWER | eff::CLASS, task);
    solver.current_ctx.in_named_call = prev_named;
}

/// Executes or partially evaluates `B6` (`MethodCall`).
#[allow(clippy::too_many_arguments)]
pub fn run_method_call(
    solver: &mut Solver<'_>,
    task: TaskId,
    receiver_place_raw: VertexId,
    receiver_val_raw: VertexId,
    method: Name,
    args: Vec<VertexId>,
    result: VertexId,
    origin: OriginId,
    in_scc: Option<&BTreeSet<TaskId>>,
) -> bool {
    let receiver_place = solver.graph.find_vertex(receiver_place_raw);
    let receiver_val = solver.graph.find_vertex(receiver_val_raw);
    let recv_lc = solver.graph.find_lower_class(receiver_place);
    let ctor_task = solver
        .graph
        .scheduler
        .find(solver.graph.lower_classes.get(recv_lc).constructor_task);

    let state = solver.graph.ctor_for_rule(receiver_place, in_scc);
    if matches!(state, ConstructorState::Failed | ConstructorState::Conflict) {
        return true;
    }

    // `B6` reads `first_params` across ALL visible candidates of `method` (arity checked in `B7`).
    let all_name_cands: Vec<_> = solver
        .env
        .candidates
        .iter()
        .filter_map(|(cid, cand)| (cand.name == method).then_some(cid))
        .collect();

    let first_heads: Vec<Option<Head>> = all_name_cands
        .iter()
        .filter_map(|&cid| {
            let cand = solver.env.candidates.get(cid);
            let first = cand.params.first()?;
            if let Type::Param(n) = first
                && cand.type_params.contains(n)
            {
                return Some(None);
            }
            if matches!(first, Type::Infer) {
                return Some(None);
            }
            if let Type::Param(n) = first
                && cand.brand_params.contains(n)
            {
                return Some(Some(Head::Brand(
                    crate::store::id::Arena::<crate::primitive::BrandId, ()>::id_at(0),
                )));
            }
            Some(first.head())
        })
        .collect();

    if state == ConstructorState::Undecided {
        if in_scc.is_none() {
            solver.graph.scheduler.add_dep(task, ctor_task);
            solver.graph.scheduler.requeue_open(&[task]);
            return false;
        }
        let recv_dom = solver.graph.vertices.get(receiver_place).domain.clone();
        let possible_states =
            possible_states_from_heads(&recv_dom, &solver.graph.scopes, &first_heads);
        for adj in [
            ReceiverAdj::AsIs,
            ReceiverAdj::RefMut,
            ReceiverAdj::RefShared,
        ] {
            let any_true = possible_states
                .iter()
                .any(|st| adj_holds(adj, st, &first_heads));
            let all_true = !possible_states.is_empty()
                && possible_states
                    .iter()
                    .all(|st| adj_holds(adj, st, &first_heads));
            if all_true {
                apply_receiver_adjustment_and_call(
                    solver,
                    receiver_place,
                    receiver_val,
                    adj,
                    &method,
                    &args,
                    result,
                    origin,
                );
                return true;
            }
            if any_true {
                return false;
            }
        }
        return false;
    }

    let selected = [
        ReceiverAdj::AsIs,
        ReceiverAdj::RefMut,
        ReceiverAdj::RefShared,
    ]
    .into_iter()
    .find(|&adj| adj_holds(adj, &state, &first_heads));

    let Some(adj) = selected else {
        solver.graph.fail_call_result(result);
        let on_rigid = solver.arg_names_rigid(receiver_place);
        let mut causes = BTreeSet::from([
            origin,
            solver.graph.vertices.get(receiver_place).primary_origin,
        ]);
        for &cid in &all_name_cands {
            causes.insert(solver.env.candidates.get(cid).origin);
        }
        solver.emit_contextual_refusal(
            Refusal {
                kind: RefusalKind::AmbiguousAlternative,
                site: origin,
                causes,
                detail: format!("no valid receiver adjustment for `.{method}(..)` (B6)"),
            },
            on_rigid,
        );
        return true;
    };

    apply_receiver_adjustment_and_call(
        solver,
        receiver_place,
        receiver_val,
        adj,
        &method,
        &args,
        result,
        origin,
    );
    true
}

fn possible_states_from_heads(
    dom: &DomainState,
    scopes: &Scopes,
    first_heads: &[Option<Head>],
) -> Vec<ConstructorState> {
    let mut ctors = BTreeSet::new();
    if dom.admits_constructor(&Constructor::Ref, scopes) {
        ctors.insert(Constructor::Ref);
    }
    for h in first_heads.iter().flatten() {
        if let Some(c) = h.constructor()
            && dom.admits_constructor(&c, scopes)
        {
            ctors.insert(c);
        }
    }
    let mut out = vec![ConstructorState::None];
    out.extend(ctors.into_iter().map(ConstructorState::Some));
    out
}

fn adj_holds(adj: ReceiverAdj, state: &ConstructorState, first_heads: &[Option<Head>]) -> bool {
    match adj {
        ReceiverAdj::AsIs => match state {
            ConstructorState::Some(c) => first_heads
                .iter()
                .any(|h| h.as_ref().is_none_or(|hd| hd.constructor().as_ref() == Some(c))),
            ConstructorState::None => first_heads.iter().any(|h| {
                h.as_ref().and_then(Head::constructor) != Some(Constructor::Ref)
            }),
            _ => false,
        },
        ReceiverAdj::RefMut => first_heads.contains(&Some(Head::Ref(Mutability::Exclusive))),
        ReceiverAdj::RefShared => first_heads.contains(&Some(Head::Ref(Mutability::Shared))),
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_receiver_adjustment_and_call(
    solver: &mut Solver<'_>,
    receiver_place: VertexId,
    receiver_val: VertexId,
    adj: ReceiverAdj,
    method: &Name,
    args: &[VertexId],
    result: VertexId,
    origin: OriginId,
) {
    let scope = solver.graph.vertices.get(receiver_place).scope;
    let adjusted_recv = match adj {
        ReceiverAdj::AsIs => receiver_val,
        ReceiverAdj::RefMut => {
            let rv = solver.graph.new_vertex(scope, VertexKind::SchemeVertex, origin);
            solver.graph.demand_type_vertex(receiver_place);
            solver
                .graph
                .link_parent_child(rv, PartKey::Target, receiver_place, origin);
            solver
                .graph
                .write_head(rv, Head::Ref(Mutability::Exclusive), origin);
            rv
        }
        ReceiverAdj::RefShared => {
            let rv = solver.graph.new_vertex(scope, VertexKind::SchemeVertex, origin);
            solver.graph.demand_type_vertex(receiver_place);
            solver
                .graph
                .link_parent_child(rv, PartKey::Target, receiver_place, origin);
            solver
                .graph
                .write_head(rv, Head::Ref(Mutability::Shared), origin);
            rv
        }
    };

    let mut full_args = Vec::with_capacity(1 + args.len());
    full_args.push(adjusted_recv);
    full_args.extend_from_slice(args);

    crate::theory::boundary::call::emit_free_call(
        solver,
        None,
        method.clone(),
        &full_args,
        result,
        origin,
    );
}

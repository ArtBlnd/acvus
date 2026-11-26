//! Declaration collection and body-only solving of `fn`/`impl` recursive
//! binding groups (`P5`, `P7`).

use std::collections::{BTreeMap, BTreeSet};

use crate::case::ast::{AstWhereReq, Block, CaseFile, ItemKind, SelfReceiver};
use crate::case::lower::OriginTable;
use crate::case::lower::ctx::DirectLowerCtx;
use crate::case::lower::visit::collect_called_names_in_block;
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::{Mutability, Type};
use crate::primitive::{Name, OriginId, RigidId};
use crate::store::id::Arena;
use crate::theory::core::tree::substitute_inferred_type;
use crate::theory::core::{ConstraintGraph, VertexId};
use crate::theory::poly::decl::{
    CandidateId, DeclEnv, EnumDecl, ExternTypeDecl, FnCandidate, ImplHeader, StructDecl,
    WhereReqSig, check_where_finiteness,
};
use crate::theory::poly::scheme::ClosureStore;
use crate::theory::solve::Solver;

#[derive(Clone, Debug)]
pub(super) struct PendingFn {
    pub name: Name,
    pub assoc_type: Option<Name>,
    pub enclosing_struct: Option<Name>,
    pub impl_origin: Option<OriginId>,
    pub type_params: Vec<Name>,
    pub brand_params: BTreeSet<Name>,
    pub params: Vec<(Name, Type)>,
    pub result: Type,
    pub own_where_reqs: Vec<WhereReqSig>,
    pub where_reqs: Vec<WhereReqSig>,
    pub body: Block,
    pub has_infer: bool,
    pub origin: OriginId,
}

pub(super) fn collect_declarations(
    file: &CaseFile,
    env: &mut DeclEnv,
    origins: &mut OriginTable,
) -> Vec<PendingFn> {
    let mut pending_fns = Vec::new();
    for item in &file.items {
        let item_orig = origins.alloc(item.span, item.label.as_deref());
        for err in &item.decl_errors {
            env.pre_refusals.push(Refusal {
                kind: RefusalKind::InvalidDeclaration,
                site: item_orig,
                causes: BTreeSet::from([item_orig]),
                detail: err.clone(),
            });
        }

        match &item.kind {
            ItemKind::ExternType {
                name,
                type_params,
                brand_param,
            } => {
                env.extern_types.insert(
                    name.clone(),
                    ExternTypeDecl {
                        name: name.clone(),
                        arity: type_params.len(),
                        branded: brand_param.is_some(),
                        origin: item_orig,
                    },
                );
            }
            ItemKind::Enum { name, variants } => {
                let mut vmap = BTreeMap::new();
                for (vn, vt) in variants {
                    if !vmap.contains_key(vn) || *vt != Type::Unit {
                        vmap.insert(vn.clone(), vt.clone());
                    }
                }
                env.enums.insert(
                    name.clone(),
                    EnumDecl {
                        name: name.clone(),
                        variants: vmap,
                        origin: item_orig,
                    },
                );
            }
            ItemKind::Context { name, ty } => {
                env.contexts.insert(name.clone(), (ty.clone(), item_orig));
            }
            ItemKind::ExternFn {
                is_conversion,
                assoc_type,
                name,
                type_params,
                brand_params,
                params,
                result,
                where_reqs,
            } => {
                if !item.decl_errors.is_empty() {
                    continue;
                }
                let lowered_where = lower_where_reqs(where_reqs, origins);
                env.add_candidate(FnCandidate {
                    name: name.clone(),
                    assoc_type: assoc_type.clone(),
                    type_params: type_params.clone(),
                    brand_params: brand_params.iter().cloned().collect(),
                    params: params.clone(),
                    result: result.clone(),
                    where_reqs: lowered_where,
                    is_conversion: *is_conversion,
                    is_extern: true,
                    origin: item_orig,
                });
            }
            ItemKind::Struct {
                name,
                type_params,
                where_reqs,
                fields,
            } => {
                let lowered_where = lower_where_reqs(where_reqs, origins);
                env.structs.insert(
                    name.clone(),
                    StructDecl {
                        name: name.clone(),
                        type_params: type_params.clone(),
                        fields: fields.iter().cloned().collect(),
                        where_reqs: lowered_where,
                        origin: item_orig,
                    },
                );
            }
            ItemKind::Impl {
                type_params,
                brand_params,
                struct_name,
                struct_args,
                struct_brand,
                where_reqs,
                methods,
            } => {
                let lowered_where = lower_where_reqs(where_reqs, origins);
                let impl_brands: BTreeSet<Name> = brand_params.iter().cloned().collect();
                env.impl_headers.push(ImplHeader {
                    struct_name: struct_name.clone(),
                    type_params: type_params.clone(),
                    brand_params: impl_brands.clone(),
                    struct_args: struct_args.clone(),
                    where_reqs: lowered_where.clone(),
                    origin: item_orig,
                });

                let is_extern_target = env.extern_types.contains_key(struct_name);
                let self_target_ty = if is_extern_target {
                    Type::Extern {
                        name: struct_name.clone(),
                        args: struct_args.clone(),
                        brand: struct_brand.clone().map(Box::new),
                    }
                } else {
                    Type::Struct(struct_name.clone(), struct_args.clone())
                };
                let enclosing_struct = (!is_extern_target).then(|| struct_name.clone());

                for m in methods {
                    let m_orig = origins.alloc(m.span, m.label.as_deref());
                    for err in &m.decl_errors {
                        env.pre_refusals.push(Refusal {
                            kind: RefusalKind::InvalidDeclaration,
                            site: m_orig,
                            causes: BTreeSet::from([m_orig]),
                            detail: err.clone(),
                        });
                    }

                    let mut all_tps = type_params.clone();
                    for tp in &m.type_params {
                        if !all_tps.contains(tp) {
                            all_tps.push(tp.clone());
                        }
                    }
                    let mut all_brands = impl_brands.clone();
                    all_brands.extend(m.brand_params.iter().cloned());

                    let mut all_params = Vec::new();
                    if let Some(sr) = m.self_receiver {
                        let sty = match sr {
                            SelfReceiver::Value => self_target_ty.clone(),
                            SelfReceiver::Shared => {
                                Type::Ref(Mutability::Shared, Box::new(self_target_ty.clone()))
                            }
                            SelfReceiver::Exclusive => {
                                Type::Ref(Mutability::Exclusive, Box::new(self_target_ty.clone()))
                            }
                        };
                        all_params.push((Name::new("self"), sty));
                    }
                    all_params.extend(m.params.clone());

                    let own_where = lower_where_reqs(&m.where_reqs, origins);
                    let mut all_where = lowered_where.clone();
                    all_where.extend(own_where.clone());

                    let has_infer = all_params.iter().any(|(_, t)| t.contains_infer())
                        || m.result.contains_infer();
                    pending_fns.push(PendingFn {
                        name: m.name.clone(),
                        assoc_type: Some(struct_name.clone()),
                        enclosing_struct: enclosing_struct.clone(),
                        impl_origin: Some(item_orig),
                        type_params: all_tps,
                        brand_params: all_brands,
                        params: all_params,
                        result: m.result.clone(),
                        own_where_reqs: own_where,
                        where_reqs: all_where,
                        body: m.body.clone(),
                        has_infer,
                        origin: m_orig,
                    });
                }
            }
            ItemKind::Fn(f) => {
                let f_orig = if f.label.is_some() {
                    origins.alloc(f.span, f.label.as_deref())
                } else {
                    item_orig
                };
                for err in &f.decl_errors {
                    env.pre_refusals.push(Refusal {
                        kind: RefusalKind::InvalidDeclaration,
                        site: f_orig,
                        causes: BTreeSet::from([f_orig]),
                        detail: err.clone(),
                    });
                }
                let lowered_where = lower_where_reqs(&f.where_reqs, origins);
                let has_infer = f.params.iter().any(|(_, t)| t.contains_infer())
                    || f.result.contains_infer();
                pending_fns.push(PendingFn {
                    name: f.name.clone(),
                    assoc_type: None,
                    enclosing_struct: None,
                    impl_origin: None,
                    type_params: f.type_params.clone(),
                    brand_params: f.brand_params.iter().cloned().collect(),
                    params: f.params.clone(),
                    result: f.result.clone(),
                    own_where_reqs: lowered_where.clone(),
                    where_reqs: lowered_where,
                    body: f.body.clone(),
                    has_infer,
                    origin: f_orig,
                });
            }
        }
    }
    pending_fns
}

pub(super) fn solve_all_fn_groups(
    pending_fns: &[PendingFn],
    env: &mut DeclEnv,
    origins: &mut OriginTable,
    solved_fn_sigs: &mut BTreeMap<(Option<Name>, Name), FnCandidate>,
    all_refusals: &mut Vec<Refusal>,
) {
    let failed_impl_origins: BTreeSet<OriginId> =
        all_refusals.iter().map(|r| r.site).collect();
    let mut decl_failed = vec![false; pending_fns.len()];

    for (idx, pf) in pending_fns.iter().enumerate() {
        let ptypes: Vec<Type> = pf.params.iter().map(|(_, t)| t.clone()).collect();
        let before_len = all_refusals.len();
        check_where_finiteness(
            &pf.type_params,
            &ptypes,
            &pf.own_where_reqs,
            pf.origin,
            all_refusals,
        );
        if all_refusals.len() > before_len
            || pf
                .impl_origin
                .is_some_and(|io| failed_impl_origins.contains(&io))
        {
            decl_failed[idx] = true;
            continue;
        }
        if !pf.has_infer {
            let cand = FnCandidate {
                name: pf.name.clone(),
                assoc_type: pf.assoc_type.clone(),
                type_params: pf.type_params.clone(),
                brand_params: pf.brand_params.clone(),
                params: ptypes,
                result: pf.result.clone(),
                where_reqs: pf.where_reqs.clone(),
                is_conversion: false,
                is_extern: false,
                origin: pf.origin,
            };
            solved_fn_sigs.insert((pf.assoc_type.clone(), pf.name.clone()), cand.clone());
            env.add_candidate(cand);
        }
    }

    let infer_indices: Vec<usize> = pending_fns
        .iter()
        .enumerate()
        .filter_map(|(idx, pf)| (pf.has_infer && !decl_failed[idx]).then_some(idx))
        .collect();
    let infer_sccs = compute_fn_sccs(&infer_indices, pending_fns);

    for scc in infer_sccs {
        solve_fn_group(
            &scc,
            pending_fns,
            env,
            origins,
            solved_fn_sigs,
            all_refusals,
        );
    }

    for (idx, pf) in pending_fns.iter().enumerate() {
        if !pf.has_infer && !decl_failed[idx] {
            solve_fn_group(
                &[idx],
                pending_fns,
                env,
                origins,
                solved_fn_sigs,
                all_refusals,
            );
        }
    }
}

fn lower_where_reqs(reqs: &[AstWhereReq], origins: &mut OriginTable) -> Vec<WhereReqSig> {
    reqs.iter()
        .map(|r| WhereReqSig {
            func: r.func.clone(),
            args: r.args.clone(),
            result: r.result.clone(),
            origin: origins.alloc(r.span, r.label.as_deref()),
        })
        .collect()
}

fn compute_fn_sccs(infer_indices: &[usize], pending_fns: &[PendingFn]) -> Vec<Vec<usize>> {
    let n = infer_indices.len();
    if n == 0 {
        return Vec::new();
    }
    let mut referenced_by: Vec<BTreeSet<Name>> = Vec::with_capacity(n);
    for &idx in infer_indices {
        let mut names = BTreeSet::new();
        let param_bound: BTreeSet<Name> = pending_fns[idx]
            .params
            .iter()
            .map(|(n, _)| n.clone())
            .collect();
        collect_called_names_in_block(&pending_fns[idx].body, &param_bound, &mut names);
        referenced_by.push(names);
    }

    let mut by_name: BTreeMap<&Name, Vec<usize>> = BTreeMap::new();
    for (pos, &idx) in infer_indices.iter().enumerate() {
        by_name
            .entry(&pending_fns[idx].name)
            .or_default()
            .push(pos);
    }

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, refs) in referenced_by.iter().enumerate() {
        for callee_name in refs {
            if let Some(targets) = by_name.get(callee_name) {
                adj[i].extend(targets.iter().copied());
            }
        }
    }

    let mut index = 0usize;
    let mut indices = vec![None; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut stack = Vec::new();
    let mut sccs = Vec::new();

    #[allow(clippy::too_many_arguments)]
    fn strongconnect(
        v: usize,
        adj: &[Vec<usize>],
        index: &mut usize,
        indices: &mut [Option<usize>],
        lowlink: &mut [usize],
        on_stack: &mut [bool],
        stack: &mut Vec<usize>,
        sccs: &mut Vec<Vec<usize>>,
        infer_indices: &[usize],
    ) {
        indices[v] = Some(*index);
        lowlink[v] = *index;
        *index += 1;
        stack.push(v);
        on_stack[v] = true;

        for &w in &adj[v] {
            if indices[w].is_none() {
                strongconnect(
                    w,
                    adj,
                    index,
                    indices,
                    lowlink,
                    on_stack,
                    stack,
                    sccs,
                    infer_indices,
                );
                lowlink[v] = lowlink[v].min(lowlink[w]);
            } else if on_stack[w] {
                lowlink[v] = lowlink[v].min(indices[w].unwrap());
            }
        }

        if Some(lowlink[v]) == indices[v] {
            let mut comp = Vec::new();
            while let Some(w) = stack.pop() {
                on_stack[w] = false;
                comp.push(infer_indices[w]);
                if w == v {
                    break;
                }
            }
            sccs.push(comp);
        }
    }

    for i in 0..n {
        if indices[i].is_none() {
            strongconnect(
                i,
                &adj,
                &mut index,
                &mut indices,
                &mut lowlink,
                &mut on_stack,
                &mut stack,
                &mut sccs,
                infer_indices,
            );
        }
    }
    sccs
}

fn solve_fn_group(
    group_indices: &[usize],
    pending_fns: &[PendingFn],
    outer_env: &mut DeclEnv,
    origins: &mut OriginTable,
    solved_fn_sigs: &mut BTreeMap<(Option<Name>, Name), FnCandidate>,
    all_refusals: &mut Vec<Refusal>,
) {
    let env_checkpoint = outer_env.checkpoint();
    let mut rigids: Arena<RigidId, Name> = Arena::new();
    let mut body_graph = ConstraintGraph::new();
    body_graph.enum_variants = outer_env
        .enums
        .iter()
        .map(|(k, ed)| (k.clone(), ed.variants.clone()))
        .collect();
    let mut body_closures = ClosureStore::new();
    let root_scope = body_graph.scopes.root();

    struct FnInstanceSetup {
        idx: usize,
        own_rigids: BTreeSet<RigidId>,
        rigid_subst: BTreeMap<Name, Type>,
        param_vs: Vec<(Name, VertexId, Type)>,
        ret_v: VertexId,
    }

    let mut setups = Vec::with_capacity(group_indices.len());
    let mut shared_candidates: BTreeMap<CandidateId, (Vec<VertexId>, VertexId)> = BTreeMap::new();

    for &idx in group_indices {
        let pf = &pending_fns[idx];
        let mut own_rigids = BTreeSet::new();
        let mut rigid_subst = BTreeMap::new();
        for tp in pf.type_params.iter().chain(&pf.brand_params) {
            let rid = rigids.push(tp.clone());
            own_rigids.insert(rid);
            rigid_subst.insert(tp.clone(), Type::Rigid(rid, tp.clone()));
        }

        for req in &pf.where_reqs {
            let r_sub = req.substitute(&rigid_subst);
            outer_env.add_candidate(FnCandidate {
                name: r_sub.func,
                assoc_type: None,
                type_params: Vec::new(),
                brand_params: BTreeSet::new(),
                params: r_sub.args,
                result: r_sub.result,
                where_reqs: Vec::new(),
                is_conversion: false,
                is_extern: true,
                origin: r_sub.origin,
            });
        }

        let mut tp_map = BTreeMap::new();
        let empty_brands = BTreeSet::new();
        let mut infer_slots = Vec::new();
        let mut param_vs = Vec::with_capacity(pf.params.len());
        let mut r_ptypes = Vec::with_capacity(pf.params.len());
        let mut raw_param_vs = Vec::with_capacity(pf.params.len());

        for (pname, pty) in &pf.params {
            let r_pty = pty.substitute(&rigid_subst);
            let pv = body_graph.instantiate_type(
                &r_pty,
                root_scope,
                pf.origin,
                &mut tp_map,
                &empty_brands,
                &mut infer_slots,
            );
            param_vs.push((pname.clone(), pv, r_pty.clone()));
            r_ptypes.push(r_pty);
            raw_param_vs.push(pv);
        }
        let ret_rigid_ty = pf.result.substitute(&rigid_subst);
        let ret_v = body_graph.instantiate_type(
            &ret_rigid_ty,
            root_scope,
            pf.origin,
            &mut tp_map,
            &empty_brands,
            &mut infer_slots,
        );

        if pf.has_infer {
            let cid = outer_env.add_candidate(FnCandidate {
                name: pf.name.clone(),
                assoc_type: pf.assoc_type.clone(),
                type_params: Vec::new(),
                brand_params: BTreeSet::new(),
                params: r_ptypes,
                result: ret_rigid_ty,
                where_reqs: Vec::new(),
                is_conversion: false,
                is_extern: false,
                origin: pf.origin,
            });
            shared_candidates.insert(cid, (raw_param_vs, ret_v));
        }

        setups.push(FnInstanceSetup {
            idx,
            own_rigids,
            rigid_subst,
            param_vs,
            ret_v,
        });
    }

    let any_rigids = setups.iter().any(|s| !s.own_rigids.is_empty());
    let mut labeled_dummy = BTreeMap::new();
    {
        let mut solver = Solver::with_shared_candidates(
            outer_env,
            &mut body_closures,
            &mut body_graph,
            shared_candidates,
        );
        solver.has_rigid_params = any_rigids;
        solver.begin_placing();

        for setup in &setups {
            let pf = &pending_fns[setup.idx];
            let fn_scope = solver.graph.scopes.child(root_scope);
            let mut ctx = DirectLowerCtx::new(
                &mut solver,
                origins,
                &mut labeled_dummy,
                fn_scope,
                setup.ret_v,
                pf.enclosing_struct.clone(),
            );
            ctx.rigid_subst = setup.rigid_subst.clone();
            for (pname, pv, r_pty) in &setup.param_vs {
                let bound_ty = (!r_pty.contains_infer()).then(|| r_pty.clone());
                ctx.vars.insert(pname.clone(), (*pv, bound_ty));
            }
            if let Some(body_v) = ctx.lower_body_last_expr(&pf.body) {
                ctx.solver
                    .emit_value_to_target(body_v, setup.ret_v, pf.origin);
            }
        }

        solver.end_placing();
        solver.solve_to_fixpoint();
    }
    outer_env.rollback(env_checkpoint);

    let failed = !body_graph.refusals.is_empty();
    for r in &body_graph.refusals {
        if !all_refusals.contains(r) {
            all_refusals.push(r.clone());
        }
    }
    if failed {
        for setup in &setups {
            let pf = &pending_fns[setup.idx];
            if !pf.has_infer {
                continue;
            }
            let mut extra_tps = Vec::new();
            let sub_params: Vec<Type> = pf
                .params
                .iter()
                .map(|(_, t)| open_infer_type(t, &mut extra_tps))
                .collect();
            let final_ret = open_infer_type(&pf.result, &mut extra_tps);
            let mut full_tps = pf.type_params.clone();
            full_tps.extend(extra_tps);
            outer_env.add_candidate(FnCandidate {
                name: pf.name.clone(),
                assoc_type: pf.assoc_type.clone(),
                type_params: full_tps,
                brand_params: pf.brand_params.clone(),
                params: sub_params,
                result: final_ret,
                where_reqs: pf.where_reqs.clone(),
                is_conversion: false,
                is_extern: false,
                origin: pf.origin,
            });
        }
        return;
    }

    for setup in &setups {
        let pf = &pending_fns[setup.idx];
        if !pf.has_infer {
            continue;
        }
        let mut extra_tps = Vec::new();
        let mut gen_map = BTreeMap::new();
        let mut sub_params = Vec::with_capacity(pf.params.len());
        let mut ok = true;
        for ((_, orig_pty), (_, pv, _)) in pf.params.iter().zip(&setup.param_vs) {
            let Some(st) = substitute_inferred_type(
                &body_graph,
                orig_pty,
                *pv,
                &setup.own_rigids,
                &mut extra_tps,
                &mut gen_map,
            ) else {
                ok = false;
                break;
            };
            sub_params.push(st);
        }
        let sub_ret = if ok {
            substitute_inferred_type(
                &body_graph,
                &pf.result,
                setup.ret_v,
                &setup.own_rigids,
                &mut extra_tps,
                &mut gen_map,
            )
        } else {
            None
        };
        if let Some(final_ret) = sub_ret {
            let mut full_tps = pf.type_params.clone();
            full_tps.extend(extra_tps);
            let cand = FnCandidate {
                name: pf.name.clone(),
                assoc_type: pf.assoc_type.clone(),
                type_params: full_tps,
                brand_params: pf.brand_params.clone(),
                params: sub_params,
                result: final_ret,
                where_reqs: pf.where_reqs.clone(),
                is_conversion: false,
                is_extern: false,
                origin: pf.origin,
            };
            solved_fn_sigs.insert((pf.assoc_type.clone(), pf.name.clone()), cand.clone());
            outer_env.add_candidate(cand);
        }
    }
}

fn open_infer_type(ty: &Type, extra_tps: &mut Vec<Name>) -> Type {
    match ty {
        Type::Infer => {
            let fresh = Name::new(format!("__F{}", extra_tps.len()));
            extra_tps.push(fresh.clone());
            Type::Param(fresh)
        }
        Type::Never
        | Type::Unit
        | Type::Scalar(_)
        | Type::String
        | Type::Str
        | Type::Scheme(_)
        | Type::Brand(_)
        | Type::Rigid(_, _)
        | Type::Param(_) => ty.clone(),
        Type::Ref(m, inner) => Type::Ref(*m, Box::new(open_infer_type(inner, extra_tps))),
        Type::Tuple(items) => Type::Tuple(
            items
                .iter()
                .map(|t| open_infer_type(t, extra_tps))
                .collect(),
        ),
        Type::Array(n, inner) => Type::Array(*n, Box::new(open_infer_type(inner, extra_tps))),
        Type::Slice(inner) => Type::Slice(Box::new(open_infer_type(inner, extra_tps))),
        Type::Option(inner) => Type::Option(Box::new(open_infer_type(inner, extra_tps))),
        Type::Result(ok, err) => Type::Result(
            Box::new(open_infer_type(ok, extra_tps)),
            Box::new(open_infer_type(err, extra_tps)),
        ),
        Type::VariantError(map) => Type::VariantError(
            map.iter()
                .map(|(k, v)| (k.clone(), open_infer_type(v, extra_tps)))
                .collect(),
        ),
        Type::AnonError(inner) => Type::AnonError(Box::new(open_infer_type(inner, extra_tps))),
        Type::Fn(params, ret) => Type::Fn(
            params
                .iter()
                .map(|p| open_infer_type(p, extra_tps))
                .collect(),
            Box::new(open_infer_type(ret, extra_tps)),
        ),
        Type::Object(map) => Type::Object(
            map.iter()
                .map(|(k, v)| (k.clone(), open_infer_type(v, extra_tps)))
                .collect(),
        ),
        Type::Enum(name, map) => Type::Enum(
            name.clone(),
            map.iter()
                .map(|(k, v)| (k.clone(), open_infer_type(v, extra_tps)))
                .collect(),
        ),
        Type::Struct(name, args) => Type::Struct(
            name.clone(),
            args.iter()
                .map(|a| open_infer_type(a, extra_tps))
                .collect(),
        ),
        Type::Extern { name, args, brand } => Type::Extern {
            name: name.clone(),
            args: args
                .iter()
                .map(|a| open_infer_type(a, extra_tps))
                .collect(),
            brand: brand
                .as_ref()
                .map(|b| Box::new(open_infer_type(b, extra_tps))),
        },
    }
}

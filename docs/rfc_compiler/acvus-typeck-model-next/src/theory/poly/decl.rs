//! Dimension 4 boundary declarations, completeness, `struct` opacity, `where`
//! finiteness, and conversion eligibility (`P6`, `P8`, `P9`, `B2`).

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::domain::VertexKind;
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::{Head, PartKey, Type};
use crate::primitive::{Name, OriginId};
use crate::store::id::{Arena, define_id};
use crate::theory::boundary::conversion::filter_non_deepening_conversions;
use crate::theory::poly::where_check::schedule_where_checks;
use crate::theory::solve::Solver;

define_id! {
    /// Handle to a function or method candidate in [`DeclEnv`].
    pub CandidateId,
    /// Handle to an eligible declared `#[conversion]` signature in [`DeclEnv`] (`B2`).
    pub ConversionId,
}

#[derive(Clone, Debug)]
pub struct ExternTypeDecl {
    pub name: Name,
    pub arity: usize,
    pub branded: bool,
    pub origin: OriginId,
}

#[derive(Clone, Debug)]
pub struct EnumDecl {
    pub name: Name,
    pub variants: BTreeMap<Name, Type>,
    pub origin: OriginId,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct WhereReqSig {
    pub func: Name,
    pub args: Vec<Type>,
    pub result: Type,
    pub origin: OriginId,
}

impl WhereReqSig {
    pub fn substitute(&self, subst: &BTreeMap<Name, Type>) -> Self {
        Self {
            func: self.func.clone(),
            args: self.args.iter().map(|a| a.substitute(subst)).collect(),
            result: self.result.substitute(subst),
            origin: self.origin,
        }
    }
}

#[derive(Clone, Debug)]
pub struct StructDecl {
    pub name: Name,
    pub type_params: Vec<Name>,
    pub fields: BTreeMap<Name, Type>,
    pub where_reqs: Vec<WhereReqSig>,
    pub origin: OriginId,
}

#[derive(Clone, Debug)]
pub struct ImplHeader {
    pub struct_name: Name,
    pub type_params: Vec<Name>,
    pub brand_params: BTreeSet<Name>,
    pub struct_args: Vec<Type>,
    pub where_reqs: Vec<WhereReqSig>,
    pub origin: OriginId,
}

#[derive(Clone, Debug)]
pub struct FnCandidate {
    pub name: Name,
    pub assoc_type: Option<Name>,
    pub type_params: Vec<Name>,
    pub brand_params: BTreeSet<Name>,
    pub params: Vec<Type>,
    pub result: Type,
    pub where_reqs: Vec<WhereReqSig>,
    pub is_conversion: bool,
    pub is_extern: bool,
    pub origin: OriginId,
}

#[derive(Clone, Debug)]
pub struct ConversionDecl {
    pub name: Name,
    pub type_params: Vec<Name>,
    pub brand_params: BTreeSet<Name>,
    pub param: Type,
    pub result: Type,
    pub where_reqs: Vec<WhereReqSig>,
    pub origin: OriginId,
}

#[derive(Clone, Copy, Debug)]
pub struct DeclCheckpoint {
    candidates_len: usize,
    conversions_len: usize,
}

/// Environment of top-level type, context, function, and conversion declarations.
#[derive(Clone, Default, Debug)]
pub struct DeclEnv {
    pub extern_types: BTreeMap<Name, ExternTypeDecl>,
    pub enums: BTreeMap<Name, EnumDecl>,
    pub structs: BTreeMap<Name, StructDecl>,
    pub impl_headers: Vec<ImplHeader>,
    pub contexts: BTreeMap<Name, (Type, OriginId)>,
    pub candidates: Arena<CandidateId, FnCandidate>,
    pub conversions: Arena<ConversionId, ConversionDecl>,
    pub pre_refusals: Vec<Refusal>,
}

impl DeclEnv {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn checkpoint(&self) -> DeclCheckpoint {
        DeclCheckpoint {
            candidates_len: self.candidates.len(),
            conversions_len: self.conversions.len(),
        }
    }

    pub fn rollback(&mut self, cp: DeclCheckpoint) {
        self.candidates.truncate(cp.candidates_len);
        self.conversions.truncate(cp.conversions_len);
    }

    pub fn add_candidate(&mut self, cand: FnCandidate) -> CandidateId {
        if cand.is_conversion && cand.params.len() == 1 {
            let param = cand.params[0].clone();
            let tp_set: BTreeSet<Name> = cand.type_params.iter().cloned().collect();
            let mut p_vars = BTreeSet::new();
            let mut r_vars = BTreeSet::new();
            param.collect_params(&mut p_vars);
            cand.result.collect_params(&mut r_vars);
            let r_tps: BTreeSet<Name> = r_vars.intersection(&tp_set).cloned().collect();
            let p_tps: BTreeSet<Name> = p_vars.intersection(&tp_set).cloned().collect();
            let root_has_ctor = param.head().and_then(|h| h.constructor()).is_some()
                && !matches!(param, Type::Param(ref n) if tp_set.contains(n) || cand.brand_params.contains(n));
            if root_has_ctor
                && r_tps.is_subset(&p_tps)
                && !param.contains_infer()
                && !cand.result.contains_infer()
            {
                self.conversions.push(ConversionDecl {
                    name: cand.name.clone(),
                    type_params: cand.type_params.clone(),
                    brand_params: cand.brand_params.clone(),
                    param,
                    result: cand.result.clone(),
                    where_reqs: cand.where_reqs.clone(),
                    origin: cand.origin,
                });
            }
        }
        self.candidates.push(cand)
    }

    /// Validates `P6-1`, `P8`, `P9`, and filters deepening `B2` conversions.
    pub fn validate(&mut self) -> Vec<Refusal> {
        let mut refusals = self.pre_refusals.clone();
        let pre_failed: BTreeSet<OriginId> = self.pre_refusals.iter().map(|r| r.site).collect();

        for (ctx_name, (ty, orig)) in &self.contexts {
            if !pre_failed.contains(orig) && ty.contains_infer() {
                refusals.push(Refusal {
                    kind: RefusalKind::InvalidDeclaration,
                    site: *orig,
                    causes: BTreeSet::from([*orig]),
                    detail: format!("context `{ctx_name}` cannot contain `_` (P6-1)"),
                });
            }
        }

        for edecl in self.enums.values() {
            if !pre_failed.contains(&edecl.origin)
                && edecl.variants.values().any(Type::contains_infer)
            {
                refusals.push(Refusal {
                    kind: RefusalKind::InvalidDeclaration,
                    site: edecl.origin,
                    causes: BTreeSet::from([edecl.origin]),
                    detail: format!("enum `{}` cannot contain `_` (P6-1)", edecl.name),
                });
            }
        }

        for sdecl in self.structs.values() {
            if !pre_failed.contains(&sdecl.origin)
                && (sdecl.fields.values().any(Type::contains_infer)
                    || sdecl
                        .where_reqs
                        .iter()
                        .any(|r| r.args.iter().any(Type::contains_infer) || r.result.contains_infer()))
            {
                refusals.push(Refusal {
                    kind: RefusalKind::InvalidDeclaration,
                    site: sdecl.origin,
                    causes: BTreeSet::from([sdecl.origin]),
                    detail: format!("struct `{}` cannot contain `_` (P6-1)", sdecl.name),
                });
            }
            if !pre_failed.contains(&sdecl.origin) {
                let struct_tp_types: Vec<Type> = sdecl
                    .type_params
                    .iter()
                    .cloned()
                    .map(Type::Param)
                    .collect();
                check_where_finiteness(
                    &sdecl.type_params,
                    &struct_tp_types,
                    &sdecl.where_reqs,
                    sdecl.origin,
                    &mut refusals,
                );
            }
        }

        for ih in &self.impl_headers {
            if pre_failed.contains(&ih.origin) {
                continue;
            }
            check_where_finiteness(
                &ih.type_params,
                &ih.struct_args,
                &ih.where_reqs,
                ih.origin,
                &mut refusals,
            );
            if let Some(sdecl) = self.structs.get(&ih.struct_name) {
                if sdecl.type_params.len() != ih.struct_args.len() {
                    refusals.push(Refusal {
                        kind: RefusalKind::InvalidDeclaration,
                        site: ih.origin,
                        causes: BTreeSet::from([ih.origin, sdecl.origin]),
                        detail: format!(
                            "`impl` for `{}` has wrong type argument count",
                            ih.struct_name
                        ),
                    });
                } else {
                    let subst: BTreeMap<Name, Type> = sdecl
                        .type_params
                        .iter()
                        .cloned()
                        .zip(ih.struct_args.iter().cloned())
                        .collect();
                    for req in &sdecl.where_reqs {
                        let expected = req.substitute(&subst);
                        let present = ih
                            .where_reqs
                            .iter()
                            .any(|ir| ir.func == expected.func && ir.args == expected.args);
                        if !present {
                            refusals.push(Refusal {
                                kind: RefusalKind::InvalidDeclaration,
                                site: ih.origin,
                                causes: BTreeSet::from([ih.origin, req.origin, sdecl.origin]),
                                detail: format!(
                                    "`impl` for `{}` omits struct `where` requirement `{}` (P8)",
                                    ih.struct_name, req.func
                                ),
                            });
                        }
                    }
                }
            }
        }

        for (_, cand) in self.candidates.iter() {
            if pre_failed.contains(&cand.origin) {
                continue;
            }
            if cand.is_extern
                && (cand.params.iter().any(Type::contains_infer)
                    || cand.result.contains_infer()
                    || cand.where_reqs.iter().any(|r| {
                        r.args.iter().any(Type::contains_infer) || r.result.contains_infer()
                    }))
            {
                refusals.push(Refusal {
                    kind: RefusalKind::InvalidDeclaration,
                    site: cand.origin,
                    causes: BTreeSet::from([cand.origin]),
                    detail: format!("extern fn `{}` cannot contain `_` (P6-1)", cand.name),
                });
            }
            check_where_finiteness(
                &cand.type_params,
                &cand.params,
                &cand.where_reqs,
                cand.origin,
                &mut refusals,
            );
        }

        filter_non_deepening_conversions(&mut self.conversions);
        refusals
    }
}

/// Validates `P9-1` and `P9-2` finiteness restrictions on `where_reqs`.
pub fn check_where_finiteness(
    type_params: &[Name],
    param_sources: &[Type],
    where_reqs: &[WhereReqSig],
    decl_origin: OriginId,
    refusals: &mut Vec<Refusal>,
) {
    let tp_set: BTreeSet<Name> = type_params.iter().cloned().collect();
    let mut available = BTreeSet::new();
    for src in param_sources {
        src.collect_params(&mut available);
    }

    for req in where_reqs {
        for arg in &req.args {
            let mut used = BTreeSet::new();
            arg.collect_params(&mut used);
            let used_tps: BTreeSet<Name> = used.intersection(&tp_set).cloned().collect();

            let shape_ok = used_tps.is_empty()
                || matches!(arg, Type::Param(n) if tp_set.contains(n))
                || matches!(arg, Type::Ref(_, inner) if matches!(inner.as_ref(), Type::Param(n) if tp_set.contains(n)));

            let bound_ok = used_tps.iter().all(|tp| available.contains(tp));

            if !shape_ok || !bound_ok {
                refusals.push(Refusal {
                    kind: RefusalKind::InvalidDeclaration,
                    site: decl_origin,
                    causes: BTreeSet::from([decl_origin, req.origin]),
                    detail: format!(
                        "`where` requirement `{}` violates finiteness restriction `P9`",
                        req.func
                    ),
                });
            }
        }
    }
}

/// Emits struct value construction `S { f1: v1, ... }` (`P6-2`, `P10`, `B8`, `R1`).
pub fn emit_struct_construct(
    solver: &mut Solver<'_>,
    struct_name: &Name,
    field_values: &[(Name, crate::theory::core::VertexId, OriginId)],
    result: crate::theory::core::VertexId,
    origin: OriginId,
) {
    let Some(sdecl) = solver.env.structs.get(struct_name).cloned() else {
        solver.emit_contextual_refusal(
            Refusal {
                kind: RefusalKind::InvalidDeclaration,
                site: origin,
                causes: BTreeSet::from([origin]),
                detail: format!("unknown struct `{struct_name}`"),
            },
            false,
        );
        solver.graph.mark_vertex_failed(result);
        return;
    };

    let provided_names: BTreeSet<Name> = field_values.iter().map(|(n, _, _)| n.clone()).collect();
    let expected_names: BTreeSet<Name> = sdecl.fields.keys().cloned().collect();
    if provided_names != expected_names || provided_names.len() != field_values.len() {
        solver.emit_contextual_refusal(
            Refusal {
                kind: RefusalKind::AmbiguousAlternative,
                site: origin,
                causes: BTreeSet::from([origin, sdecl.origin]),
                detail: format!("struct `{struct_name}` literal field mismatch"),
            },
            false,
        );
        solver.graph.mark_vertex_failed(result);
        return;
    }

    let scope = solver
        .graph
        .vertices
        .get(solver.graph.find_vertex(result))
        .scope;
    let mut tp_map = BTreeMap::new();
    let empty_brands = BTreeSet::new();
    let mut unused_infers = Vec::new();

    let sv = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
    for (i, tp) in sdecl.type_params.iter().enumerate() {
        let tv = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
        tp_map.insert(tp.clone(), tv);
        solver.graph.link_parent_child(sv, PartKey::Arg(i), tv, origin);
    }
    solver.graph.write_head(
        sv,
        Head::Struct(sdecl.name.clone(), sdecl.type_params.len()),
        origin,
    );

    for &(ref fname, val_v, forig) in field_values {
        let fty = sdecl.fields.get(fname).expect("verified field set").clone();
        let fv = solver.graph.instantiate_type(
            &fty,
            scope,
            forig,
            &mut tp_map,
            &empty_brands,
            &mut unused_infers,
        );
        solver.emit_value_to_target(val_v, fv, forig);
    }

    solver.target_connect(sv, result, origin);
    if !sdecl.where_reqs.is_empty() {
        schedule_where_checks(solver, &sdecl.where_reqs, &tp_map, origin);
    }
}

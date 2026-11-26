//! Pattern lowering for `let` destructuring and `match` arms (`S1`, `B3-1`, `S5-3`, `S8`).

use std::collections::{BTreeMap, BTreeSet};

use crate::case::ast::{Pat, PatKind};
use crate::case::lower::ctx::DirectLowerCtx;
use crate::primitive::domain::VertexKind;
use crate::primitive::ty::{Head, PartKey, Type, VariantOf};
use crate::primitive::{Name, OriginId};
use crate::theory::core::VertexId;

impl DirectLowerCtx<'_, '_> {
    /// Declares `let pat (: ty_ann)` in `self.vars` and returns the pattern target vertex (`S1`, `B3-1`).
    #[allow(clippy::too_many_arguments)]
    pub fn declare_let_pattern(
        &mut self,
        pat: &Pat,
        ty_ann: Option<&Type>,
        stmt_orig: OriginId,
        stmt_label: Option<&str>,
        ref_vars: &BTreeSet<Name>,
        record_top: bool,
        top_bindings: &mut BTreeMap<Name, VertexId>,
    ) -> VertexId {
        if let (PatKind::Bind(name), Some(ty)) = (&pat.kind, ty_ann) {
            let sub_ty = ty.substitute(&self.rigid_subst);
            let mut tp_map = BTreeMap::new();
            let empty_brands = BTreeSet::new();
            let mut unused_infers = Vec::new();
            let target_v = self.solver.graph.instantiate_type(
                &sub_ty,
                self.current_scope,
                stmt_orig,
                &mut tp_map,
                &empty_brands,
                &mut unused_infers,
            );
            self.record_label(stmt_label, target_v);
            let clean_ty = (!sub_ty.contains_infer()).then_some(sub_ty);
            self.vars.insert(name.clone(), (target_v, clean_ty));
            if record_top {
                top_bindings.insert(name.clone(), target_v);
            }
            return target_v;
        }

        let mut new_binds = BTreeMap::new();
        let pat_v = match &pat.kind {
            PatKind::Bind(name) => {
                let kind = if ref_vars.contains(name) {
                    VertexKind::TypeVertex
                } else {
                    VertexKind::SchemeVertex
                };
                let v = self
                    .solver
                    .graph
                    .new_vertex(self.current_scope, kind, stmt_orig);
                new_binds.insert(name.clone(), v);
                v
            }
            PatKind::Wildcard if ty_ann.is_none() => self.solver.graph.new_vertex(
                self.current_scope,
                VertexKind::SchemeVertex,
                stmt_orig,
            ),
            _ => self.build_pat_upper(pat, &mut new_binds),
        };

        if let Some(ty) = ty_ann {
            let sub_ty = ty.substitute(&self.rigid_subst);
            let mut tp_map = BTreeMap::new();
            let empty_brands = BTreeSet::new();
            let mut unused_infers = Vec::new();
            let ann_v = self.solver.graph.instantiate_type(
                &sub_ty,
                self.current_scope,
                stmt_orig,
                &mut tp_map,
                &empty_brands,
                &mut unused_infers,
            );
            self.solver.graph.same_text(pat_v, ann_v, stmt_orig);
        }

        self.record_label(stmt_label, pat_v);
        for (name, bv) in new_binds {
            self.vars.insert(name.clone(), (bv, None));
            if record_top {
                top_bindings.insert(name, bv);
            }
        }
        pat_v
    }

    pub fn lower_match_arm_pat(
        &mut self,
        pat: &Pat,
        scrutinee_v: VertexId,
        ref_vars: &BTreeSet<Name>,
    ) -> BTreeMap<Name, (VertexId, Option<Type>)> {
        let pat_orig = self.alloc_origin(pat.span, None);
        match &pat.kind {
            PatKind::Wildcard => BTreeMap::new(),
            PatKind::Bind(name) => {
                let kind = if ref_vars.contains(name) {
                    VertexKind::TypeVertex
                } else {
                    VertexKind::SchemeVertex
                };
                let bv = self
                    .solver
                    .graph
                    .new_vertex(self.current_scope, kind, pat_orig);
                self.solver.emit_value_to_target(scrutinee_v, bv, pat_orig);
                BTreeMap::from([(name.clone(), (bv, None))])
            }
            _ => {
                let mut arm_binds = BTreeMap::new();
                let pat_upper = self.build_pat_upper(pat, &mut arm_binds);
                self.solver
                    .emit_value_to_target(scrutinee_v, pat_upper, pat_orig);
                arm_binds
                    .into_iter()
                    .map(|(n, v)| (n, (self.solver.graph.find_vertex(v), None)))
                    .collect()
            }
        }
    }

    fn build_pat_upper(&mut self, pat: &Pat, binds: &mut BTreeMap<Name, VertexId>) -> VertexId {
        let orig = self.alloc_origin(pat.span, None);
        let v = self
            .solver
            .graph
            .new_vertex(self.current_scope, VertexKind::TypeVertex, orig);

        match &pat.kind {
            PatKind::Wildcard => v,
            PatKind::Bind(name) => {
                binds.insert(name.clone(), v);
                v
            }
            PatKind::Unit => {
                self.solver.graph.write_head(v, Head::Unit, orig);
                v
            }
            PatKind::Tuple(items) => {
                for (i, sub) in items.iter().enumerate() {
                    let cv = self.build_pat_upper(sub, binds);
                    self.solver
                        .graph
                        .link_parent_child(v, PartKey::Component(i), cv, orig);
                }
                self.solver
                    .graph
                    .write_head(v, Head::Tuple(items.len()), orig);
                v
            }
            PatKind::Some(sub) => {
                let cv = self.build_pat_upper(sub, binds);
                self.solver.graph.link_parent_child(
                    v,
                    PartKey::Payload(VariantOf::Option, Name::new("Some")),
                    cv,
                    orig,
                );
                self.solver.graph.write_head(v, Head::Option, orig);
                v
            }
            PatKind::None => {
                self.solver.graph.write_head(v, Head::Option, orig);
                v
            }
            PatKind::Ok(sub) => {
                let cv = self.build_pat_upper(sub, binds);
                self.solver.graph.link_parent_child(
                    v,
                    PartKey::Payload(VariantOf::Result, Name::new("Ok")),
                    cv,
                    orig,
                );
                self.solver.graph.write_head(v, Head::Result, orig);
                v
            }
            PatKind::Err(sub) => {
                let cv = self.build_pat_upper(sub, binds);
                self.solver.graph.link_parent_child(
                    v,
                    PartKey::Payload(VariantOf::Result, Name::new("Err")),
                    cv,
                    orig,
                );
                self.solver.graph.write_head(v, Head::Result, orig);
                v
            }
            PatKind::ErrorVariant(vname, sub) => {
                let cv = self.build_pat_upper(sub, binds);
                self.solver.graph.link_parent_child(
                    v,
                    PartKey::Payload(VariantOf::VariantError, vname.clone()),
                    cv,
                    orig,
                );
                self.solver.graph.write_head(
                    v,
                    Head::VariantError(BTreeSet::from([vname.clone()])),
                    orig,
                );
                v
            }
            PatKind::EnumVariant(ename, vname, opt_sub) => {
                let all_variants = self
                    .solver
                    .env
                    .enums
                    .get(ename)
                    .map(|ed| ed.variants.keys().cloned().collect())
                    .unwrap_or_else(|| BTreeSet::from([vname.clone()]));
                if let Some(sub) = opt_sub {
                    let cv = self.build_pat_upper(sub, binds);
                    self.solver.graph.link_parent_child(
                        v,
                        PartKey::Payload(VariantOf::Enum(ename.clone()), vname.clone()),
                        cv,
                        orig,
                    );
                }
                self.solver
                    .graph
                    .write_head(v, Head::Enum(ename.clone(), all_variants), orig);
                v
            }
        }
    }
}

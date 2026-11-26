//! Lambda expression lowering into constrained type schemes (`P2`–`P5`).

use std::collections::{BTreeMap, BTreeSet};

use crate::case::ast::{Expr, ExprKind};
use crate::case::lower::ctx::DirectLowerCtx;
use crate::case::lower::visit::collect_free_vars_in_expr;
use crate::primitive::domain::VertexKind;
use crate::primitive::ty::Type;
use crate::primitive::{Name, OriginId};
use crate::theory::core::{ConstraintGraph, VertexId};
use crate::theory::poly::scheme::{LambdaScheme, emit_make_closure};
use crate::theory::solve::Solver;

impl DirectLowerCtx<'_, '_> {
    pub fn lower_lambda_expr(
        &mut self,
        params: &[(Name, Option<Type>)],
        body: &Expr,
        expr_orig: OriginId,
    ) -> VertexId {
        let mut bound = BTreeSet::new();
        for (pn, _) in params {
            bound.insert(pn.clone());
        }
        let mut raw_free = BTreeSet::new();
        collect_free_vars_in_expr(body, &bound, &mut raw_free);

        let mut capture_names = Vec::new();
        let mut outer_captures = Vec::new();
        for name in raw_free {
            if let Some(&(outer_v, _)) = self.vars.get(&name) {
                capture_names.push(name);
                outer_captures.push(self.solver.graph.find_vertex(outer_v));
            }
        }

        let mut body_graph = ConstraintGraph::new();
        body_graph.enum_variants = self.solver.graph.enum_variants.clone();
        let body_root = body_graph.scopes.root();
        let lam_scope = body_graph.scopes.child(body_root);

        let mut capture_proxies = Vec::with_capacity(capture_names.len());
        for &outer_v in &outer_captures {
            let cap_orig = self.solver.graph.vertices.get(outer_v).primary_origin;
            let proxy = body_graph.new_vertex(body_root, VertexKind::SchemeVertex, cap_orig);
            capture_proxies.push(proxy);
        }

        let mut param_vertices = Vec::with_capacity(params.len());
        let mut param_bindings = Vec::with_capacity(params.len());
        for (pname, opt_ty) in params {
            if let Some(pty) = opt_ty {
                let sub_pty = pty.substitute(&self.rigid_subst);
                let mut tp_map = BTreeMap::new();
                let empty_brands = BTreeSet::new();
                let mut unused_infers = Vec::new();
                let pv = body_graph.instantiate_type(
                    &sub_pty,
                    lam_scope,
                    expr_orig,
                    &mut tp_map,
                    &empty_brands,
                    &mut unused_infers,
                );
                param_vertices.push(pv);
                param_bindings.push((pname.clone(), pv, Some(sub_pty)));
            } else {
                let pv = body_graph.new_vertex(lam_scope, VertexKind::TypeVertex, expr_orig);
                param_vertices.push(pv);
                param_bindings.push((pname.clone(), pv, None));
            }
        }

        let ret_vertex = body_graph.new_vertex(lam_scope, VertexKind::SchemeVertex, expr_orig);

        let recorded_rules = {
            let shared_clone = self.solver.shared_candidates.clone();
            let has_rigids = self.solver.has_rigid_params;
            let mut sub_solver = Solver::with_shared_candidates(
                self.solver.env,
                self.solver.closures,
                &mut body_graph,
                shared_clone,
            );
            sub_solver.has_rigid_params = has_rigids;
            sub_solver.recording_ext_rules = Some(Vec::new());

            let mut body_labels = BTreeMap::new();
            let mut sub_ctx = DirectLowerCtx::new(
                &mut sub_solver,
                self.origins,
                &mut body_labels,
                lam_scope,
                ret_vertex,
                self.enclosing_struct.clone(),
            );
            sub_ctx.in_lambda = true;
            sub_ctx.rigid_subst = self.rigid_subst.clone();
            for (cname, &proxy_v) in capture_names.iter().zip(&capture_proxies) {
                sub_ctx.vars.insert(cname.clone(), (proxy_v, None));
            }
            for (pname, pv, opt_ty) in param_bindings {
                sub_ctx.vars.insert(pname, (pv, opt_ty));
            }

            let body_val = match &body.kind {
                ExprKind::Block(blk) => sub_ctx.lower_body_last_expr(blk),
                _ => Some(sub_ctx.lower_expr(body)),
            };
            if let Some(bv) = body_val {
                let body_orig = sub_ctx.alloc_origin(body.span, body.label.as_deref());
                sub_ctx
                    .solver
                    .emit_value_to_target(bv, ret_vertex, body_orig);
            }

            sub_solver
                .recording_ext_rules
                .take()
                .expect("recording_ext_rules initialized")
        };

        let scheme = LambdaScheme::build(
            body_graph,
            capture_proxies,
            param_vertices,
            ret_vertex,
            recorded_rules,
            &self.solver.closures.templates,
            self.solver.env,
        );
        let lambda_id = self.solver.closures.add_template(scheme);

        let expr_v = self.solver.graph.new_vertex(
            self.current_scope,
            VertexKind::SchemeVertex,
            expr_orig,
        );
        emit_make_closure(self.solver, lambda_id, outer_captures, expr_v, expr_orig);
        expr_v
    }
}

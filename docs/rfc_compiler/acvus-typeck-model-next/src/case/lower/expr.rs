//! Expression and literal lowering into constraint graph relations (`B3`–`B8`, `P1`–`P3`).

use std::collections::{BTreeMap, BTreeSet};

use crate::case::ast::{Expr, ExprKind, Lit};
use crate::case::lower::ctx::DirectLowerCtx;
use crate::case::lower::visit::{collect_pat_binds, collect_ref_target_vars};
use crate::primitive::domain::{DomainConstraint, VertexKind};
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::{Head, Mutability, PartKey, Scalar, Type, VariantOf};
use crate::primitive::{Name, OriginId};
use crate::theory::boundary::autoderef::{emit_field_access, emit_method_call, emit_try_error};
use crate::theory::boundary::call::emit_free_call;
use crate::theory::core::VertexId;
use crate::theory::poly::decl::emit_struct_construct;
use crate::theory::poly::monomorph::emit_value_call;

impl DirectLowerCtx<'_, '_> {
    pub fn lower_expr(&mut self, expr: &Expr) -> VertexId {
        let orig = self.alloc_origin(expr.span, expr.label.as_deref());
        let v = match &expr.kind {
            ExprKind::Paren(inner) => self.lower_expr(inner),
            ExprKind::Lit(lit) => self.lower_lit(lit, orig),
            ExprKind::Var(name) => {
                if let Some(&(var_v, _)) = self.vars.get(name) {
                    var_v
                } else {
                    let res_v = self.solver.graph.new_vertex(
                        self.current_scope,
                        VertexKind::SchemeVertex,
                        orig,
                    );
                    let any_cand = self
                        .solver
                        .env
                        .candidates
                        .iter()
                        .any(|(_, c)| c.name == *name);
                    if any_cand {
                        emit_free_call(self.solver, None, name.clone(), &[], res_v, orig);
                    } else {
                        self.solver.graph.emit_refusal(Refusal {
                            kind: RefusalKind::Unassignable,
                            site: orig,
                            causes: BTreeSet::from([orig]),
                            detail: format!("unbound variable `{name}`"),
                        });
                        self.solver.graph.mark_vertex_failed(res_v);
                    }
                    res_v
                }
            }
            ExprKind::Context(name) => self.ensure_context_vertex(name, orig),
            ExprKind::Tuple(items) => {
                let tv = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver
                    .graph
                    .write_head(tv, Head::Tuple(items.len()), orig);
                for (i, item) in items.iter().enumerate() {
                    let iv = self.lower_expr(item);
                    let child = self
                        .solver
                        .graph
                        .ensure_child(tv, PartKey::Component(i), orig);
                    self.solver.emit_value_to_target(iv, child, orig);
                }
                tv
            }
            ExprKind::ArrayList(items) => {
                let av = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver
                    .graph
                    .write_head(av, Head::Array(items.len()), orig);
                let elem_v = self.solver.graph.ensure_child(av, PartKey::Elem, orig);
                for item in items {
                    let iv = self.lower_expr(item);
                    let item_orig = self.alloc_origin(item.span, item.label.as_deref());
                    self.solver.emit_value_to_target(iv, elem_v, item_orig);
                }
                av
            }
            ExprKind::ArrayRepeat(elem_expr, len) => {
                let av = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(av, Head::Array(*len), orig);
                let elem_v = self.solver.graph.ensure_child(av, PartKey::Elem, orig);
                let ev = self.lower_expr(elem_expr);
                let elem_orig = self.alloc_origin(elem_expr.span, elem_expr.label.as_deref());
                self.solver.emit_value_to_target(ev, elem_v, elem_orig);
                av
            }
            ExprKind::Object(fields) => {
                let ov = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                let field_names: BTreeSet<Name> = fields.iter().map(|(n, _)| n.clone()).collect();
                self.solver.graph.write_head(ov, Head::Object(field_names), orig);
                for (fname, fexpr) in fields {
                    let fv = self.lower_expr(fexpr);
                    let f_orig = self.alloc_origin(fexpr.span, fexpr.label.as_deref());
                    let child =
                        self.solver
                            .graph
                            .ensure_child(ov, PartKey::Field(fname.clone()), orig);
                    self.solver.emit_value_to_target(fv, child, f_orig);
                }
                ov
            }
            ExprKind::StructLit { name, fields } => {
                let res_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::SchemeVertex,
                    orig,
                );
                let mut lowered_fields = Vec::with_capacity(fields.len());
                for (fname, fexpr) in fields {
                    let fv = self.lower_expr(fexpr);
                    let f_orig = self.alloc_origin(fexpr.span, fexpr.label.as_deref());
                    lowered_fields.push((fname.clone(), fv, f_orig));
                }
                emit_struct_construct(self.solver, name, &lowered_fields, res_v, orig);
                res_v
            }
            ExprKind::Some(inner) => {
                let ov = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(ov, Head::Option, orig);
                let child = self.solver.graph.ensure_child(
                    ov,
                    PartKey::Payload(VariantOf::Option, Name::new("Some")),
                    orig,
                );
                let iv = self.lower_expr(inner);
                self.solver.emit_value_to_target(iv, child, orig);
                ov
            }
            ExprKind::None => {
                let ov = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(ov, Head::Option, orig);
                ov
            }
            ExprKind::Ok(inner) => {
                let rv = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(rv, Head::Result, orig);
                let ok_child = self.solver.graph.ensure_child(
                    rv,
                    PartKey::Payload(VariantOf::Result, Name::new("Ok")),
                    orig,
                );
                let iv = self.lower_expr(inner);
                self.solver.emit_value_to_target(iv, ok_child, orig);
                rv
            }
            ExprKind::Err(inner) => {
                let rv = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(rv, Head::Result, orig);
                let err_child = self.solver.graph.ensure_child(
                    rv,
                    PartKey::Payload(VariantOf::Result, Name::new("Err")),
                    orig,
                );
                let iv = self.lower_expr(inner);
                self.solver.emit_value_to_target(iv, err_child, orig);
                rv
            }
            ExprKind::ErrorVariant(vname, inner) => {
                let ev = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(
                    ev,
                    Head::VariantError(BTreeSet::from([vname.clone()])),
                    orig,
                );
                let child = self.solver.graph.ensure_child(
                    ev,
                    PartKey::Payload(VariantOf::VariantError, vname.clone()),
                    orig,
                );
                let iv = self.lower_expr(inner);
                self.solver.emit_value_to_target(iv, child, orig);
                ev
            }
            ExprKind::AnonError(inner) => {
                let ev = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(ev, Head::AnonError, orig);
                let child = self.solver.graph.ensure_child(ev, PartKey::Arg(0), orig);
                let iv = self.lower_expr(inner);
                self.solver.emit_value_to_target(iv, child, orig);
                ev
            }
            ExprKind::EnumVariant {
                enum_name,
                variant,
                payload,
            } => {
                let ev = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                let expected_ty = self
                    .solver
                    .env
                    .enums
                    .get(enum_name)
                    .and_then(|ed| ed.variants.get(variant))
                    .cloned()
                    .unwrap_or(Type::Unit);

                let mut tp_map = BTreeMap::new();
                let empty_brands = BTreeSet::new();
                let mut unused_infers = Vec::new();
                let param_v = self.solver.graph.instantiate_type(
                    &expected_ty,
                    self.current_scope,
                    orig,
                    &mut tp_map,
                    &empty_brands,
                    &mut unused_infers,
                );
                self.solver.graph.link_parent_child(
                    ev,
                    PartKey::Payload(VariantOf::Enum(enum_name.clone()), variant.clone()),
                    param_v,
                    orig,
                );
                self.solver.graph.write_head(
                    ev,
                    Head::Enum(enum_name.clone(), BTreeSet::from([variant.clone()])),
                    orig,
                );

                let pay_v = if let Some(p_expr) = payload {
                    self.lower_expr(p_expr)
                } else {
                    let uv = self.solver.graph.new_vertex(
                        self.current_scope,
                        VertexKind::TypeVertex,
                        orig,
                    );
                    self.solver.graph.write_head(uv, Head::Unit, orig);
                    uv
                };
                self.solver.emit_value_to_target(pay_v, param_v, orig);
                ev
            }
            ExprKind::Ref(mutability, inner) => {
                let iv = self.lower_expr(inner);
                let target_place = if self.is_place_expr(inner) {
                    self.solver.graph.demand_type_vertex(iv);
                    iv
                } else {
                    let pv = self.solver.graph.new_vertex(
                        self.current_scope,
                        VertexKind::TypeVertex,
                        orig,
                    );
                    self.solver.emit_value_to_target(iv, pv, orig);
                    pv
                };
                let rv = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::SchemeVertex,
                    orig,
                );
                self.solver
                    .graph
                    .link_parent_child(rv, PartKey::Target, target_place, orig);
                self.solver
                    .graph
                    .write_head(rv, Head::Ref(*mutability), orig);
                rv
            }
            ExprKind::Deref(inner) => {
                let ptr_v = self.lower_expr(inner);
                let ref_upper = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver
                    .graph
                    .write_head(ref_upper, Head::Ref(Mutability::Shared), orig);
                self.solver.target_connect(ptr_v, ref_upper, orig);
                self.solver.graph.ensure_child(ptr_v, PartKey::Target, orig)
            }
            ExprKind::Field(base_expr, field_name) => {
                let base_v = self.lower_expr(base_expr);
                let place_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                emit_field_access(
                    self.solver,
                    base_v,
                    field_name.clone(),
                    place_v,
                    None,
                    self.enclosing_struct.clone(),
                    orig,
                );
                place_v
            }
            ExprKind::TupleIndex(base_expr, idx) => {
                let base_v = self.lower_expr(base_expr);
                self.solver
                    .graph
                    .ensure_child(base_v, PartKey::Component(*idx), orig)
            }
            ExprKind::AsUnderscore(inner) => {
                let in_v = self.lower_expr(inner);
                let out_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::SchemeVertex,
                    orig,
                );
                self.solver.graph.record_as_underscore(in_v, out_v, orig);
                out_v
            }
            ExprKind::Try(inner) => {
                let op_v = self.lower_expr(inner);
                let res_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::SchemeVertex,
                    orig,
                );
                emit_try_error(self.solver, op_v, res_v, self.return_target, orig);
                res_v
            }
            ExprKind::Assign { place, value } => {
                self.lower_place_assign(place, value, orig);
                let uv = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(uv, Head::Unit, orig);
                uv
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let lv = self.lower_expr(lhs);
                let rv = self.lower_expr(rhs);
                let res_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::SchemeVertex,
                    orig,
                );
                emit_free_call(
                    self.solver,
                    None,
                    Name::new(op.candidate_name()),
                    &[lv, rv],
                    res_v,
                    orig,
                );
                res_v
            }
            ExprKind::Call { callee, args } => {
                let res_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::SchemeVertex,
                    orig,
                );
                if let ExprKind::Var(ref fname) = callee.kind
                    && !self.vars.contains_key(fname)
                {
                    let arg_vs: Vec<VertexId> = args.iter().map(|a| self.lower_expr(a)).collect();
                    emit_free_call(self.solver, None, fname.clone(), &arg_vs, res_v, orig);
                    res_v
                } else {
                    let cv = self.lower_expr(callee);
                    let arg_vs: Vec<VertexId> = args.iter().map(|a| self.lower_expr(a)).collect();
                    emit_value_call(self.solver, cv, arg_vs, res_v, orig);
                    res_v
                }
            }
            ExprKind::AssocCall { owner, func, args } => {
                let arg_vs: Vec<VertexId> = args.iter().map(|a| self.lower_expr(a)).collect();
                let res_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::SchemeVertex,
                    orig,
                );
                emit_free_call(
                    self.solver,
                    Some(owner.clone()),
                    func.clone(),
                    &arg_vs,
                    res_v,
                    orig,
                );
                res_v
            }
            ExprKind::MethodCall {
                receiver,
                method,
                args,
            } => {
                let recv_val = self.lower_expr(receiver);
                let recv_place = if self.is_place_expr(receiver) {
                    recv_val
                } else {
                    let r_orig = self.alloc_origin(receiver.span, receiver.label.as_deref());
                    let pv = self.solver.graph.new_vertex(
                        self.current_scope,
                        VertexKind::SchemeVertex,
                        r_orig,
                    );
                    self.solver.emit_value_to_target(recv_val, pv, r_orig);
                    pv
                };
                let arg_vs: Vec<VertexId> = args.iter().map(|a| self.lower_expr(a)).collect();
                let res_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::SchemeVertex,
                    orig,
                );
                emit_method_call(
                    self.solver,
                    recv_place,
                    recv_val,
                    method.clone(),
                    arg_vs,
                    res_v,
                    orig,
                );
                res_v
            }
            ExprKind::Block(blk) => self.lower_block_in_new_scope(blk),
            ExprKind::While { cond, body } => {
                let cond_v = self.lower_expr(cond);
                let cond_orig = self.alloc_origin(cond.span, cond.label.as_deref());
                let bool_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    cond_orig,
                );
                self.solver
                    .graph
                    .write_head(bool_v, Head::Scalar(Scalar::Bool), cond_orig);
                self.solver.emit_value_to_target(cond_v, bool_v, cond_orig);
                let _ = self.lower_block_in_new_scope(body);

                let unit_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(unit_v, Head::Unit, orig);
                unit_v
            }
            ExprKind::Loop(body) => {
                let _ = self.lower_block_in_new_scope(body);
                let never_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(never_v, Head::Never, orig);
                never_v
            }
            ExprKind::If {
                cond,
                then_block,
                else_expr,
            } => {
                let cond_v = self.lower_expr(cond);
                let cond_orig = self.alloc_origin(cond.span, cond.label.as_deref());
                let bool_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    cond_orig,
                );
                self.solver
                    .graph
                    .write_head(bool_v, Head::Scalar(Scalar::Bool), cond_orig);
                self.solver.emit_value_to_target(cond_v, bool_v, cond_orig);

                if let Some(el) = else_expr {
                    let join_v = self.solver.graph.new_vertex(
                        self.current_scope,
                        VertexKind::SchemeVertex,
                        orig,
                    );
                    let tv = self.lower_block_in_new_scope(then_block);
                    let t_orig = self.alloc_origin(then_block.span, None);
                    self.solver.emit_value_to_target(tv, join_v, t_orig);

                    let ev = self.lower_expr(el);
                    let e_orig = self.alloc_origin(el.span, el.label.as_deref());
                    self.solver.emit_value_to_target(ev, join_v, e_orig);
                    join_v
                } else {
                    let tv = self.lower_block_in_new_scope(then_block);
                    let unit_v = self.solver.graph.new_vertex(
                        self.current_scope,
                        VertexKind::TypeVertex,
                        orig,
                    );
                    self.solver.graph.write_head(unit_v, Head::Unit, orig);
                    self.solver.emit_value_to_target(tv, unit_v, orig);
                    unit_v
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                let scrut_v = self.lower_expr(scrutinee);
                let join_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::SchemeVertex,
                    orig,
                );
                for (pat, arm_expr) in arms {
                    let (saved_scope, saved_vars) = self.enter_block_scope();
                    let mut pat_names = BTreeSet::new();
                    collect_pat_binds(pat, &mut pat_names);
                    let mut arm_ref_vars = BTreeSet::new();
                    collect_ref_target_vars(&[], Some(arm_expr), &BTreeSet::new(), &mut arm_ref_vars);
                    arm_ref_vars.retain(|n| pat_names.contains(n));

                    let arm_binds = self.lower_match_arm_pat(pat, scrut_v, &arm_ref_vars);
                    self.vars.extend(arm_binds);
                    let av = self.lower_expr(arm_expr);
                    let a_orig = self.alloc_origin(arm_expr.span, arm_expr.label.as_deref());
                    self.solver.emit_value_to_target(av, join_v, a_orig);
                    self.leave_block_scope(saved_scope, saved_vars);
                }
                join_v
            }
            ExprKind::Return(opt_val) => {
                let val_v = if let Some(val_expr) = opt_val {
                    self.lower_expr(val_expr)
                } else {
                    let uv = self.solver.graph.new_vertex(
                        self.current_scope,
                        VertexKind::TypeVertex,
                        orig,
                    );
                    self.solver.graph.write_head(uv, Head::Unit, orig);
                    uv
                };
                self.solver
                    .emit_value_to_target(val_v, self.return_target, orig);
                let never_v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(never_v, Head::Never, orig);
                never_v
            }
            ExprKind::Lambda { params, body } => self.lower_lambda_expr(params, body, orig),
        };
        self.record_label(expr.label.as_deref(), v);
        v
    }

    fn lower_lit(&mut self, lit: &Lit, orig: OriginId) -> VertexId {
        match lit {
            Lit::IntUnsuffixed { value, negative } => {
                let v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::SchemeVertex,
                    orig,
                );
                let allowed = Scalar::integer_domain_for(*value, *negative);
                self.solver
                    .graph
                    .add_domain(v, DomainConstraint::IntLiteral(allowed), orig);
                v
            }
            Lit::FloatUnsuffixed => {
                let v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::SchemeVertex,
                    orig,
                );
                self.solver
                    .graph
                    .add_domain(v, DomainConstraint::FloatLiteral, orig);
                v
            }
            Lit::IntSuffixed(sc) | Lit::FloatSuffixed(sc) => {
                let v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(v, Head::Scalar(*sc), orig);
                v
            }
            Lit::Bool => {
                let v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver
                    .graph
                    .write_head(v, Head::Scalar(Scalar::Bool), orig);
                v
            }
            Lit::Char => {
                let v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver
                    .graph
                    .write_head(v, Head::Scalar(Scalar::Char), orig);
                v
            }
            Lit::String => {
                let inner = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(inner, Head::Str, orig);
                let rv = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver
                    .graph
                    .link_parent_child(rv, PartKey::Target, inner, orig);
                self.solver
                    .graph
                    .write_head(rv, Head::Ref(Mutability::Shared), orig);
                rv
            }
            Lit::Unit => {
                let v = self.solver.graph.new_vertex(
                    self.current_scope,
                    VertexKind::TypeVertex,
                    orig,
                );
                self.solver.graph.write_head(v, Head::Unit, orig);
                v
            }
        }
    }
}

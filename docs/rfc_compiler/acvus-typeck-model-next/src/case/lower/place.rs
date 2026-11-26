//! Syntactic place classification and place assignment (`B3-1`, `E1`).

use std::collections::BTreeSet;

use crate::case::ast::{Expr, ExprKind};
use crate::case::lower::ctx::DirectLowerCtx;
use crate::primitive::OriginId;
use crate::primitive::domain::VertexKind;
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::theory::boundary::autoderef::emit_field_access;

impl DirectLowerCtx<'_, '_> {
    /// Returns whether `expr` syntactically denotes a place (`§1.2`, `B3-1`).
    pub fn is_place_expr(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Paren(inner) => self.is_place_expr(inner),
            ExprKind::Var(name) => self.vars.contains_key(name),
            ExprKind::Context(_)
            | ExprKind::Deref(_)
            | ExprKind::Field(_, _)
            | ExprKind::TupleIndex(_, _) => true,
            _ => false,
        }
    }

    pub fn lower_place_assign(&mut self, place: &Expr, value: &Expr, assign_orig: OriginId) {
        if let ExprKind::Paren(inner) = &place.kind {
            self.lower_place_assign(inner, value, assign_orig);
            return;
        }
        let place_orig = self.alloc_origin(place.span, place.label.as_deref());
        let val_v = self.lower_expr(value);

        if let ExprKind::Field(base_expr, field_name) = &place.kind {
            let base_v = self.lower_expr(base_expr);
            let place_v = self.solver.graph.new_vertex(
                self.current_scope,
                VertexKind::TypeVertex,
                place_orig,
            );
            emit_field_access(
                self.solver,
                base_v,
                field_name.clone(),
                place_v,
                Some((val_v, assign_orig)),
                self.enclosing_struct.clone(),
                place_orig,
            );
            return;
        }

        if self.is_place_expr(place) {
            let place_v = self.lower_expr(place);
            self.solver
                .emit_value_to_target(val_v, place_v, assign_orig);
            return;
        }

        let _ = self.lower_expr(place);
        self.solver.graph.emit_refusal(Refusal {
            kind: RefusalKind::Unassignable,
            site: assign_orig,
            causes: BTreeSet::from([assign_orig, place_orig]),
            detail: "expression is not an assignable place (B3-1)".to_owned(),
        });
    }
}

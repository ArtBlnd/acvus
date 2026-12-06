//! Statements, blocks, and the body a unit is.

use acvus_ast::{Expr, Span, Stmt};
use acvus_mir::ir::ValueId;
use acvus_utils::Astr;

use super::place::{Home, Place};
use super::{Lcx, Lowered};
use crate::Name;

/// Lowers a body that takes `inputs`, each a parameter of a type, held in a
/// slot of its own, and whose content is lowered by `content`: what it
/// gives is returned.
pub(crate) fn body<C>(
    mut lcx: Lcx<'_, '_>,
    inputs: &[(Astr, acvus_mir::ty::Ty)],
    span: Span,
    content: C,
) -> acvus_mir::ir::cfg::BodyId
where
    C: FnOnce(&mut Lcx<'_, '_>) -> Lowered<ValueId>,
{
    let params: Vec<ValueId> = inputs
        .iter()
        .map(|(name, ty)| lcx.param(*name, *ty, span))
        .collect();
    for ((name, ty), param) in inputs.iter().zip(params) {
        let slot = lcx.slot(*ty, span);
        let place = Place::slot(&lcx, slot);
        lcx.assign(place, param, span);
        lcx.inputs.insert(*name, Home::Slot(slot));
    }
    if let Ok(value) = content(&mut lcx) {
        lcx.return_value(value, span);
    }
    lcx.seal()
}

impl Lcx<'_, '_> {
    pub(super) fn stmt(&mut self, stmt: &Stmt) -> Lowered<()> {
        match stmt {
            Stmt::Expr(expr) => self.expr(expr).map(|_| ()),
            Stmt::LetBind {
                binder, expr, span, ..
            } => {
                let value = self.expr(expr)?;
                let place = self.binding(binder.id, *span);
                let value = self.into(value, place.ty, *span)?;
                self.assign(place, value, *span);
                Ok(())
            }
            Stmt::LetUninit { binder, span, .. } => {
                self.binding(binder.id, *span);
                Ok(())
            }
            Stmt::Assign { id, expr, span, .. } => {
                let value = self.expr(expr)?;
                let Some(Name::Binding(binder)) = self.at.unit.names.get(id).copied() else {
                    panic!("an assignment is to a binding in scope");
                };
                let place = Place::of_home(self, self.home(binder));
                let value = self.into(value, place.ty, *span)?;
                self.assign(place, value, *span);
                Ok(())
            }
            other => panic!("{other:?} is not lowered yet"),
        }
    }

    /// The slot of the binding `binder` makes, of its type.
    fn binding(&mut self, binder: acvus_ast::AstId, span: Span) -> Place {
        let variable = *self
            .at
            .unit
            .bindings
            .get(&binder)
            .unwrap_or_else(|| panic!("every binding of a unit is drawn, and not {binder:?}"));
        let ty = self.ty(variable);
        let slot = self.slot(ty, span);
        self.homes.insert(binder, Home::Slot(slot));
        Place::slot(self, slot)
    }

    /// The statements `stmts` and then `tail`: what `tail` gives, or `()`
    /// without one.
    pub(in crate::lower) fn block(
        &mut self,
        stmts: &[Stmt],
        tail: Option<&Expr>,
        span: Span,
    ) -> Lowered<ValueId> {
        for stmt in stmts {
            self.stmt(stmt)?;
        }
        match tail {
            Some(tail) => self.expr(tail),
            None => Ok(self.unit(span)),
        }
    }
}

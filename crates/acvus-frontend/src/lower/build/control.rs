//! Regions of control: a two-way region, `if`, and `&&` and `||`, each a
//! `Diamond` into two arms that meet at a join taking the region's value.

use acvus_ast::{ElseBranch, Expr, Literal, Span, Stmt};
use acvus_mir::ir::ValueId;
use acvus_mir::ir::cfg::Terminator;
use acvus_mir::ty::{Ty, TyKind};

use super::{Lcx, Lowered};

impl Lcx<'_, '_> {
    /// A `Diamond` on `cond` into two arms that meet at a join taking one
    /// value of `ty`. Each arm lowers itself in its own block and yields its
    /// value, which enters `ty`; an arm a run gets past enters the join with
    /// it. Where neither is, the region is `Unreached`.
    pub(super) fn diamond<T, E>(
        &mut self,
        cond: ValueId,
        ty: Ty,
        span: Span,
        then_arm: T,
        else_arm: E,
    ) -> Lowered<ValueId>
    where
        T: FnOnce(&mut Self) -> Lowered<ValueId>,
        E: FnOnce(&mut Self) -> Lowered<ValueId>,
    {
        let then_to = self.new_block(&[]);
        let else_to = self.new_block(&[]);
        let join = self.new_block(&[ty]);
        let terminator = Terminator::Diamond {
            cond,
            then_to,
            then_args: Vec::new(),
            else_to,
            else_args: Vec::new(),
            join,
        };
        self.terminate(terminator, span);
        let mut joined = false;
        let then = self
            .enter_block(then_to, span)
            .and_then(|_| then_arm(self))
            .and_then(|value| self.into(value, ty, span));
        if let Ok(value) = then {
            self.jump(join, vec![value], span);
            joined = true;
        }
        let otherwise = self
            .enter_block(else_to, span)
            .and_then(|_| else_arm(self))
            .and_then(|value| self.into(value, ty, span));
        if let Ok(value) = otherwise {
            self.jump(join, vec![value], span);
            joined = true;
        }
        let params = self.enter_block(join, span)?;
        match joined {
            true => Ok(params[0]),
            false => Err(self.end_block(Terminator::Diverge, span)),
        }
    }

    /// `if cond { then } else { otherwise }`, the expression `id`.
    pub(super) fn branch(
        &mut self,
        id: acvus_ast::AstId,
        cond: &Expr,
        then: (&[Stmt], Option<&Expr>),
        otherwise: Option<&ElseBranch>,
        span: Span,
    ) -> Lowered<ValueId> {
        let cond = self.expr(cond)?;
        let ty = self.ty_at(id);
        self.diamond(
            cond,
            ty,
            span,
            |lcx| lcx.block(then.0, then.1, span),
            |lcx| match otherwise {
                None => Ok(lcx.unit(span)),
                Some(ElseBranch::ElseIf(expr)) => lcx.expr(expr),
                Some(ElseBranch::Else { body, tail, .. }) => lcx.block(body, tail.as_deref(), span),
            },
        )
    }

    /// `left && right` where `is_and`, and `left || right` otherwise: the
    /// right operand is evaluated only where the left does not answer.
    pub(super) fn short_circuit(
        &mut self,
        is_and: bool,
        left: &Expr,
        right: &Expr,
        span: Span,
    ) -> Lowered<ValueId> {
        let cond = self.expr(left)?;
        let truth = self.intern(TyKind::Bool);
        let answer = |lcx: &mut Self| Ok(lcx.constant(Literal::Bool(!is_and), truth, span));
        let evaluated = |lcx: &mut Self| lcx.expr(right);
        match is_and {
            true => self.diamond(cond, truth, span, evaluated, answer),
            false => self.diamond(cond, truth, span, answer, evaluated),
        }
    }
}

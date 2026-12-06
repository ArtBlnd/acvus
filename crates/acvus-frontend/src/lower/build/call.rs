//! Calls, and the operators that are calls of `core` functions (operators
//! §2).
//!
//! What a call applies, and at what types, is what the unit drew for it
//! ([`crate::Call`]), read at this body's instance: a function from outside
//! is called by its name, at the function type its instance is here, and the
//! declaration of that name answers it at those types.

use acvus_ast::{AstId, BinOp, Expr, Literal, Span};
use acvus_mir::decl::PairMember;
use acvus_mir::ir::cfg::Op;
use acvus_mir::ir::{Callee, UnaryOp, ValueId};
use acvus_mir::ty::{Calls, Holds, Mutability, TyKind};

use super::place::Operand;
use super::{Lcx, Lowered};

impl Lcx<'_, '_> {
    /// What the call `id` calls, `func`: a place or a value, and none where
    /// it is a function from outside, which is called by its name.
    pub(super) fn callee(&mut self, id: AstId, func: &Expr) -> Lowered<Option<Operand>> {
        let function = self.drawn(id).function;
        match self.at.unit.imported.contains_key(&function) {
            true => Ok(None),
            false => self.operand(func).map(Some),
        }
    }

    /// The call `id` as it is drawn.
    fn drawn(&self, id: AstId) -> crate::Call {
        self.at
            .unit
            .calls
            .get(&id)
            .unwrap_or_else(|| panic!("every call of a unit is drawn, and not {id:?}"))
            .clone()
    }

    /// The call `id` makes of `function`, a value, or of the function from
    /// outside it names where none: given `arguments`, each lowered already,
    /// what it gives.
    pub(super) fn call(
        &mut self,
        id: AstId,
        function: Option<Operand>,
        arguments: Vec<ValueId>,
        span: Span,
    ) -> Lowered<ValueId> {
        let call = self.drawn(id);
        let Some(name) = self.at.unit.imported.get(&call.function).copied() else {
            let function = function.expect("a call of no function from outside calls a value");
            return self.call_value(&call, function, arguments, span);
        };
        let effect = self.externs.effect(name);
        let instance = self.function_ty(call.callee, effect);
        let TyKind::Fn { params, ret, .. } = self.kind(instance).clone() else {
            panic!("a call's callee is a function");
        };
        // The lifetimes of its positions are its own signature's, read at
        // the types this call has it at.
        let lifetimes = self.lifetimes(call.function, &params, ret);
        let callee_ty = self.with_lifetimes(instance, lifetimes);
        let params = params.to_vec();
        let mut args = Vec::with_capacity(arguments.len());
        for (argument, param) in arguments.into_iter().zip(params) {
            args.push(self.into(argument, param, span)?);
        }
        let callee = Callee::Extern {
            id: name,
            required: Vec::new(),
            member: PairMember::Uniform,
        };
        let op = Op::FunctionCall {
            callee,
            callee_ty,
            args,
        };
        self.emit(op, ret, span)
    }

    /// A call of the function value `function`, at the function type the
    /// call has it at, one of the closure's signatures (functions §3): a
    /// closure called many times that a place holds is lent to the call, so
    /// the place keeps it; any other is given by value, at that signature.
    fn call_value(
        &mut self,
        call: &crate::Call,
        function: Operand,
        arguments: Vec<ValueId>,
        span: Span,
    ) -> Lowered<ValueId> {
        // What the call takes and gives is the solved types'; what the
        // closure holds is the value's own, which the types do not say.
        let wanted = self.ty(call.callee);
        let held = match &function {
            Operand::Place(place) => place.ty,
            Operand::Value(value) => self.value_ty(*value),
        };
        let callee_ty = self.signature_of(held, wanted);
        let TyKind::Fn { calls, holds, .. } = self.kind(callee_ty).clone() else {
            panic!("a call's callee is a function");
        };
        let function = match (&function, calls) {
            (Operand::Place(_), Calls::Many) => {
                let mutability = match holds {
                    Holds::Mut => Mutability::Mut,
                    Holds::Shared | Holds::Nothing => Mutability::Shared,
                };
                self.lend(function, mutability, span)?
            }
            _ => {
                let value = self.read(function, span)?;
                self.into(value, callee_ty, span)?
            }
        };
        let TyKind::Fn { params, ret, .. } = self.kind(callee_ty).clone() else {
            panic!("a call's callee is a function");
        };
        let mut args = Vec::with_capacity(arguments.len());
        for (argument, param) in arguments.into_iter().zip(params.iter()) {
            args.push(self.into(argument, *param, span)?);
        }
        let op = Op::FunctionCall {
            callee: Callee::Indirect(function),
            callee_ty,
            args,
        };
        self.emit(op, ret, span)
    }

    /// The signature of a function value of `held` that `wanted` is: the
    /// function type it is, or the one of its signatures, that takes and
    /// gives what `wanted` does.
    fn signature_of(
        &self,
        held: acvus_mir::ty::Ty,
        wanted: acvus_mir::ty::Ty,
    ) -> acvus_mir::ty::Ty {
        let same = |signature: &acvus_mir::ty::Ty| match (self.kind(*signature), self.kind(wanted))
        {
            (
                TyKind::Fn {
                    params,
                    ret,
                    effect,
                    ..
                },
                TyKind::Fn {
                    params: taken,
                    ret: given,
                    effect: done,
                    ..
                },
            ) => params == taken && ret == given && effect == done,
            _ => false,
        };
        let signatures = match self.kind(held) {
            TyKind::Closures(signatures) => signatures.to_vec(),
            _ => vec![held],
        };
        signatures.into_iter().find(same).unwrap_or(wanted)
    }

    /// An arithmetic operator `id` on `operands`, as they are.
    pub(super) fn arithmetic(
        &mut self,
        id: AstId,
        operands: &[&Expr],
        span: Span,
    ) -> Lowered<ValueId> {
        let mut arguments = Vec::with_capacity(operands.len());
        for operand in operands {
            arguments.push(self.expr(operand)?);
        }
        self.call(id, None, arguments, span)
    }

    /// A comparison `id`: `core::eq` or `core::cmp` on a shared reference to
    /// each of `left` and `right`, and what `op` reads of its answer.
    pub(super) fn comparison(
        &mut self,
        id: AstId,
        op: BinOp,
        left: &Expr,
        right: &Expr,
        span: Span,
    ) -> Lowered<ValueId> {
        let mut arguments = Vec::with_capacity(2);
        for operand in [left, right] {
            let operand = self.operand(operand)?;
            arguments.push(self.lend(operand, Mutability::Shared, span)?);
        }
        let answer = self.call(id, None, arguments, span)?;
        let truth = self.intern(TyKind::Bool);
        let ordering = match op {
            BinOp::Eq => return Ok(answer),
            BinOp::Neq => {
                let op = Op::UnaryOp {
                    op: UnaryOp::Not,
                    operand: answer,
                };
                return Ok(self.made(op, truth, span));
            }
            BinOp::Lt => acvus_mir::ir::BinOp::Lt,
            BinOp::Gt => acvus_mir::ir::BinOp::Gt,
            BinOp::Lte => acvus_mir::ir::BinOp::Lte,
            BinOp::Gte => acvus_mir::ir::BinOp::Gte,
            other => panic!("{other:?} is no comparison"),
        };
        // `core::cmp` answers `-1`, `0` or `1`: the ordering is that answer
        // against `0`.
        let answer_ty = self.value_ty(answer);
        let zero = self.constant(Literal::Int(0), answer_ty, span);
        let op = Op::BinOp {
            op: ordering,
            left: answer,
            right: zero,
        };
        Ok(self.made(op, truth, span))
    }
}

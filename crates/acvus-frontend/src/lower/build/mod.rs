//! Building one body of the module: each statement and each expression of
//! it as the IR has it, read at one instance ([`At`]).
//!
//! It is laid out as rustc's MIR builder is, by what an expression is
//! lowered as: a place (`place`), a value (`expr`), what a call or an
//! operator makes (`call`), a value that enters a position (`into`), and a
//! region of control (`control`). What it decides is the shape of the IR:
//! blocks, values, storage, calls. Every type it reads, the view answers.
//!
//! A form yields [`Lowered`]: its value where a run gets past it, the block
//! it ends in open, and [`Unreached`] where none does, the block it ends in
//! terminated and none open.

mod call;
mod closure;
mod control;
mod expr;
mod into;
mod place;
mod stmt;

use std::collections::HashMap;

use acvus_ast::{AstId, Literal, Span};
use acvus_mir::ir::ValueId;
use acvus_mir::ir::cfg::{BlockId, Builder, Op, Terminator};
use acvus_mir::ty::{Concrete, Ty, TyKind, inhabited};
use acvus_typeck::Variable;
use acvus_utils::Astr;

use super::Externs;
use super::at::At;
use super::collect::Here;
use place::Home;

pub(super) use stmt::body;

/// No run gets past the form that yields this: the block lowering appended
/// to is terminated, and no block is open.
#[derive(Debug, Clone, Copy)]
pub(super) struct Unreached;

/// A form's value where a run gets past it, the block it ends in open;
/// `Unreached` where none does.
pub(super) type Lowered<T> = Result<T, Unreached>;

/// What lowering one body holds.
pub(super) struct Lcx<'a, 'm> {
    pub at: At<'a>,
    pub externs: &'a dyn Externs,
    builder: Builder<'m>,
    /// Where each binding lives, by its binder's id.
    pub homes: HashMap<AstId, Home>,
    /// Where each input of the unit lives, by its name.
    pub inputs: HashMap<Astr, Home>,
    /// What the body returns.
    pub ret: Ty,
    /// The body, as it is written.
    pub here: Here<'a>,
}

impl<'a, 'm> Lcx<'a, 'm> {
    pub fn new(
        at: At<'a>,
        externs: &'a dyn Externs,
        builder: Builder<'m>,
        ret: Ty,
        here: Here<'a>,
    ) -> Self {
        Lcx {
            at,
            externs,
            builder,
            homes: HashMap::new(),
            inputs: HashMap::new(),
            ret,
            here,
        }
    }

    pub fn seal(self) -> acvus_mir::ir::cfg::BodyId {
        self.builder
            .seal()
            .unwrap_or_else(|open| panic!("a lowered body is sealed whole: {open:?}"))
    }

    // -- Types -------------------------------------------------------------------

    /// The MIR type of `variable` at this body's instance.
    pub fn ty(&mut self, variable: Variable) -> Ty {
        let at = &self.at;
        at.ty(variable, &mut self.builder)
    }

    /// The MIR type of the expression `id`.
    pub fn ty_at(&mut self, id: AstId) -> Ty {
        let variable = self.variable(id);
        self.ty(variable)
    }

    /// The variable the expression `id` is drawn as.
    pub fn variable(&self, id: AstId) -> Variable {
        *self
            .at
            .unit
            .exprs
            .get(&id)
            .unwrap_or_else(|| panic!("every expression of a unit is drawn, and not {id:?}"))
    }

    pub fn intern(&mut self, kind: TyKind<Concrete>) -> Ty {
        self.builder.intern(kind)
    }

    pub fn kind(&self, ty: Ty) -> &TyKind<Concrete> {
        self.builder.types().kind(ty)
    }

    pub fn value_ty(&self, value: ValueId) -> Ty {
        self.builder.ty_of(value)
    }

    pub fn function_ty(&mut self, variable: Variable, effect: acvus_mir::ty::Effect) -> Ty {
        let at = &self.at;
        at.function_ty(variable, effect, &mut self.builder)
    }

    /// The lifetimes of the function `function`, whose MIR type here takes
    /// `params` and gives `ret`.
    pub fn lifetimes(
        &mut self,
        function: Variable,
        params: &[Ty],
        ret: Ty,
    ) -> acvus_mir::ty::Lifetimes {
        let at = &self.at;
        at.lifetimes(function, params, ret, &self.builder)
    }

    /// The function type `function` with `lifetimes`.
    pub fn with_lifetimes(&mut self, function: Ty, lifetimes: acvus_mir::ty::Lifetimes) -> Ty {
        let TyKind::Fn {
            params,
            ret,
            effect,
            calls,
            holds,
            ..
        } = self.kind(function).clone()
        else {
            panic!("only a function type has lifetimes");
        };
        self.intern(TyKind::Fn {
            params,
            ret,
            effect,
            lifetimes,
            calls,
            holds,
        })
    }

    // -- Instructions -------------------------------------------------------------

    /// An instruction whose result is a part or a target of an operand, or
    /// a callee's result: its type may be one no value has, and where it is,
    /// no run gets past it.
    pub fn emit(&mut self, op: Op, ty: Ty, span: Span) -> Lowered<ValueId> {
        let value = self.builder.add(op, ty, span);
        self.judged(value, span)
    }

    /// An instruction whose result is made from its operands, values that
    /// exist: some value has its type.
    pub fn made(&mut self, op: Op, ty: Ty, span: Span) -> ValueId {
        assert!(
            inhabited(self.builder.types(), ty),
            "{op:?} is made of values, so some value has its type"
        );
        self.builder.add(op, ty, span)
    }

    /// An instruction that yields nothing.
    pub fn emit_unit(&mut self, op: Op, span: Span) {
        self.builder.add_unit(op, span);
    }

    pub fn constant(&mut self, value: Literal, ty: Ty, span: Span) -> ValueId {
        self.made(Op::Const { value }, ty, span)
    }

    pub fn unit(&mut self, span: Span) -> ValueId {
        let ty = self.intern(TyKind::Unit);
        self.constant(Literal::Unit, ty, span)
    }

    /// A storage slot of the body holding a `ty`.
    pub fn slot(&mut self, ty: Ty, span: Span) -> ValueId {
        self.builder.slot(ty, span)
    }

    /// A parameter of the body.
    pub fn param(&mut self, name: Astr, ty: Ty, span: Span) -> ValueId {
        self.builder.param(name, ty, span)
    }

    /// `value` where some value has its type; where none does, no run gets
    /// past the point that gives it, and the block ends there.
    fn judged(&mut self, value: ValueId, span: Span) -> Lowered<ValueId> {
        match inhabited(self.builder.types(), self.value_ty(value)) {
            true => Ok(value),
            false => Err(self.end_block(Terminator::Diverge, span)),
        }
    }

    // -- Blocks --------------------------------------------------------------------

    pub fn new_block(&mut self, params: &[Ty]) -> BlockId {
        self.builder.new_block(params)
    }

    /// Goes on in `block`, its parameters what each edge into it gives.
    pub fn enter_block(&mut self, block: BlockId, span: Span) -> Lowered<Vec<ValueId>> {
        self.builder.switch_to(block);
        let params = self.builder.block_params(block).to_vec();
        for param in &params {
            self.judged(*param, span)?;
        }
        Ok(params)
    }

    /// Ends the current block with a terminator into a region's blocks.
    pub fn terminate(&mut self, terminator: Terminator, span: Span) {
        self.builder.terminate(terminator, span);
    }

    /// Ends the current block with a terminator no run passes on from.
    pub fn end_block(&mut self, terminator: Terminator, span: Span) -> Unreached {
        self.builder.terminate(terminator, span);
        Unreached
    }

    pub fn jump(&mut self, to: BlockId, args: Vec<ValueId>, span: Span) {
        self.builder.terminate(Terminator::Jump { to, args }, span);
    }

    /// The body's return of `value`, which enters what the body returns.
    pub fn return_value(&mut self, value: ValueId, span: Span) -> Unreached {
        let ret = self.ret;
        match self.into(value, ret, span) {
            Ok(value) => self.end_block(
                Terminator::Return {
                    value,
                    order: None,
                    span,
                },
                span,
            ),
            Err(unreached) => unreached,
        }
    }
}

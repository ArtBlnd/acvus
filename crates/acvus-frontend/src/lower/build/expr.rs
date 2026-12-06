//! An expression as a value (rustc's `as_operand` and `as_rvalue`).

use acvus_ast::{Args, BinOp, Expr, Literal, Span, TupleElem, UnaryOp};
use acvus_mir::ir::cfg::Op;
use acvus_mir::ir::{UnaryOp as IrUnaryOp, ValueId};
use acvus_mir::ty::{Mutability, TyKind};

use super::{Lcx, Lowered};

impl Lcx<'_, '_> {
    /// The value of `expr`.
    pub(super) fn expr(&mut self, expr: &Expr) -> Lowered<ValueId> {
        acvus_utils::grow(|| self.expr_level(expr))
    }

    fn expr_level(&mut self, expr: &Expr) -> Lowered<ValueId> {
        match expr {
            Expr::Literal { id, value, span } => {
                let ty = self.ty_at(*id);
                Ok(self.literal(value, ty, *span))
            }
            Expr::Ident { span, .. } => {
                let Some(place) = self.place_of(expr) else {
                    panic!("a function from outside as a value is not lowered yet");
                };
                self.read(super::place::Operand::Place(place), *span)
            }
            Expr::Paren { inner, .. } => self.expr(inner),
            Expr::Borrow {
                mutable,
                place,
                span,
                ..
            } => {
                let operand = self.operand(place)?;
                let mutability = if *mutable {
                    Mutability::Mut
                } else {
                    Mutability::Shared
                };
                self.lend(operand, mutability, *span)
            }
            Expr::Tuple { elements, span, .. } => self.tuple(elements, *span),
            Expr::FuncCall {
                id,
                func,
                args,
                span,
            } => {
                let Args::Positional(args) = args else {
                    panic!("a call by named arguments is not lowered yet");
                };
                let function = self.callee(*id, func)?;
                let mut arguments = Vec::with_capacity(args.len());
                for arg in args {
                    arguments.push(self.expr(arg)?);
                }
                self.call(*id, function, arguments, *span)
            }
            Expr::Pipe {
                id,
                left,
                right,
                span,
            } => {
                let argument = self.expr(left)?;
                let function = self.callee(*id, right)?;
                self.call(*id, function, vec![argument], *span)
            }
            Expr::Lambda { id, span, .. } => self.lambda(*id, *span),
            Expr::BinaryOp {
                id,
                left,
                op,
                right,
                span,
            } => match op {
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                    self.arithmetic(*id, &[left, right], *span)
                }
                BinOp::Eq | BinOp::Neq | BinOp::Lt | BinOp::Gt | BinOp::Lte | BinOp::Gte => {
                    self.comparison(*id, *op, left, right, *span)
                }
                BinOp::And => self.short_circuit(true, left, right, *span),
                BinOp::Or => self.short_circuit(false, left, right, *span),
                BinOp::Xor | BinOp::BitAnd | BinOp::Shl | BinOp::Shr => {
                    panic!("a bitwise operator is not lowered yet")
                }
            },
            Expr::UnaryOp {
                id,
                op,
                operand,
                span,
            } => match op {
                UnaryOp::Neg => self.arithmetic(*id, &[operand], *span),
                UnaryOp::Not => {
                    let value = self.expr(operand)?;
                    let truth = self.intern(TyKind::Bool);
                    let op = Op::UnaryOp {
                        op: IrUnaryOp::Not,
                        operand: value,
                    };
                    Ok(self.made(op, truth, *span))
                }
                UnaryOp::Deref => panic!("a `*` is not lowered yet"),
            },
            Expr::Block {
                stmts, tail, span, ..
            } => self.block(stmts, Some(tail), *span),
            Expr::If {
                id,
                cond,
                then_body,
                then_tail,
                else_branch,
                span,
            } => self.branch(
                *id,
                cond,
                (then_body, then_tail.as_deref()),
                else_branch.as_deref(),
                *span,
            ),
            Expr::Return { value, span, .. } => {
                let value = self.expr(value)?;
                Err(self.return_value(value, *span))
            }
            other => panic!("{:?} is not lowered yet", other.span()),
        }
    }

    /// The constant `literal`, of `ty`.
    fn literal(&mut self, literal: &Literal, ty: acvus_mir::ty::Ty, span: Span) -> ValueId {
        match literal {
            Literal::String(text) => self.made(Op::ConstStr { text: text.clone() }, ty, span),
            Literal::Bytes(_) | Literal::List(_) => {
                panic!("a byte string and a list literal are not lowered yet")
            }
            Literal::Int(_)
            | Literal::IntOf(_)
            | Literal::Float(_)
            | Literal::Char(_)
            | Literal::Bool(_)
            | Literal::Unit => self.constant(literal.clone(), ty, span),
        }
    }

    /// `(a, b)`, and `()` with no element.
    fn tuple(&mut self, elements: &[TupleElem], span: Span) -> Lowered<ValueId> {
        if elements.is_empty() {
            return Ok(self.unit(span));
        }
        let mut values = Vec::with_capacity(elements.len());
        for element in elements {
            let TupleElem::Expr(expr) = element else {
                panic!("`_` standing as a value is refused, and never lowered");
            };
            values.push(self.expr(expr)?);
        }
        let parts: Vec<_> = values.iter().map(|value| self.value_ty(*value)).collect();
        let ty = self.intern(TyKind::Tuple(parts.into()));
        Ok(self.made(Op::MakeTuple { elements: values }, ty, span))
    }
}

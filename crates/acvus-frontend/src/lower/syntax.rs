//! Walking a body's syntax: each expression and each binder in it, in the
//! order written.

use acvus_ast::{Binder, ElseBranch, Expr, ForHead, Place, PlaceBase, Stmt, TupleElem};

/// What a walk is told of what it meets.
pub(super) trait Visit<'s> {
    /// An expression. Where it is a lambda, the walk goes into its body only
    /// where this answers so.
    fn expr(&mut self, expr: &'s Expr) -> Into;

    /// A binder: of a `let`, or a lambda's parameter.
    fn binder(&mut self, _: &'s Binder) {}
}

/// Whether a walk goes into the body of a lambda it meets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Into {
    Lambda,
    Not,
}

/// Walks `stmts` and then `tail`.
pub(super) fn block<'s, V>(visit: &mut V, stmts: &'s [Stmt], tail: Option<&'s Expr>)
where
    V: Visit<'s>,
{
    for stmt in stmts {
        acvus_utils::grow(|| stmt_level(visit, stmt));
    }
    if let Some(tail) = tail {
        expr(visit, tail);
    }
}

fn stmt_level<'s, V>(visit: &mut V, stmt: &'s Stmt)
where
    V: Visit<'s>,
{
    match stmt {
        Stmt::Store {
            place, expr: value, ..
        } => {
            place_level(visit, place);
            expr(visit, value);
        }
        Stmt::DerefStore {
            target,
            expr: value,
            ..
        } => {
            expr(visit, target);
            expr(visit, value);
        }
        Stmt::Expr(value) | Stmt::Assign { expr: value, .. } | Stmt::Append { expr: value, .. } => {
            expr(visit, value);
        }
        Stmt::LetBind {
            binder,
            expr: value,
            ..
        } => {
            expr(visit, value);
            visit.binder(binder);
        }
        Stmt::LetUninit { binder, .. } => visit.binder(binder),
        Stmt::While { cond, body, .. } => {
            expr(visit, cond);
            block(visit, body, None);
        }
        Stmt::WhileLet { source, body, .. } => {
            expr(visit, source);
            block(visit, body, None);
        }
        Stmt::For {
            head, body, binder, ..
        } => {
            match head {
                ForHead::Value(value) => expr(visit, value),
                ForHead::Range { lo, hi } => {
                    expr(visit, lo);
                    expr(visit, hi);
                }
            }
            visit.binder(binder);
            block(visit, body, None);
        }
        Stmt::Anyorder { body, .. } => block(visit, body, None),
        Stmt::FnDecl(_) | Stmt::Break { .. } | Stmt::Continue { .. } | Stmt::Text { .. } => {}
        Stmt::Error(never) => match *never {},
    }
}

fn place_level<'s, V>(visit: &mut V, place: &'s Place)
where
    V: Visit<'s>,
{
    match place {
        Place::Field { object, .. } => place_level(visit, object),
        Place::Base(PlaceBase::Root { .. }) => {}
        Place::Base(PlaceBase::Element {
            container, index, ..
        }) => {
            expr(visit, container.expr());
            expr(visit, index);
        }
    }
}

/// Walks `value`.
pub(super) fn expr<'s, V>(visit: &mut V, value: &'s Expr)
where
    V: Visit<'s>,
{
    acvus_utils::grow(|| expr_level(visit, value));
}

fn expr_level<'s, V>(visit: &mut V, value: &'s Expr)
where
    V: Visit<'s>,
{
    let into = visit.expr(value);
    match value {
        Expr::Ident { .. } | Expr::Literal { .. } | Expr::ContextRef { .. } => {}
        Expr::BinaryOp { left, right, .. } | Expr::Pipe { left, right, .. } => {
            expr(visit, left);
            expr(visit, right);
        }
        Expr::Lambda { params, body, .. } => {
            if into == Into::Lambda {
                for param in params {
                    visit.binder(param);
                }
                expr(visit, body);
            }
        }
        Expr::UnaryOp { operand: inner, .. }
        | Expr::FieldAccess { object: inner, .. }
        | Expr::Paren { inner, .. }
        | Expr::Borrow { place: inner, .. }
        | Expr::Cast { expr: inner, .. }
        | Expr::Try { inner, .. }
        | Expr::Return { value: inner, .. } => expr(visit, inner),
        Expr::Index { object, index, .. } => {
            expr(visit, object);
            expr(visit, index);
        }
        Expr::FuncCall { func, args, .. } => {
            expr(visit, func);
            for arg in args.exprs() {
                expr(visit, arg);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            expr(visit, receiver);
            for arg in args {
                expr(visit, arg);
            }
        }
        Expr::List { head, tail, .. } => {
            for element in head.iter().chain(tail) {
                expr(visit, element);
            }
        }
        Expr::Group { elements, .. } => {
            for element in elements {
                expr(visit, element);
            }
        }
        Expr::Object { fields, .. } | Expr::Struct { fields, .. } => {
            for field in fields {
                expr(visit, &field.value);
            }
        }
        Expr::Tuple { elements, .. } => {
            for element in elements {
                if let TupleElem::Expr(element) = element {
                    expr(visit, element);
                }
            }
        }
        Expr::Variant { payload, .. } => {
            if let Some(payload) = payload {
                expr(visit, payload);
            }
        }
        Expr::Block { stmts, tail, .. } => block(visit, stmts, Some(tail)),
        Expr::If {
            cond,
            then_body,
            then_tail,
            else_branch,
            ..
        } => {
            expr(visit, cond);
            block(visit, then_body, then_tail.as_deref());
            else_branch_level(visit, else_branch.as_deref());
        }
        Expr::IfLet {
            source,
            then_body,
            then_tail,
            else_branch,
            ..
        } => {
            expr(visit, source);
            block(visit, then_body, then_tail.as_deref());
            else_branch_level(visit, else_branch.as_deref());
        }
        Expr::Match {
            scrutinee, arms, ..
        } => {
            expr(visit, scrutinee);
            for arm in arms {
                block(visit, &arm.body, arm.tail.as_deref());
            }
        }
        Expr::Error(never) => match *never {},
    }
}

fn else_branch_level<'s, V>(visit: &mut V, branch: Option<&'s ElseBranch>)
where
    V: Visit<'s>,
{
    match branch {
        None => {}
        Some(ElseBranch::ElseIf(value)) => expr(visit, value),
        Some(ElseBranch::Else { body, tail, .. }) => block(visit, body, tail.as_deref()),
    }
}

//! Pure recursive syntax-tree queries: called function names (`P7-2`), free
//! variables (`P2`, `P4`), `&x` place references (`§1.2`, `G3`), divergence
//! (`B3-2`), and pattern bindings.

use std::collections::BTreeSet;

use crate::case::ast::{Block, Expr, ExprKind, Pat, PatKind, Stmt, StmtKind};
use crate::primitive::Name;

pub(super) fn block_diverges(blk: &Block) -> bool {
    stmts_or_tail_diverge(&blk.stmts, blk.tail.as_deref())
}

pub(super) fn stmts_or_tail_diverge(stmts: &[Stmt], tail: Option<&Expr>) -> bool {
    let stmt_diverges = stmts.iter().any(|s| match &s.kind {
        StmtKind::Expr(e) => expr_diverges(e),
        StmtKind::Let { init: Some(e), .. } => expr_diverges(e),
        StmtKind::Let { init: None, .. } => false,
    });
    stmt_diverges || tail.is_some_and(expr_diverges)
}

pub(super) fn expr_diverges(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Paren(inner) => expr_diverges(inner),
        ExprKind::Return(_) | ExprKind::Loop(_) => true,
        ExprKind::Block(b) => block_diverges(b),
        ExprKind::If {
            then_block,
            else_expr: Some(el),
            ..
        } => block_diverges(then_block) && expr_diverges(el),
        ExprKind::Match { arms, .. } => {
            !arms.is_empty() && arms.iter().all(|(_, ae)| expr_diverges(ae))
        }
        _ => false,
    }
}

/// Collects unshadowed variable names appearing directly as `&x` or `&mut x`
/// within `(stmts, tail)` so `let` bindings at child positions start as `TypeVertex` (`§1.2`, `G3`).
pub(super) fn collect_ref_target_vars(
    stmts: &[Stmt],
    tail: Option<&Expr>,
    shadowed: &BTreeSet<Name>,
    out: &mut BTreeSet<Name>,
) {
    for s in stmts {
        match &s.kind {
            StmtKind::Let { init: Some(e), .. } | StmtKind::Expr(e) => {
                collect_ref_target_vars_in_expr(e, shadowed, out);
            }
            StmtKind::Let { init: None, .. } => {}
        }
    }
    if let Some(t) = tail {
        collect_ref_target_vars_in_expr(t, shadowed, out);
    }
}

fn collect_ref_target_vars_in_expr(
    expr: &Expr,
    shadowed: &BTreeSet<Name>,
    out: &mut BTreeSet<Name>,
) {
    match &expr.kind {
        ExprKind::Ref(_, inner) => {
            let mut peeled: &Expr = inner;
            while let ExprKind::Paren(p) = &peeled.kind {
                peeled = p;
            }
            if let ExprKind::Var(name) = &peeled.kind
                && !shadowed.contains(name)
            {
                out.insert(name.clone());
            }
            collect_ref_target_vars_in_expr(inner, shadowed, out);
        }
        ExprKind::Lit(_) | ExprKind::Var(_) | ExprKind::Context(_) | ExprKind::None => {}
        ExprKind::Tuple(es) | ExprKind::ArrayList(es) => {
            for e in es {
                collect_ref_target_vars_in_expr(e, shadowed, out);
            }
        }
        ExprKind::Paren(e)
        | ExprKind::ArrayRepeat(e, _)
        | ExprKind::Some(e)
        | ExprKind::Ok(e)
        | ExprKind::Err(e)
        | ExprKind::ErrorVariant(_, e)
        | ExprKind::AnonError(e)
        | ExprKind::Deref(e)
        | ExprKind::Field(e, _)
        | ExprKind::TupleIndex(e, _)
        | ExprKind::AsUnderscore(e)
        | ExprKind::Try(e) => collect_ref_target_vars_in_expr(e, shadowed, out),
        ExprKind::Object(fs) | ExprKind::StructLit { fields: fs, .. } => {
            for (_, e) in fs {
                collect_ref_target_vars_in_expr(e, shadowed, out);
            }
        }
        ExprKind::EnumVariant { payload, .. } | ExprKind::Return(payload) => {
            if let Some(e) = payload {
                collect_ref_target_vars_in_expr(e, shadowed, out);
            }
        }
        ExprKind::Assign { place, value } => {
            collect_ref_target_vars_in_expr(place, shadowed, out);
            collect_ref_target_vars_in_expr(value, shadowed, out);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_ref_target_vars_in_expr(lhs, shadowed, out);
            collect_ref_target_vars_in_expr(rhs, shadowed, out);
        }
        ExprKind::Call { callee, args } => {
            collect_ref_target_vars_in_expr(callee, shadowed, out);
            for a in args {
                collect_ref_target_vars_in_expr(a, shadowed, out);
            }
        }
        ExprKind::AssocCall { args, .. } => {
            for a in args {
                collect_ref_target_vars_in_expr(a, shadowed, out);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_ref_target_vars_in_expr(receiver, shadowed, out);
            for a in args {
                collect_ref_target_vars_in_expr(a, shadowed, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Loop(b) => collect_ref_target_vars_in_block(b, shadowed, out),
        ExprKind::While { cond, body } => {
            collect_ref_target_vars_in_expr(cond, shadowed, out);
            collect_ref_target_vars_in_block(body, shadowed, out);
        }
        ExprKind::If {
            cond,
            then_block,
            else_expr,
        } => {
            collect_ref_target_vars_in_expr(cond, shadowed, out);
            collect_ref_target_vars_in_block(then_block, shadowed, out);
            if let Some(el) = else_expr {
                collect_ref_target_vars_in_expr(el, shadowed, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_ref_target_vars_in_expr(scrutinee, shadowed, out);
            for (p, ae) in arms {
                let mut inner_shadowed = shadowed.clone();
                collect_pat_binds(p, &mut inner_shadowed);
                collect_ref_target_vars_in_expr(ae, &inner_shadowed, out);
            }
        }
        ExprKind::Lambda { params, body } => {
            let mut inner_shadowed = shadowed.clone();
            for (pn, _) in params {
                inner_shadowed.insert(pn.clone());
            }
            collect_ref_target_vars_in_expr(body, &inner_shadowed, out);
        }
    }
}

fn collect_ref_target_vars_in_block(
    blk: &Block,
    shadowed: &BTreeSet<Name>,
    out: &mut BTreeSet<Name>,
) {
    let mut inner_shadowed = shadowed.clone();
    for s in &blk.stmts {
        if let StmtKind::Let { pat, .. } = &s.kind {
            collect_pat_binds(pat, &mut inner_shadowed);
        }
    }
    collect_ref_target_vars(&blk.stmts, blk.tail.as_deref(), &inner_shadowed, out);
}

pub(super) fn collect_called_names_in_block(
    blk: &Block,
    bound: &BTreeSet<Name>,
    out: &mut BTreeSet<Name>,
) {
    let mut local_bound = bound.clone();
    for s in &blk.stmts {
        match &s.kind {
            StmtKind::Let { pat, init, .. } => {
                if let Some(e) = init {
                    collect_called_names_in_expr(e, &local_bound, out);
                }
                collect_pat_binds(pat, &mut local_bound);
            }
            StmtKind::Expr(e) => {
                collect_called_names_in_expr(e, &local_bound, out);
            }
        }
    }
    if let Some(ref t) = blk.tail {
        collect_called_names_in_expr(t, &local_bound, out);
    }
}

fn collect_called_names_in_expr(expr: &Expr, bound: &BTreeSet<Name>, out: &mut BTreeSet<Name>) {
    match &expr.kind {
        ExprKind::Var(n) => {
            if !bound.contains(n) {
                out.insert(n.clone());
            }
        }
        ExprKind::Binary { op, lhs, rhs } => {
            out.insert(Name::new(op.candidate_name()));
            collect_called_names_in_expr(lhs, bound, out);
            collect_called_names_in_expr(rhs, bound, out);
        }
        ExprKind::Call { callee, args } => {
            collect_called_names_in_expr(callee, bound, out);
            for a in args {
                collect_called_names_in_expr(a, bound, out);
            }
        }
        ExprKind::AssocCall { func, args, .. } => {
            out.insert(func.clone());
            for a in args {
                collect_called_names_in_expr(a, bound, out);
            }
        }
        ExprKind::MethodCall {
            receiver,
            method,
            args,
        } => {
            out.insert(method.clone());
            collect_called_names_in_expr(receiver, bound, out);
            for a in args {
                collect_called_names_in_expr(a, bound, out);
            }
        }
        ExprKind::Tuple(es) | ExprKind::ArrayList(es) => {
            for e in es {
                collect_called_names_in_expr(e, bound, out);
            }
        }
        ExprKind::Paren(e)
        | ExprKind::ArrayRepeat(e, _)
        | ExprKind::Some(e)
        | ExprKind::Ok(e)
        | ExprKind::Err(e)
        | ExprKind::ErrorVariant(_, e)
        | ExprKind::AnonError(e)
        | ExprKind::Ref(_, e)
        | ExprKind::Deref(e)
        | ExprKind::Field(e, _)
        | ExprKind::TupleIndex(e, _)
        | ExprKind::AsUnderscore(e)
        | ExprKind::Try(e) => collect_called_names_in_expr(e, bound, out),
        ExprKind::Object(fs) | ExprKind::StructLit { fields: fs, .. } => {
            for (_, e) in fs {
                collect_called_names_in_expr(e, bound, out);
            }
        }
        ExprKind::EnumVariant { payload, .. } | ExprKind::Return(payload) => {
            if let Some(e) = payload {
                collect_called_names_in_expr(e, bound, out);
            }
        }
        ExprKind::Assign { place, value } => {
            collect_called_names_in_expr(place, bound, out);
            collect_called_names_in_expr(value, bound, out);
        }
        ExprKind::Block(b) | ExprKind::Loop(b) => collect_called_names_in_block(b, bound, out),
        ExprKind::While { cond, body } => {
            collect_called_names_in_expr(cond, bound, out);
            collect_called_names_in_block(body, bound, out);
        }
        ExprKind::If {
            cond,
            then_block,
            else_expr,
        } => {
            collect_called_names_in_expr(cond, bound, out);
            collect_called_names_in_block(then_block, bound, out);
            if let Some(el) = else_expr {
                collect_called_names_in_expr(el, bound, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_called_names_in_expr(scrutinee, bound, out);
            for (p, ae) in arms {
                let mut inner_bound = bound.clone();
                collect_pat_binds(p, &mut inner_bound);
                collect_called_names_in_expr(ae, &inner_bound, out);
            }
        }
        ExprKind::Lambda { params, body } => {
            let mut inner_bound = bound.clone();
            for (pn, _) in params {
                inner_bound.insert(pn.clone());
            }
            collect_called_names_in_expr(body, &inner_bound, out);
        }
        ExprKind::Lit(_) | ExprKind::Context(_) | ExprKind::None => {}
    }
}

pub(super) fn collect_free_vars_in_expr(
    expr: &Expr,
    bound: &BTreeSet<Name>,
    out: &mut BTreeSet<Name>,
) {
    match &expr.kind {
        ExprKind::Var(n) => {
            if !bound.contains(n) {
                out.insert(n.clone());
            }
        }
        ExprKind::Lit(_) | ExprKind::Context(_) | ExprKind::None => {}
        ExprKind::Tuple(es) | ExprKind::ArrayList(es) => {
            for e in es {
                collect_free_vars_in_expr(e, bound, out);
            }
        }
        ExprKind::Paren(e)
        | ExprKind::ArrayRepeat(e, _)
        | ExprKind::Some(e)
        | ExprKind::Ok(e)
        | ExprKind::Err(e)
        | ExprKind::ErrorVariant(_, e)
        | ExprKind::AnonError(e)
        | ExprKind::Ref(_, e)
        | ExprKind::Deref(e)
        | ExprKind::Field(e, _)
        | ExprKind::TupleIndex(e, _)
        | ExprKind::AsUnderscore(e)
        | ExprKind::Try(e) => collect_free_vars_in_expr(e, bound, out),
        ExprKind::Object(fs) | ExprKind::StructLit { fields: fs, .. } => {
            for (_, e) in fs {
                collect_free_vars_in_expr(e, bound, out);
            }
        }
        ExprKind::EnumVariant { payload, .. } | ExprKind::Return(payload) => {
            if let Some(e) = payload {
                collect_free_vars_in_expr(e, bound, out);
            }
        }
        ExprKind::Assign { place, value } => {
            collect_free_vars_in_expr(place, bound, out);
            collect_free_vars_in_expr(value, bound, out);
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            collect_free_vars_in_expr(lhs, bound, out);
            collect_free_vars_in_expr(rhs, bound, out);
        }
        ExprKind::Call { callee, args } => {
            collect_free_vars_in_expr(callee, bound, out);
            for a in args {
                collect_free_vars_in_expr(a, bound, out);
            }
        }
        ExprKind::AssocCall { args, .. } => {
            for a in args {
                collect_free_vars_in_expr(a, bound, out);
            }
        }
        ExprKind::MethodCall { receiver, args, .. } => {
            collect_free_vars_in_expr(receiver, bound, out);
            for a in args {
                collect_free_vars_in_expr(a, bound, out);
            }
        }
        ExprKind::Block(b) | ExprKind::Loop(b) => collect_free_vars_in_block(b, bound, out),
        ExprKind::While { cond, body } => {
            collect_free_vars_in_expr(cond, bound, out);
            collect_free_vars_in_block(body, bound, out);
        }
        ExprKind::If {
            cond,
            then_block,
            else_expr,
        } => {
            collect_free_vars_in_expr(cond, bound, out);
            collect_free_vars_in_block(then_block, bound, out);
            if let Some(el) = else_expr {
                collect_free_vars_in_expr(el, bound, out);
            }
        }
        ExprKind::Match { scrutinee, arms } => {
            collect_free_vars_in_expr(scrutinee, bound, out);
            for (p, ae) in arms {
                let mut inner_bound = bound.clone();
                collect_pat_binds(p, &mut inner_bound);
                collect_free_vars_in_expr(ae, &inner_bound, out);
            }
        }
        ExprKind::Lambda { params, body } => {
            let mut inner_bound = bound.clone();
            for (pn, _) in params {
                inner_bound.insert(pn.clone());
            }
            collect_free_vars_in_expr(body, &inner_bound, out);
        }
    }
}

fn collect_free_vars_in_block(blk: &Block, bound: &BTreeSet<Name>, out: &mut BTreeSet<Name>) {
    let mut local_bound = bound.clone();
    for s in &blk.stmts {
        match &s.kind {
            StmtKind::Let { pat, init, .. } => {
                if let Some(e) = init {
                    collect_free_vars_in_expr(e, &local_bound, out);
                }
                collect_pat_binds(pat, &mut local_bound);
            }
            StmtKind::Expr(e) => collect_free_vars_in_expr(e, &local_bound, out),
        }
    }
    if let Some(ref t) = blk.tail {
        collect_free_vars_in_expr(t, &local_bound, out);
    }
}

pub(super) fn collect_pat_binds(pat: &Pat, out: &mut BTreeSet<Name>) {
    match &pat.kind {
        PatKind::Bind(n) => {
            out.insert(n.clone());
        }
        PatKind::Tuple(ps) => {
            for p in ps {
                collect_pat_binds(p, out);
            }
        }
        PatKind::Some(p) | PatKind::Ok(p) | PatKind::Err(p) | PatKind::ErrorVariant(_, p) => {
            collect_pat_binds(p, out);
        }
        PatKind::EnumVariant(_, _, Some(p)) => collect_pat_binds(p, out),
        PatKind::Wildcard | PatKind::Unit | PatKind::None | PatKind::EnumVariant(_, _, None) => {}
    }
}

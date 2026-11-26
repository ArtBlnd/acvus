//! Shared lowering context, lexical block scoping, `@context` materialization,
//! and statement dispatch.

use std::collections::{BTreeMap, BTreeSet};

use crate::case::ast::{Block, Span, Stmt, StmtKind};
use crate::case::lower::OriginTable;
use crate::case::lower::visit::{block_diverges, collect_pat_binds, collect_ref_target_vars};
use crate::primitive::domain::VertexKind;
use crate::primitive::ty::{Head, Type};
use crate::primitive::{Name, OriginId, ScopeId};
use crate::theory::core::VertexId;
use crate::theory::solve::Solver;

/// Lowering state for a single function body, lambda body, or script body.
pub(super) struct DirectLowerCtx<'s, 'a> {
    pub solver: &'s mut Solver<'a>,
    pub origins: &'s mut OriginTable,
    pub labeled_vertices: &'s mut BTreeMap<String, VertexId>,
    pub current_scope: ScopeId,
    pub return_target: VertexId,
    pub enclosing_struct: Option<Name>,
    pub in_lambda: bool,
    pub vars: BTreeMap<Name, (VertexId, Option<Type>)>,
    pub contexts_cache: BTreeMap<Name, VertexId>,
    pub rigid_subst: BTreeMap<Name, Type>,
}

impl<'s, 'a> DirectLowerCtx<'s, 'a> {
    pub fn new(
        solver: &'s mut Solver<'a>,
        origins: &'s mut OriginTable,
        labeled_vertices: &'s mut BTreeMap<String, VertexId>,
        current_scope: ScopeId,
        return_target: VertexId,
        enclosing_struct: Option<Name>,
    ) -> Self {
        Self {
            solver,
            origins,
            labeled_vertices,
            current_scope,
            return_target,
            enclosing_struct,
            in_lambda: false,
            vars: BTreeMap::new(),
            contexts_cache: BTreeMap::new(),
            rigid_subst: BTreeMap::new(),
        }
    }

    pub fn alloc_origin(&mut self, span: Span, label: Option<&str>) -> OriginId {
        self.origins.alloc(span, label)
    }

    pub fn record_label(&mut self, label: Option<&str>, v: VertexId) {
        if let Some(lbl) = label {
            self.labeled_vertices.insert(lbl.to_owned(), v);
        }
    }

    /// Materializes declared `@context` `name` once at the root scope (`B3-1`).
    pub fn ensure_context_vertex(&mut self, name: &Name, origin: OriginId) -> VertexId {
        if let Some(&existing) = self.contexts_cache.get(name) {
            return existing;
        }
        let root_scope = self.solver.graph.scopes.root();
        let v = if let Some((ctx_ty, decl_orig)) = self.solver.env.contexts.get(name).cloned() {
            let mut tp_map = BTreeMap::new();
            let empty_brands = BTreeSet::new();
            let mut unused_infers = Vec::new();
            self.solver.graph.instantiate_type(
                &ctx_ty,
                root_scope,
                decl_orig,
                &mut tp_map,
                &empty_brands,
                &mut unused_infers,
            )
        } else {
            self.solver
                .graph
                .new_vertex(root_scope, VertexKind::TypeVertex, origin)
        };
        self.contexts_cache.insert(name.clone(), v);
        v
    }

    /// Enters a block/branch/loop scope (`T6-1`: inside a lambda, keeps the lambda's scope).
    pub fn enter_block_scope(&mut self) -> (ScopeId, BTreeMap<Name, (VertexId, Option<Type>)>) {
        let saved_scope = self.current_scope;
        let saved_vars = self.vars.clone();
        if !self.in_lambda {
            self.current_scope = self.solver.graph.scopes.child(saved_scope);
        }
        (saved_scope, saved_vars)
    }

    pub fn leave_block_scope(
        &mut self,
        saved_scope: ScopeId,
        saved_vars: BTreeMap<Name, (VertexId, Option<Type>)>,
    ) {
        self.vars = saved_vars;
        self.current_scope = saved_scope;
    }

    /// Lowers a block as an expression (`ExprKind::Block`, `if` branch).
    pub fn lower_block_in_new_scope(&mut self, blk: &Block) -> VertexId {
        let (saved_scope, saved_vars) = self.enter_block_scope();
        let tail_opt = self.lower_block_stmts_and_tail(blk);
        let res = match tail_opt {
            Some(tv) => tv,
            None => {
                let orig = self.alloc_origin(blk.span, None);
                let v = self
                    .solver
                    .graph
                    .new_vertex(self.current_scope, VertexKind::TypeVertex, orig);
                let head = if block_diverges(blk) {
                    Head::Never
                } else {
                    Head::Unit
                };
                self.solver.graph.write_head(v, head, orig);
                v
            }
        };
        self.leave_block_scope(saved_scope, saved_vars);
        res
    }

    /// Lowers a `fn` or block-lambda body in the current scope (`B3-2`),
    /// returning `None` when the block has no tail and diverges.
    pub fn lower_body_last_expr(&mut self, blk: &Block) -> Option<VertexId> {
        let tail_opt = self.lower_block_stmts_and_tail(blk);
        match tail_opt {
            Some(tv) => Some(tv),
            None if block_diverges(blk) => None,
            None => {
                let orig = self.alloc_origin(blk.span, None);
                let v = self
                    .solver
                    .graph
                    .new_vertex(self.current_scope, VertexKind::TypeVertex, orig);
                self.solver.graph.write_head(v, Head::Unit, orig);
                Some(v)
            }
        }
    }

    fn lower_block_stmts_and_tail(&mut self, blk: &Block) -> Option<VertexId> {
        let mut dummy_top = BTreeMap::new();
        let has_shadowed_lets = block_has_duplicate_let_names(&blk.stmts);
        let mut ref_vars = BTreeSet::new();
        collect_ref_target_vars(&blk.stmts, blk.tail.as_deref(), &BTreeSet::new(), &mut ref_vars);

        if !has_shadowed_lets {
            let mut pat_targets = Vec::with_capacity(blk.stmts.len());
            for stmt in &blk.stmts {
                if let StmtKind::Let { pat, ty, .. } = &stmt.kind {
                    let sorig = self.alloc_origin(stmt.span, stmt.label.as_deref());
                    let tv = self.declare_let_pattern(
                        pat,
                        ty.as_ref(),
                        sorig,
                        stmt.label.as_deref(),
                        &ref_vars,
                        false,
                        &mut dummy_top,
                    );
                    pat_targets.push(Some((tv, sorig)));
                } else {
                    pat_targets.push(None);
                }
            }
            for (stmt, pat_info) in blk.stmts.iter().zip(pat_targets) {
                self.lower_predeclared_stmt(stmt, pat_info);
            }
        } else {
            for stmt in &blk.stmts {
                self.lower_stmt(stmt, &ref_vars, false, &mut dummy_top);
            }
        }
        blk.tail.as_ref().map(|t| self.lower_expr(t))
    }

    pub fn lower_predeclared_stmt(&mut self, stmt: &Stmt, pat_info: Option<(VertexId, OriginId)>) {
        match (&stmt.kind, pat_info) {
            (StmtKind::Let { init: Some(init_expr), .. }, Some((target_v, sorig))) => {
                let iv = self.lower_expr(init_expr);
                self.solver.emit_value_to_target(iv, target_v, sorig);
            }
            (StmtKind::Expr(expr), _) => {
                let mut expr_with_lbl = expr.clone();
                if expr_with_lbl.label.is_none() && stmt.label.is_some() {
                    expr_with_lbl.label = stmt.label.clone();
                }
                let _ = self.lower_expr(&expr_with_lbl);
            }
            _ => {}
        }
    }

    pub fn lower_stmt(
        &mut self,
        stmt: &Stmt,
        ref_vars: &BTreeSet<Name>,
        record_top: bool,
        top_bindings: &mut BTreeMap<Name, VertexId>,
    ) {
        let stmt_orig = self.alloc_origin(stmt.span, stmt.label.as_deref());
        match &stmt.kind {
            StmtKind::Let { pat, ty, init } => {
                let init_v = init.as_ref().map(|e| self.lower_expr(e));
                let target_v = self.declare_let_pattern(
                    pat,
                    ty.as_ref(),
                    stmt_orig,
                    stmt.label.as_deref(),
                    ref_vars,
                    record_top,
                    top_bindings,
                );
                if let Some(iv) = init_v {
                    self.solver.emit_value_to_target(iv, target_v, stmt_orig);
                }
            }
            StmtKind::Expr(expr) => {
                let mut expr_with_lbl = expr.clone();
                if expr_with_lbl.label.is_none() && stmt.label.is_some() {
                    expr_with_lbl.label = stmt.label.clone();
                }
                let _ = self.lower_expr(&expr_with_lbl);
            }
        }
    }
}

pub(super) fn block_has_duplicate_let_names(stmts: &[Stmt]) -> bool {
    let mut seen = BTreeSet::new();
    for s in stmts {
        if let StmtKind::Let { pat, .. } = &s.kind {
            let mut binds = BTreeSet::new();
            collect_pat_binds(pat, &mut binds);
            for b in binds {
                if !seen.insert(b) {
                    return true;
                }
            }
        }
    }
    false
}

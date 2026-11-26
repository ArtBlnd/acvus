//! Lowering `.case` declarations, `fn`/`impl` recursive binding groups (`P7`),
//! and script bodies into [`DeclEnv`], [`ClosureStore`], and [`ConstraintGraph`].

mod ctx;
mod expr;
mod fn_group;
mod lambda;
mod pat;
mod place;
mod visit;

use std::collections::{BTreeMap, BTreeSet};

use crate::case::ast::{CaseFile, Span, Stmt, StmtKind};
use crate::case::parse::parse_case;
use crate::primitive::domain::VertexKind;
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::{Head, Type};
use crate::primitive::{Name, OriginId};
use crate::store::id::Arena;
use crate::theory::core::{ConstraintGraph, TraceEvent, VertexDecision, VertexId};
use crate::theory::poly::decl::{DeclEnv, FnCandidate};
use crate::theory::poly::scheme::ClosureStore;
use crate::theory::solve::Solver;

use self::ctx::{DirectLowerCtx, block_has_duplicate_let_names};
use self::fn_group::{collect_declarations, solve_all_fn_groups};
use self::visit::{collect_ref_target_vars, stmts_or_tail_diverge};

/// Provenance metadata of an [`OriginId`].
#[derive(Clone, Debug)]
pub struct OriginInfo {
    pub span: Span,
    pub label: Option<String>,
}

/// Maps spans and user-written `'label`s to [`OriginId`]s.
#[derive(Clone, Default, Debug)]
pub struct OriginTable {
    pub arena: Arena<OriginId, OriginInfo>,
    pub by_label: BTreeMap<String, BTreeSet<OriginId>>,
}

impl OriginTable {
    pub fn alloc(&mut self, span: Span, label: Option<&str>) -> OriginId {
        let id = self.arena.push(OriginInfo {
            span,
            label: label.map(ToOwned::to_owned),
        });
        if let Some(lbl) = label {
            self.by_label.entry(lbl.to_owned()).or_default().insert(id);
        }
        id
    }
}

/// Complete outcome of solving a `.case` file.
#[derive(Clone, Debug)]
pub struct CaseOutcome {
    pub env: DeclEnv,
    pub origins: OriginTable,
    pub graph: ConstraintGraph,
    pub closures: ClosureStore,
    pub top_bindings: BTreeMap<Name, VertexId>,
    pub labeled_vertices: BTreeMap<String, VertexId>,
    pub solved_fn_sigs: BTreeMap<(Option<Name>, Name), FnCandidate>,
    pub all_refusals: Vec<Refusal>,
    pub trace: Vec<TraceEvent>,
}

impl CaseOutcome {
    pub fn is_accepted(&self) -> bool {
        self.all_refusals.is_empty()
    }

    pub fn lookup_target_vertex(&self, target: &str) -> Option<VertexId> {
        if let Some(lbl) = target.strip_prefix('\'') {
            self.labeled_vertices.get(lbl).copied()
        } else {
            self.top_bindings.get(&Name::new(target)).copied()
        }
    }

    pub fn lookup_target_type(&self, target: &str) -> Option<Type> {
        let v = self.lookup_target_vertex(target)?;
        self.graph.read_type(v)
    }

    pub fn lookup_target_is_scheme(&self, target: &str) -> bool {
        let Some(v) = self.lookup_target_vertex(target) else {
            return false;
        };
        let root = self.graph.find_vertex(v);
        matches!(
            self.graph.vertices.get(root).decision,
            VertexDecision::Decided {
                head: Head::Scheme(_),
                ..
            }
        )
    }
}

/// Parses and solves a `.case` source string.
pub fn run_case_str(src: &str) -> Result<CaseOutcome, String> {
    let file = parse_case(src)?;
    Ok(run_case(&file, 0))
}

/// Lowers and solves a parsed [`CaseFile`] using `order_seed` (`0` = canonical
/// written order; `> 0` = deterministic statement permutation seed for `G3`).
pub fn run_case(file: &CaseFile, order_seed: u64) -> CaseOutcome {
    let mut origins = OriginTable::default();
    let mut env = DeclEnv::new();
    let pending_fns = collect_declarations(file, &mut env, &mut origins);
    for (sp, lbl, msg) in &file.script_decl_errors {
        let eorig = origins.alloc(*sp, lbl.as_deref());
        env.pre_refusals.push(Refusal {
            kind: RefusalKind::InvalidDeclaration,
            site: eorig,
            causes: BTreeSet::from([eorig]),
            detail: msg.clone(),
        });
    }

    let mut all_refusals = env.validate();
    let mut solved_fn_sigs = BTreeMap::new();
    solve_all_fn_groups(
        &pending_fns,
        &mut env,
        &mut origins,
        &mut solved_fn_sigs,
        &mut all_refusals,
    );

    let mut graph = ConstraintGraph::new();
    graph.enum_variants = env
        .enums
        .iter()
        .map(|(k, ed)| (k.clone(), ed.variants.clone()))
        .collect();
    let mut closures = ClosureStore::new();
    let root_scope = graph.scopes.root();
    let script_orig = origins.alloc(Span { line: 1, col: 1 }, None);

    let script_ret_v = if let Some(ref sr_ty) = file.script_return {
        let mut tp_map = BTreeMap::new();
        let empty_brands = BTreeSet::new();
        let mut unused_infers = Vec::new();
        graph.instantiate_type(
            sr_ty,
            root_scope,
            script_orig,
            &mut tp_map,
            &empty_brands,
            &mut unused_infers,
        )
    } else {
        graph.new_vertex(root_scope, VertexKind::SchemeVertex, script_orig)
    };

    let mut top_bindings = BTreeMap::new();
    let mut labeled_vertices = BTreeMap::new();
    {
        let mut solver = Solver::new(&env, &mut closures, &mut graph);
        solver.begin_placing();
        let mut ctx = DirectLowerCtx::new(
            &mut solver,
            &mut origins,
            &mut labeled_vertices,
            root_scope,
            script_ret_v,
            None,
        );

        let mut ref_vars = BTreeSet::new();
        collect_ref_target_vars(
            &file.script_stmts,
            file.script_tail.as_ref(),
            &BTreeSet::new(),
            &mut ref_vars,
        );

        if !block_has_duplicate_let_names(&file.script_stmts) {
            let mut pat_targets = Vec::with_capacity(file.script_stmts.len());
            for stmt in &file.script_stmts {
                if let StmtKind::Let { pat, ty, .. } = &stmt.kind {
                    let sorig = ctx.alloc_origin(stmt.span, stmt.label.as_deref());
                    let tv = ctx.declare_let_pattern(
                        pat,
                        ty.as_ref(),
                        sorig,
                        stmt.label.as_deref(),
                        &ref_vars,
                        true,
                        &mut top_bindings,
                    );
                    pat_targets.push(Some((tv, sorig)));
                } else {
                    pat_targets.push(None);
                }
            }
            let mut indices: Vec<usize> = (0..file.script_stmts.len()).collect();
            if order_seed > 0 && indices.len() > 1 {
                shuffle_slice(&mut indices, order_seed);
            }
            for idx in indices {
                ctx.lower_predeclared_stmt(&file.script_stmts[idx], pat_targets[idx]);
            }
        } else {
            let stmts_ordered = permute_independent_stmts(&file.script_stmts, order_seed);
            for stmt in stmts_ordered {
                ctx.lower_stmt(stmt, &ref_vars, true, &mut top_bindings);
            }
        }

        if let Some(ref tail) = file.script_tail {
            let tv = ctx.lower_expr(tail);
            let orig = ctx.alloc_origin(tail.span, tail.label.as_deref());
            ctx.solver.emit_value_to_target(tv, script_ret_v, orig);
        } else if !stmts_or_tail_diverge(&file.script_stmts, file.script_tail.as_ref())
            && file.script_return.is_some()
        {
            let unit_v = ctx
                .solver
                .graph
                .new_vertex(root_scope, VertexKind::TypeVertex, script_orig);
            ctx.solver.graph.write_head(unit_v, Head::Unit, script_orig);
            ctx.solver
                .emit_value_to_target(unit_v, script_ret_v, script_orig);
        }
        solver.end_placing();
        solver.solve_to_fixpoint();
    }

    for r in &graph.refusals {
        if !all_refusals.contains(r) {
            all_refusals.push(r.clone());
        }
    }
    let trace = graph.trace.clone();

    CaseOutcome {
        env,
        origins,
        graph,
        closures,
        top_bindings,
        labeled_vertices,
        solved_fn_sigs,
        all_refusals,
        trace,
    }
}

fn permute_independent_stmts(stmts: &[Stmt], order_seed: u64) -> Vec<&Stmt> {
    let refs: Vec<&Stmt> = stmts.iter().collect();
    if order_seed == 0 || refs.len() <= 1 {
        return refs;
    }
    let mut out = refs;
    let mut i = 0;
    while i < out.len() {
        if matches!(out[i].kind, StmtKind::Expr(_)) {
            let mut j = i + 1;
            while j < out.len() && matches!(out[j].kind, StmtKind::Expr(_)) {
                j += 1;
            }
            if j - i >= 2 {
                shuffle_slice(&mut out[i..j], order_seed.wrapping_add(i as u64));
            }
            i = j;
        } else {
            i += 1;
        }
    }
    out
}

fn shuffle_slice<T>(slice: &mut [T], mut seed: u64) {
    for idx in (1..slice.len()).rev() {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let pick = ((seed >> 33) as usize) % (idx + 1);
        slice.swap(idx, pick);
    }
}

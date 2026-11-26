//! Composition of Dimensions 2, 3, and 4: external rule table [`ExtRuleKind`],
//! [`Solver`], and [`CoreDelegate`] implementation.

use std::collections::{BTreeMap, BTreeSet};
use std::mem;

use crate::primitive::domain::VertexKind;
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::{Constructor, Head, PartKey};
use crate::primitive::{ClosureId, LambdaId, Name, OriginId};
use crate::store::id::Arena;
use crate::theory::boundary::autoderef::{
    emit_field_access, emit_method_call, register_try_error_rule, run_field_access,
    run_method_call, run_try_error,
};
use crate::theory::boundary::call::{
    emit_arg_to_param, emit_resolved_call_set, run_arg_grade_select, run_candidate_select,
    run_declared_conversion,
};
use crate::theory::boundary::coercion::{
    HeadAssignability, apply_builtin_coercion, classify_head_assignability,
};
use crate::theory::core::{
    CompleteState, ConstraintGraph, ConstructorState, CoreDelegate, CoreRuleId, DecisionStage,
    ExtRuleId, GuardSpec, LowerClassId, ParamUpperAction, TaskId, TraceEvent, VertexDecision,
    VertexId,
};
use crate::theory::poly::decl::{CandidateId, DeclEnv, WhereReqSig};
use crate::theory::poly::monomorph::{
    connect_to_target, emit_value_call, finish_value_call, instantiate_scheme_into_fn_upper,
    run_callee_apply, run_monomorph_connect, run_scheme_instantiate, scheme_arities_of,
};
use crate::theory::poly::scheme::{ClosureStore, emit_make_closure};
use crate::theory::poly::where_check::{
    ReqKey, flush_unmet_requirements, register_where_check_rule, run_where_check,
};

/// Contextual provenance carried by spawned rules and boundary edges (`P5`, `P10`, `R1`).
#[derive(Clone, Default, Debug)]
pub struct RuleContext {
    pub chain: Vec<(ClosureId, usize)>,
    pub req: Option<ReqKey>,
    pub in_named_call: bool,
    pub boundary: Option<(VertexId, VertexId)>,
}

/// External rules owned by Dimension 3 (`B2`, `B5`–`B8`) and Dimension 4 (`P1`–`P3`, `P10`).
#[derive(Clone, Debug)]
pub enum ExtRuleKind {
    MonomorphConnect {
        source: VertexId,
        target: VertexId,
        allow_conversions: bool,
        origin: OriginId,
    },
    CalleeApply {
        callee: VertexId,
        args: Vec<VertexId>,
        result: VertexId,
        origin: OriginId,
    },
    SchemeInstantiate {
        callee: VertexId,
        args: Vec<VertexId>,
        result: VertexId,
        origin: OriginId,
    },
    TryError {
        err_v: VertexId,
        return_target: VertexId,
        origin: OriginId,
    },
    FieldAccess {
        base: VertexId,
        field: Name,
        place: VertexId,
        assign: Option<(VertexId, OriginId)>,
        enclosing_struct: Option<Name>,
        origin: OriginId,
    },
    MethodCall {
        receiver_place: VertexId,
        receiver_val: VertexId,
        method: Name,
        args: Vec<VertexId>,
        result: VertexId,
        origin: OriginId,
    },
    CandidateSelect {
        candidates: Vec<CandidateId>,
        args: Vec<VertexId>,
        result: VertexId,
        origin: OriginId,
    },
    ArgGradeSelect {
        arg: VertexId,
        param: VertexId,
        origin: OriginId,
    },
    DeclaredConversion {
        arg: VertexId,
        param: VertexId,
        origin: OriginId,
    },
    WhereCheck {
        req: WhereReqSig,
        arg_vertices: Vec<VertexId>,
        call_origin: OriginId,
    },
    MakeClosure {
        lambda: LambdaId,
        captures: Vec<VertexId>,
        expr_vertex: VertexId,
        origin: OriginId,
    },
    Connect {
        source: VertexId,
        target: VertexId,
        allow_conversions: bool,
        origin: OriginId,
    },
}

impl ExtRuleKind {
    pub fn origin(&self) -> OriginId {
        match self {
            Self::MonomorphConnect { origin, .. }
            | Self::CalleeApply { origin, .. }
            | Self::SchemeInstantiate { origin, .. }
            | Self::TryError { origin, .. }
            | Self::FieldAccess { origin, .. }
            | Self::MethodCall { origin, .. }
            | Self::CandidateSelect { origin, .. }
            | Self::ArgGradeSelect { origin, .. }
            | Self::DeclaredConversion { origin, .. }
            | Self::MakeClosure { origin, .. }
            | Self::Connect { origin, .. } => *origin,
            Self::WhereCheck { call_origin, .. } => *call_origin,
        }
    }

    pub fn result_vertex(&self) -> Option<VertexId> {
        match self {
            Self::CalleeApply { result, .. }
            | Self::SchemeInstantiate { result, .. }
            | Self::MethodCall { result, .. }
            | Self::CandidateSelect { result, .. } => Some(*result),
            _ => None,
        }
    }

    /// Visits every vertex referenced by `self` (used by `P2` scheme partitioning).
    pub fn for_each_vertex<F>(&self, mut f: F)
    where
        F: FnMut(VertexId),
    {
        match self {
            Self::MonomorphConnect { source, target, .. }
            | Self::Connect { source, target, .. } => {
                f(*source);
                f(*target);
            }
            Self::CalleeApply {
                callee,
                args,
                result,
                ..
            }
            | Self::SchemeInstantiate {
                callee,
                args,
                result,
                ..
            } => {
                f(*callee);
                for &a in args {
                    f(a);
                }
                f(*result);
            }
            Self::TryError {
                err_v,
                return_target,
                ..
            } => {
                f(*err_v);
                f(*return_target);
            }
            Self::FieldAccess {
                base,
                place,
                assign,
                ..
            } => {
                f(*base);
                f(*place);
                if let Some((val, _)) = assign {
                    f(*val);
                }
            }
            Self::MethodCall {
                receiver_place,
                receiver_val,
                args,
                result,
                ..
            } => {
                f(*receiver_place);
                f(*receiver_val);
                for &a in args {
                    f(a);
                }
                f(*result);
            }
            Self::CandidateSelect { args, result, .. } => {
                for &a in args {
                    f(a);
                }
                f(*result);
            }
            Self::ArgGradeSelect { arg, param, .. }
            | Self::DeclaredConversion { arg, param, .. } => {
                f(*arg);
                f(*param);
            }
            Self::WhereCheck { arg_vertices, .. } => {
                for &v in arg_vertices {
                    f(v);
                }
            }
            Self::MakeClosure {
                captures,
                expr_vertex,
                ..
            } => {
                for &c in captures {
                    f(c);
                }
                f(*expr_vertex);
            }
        }
    }

    /// Replays `self` through vertex mapping `vmap` during `P2-2` / `P3` instantiation.
    pub fn instantiate(&self, solver: &mut Solver<'_>, vmap: &BTreeMap<VertexId, VertexId>) {
        let map_v = |v: VertexId| -> VertexId { vmap[&v] };
        match self {
            Self::MonomorphConnect {
                source,
                target,
                allow_conversions,
                origin,
            }
            | Self::Connect {
                source,
                target,
                allow_conversions,
                origin,
            } => {
                solver.place_connection(map_v(*source), map_v(*target), *allow_conversions, *origin);
            }
            Self::CalleeApply {
                callee,
                args,
                result,
                origin,
            }
            | Self::SchemeInstantiate {
                callee,
                args,
                result,
                origin,
            } => {
                let mapped_args = args.iter().map(|&a| map_v(a)).collect();
                emit_value_call(solver, map_v(*callee), mapped_args, map_v(*result), *origin);
            }
            Self::TryError {
                err_v,
                return_target,
                origin,
            } => {
                register_try_error_rule(solver, map_v(*err_v), map_v(*return_target), *origin);
            }
            Self::FieldAccess {
                base,
                field,
                place,
                assign,
                enclosing_struct,
                origin,
            } => {
                let mapped_assign = assign.map(|(v, o)| (map_v(v), o));
                emit_field_access(
                    solver,
                    map_v(*base),
                    field.clone(),
                    map_v(*place),
                    mapped_assign,
                    enclosing_struct.clone(),
                    *origin,
                );
            }
            Self::MethodCall {
                receiver_place,
                receiver_val,
                method,
                args,
                result,
                origin,
            } => {
                let mapped_args = args.iter().map(|&a| map_v(a)).collect();
                emit_method_call(
                    solver,
                    map_v(*receiver_place),
                    map_v(*receiver_val),
                    method.clone(),
                    mapped_args,
                    map_v(*result),
                    *origin,
                );
            }
            Self::CandidateSelect {
                candidates,
                args,
                result,
                origin,
            } => {
                let mapped_args: Vec<VertexId> = args.iter().map(|&a| map_v(a)).collect();
                emit_resolved_call_set(solver, candidates, &mapped_args, map_v(*result), *origin);
            }
            Self::ArgGradeSelect {
                arg,
                param,
                origin,
            }
            | Self::DeclaredConversion {
                arg,
                param,
                origin,
            } => {
                emit_arg_to_param(solver, map_v(*arg), map_v(*param), *origin);
            }
            Self::WhereCheck {
                req,
                arg_vertices,
                call_origin,
            } => {
                let mapped_args = arg_vertices.iter().map(|&v| map_v(v)).collect();
                register_where_check_rule(solver, req.clone(), mapped_args, *call_origin);
            }
            Self::MakeClosure {
                lambda,
                captures,
                expr_vertex,
                origin,
            } => {
                let mapped_caps = captures.iter().map(|&c| map_v(c)).collect();
                emit_make_closure(solver, *lambda, mapped_caps, map_v(*expr_vertex), *origin);
            }
        }
    }

    /// `S4`: Checks whether the specific monotone property read by `self` has failed.
    fn has_failed_input(&self, graph: &ConstraintGraph) -> bool {
        let ctor_failed = |v: VertexId| -> bool {
            matches!(
                graph.constructor_of(v),
                ConstructorState::Failed | ConstructorState::Conflict
            )
        };
        let dec_failed = |v: VertexId| -> bool {
            let r = graph.find_vertex(v);
            matches!(graph.vertices.get(r).decision, VertexDecision::Failed)
        };
        let comp_failed = |v: VertexId| -> bool {
            let r = graph.find_vertex(v);
            graph.vertices.get(r).complete == CompleteState::Failed || dec_failed(r)
        };
        match self {
            Self::MonomorphConnect { source, .. } => ctor_failed(*source),
            Self::CalleeApply { callee, .. } => ctor_failed(*callee),
            Self::SchemeInstantiate { callee, .. } => dec_failed(*callee),
            Self::TryError { err_v, .. } => ctor_failed(*err_v),
            Self::FieldAccess { base, .. } => ctor_failed(*base),
            Self::MethodCall { receiver_place, .. } => ctor_failed(*receiver_place),
            Self::CandidateSelect { .. } | Self::ArgGradeSelect { .. } => false,
            Self::DeclaredConversion { arg, .. } => comp_failed(*arg),
            Self::WhereCheck { arg_vertices, .. } => arg_vertices.iter().copied().any(comp_failed),
            Self::MakeClosure { .. } | Self::Connect { .. } => false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExtRuleEntry {
    pub kind: ExtRuleKind,
    pub ctx: RuleContext,
    pub task: TaskId,
    pub done: bool,
}

/// Top-level solver composing Dimension 2 (`ConstraintGraph`), Dimension 3
/// (`boundary`), and Dimension 4 (`poly`).
pub struct Solver<'a> {
    pub env: &'a DeclEnv,
    pub closures: &'a mut ClosureStore,
    pub graph: &'a mut ConstraintGraph,
    pub ext_rules: Arena<ExtRuleId, ExtRuleEntry>,
    pub param_upper_ctx: BTreeMap<CoreRuleId, RuleContext>,
    pub shared_candidates: BTreeMap<CandidateId, (Vec<VertexId>, VertexId)>,
    pub has_rigid_params: bool,
    pub placing_depth: usize,
    pub deferred_asking: Vec<(VertexId, VertexId, bool, OriginId, RuleContext)>,
    pub deferred_calls: Vec<(VertexId, Vec<VertexId>, VertexId, OriginId, RuleContext)>,
    pub recording_ext_rules: Option<Vec<ExtRuleKind>>,
    pub current_ctx: RuleContext,
}

impl<'a> Solver<'a> {
    pub fn new(
        env: &'a DeclEnv,
        closures: &'a mut ClosureStore,
        graph: &'a mut ConstraintGraph,
    ) -> Self {
        Self::with_shared_candidates(env, closures, graph, BTreeMap::new())
    }

    pub fn with_shared_candidates(
        env: &'a DeclEnv,
        closures: &'a mut ClosureStore,
        graph: &'a mut ConstraintGraph,
        shared_candidates: BTreeMap<CandidateId, (Vec<VertexId>, VertexId)>,
    ) -> Self {
        Self {
            env,
            closures,
            graph,
            ext_rules: Arena::new(),
            param_upper_ctx: BTreeMap::new(),
            shared_candidates,
            has_rigid_params: false,
            placing_depth: 0,
            deferred_asking: Vec::new(),
            deferred_calls: Vec::new(),
            recording_ext_rules: None,
            current_ctx: RuleContext::default(),
        }
    }

    /// Enters a body-placing scope where `P1-1`-reading connections and calls are batched (`G3`).
    pub fn begin_placing(&mut self) {
        self.placing_depth += 1;
    }

    /// Exits a body-placing scope; when the outermost body finishes placing, writes
    /// all `P1-1` `Fn` heads, settles sourced constructors, and dispatches deferred
    /// calls and connections independent of statement order (`G3`, `P1-1`, `P1-3`).
    pub fn end_placing(&mut self) {
        self.placing_depth = self.placing_depth.saturating_sub(1);
        if self.placing_depth > 0 {
            return;
        }
        if !self.deferred_calls.is_empty() {
            let calls = mem::take(&mut self.deferred_calls);
            for &(callee_raw, ref args, _, orig, _) in &calls {
                if self.is_unwritten_for_p1(callee_raw) {
                    self.write_p1_fn_head(callee_raw, args.len(), orig);
                }
            }
            let prev_ctx = self.current_ctx.clone();
            self.placing_depth = 1;
            for (callee_raw, args, result_raw, orig, ctx) in calls {
                self.current_ctx = ctx;
                finish_value_call(self, callee_raw, args, result_raw, orig);
            }
            self.placing_depth = 0;
            self.current_ctx = prev_ctx;
        }
        self.graph.settle_sourced_constructors();
        if self.deferred_asking.is_empty() {
            return;
        }
        let asking = mem::take(&mut self.deferred_asking);
        let written: Vec<BTreeSet<usize>> = asking
            .iter()
            .map(|&(src, tgt, ..)| {
                if self.asks_p1(src, tgt) {
                    scheme_arities_of(self, src)
                } else {
                    BTreeSet::new()
                }
            })
            .collect();
        for (&(_, tgt, _, orig, _), arities) in asking.iter().zip(written) {
            for n in arities {
                self.write_p1_fn_head(tgt, n, orig);
            }
        }
        let prev_ctx = self.current_ctx.clone();
        for (src, tgt, allow_conv, orig, ctx) in asking {
            self.current_ctx = ctx;
            connect_to_target(self, src, tgt, allow_conv, orig);
        }
        self.current_ctx = prev_ctx;
        self.graph.settle_sourced_constructors();
    }

    /// Returns whether `v_raw` is a `TypeVertex` with no explicit syntactic/declared head (`P1-1`).
    pub fn is_unwritten_for_p1(&self, v_raw: VertexId) -> bool {
        let v = self.graph.find_vertex(v_raw);
        let vd = self.graph.vertices.get(v);
        vd.domain.kind == VertexKind::TypeVertex && !vd.has_explicit_head
    }

    /// Returns whether passing `source_raw` to `target_raw` reads `P1-1`.
    pub fn asks_p1(&self, source_raw: VertexId, target_raw: VertexId) -> bool {
        let s = self.graph.find_vertex(source_raw);
        let t = self.graph.find_vertex(target_raw);
        self.graph.vertices.get(t).domain.kind == VertexKind::TypeVertex
            && self.graph.own_head(target_raw).is_none()
            && self.graph.vertices.get(s).domain.kind == VertexKind::SchemeVertex
    }

    /// Writes `Head::Fn(arity)` onto `target_raw` by `P1-1` (`G3`).
    pub fn write_p1_fn_head(&mut self, target_raw: VertexId, arity: usize, origin: OriginId) {
        let t = self.graph.find_vertex(target_raw);
        if !matches!(
            self.graph.vertices.get(t).decision,
            VertexDecision::Decided { .. }
        ) {
            self.graph
                .write_head_with_explicit(target_raw, Head::Fn(arity), origin, false);
        }
    }

    /// Runs the full fixpoint solver across Dimensions 2, 3, and 4.
    pub fn solve_to_fixpoint(&mut self) {
        while self.placing_depth > 0 {
            self.end_placing();
        }
        let mut graph = mem::take(self.graph);
        graph.solve_to_fixpoint(self);
        flush_unmet_requirements(self.closures, &mut graph);
        *self.graph = graph;
    }

    /// Registers an external rule task in `self.graph`.
    pub fn register_ext_rule(
        &mut self,
        kind: ExtRuleKind,
        read_tasks: &[TaskId],
        guards: GuardSpec<'_>,
    ) -> TaskId {
        if let Some(ref mut list) = self.recording_ext_rules {
            list.push(kind.clone());
        }
        let next_eid = Arena::<ExtRuleId, ()>::id_at(self.ext_rules.len());
        let task = self.graph.add_ext_rule_task(next_eid, read_tasks, guards);
        let eid = self.ext_rules.push(ExtRuleEntry {
            kind,
            ctx: self.current_ctx.clone(),
            task,
            done: false,
        });
        debug_assert_eq!(eid, next_eid);
        task
    }

    /// Returns open `MonomorphConnect` tasks targeting `target_raw` whose source
    /// could still turn out to be `Constructor::Scheme` (`G3`).
    pub fn pending_monomorph_writers_for(
        &self,
        target_raw: VertexId,
        exclude_task: TaskId,
    ) -> Vec<TaskId> {
        let target = self.graph.find_vertex(target_raw);
        let exclude = self.graph.scheduler.find(exclude_task);
        let mut out = Vec::new();
        for (_, entry) in self.ext_rules.iter() {
            if entry.done {
                continue;
            }
            let rt = self.graph.scheduler.find(entry.task);
            if rt == exclude || self.graph.scheduler.is_done(rt) {
                continue;
            }
            if let ExtRuleKind::MonomorphConnect {
                source,
                target: other_tgt,
                ..
            } = entry.kind
                && self.graph.find_vertex(other_tgt) == target
                && matches!(
                    self.graph.constructor_of(source),
                    ConstructorState::Undecided | ConstructorState::Some(Constructor::Scheme)
                )
            {
                out.push(rt);
            }
        }
        out
    }

    /// Registers `task` as a `P4` scheme consumer on `lc`.
    pub fn register_p4_consumer(&mut self, lc: LowerClassId, task: TaskId) {
        if self.recording_ext_rules.is_none() {
            let caller = self.current_ctx.chain.last().map(|&(c, _)| c);
            self.closures
                .register_p4_scheme_consumer(self.graph, lc, task, caller);
        }
    }

    /// Records parameter upper bound `param_upper` on `arg` (`B8`, `P1-2`, `P4`, `R1`).
    pub fn record_param_upper(
        &mut self,
        arg_raw: VertexId,
        param_upper_raw: VertexId,
        origin: OriginId,
    ) {
        let arg = self.graph.find_vertex(arg_raw);
        let param_upper = self.graph.find_vertex(param_upper_raw);
        let Some((cid, prop_task)) = self.graph.record_param_upper(arg, param_upper, origin) else {
            return;
        };
        let mut ctx = self.current_ctx.clone();
        if ctx.boundary.is_none() {
            ctx.boundary = Some((arg, param_upper));
        }
        self.param_upper_ctx.insert(cid, ctx);

        if self.recording_ext_rules.is_none()
            && self.graph.vertices.get(arg).domain.kind == VertexKind::SchemeVertex
            && self
                .graph
                .vertices
                .get(param_upper)
                .written_heads
                .keys()
                .any(|h| matches!(h, Head::Fn(_)))
        {
            let arg_lc = self.graph.find_lower_class(arg);
            let caller = self.current_ctx.chain.last().map(|&(c, _)| c);
            self.closures
                .register_p4_scheme_consumer(self.graph, arg_lc, prop_task, caller);
        }
    }

    /// Places a connection `(source_raw, target_raw)` either into `deferred_asking`
    /// (when placing a body and `asks_p1` holds) or immediately (`§1.2`, `P1-1`, `G3`).
    pub fn place_connection(
        &mut self,
        source_raw: VertexId,
        target_raw: VertexId,
        allow_conversions: bool,
        origin: OriginId,
    ) {
        if let Some(ref mut list) = self.recording_ext_rules {
            list.push(ExtRuleKind::Connect {
                source: source_raw,
                target: target_raw,
                allow_conversions,
                origin,
            });
            return;
        }
        if self.graph.find_vertex(source_raw) == self.graph.find_vertex(target_raw) {
            return;
        }
        let t = self.graph.find_vertex(target_raw);
        if self.placing_depth > 0
            && self.graph.vertices.get(t).domain.kind == VertexKind::TypeVertex
            && self.graph.own_head(target_raw).is_none()
        {
            self.deferred_asking.push((
                source_raw,
                target_raw,
                allow_conversions,
                origin,
                self.current_ctx.clone(),
            ));
            return;
        }
        connect_to_target(self, source_raw, target_raw, allow_conversions, origin);
    }

    /// Polymorphic `대상 연결(source, target)` without declared conversions (`§1.2`, `B8-1`, `P1-1`).
    pub fn target_connect(&mut self, source: VertexId, target: VertexId, origin: OriginId) {
        self.place_connection(source, target, false, origin);
    }

    /// Passes expression `value` into target/place/return vertex `target` (`B3`, `B8`).
    pub fn emit_value_to_target(&mut self, value: VertexId, target: VertexId, origin: OriginId) {
        self.place_connection(value, target, true, origin);
    }

    /// Emits `refusal`, routing to `unmet_requirements` inside `P10` checks or
    /// upgrading to `UnsatisfiedRequirement` when failing on a `P7-1` rigid parameter (`R1`).
    pub fn emit_contextual_refusal(&mut self, mut refusal: Refusal, on_rigid: bool) {
        if let Some(ref req_key) = self.current_ctx.req {
            self.closures.unmet_requirements.insert(req_key.clone());
            return;
        }
        if on_rigid {
            refusal.kind = RefusalKind::UnsatisfiedRequirement;
        }
        self.graph.emit_refusal(refusal);
    }

    /// Returns whether `arg_raw` has `P9-1` rigid constructor shape (`T`, `&T`, `&mut T`).
    pub fn arg_names_rigid(&self, arg_raw: VertexId) -> bool {
        if !self.has_rigid_params {
            return false;
        }
        let is_rigid_v = |v_raw: VertexId| -> bool {
            let v = self.graph.find_vertex(v_raw);
            matches!(
                self.graph.constructor_of(v),
                ConstructorState::Some(Constructor::Rigid(..))
            ) || self
                .graph
                .vertices
                .get(v)
                .written_heads
                .keys()
                .any(|h| matches!(h, Head::Rigid(..)))
        };
        let arg = self.graph.find_vertex(arg_raw);
        if is_rigid_v(arg) {
            return true;
        }
        let is_ref = matches!(
            self.graph.constructor_of(arg),
            ConstructorState::Some(Constructor::Ref)
        ) || self
            .graph
            .vertices
            .get(arg)
            .written_heads
            .keys()
            .any(|h| matches!(h, Head::Ref(_)));
        is_ref
            && self
                .graph
                .vertices
                .get(arg)
                .children
                .get(&PartKey::Target)
                .is_some_and(|&c| is_rigid_v(c))
    }

    /// Returns whether decided `arg_raw` has `P9-1` rigid type (`T`, `&T`, `&mut T`).
    pub fn arg_is_decided_rigid(&self, arg_raw: VertexId) -> bool {
        if !self.has_rigid_params {
            return false;
        }
        let head_of = |v_raw: VertexId| -> Option<Head> {
            let v = self.graph.find_vertex(v_raw);
            match self.graph.vertices.get(v).decision {
                VertexDecision::Decided { ref head, .. } => Some(head.clone()),
                _ => None,
            }
        };
        let arg = self.graph.find_vertex(arg_raw);
        if matches!(head_of(arg), Some(Head::Rigid(..))) {
            return true;
        }
        matches!(head_of(arg), Some(Head::Ref(_)))
            && self
                .graph
                .vertices
                .get(arg)
                .children
                .get(&PartKey::Target)
                .is_some_and(|&c| matches!(head_of(c), Some(Head::Rigid(..))))
    }

    fn dispatch_ext_rule(
        &mut self,
        eid: ExtRuleId,
        task: TaskId,
        in_scc: Option<&BTreeSet<TaskId>>,
    ) -> bool {
        if self.ext_rules.get(eid).done {
            return true;
        }
        let entry = self.ext_rules.get(eid).clone();
        let prev_ctx = mem::replace(&mut self.current_ctx, entry.ctx);
        let finished = match entry.kind {
            ExtRuleKind::MonomorphConnect {
                source,
                target,
                allow_conversions,
                origin,
            } => run_monomorph_connect(self, task, source, target, allow_conversions, origin, in_scc),
            ExtRuleKind::CalleeApply {
                callee,
                args,
                result,
                origin,
            } => run_callee_apply(self, (task, in_scc), callee, args, result, origin),
            ExtRuleKind::SchemeInstantiate {
                callee,
                args,
                result,
                origin,
            } => run_scheme_instantiate(self, (task, in_scc), callee, args, result, origin),
            ExtRuleKind::TryError {
                err_v,
                return_target,
                origin,
            } => run_try_error(self, task, err_v, return_target, origin, in_scc),
            ExtRuleKind::FieldAccess {
                base,
                field,
                place,
                assign,
                enclosing_struct,
                origin,
            } => run_field_access(
                self,
                (task, in_scc),
                base,
                field,
                place,
                assign,
                enclosing_struct,
                origin,
            ),
            ExtRuleKind::MethodCall {
                receiver_place,
                receiver_val,
                method,
                args,
                result,
                origin,
            } => run_method_call(
                self,
                task,
                receiver_place,
                receiver_val,
                method,
                args,
                result,
                origin,
                in_scc,
            ),
            ExtRuleKind::CandidateSelect {
                candidates,
                args,
                result,
                origin,
            } => run_candidate_select(self, task, candidates, args, result, origin, in_scc),
            ExtRuleKind::ArgGradeSelect {
                arg,
                param,
                origin,
            } => run_arg_grade_select(self, (task, in_scc), arg, param, origin),
            ExtRuleKind::DeclaredConversion {
                arg,
                param,
                origin,
            } => run_declared_conversion(self, (task, in_scc), arg, param, origin),
            ExtRuleKind::WhereCheck {
                req,
                arg_vertices,
                call_origin,
            } => run_where_check(self, task, req, arg_vertices, call_origin, in_scc),
            ExtRuleKind::MakeClosure {
                lambda,
                captures,
                expr_vertex,
                origin,
            } => {
                emit_make_closure(self, lambda, captures, expr_vertex, origin);
                true
            }
            ExtRuleKind::Connect {
                source,
                target,
                allow_conversions,
                origin,
            } => {
                self.place_connection(source, target, allow_conversions, origin);
                true
            }
        };
        self.current_ctx = prev_ctx;

        if finished {
            self.ext_rules.get_mut(eid).done = true;
            self.graph.trace.push(TraceEvent::RuleApplied {
                summary: format!("ExtRule::{eid:?}"),
            });
        }
        finished
    }
}

impl CoreDelegate for Solver<'_> {
    fn on_param_upper_heads(
        &mut self,
        graph: &mut ConstraintGraph,
        cid: CoreRuleId,
        lower_info: (VertexId, &Head, DecisionStage),
        upper_info: (VertexId, &Head),
        origin: OriginId,
    ) -> ParamUpperAction {
        let (lower, head_l, stage_l) = lower_info;
        let (upper, head_u) = upper_info;
        mem::swap(self.graph, graph);
        let saved_ctx = mem::replace(
            &mut self.current_ctx,
            self.param_upper_ctx.get(&cid).cloned().unwrap_or_default(),
        );

        let action = match classify_head_assignability(
            self.graph, lower, head_l, stage_l, upper, head_u,
        ) {
            HeadAssignability::Exact | HeadAssignability::IndexCoercion => {
                ParamUpperAction::PropagateChildren
            }
            HeadAssignability::Builtin(coercion) => {
                apply_builtin_coercion(self, lower, upper, coercion, origin);
                ParamUpperAction::Handled
            }
            HeadAssignability::SchemeToFn(arity) => {
                if let Head::Scheme(cs) = head_l {
                    instantiate_scheme_into_fn_upper(self, cs, upper, arity, origin);
                }
                ParamUpperAction::Handled
            }
            HeadAssignability::Incompatible => {
                let (arg_b, param_b) = self.current_ctx.boundary.unwrap_or((lower, upper));
                let l_root = self.graph.find_vertex(arg_b);
                let u_root = self.graph.find_vertex(param_b);
                let mut causes = BTreeSet::from([
                    origin,
                    self.graph.vertices.get(l_root).primary_origin,
                    self.graph.vertices.get(u_root).primary_origin,
                ]);
                for origins in self.graph.vertices.get(l_root).written_heads.values() {
                    causes.extend(origins.iter().copied());
                }
                for origins in self.graph.vertices.get(u_root).written_heads.values() {
                    causes.extend(origins.iter().copied());
                }
                let on_rigid =
                    self.current_ctx.in_named_call && self.arg_is_decided_rigid(lower);
                self.emit_contextual_refusal(
                    Refusal {
                        kind: RefusalKind::Unassignable,
                        site: origin,
                        causes,
                        detail: format!(
                            "`{head_l}` ({stage_l:?}) is not assignable to `{head_u}` (B1, B8-2, S6)"
                        ),
                    },
                    on_rigid,
                );
                ParamUpperAction::Handled
            }
        };

        self.current_ctx = saved_ctx;
        mem::swap(self.graph, graph);
        action
    }

    fn on_child_param_upper(&mut self, parent_cid: CoreRuleId, child_cid: CoreRuleId) {
        if let Some(ctx) = self.param_upper_ctx.get(&parent_cid).cloned() {
            self.param_upper_ctx.insert(child_cid, ctx);
        }
    }

    fn execute_ext_rule(
        &mut self,
        graph: &mut ConstraintGraph,
        rule: ExtRuleId,
        task: TaskId,
    ) -> bool {
        mem::swap(self.graph, graph);
        let completed = self.dispatch_ext_rule(rule, task, None);
        mem::swap(self.graph, graph);
        completed
    }

    fn try_partial_eval_ext_rule(
        &mut self,
        graph: &mut ConstraintGraph,
        rule: ExtRuleId,
        task: TaskId,
        scc_set: &BTreeSet<TaskId>,
    ) -> bool {
        mem::swap(self.graph, graph);
        let completed = self.dispatch_ext_rule(rule, task, Some(scc_set));
        mem::swap(self.graph, graph);
        completed
    }

    fn is_ext_rule_done(&self, rule: ExtRuleId) -> bool {
        self.ext_rules.get(rule).done
    }

    fn mark_ext_rule_done(&mut self, rule: ExtRuleId) {
        self.ext_rules.get_mut(rule).done = true;
    }

    fn ext_rule_has_failed_input(&self, graph: &ConstraintGraph, rule: ExtRuleId) -> bool {
        self.ext_rules.get(rule).kind.has_failed_input(graph)
    }

    fn ext_rule_origin(&self, rule: ExtRuleId) -> OriginId {
        self.ext_rules.get(rule).kind.origin()
    }

    fn ext_rule_result_vertex(&self, rule: ExtRuleId) -> Option<VertexId> {
        self.ext_rules.get(rule).kind.result_vertex()
    }

    fn on_quotients_updated(&mut self, graph: &mut ConstraintGraph) {
        self.closures.flush_quotient_observers(graph);
    }
}

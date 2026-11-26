//! Dimension 4 constrained type schemes (`P2`), polymorphic scheme instantiation
//! (`P3`), capture dependency guards (`P4`), and recursive closure sharing (`P5`).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::mem;

use crate::primitive::domain::{DomainConstraint, VertexKind};
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::{Constructor, Head};
use crate::primitive::{BrandId, ClosureId, LambdaId, Name, OriginId, ScopeId};
use crate::store::id::{Arena, Id};
use crate::theory::core::{ConstraintGraph, ConstructorState, LowerClassId, TaskId, VertexId, eff};
use crate::theory::poly::decl::DeclEnv;
use crate::theory::poly::where_check::{CheckedRequirement, ReqKey};
use crate::theory::solve::{ExtRuleKind, Solver};

/// Partitioned constrained type scheme of a syntactic lambda expression (`P2`).
#[derive(Clone, Debug)]
pub struct LambdaScheme {
    pub body_graph: ConstraintGraph,
    pub capture_proxies: Vec<VertexId>,
    pub param_vertices: Vec<VertexId>,
    pub ret_vertex: VertexId,
    /// Generalized body vertices (`P2-1`).
    pub gen_vertices: BTreeSet<VertexId>,
    /// Non-generalized body vertices solved once in the enclosing graph (`P2-2`).
    pub non_gen_vertices: BTreeSet<VertexId>,
    /// External rules incident to at least one vertex in `gen_vertices` (`P2-1`).
    pub gen_rules: Vec<ExtRuleKind>,
    /// External rules disjoint from `gen_vertices` (`P2-2`).
    pub non_gen_rules: Vec<ExtRuleKind>,
    /// Root `eff` bitmask per capture slot touched by the generalized partition (`P4`).
    pub gen_capture_effects: BTreeMap<usize, u8>,
    /// Capture slots called as `callee` in the generalized partition (`P1-1`, `P1-3`, `P3`, `P4`).
    pub gen_called_slots: BTreeSet<usize>,
    /// Function/method names called from `gen_rules` (`P4` + `P5`).
    pub gen_called_names: BTreeSet<Name>,
    /// Root `eff` bitmask per capture slot touched anywhere in the lambda (`P2-1` inner closures).
    pub all_capture_effects: BTreeMap<usize, u8>,
    /// Capture slots called as `callee` anywhere in the lambda (`P2-1` inner closures).
    pub all_called_slots: BTreeSet<usize>,
    /// Function/method names called anywhere in the lambda (`P2-1` inner closures).
    pub all_called_names: BTreeSet<Name>,
}

impl LambdaScheme {
    /// Partitions `body_graph` and `body_ext_rules` into generalized (`P2-1`)
    /// and non-generalized (`P2-2`) components, identifying `P4` capture effects.
    pub fn build(
        body_graph: ConstraintGraph,
        capture_proxies: Vec<VertexId>,
        param_vertices: Vec<VertexId>,
        ret_vertex: VertexId,
        body_ext_rules: Vec<ExtRuleKind>,
        templates: &Arena<LambdaId, LambdaScheme>,
        env: &DeclEnv,
    ) -> Self {
        let mut slots_by_root: BTreeMap<VertexId, BTreeSet<usize>> = BTreeMap::new();
        for (slot, &proxy_raw) in capture_proxies.iter().enumerate() {
            let root = body_graph.find_vertex(proxy_raw);
            slots_by_root.entry(root).or_default().insert(slot);
        }

        let all_roots = body_graph.vertices.roots();
        let mut adj: BTreeMap<VertexId, BTreeSet<VertexId>> = BTreeMap::new();
        for &r in &all_roots {
            adj.entry(r).or_default();
        }

        let mut add_undirected = |a_raw: VertexId, b_raw: VertexId| {
            let a = body_graph.find_vertex(a_raw);
            let b = body_graph.find_vertex(b_raw);
            if a != b {
                adj.entry(a).or_default().insert(b);
                adj.entry(b).or_default().insert(a);
            }
        };

        for &r in &all_roots {
            let vd = body_graph.vertices.get(r);
            for &c in vd.children.values() {
                add_undirected(r, c);
            }
            for &(lv, _) in &vd.general_lowers {
                add_undirected(r, lv);
            }
            for &(iv, _) in &vd.as_underscore_lowers {
                add_undirected(r, iv);
            }
            for &(pu, _) in &vd.param_uppers {
                add_undirected(r, pu);
            }
        }

        let mut rule_vertices: Vec<BTreeSet<VertexId>> = Vec::with_capacity(body_ext_rules.len());
        for rule in &body_ext_rules {
            let mut rvs = BTreeSet::new();
            rule.for_each_vertex(|v| {
                rvs.insert(body_graph.find_vertex(v));
            });
            let list: Vec<VertexId> = rvs.iter().copied().collect();
            for i in 0..list.len() {
                for j in (i + 1)..list.len() {
                    add_undirected(list[i], list[j]);
                }
            }
            rule_vertices.push(rvs);
        }

        // `P2`: Capture vertices are excluded from the body vertex set during
        // connected-component reachability from parameter vertices.
        let mut gen_vertices = BTreeSet::new();
        let mut queue = VecDeque::new();
        for &pv_raw in &param_vertices {
            let pv = body_graph.find_vertex(pv_raw);
            if !slots_by_root.contains_key(&pv) && gen_vertices.insert(pv) {
                queue.push_back(pv);
            }
        }
        while let Some(curr) = queue.pop_front() {
            if let Some(neighbors) = adj.get(&curr) {
                for &next in neighbors {
                    if !slots_by_root.contains_key(&next) && gen_vertices.insert(next) {
                        queue.push_back(next);
                    }
                }
            }
        }

        let non_gen_vertices: BTreeSet<VertexId> = all_roots
            .iter()
            .copied()
            .filter(|r| !slots_by_root.contains_key(r) && !gen_vertices.contains(r))
            .collect();

        let mut gen_rules = Vec::new();
        let mut non_gen_rules = Vec::new();
        let mut gen_capture_effects: BTreeMap<usize, u8> = BTreeMap::new();
        let mut gen_called_slots: BTreeSet<usize> = BTreeSet::new();
        let mut gen_called_names: BTreeSet<Name> = BTreeSet::new();
        let mut all_capture_effects: BTreeMap<usize, u8> = BTreeMap::new();
        let mut all_called_slots: BTreeSet<usize> = BTreeSet::new();
        let mut all_called_names: BTreeSet<Name> = BTreeSet::new();

        let add_slot_eff = |map: &mut BTreeMap<usize, u8>, v_raw: VertexId, flags: u8| {
            let v = body_graph.find_vertex(v_raw);
            if let Some(slots) = slots_by_root.get(&v) {
                for &s in slots {
                    *map.entry(s).or_insert(0) |= flags;
                }
            }
        };

        for &u in &all_roots {
            let ud = body_graph.vertices.get(u);
            let u_gen = gen_vertices.contains(&u);

            for &c_raw in ud.children.values() {
                let c = body_graph.find_vertex(c_raw);
                let touches_gen = u_gen || gen_vertices.contains(&c);
                add_slot_eff(&mut all_capture_effects, u, 0);
                add_slot_eff(&mut all_capture_effects, c, eff::MERGE | eff::CLASS);
                if touches_gen {
                    add_slot_eff(&mut gen_capture_effects, u, 0);
                    add_slot_eff(&mut gen_capture_effects, c, eff::MERGE | eff::CLASS);
                }
            }
            for &(lv_raw, _) in &ud.general_lowers {
                let lv = body_graph.find_vertex(lv_raw);
                if lv == u {
                    continue;
                }
                let touches_gen = u_gen || gen_vertices.contains(&lv);
                add_slot_eff(&mut all_capture_effects, lv, eff::UPPER | eff::CLASS);
                add_slot_eff(&mut all_capture_effects, u, eff::LOWER | eff::CLASS);
                if touches_gen {
                    add_slot_eff(&mut gen_capture_effects, lv, eff::UPPER | eff::CLASS);
                    add_slot_eff(&mut gen_capture_effects, u, eff::LOWER | eff::CLASS);
                }
            }
            for &(iv_raw, _) in &ud.as_underscore_lowers {
                let iv = body_graph.find_vertex(iv_raw);
                if iv == u {
                    continue;
                }
                let touches_gen = u_gen || gen_vertices.contains(&iv);
                add_slot_eff(&mut all_capture_effects, u, eff::LOWER | eff::CLASS);
                if touches_gen {
                    add_slot_eff(&mut gen_capture_effects, u, eff::LOWER | eff::CLASS);
                }
            }
            for &(pu_raw, _) in &ud.param_uppers {
                let pu = body_graph.find_vertex(pu_raw);
                if pu == u {
                    continue;
                }
                let touches_gen = u_gen || gen_vertices.contains(&pu);
                add_slot_eff(&mut all_capture_effects, u, eff::UPPER);
                add_slot_eff(&mut all_capture_effects, pu, 0);
                if touches_gen {
                    add_slot_eff(&mut gen_capture_effects, u, eff::UPPER);
                    add_slot_eff(&mut gen_capture_effects, pu, 0);
                }
            }
        }

        for (rule, rvs) in body_ext_rules.into_iter().zip(rule_vertices) {
            record_rule_slot_effects(
                &rule,
                &body_graph,
                &slots_by_root,
                templates,
                env,
                (&mut all_capture_effects, &mut all_called_slots, &mut all_called_names),
            );
            if rvs.iter().any(|v| gen_vertices.contains(v)) {
                record_rule_slot_effects(
                    &rule,
                    &body_graph,
                    &slots_by_root,
                    templates,
                    env,
                    (&mut gen_capture_effects, &mut gen_called_slots, &mut gen_called_names),
                );
                gen_rules.push(rule);
            } else {
                non_gen_rules.push(rule);
            }
        }

        let canon_params = param_vertices
            .into_iter()
            .map(|v| body_graph.find_vertex(v))
            .collect();
        let canon_ret = body_graph.find_vertex(ret_vertex);
        let canon_proxies = capture_proxies
            .into_iter()
            .map(|v| body_graph.find_vertex(v))
            .collect();

        Self {
            body_graph,
            capture_proxies: canon_proxies,
            param_vertices: canon_params,
            ret_vertex: canon_ret,
            gen_vertices,
            non_gen_vertices,
            gen_rules,
            non_gen_rules,
            gen_capture_effects,
            gen_called_slots,
            gen_called_names,
            all_capture_effects,
            all_called_slots,
            all_called_names,
        }
    }
}

fn record_rule_slot_effects(
    rule: &ExtRuleKind,
    body_graph: &ConstraintGraph,
    slots_by_root: &BTreeMap<VertexId, BTreeSet<usize>>,
    templates: &Arena<LambdaId, LambdaScheme>,
    env: &DeclEnv,
    out: (
        &mut BTreeMap<usize, u8>,
        &mut BTreeSet<usize>,
        &mut BTreeSet<Name>,
    ),
) {
    let (effects, called_slots, called_names) = out;
    let mut add_eff = |v_raw: VertexId, flags: u8| {
        let root = body_graph.find_vertex(v_raw);
        if let Some(slots) = slots_by_root.get(&root) {
            for &s in slots {
                *effects.entry(s).or_insert(0) |= flags;
            }
        }
    };
    let mut add_called = |v_raw: VertexId| {
        let root = body_graph.find_vertex(v_raw);
        if let Some(slots) = slots_by_root.get(&root) {
            called_slots.extend(slots.iter().copied());
        }
    };

    match rule {
        ExtRuleKind::MonomorphConnect { source, target, .. }
        | ExtRuleKind::Connect { source, target, .. } => {
            add_eff(*source, eff::UPPER | eff::CLASS);
            add_eff(*target, eff::LOWER | eff::CLASS | eff::MERGE);
        }
        ExtRuleKind::ArgGradeSelect { arg, param, .. }
        | ExtRuleKind::DeclaredConversion { arg, param, .. } => {
            add_eff(*arg, eff::UPPER | eff::CLASS);
            add_eff(*param, eff::LOWER | eff::CLASS | eff::MERGE);
        }
        ExtRuleKind::CalleeApply {
            callee,
            args,
            result,
            ..
        }
        | ExtRuleKind::SchemeInstantiate {
            callee,
            args,
            result,
            ..
        } => {
            add_called(*callee);
            for &a in args {
                add_eff(a, eff::UPPER | eff::CLASS);
            }
            add_eff(*result, eff::LOWER | eff::CLASS | eff::MERGE);
        }
        ExtRuleKind::CandidateSelect {
            candidates,
            args,
            result,
            ..
        } => {
            for &cid in candidates {
                called_names.insert(env.candidates.get(cid).name.clone());
            }
            for &a in args {
                add_eff(a, eff::UPPER | eff::CLASS);
            }
            add_eff(*result, eff::LOWER | eff::CLASS | eff::MERGE);
        }
        ExtRuleKind::MethodCall {
            receiver_place,
            receiver_val,
            method,
            args,
            result,
            ..
        } => {
            called_names.insert(method.clone());
            add_eff(*receiver_place, eff::ANY);
            add_eff(*receiver_val, eff::UPPER | eff::CLASS);
            for &a in args {
                add_eff(a, eff::UPPER | eff::CLASS);
            }
            add_eff(*result, eff::LOWER | eff::CLASS | eff::MERGE);
        }
        ExtRuleKind::FieldAccess {
            base,
            place,
            assign,
            ..
        } => {
            add_eff(*base, eff::UPPER);
            add_eff(*place, eff::ANY);
            if let Some((val, _)) = assign {
                add_eff(*val, eff::UPPER | eff::CLASS);
            }
        }
        ExtRuleKind::TryError {
            err_v,
            return_target,
            ..
        } => {
            add_eff(*err_v, eff::ANY);
            add_eff(*return_target, eff::LOWER | eff::CLASS | eff::MERGE);
        }
        ExtRuleKind::WhereCheck { arg_vertices, .. } => {
            for &v in arg_vertices {
                add_eff(v, eff::UPPER | eff::CLASS);
            }
        }
        ExtRuleKind::MakeClosure {
            lambda,
            captures,
            expr_vertex,
            ..
        } => {
            add_eff(*expr_vertex, eff::LOWER | eff::CLASS | eff::MERGE);
            let inner = templates.get(*lambda);
            called_names.extend(inner.all_called_names.iter().cloned());
            for (&inner_slot, &flags) in &inner.all_capture_effects {
                if let Some(&cv) = captures.get(inner_slot) {
                    add_eff(cv, flags);
                }
            }
            for &inner_slot in &inner.all_called_slots {
                if let Some(&cv) = captures.get(inner_slot) {
                    add_called(cv);
                }
            }
        }
    }
}

/// Live closure `(lambda body, capture map)` in an enclosing graph (`§1.3`, `P2`).
#[derive(Clone, Debug)]
pub struct ClosureData {
    pub lambda: LambdaId,
    pub origin: OriginId,
    pub captures: Vec<VertexId>,
    pub non_gen_map: BTreeMap<VertexId, VertexId>,
    pub non_gen_ret: Option<VertexId>,
    pub effective_capture_effects: BTreeMap<VertexId, u8>,
    pub effective_called_captures: BTreeSet<VertexId>,
}

/// Instantiated generalized parameters and result of a closure (`P3`, `P5`).
#[derive(Clone, Debug)]
pub struct ClosureInstance {
    pub closure: ClosureId,
    pub params: Vec<VertexId>,
    pub result: VertexId,
    pub within: Vec<usize>,
}

/// Per-lower-class observer bucket for `P4` capture dependencies.
#[derive(Clone, Default, Debug)]
pub struct P4Bucket {
    pub closures_in_class: BTreeSet<ClosureId>,
    pub capturing_closures: BTreeSet<ClosureId>,
    pub consumer_tasks: BTreeSet<TaskId>,
}

/// Arena of lambda templates, live closures, `P4` quotient buckets, `P5` closure
/// groups, `P1-2` upper memoization, and `P10` checked requirements.
#[derive(Clone, Default, Debug)]
pub struct ClosureStore {
    pub templates: Arena<LambdaId, LambdaScheme>,
    pub closures: Arena<ClosureId, ClosureData>,
    pub placings: Vec<ClosureId>,
    pub instances: Vec<ClosureInstance>,
    pub closure_calls: BTreeSet<(ClosureId, ClosureId)>,
    pub instantiated_fn_uppers: BTreeSet<(ClosureId, VertexId)>,
    pub p4_buckets: BTreeMap<LowerClassId, P4Bucket>,
    pub task_callers: BTreeMap<TaskId, ClosureId>,
    pub p4_dirty: bool,
    pub guarded_pairs: BTreeSet<(VertexId, TaskId, u8)>,
    pub checked_requirements: BTreeMap<ReqKey, CheckedRequirement>,
    pub unmet_requirements: BTreeSet<ReqKey>,
    pub synthetic_req_origins: BTreeMap<OriginId, ReqKey>,
}

impl ClosureStore {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_template(&mut self, scheme: LambdaScheme) -> LambdaId {
        self.templates.push(scheme)
    }

    pub fn arity(&self, cid: ClosureId) -> usize {
        let lid = self.closures.get(cid).lambda;
        self.templates.get(lid).param_vertices.len()
    }

    pub fn new_placing(&mut self, cid: ClosureId) -> usize {
        self.placings.push(cid);
        self.placings.len() - 1
    }

    pub fn register_p4_scheme_consumer(
        &mut self,
        graph: &mut ConstraintGraph,
        lc_raw: LowerClassId,
        task: TaskId,
        caller: Option<ClosureId>,
    ) {
        let lc = graph.lower_classes.find(lc_raw);
        let rtask = graph.scheduler.find(task);
        if let Some(c) = caller {
            self.task_callers.insert(rtask, c);
        }
        let bucket = self.p4_buckets.entry(lc).or_default();
        bucket.consumer_tasks.insert(rtask);
        if !bucket.closures_in_class.is_empty() {
            self.p4_dirty = true;
            self.flush_quotient_observers(graph);
        }
    }

    /// Computes cyclic strongly connected components over a directed closure call graph.
    fn cyclic_closure_sccs(&self, edges: &BTreeSet<(ClosureId, ClosureId)>) -> Vec<BTreeSet<ClosureId>> {
        let n = self.closures.len();
        if n == 0 || edges.is_empty() {
            return Vec::new();
        }
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for &(u, v) in edges {
            adj[u.index()].push(v.index());
        }
        let mut idx = 0usize;
        let mut indices = vec![None; n];
        let mut lowlink = vec![0usize; n];
        let mut on_stack = vec![false; n];
        let mut stack = Vec::new();
        let mut out = Vec::new();

        #[allow(clippy::too_many_arguments)]
        fn dfs(
            v: usize,
            adj: &[Vec<usize>],
            idx: &mut usize,
            indices: &mut [Option<usize>],
            lowlink: &mut [usize],
            on_stack: &mut [bool],
            stack: &mut Vec<usize>,
            out: &mut Vec<BTreeSet<ClosureId>>,
        ) {
            indices[v] = Some(*idx);
            lowlink[v] = *idx;
            *idx += 1;
            stack.push(v);
            on_stack[v] = true;
            for &w in &adj[v] {
                if indices[w].is_none() {
                    dfs(w, adj, idx, indices, lowlink, on_stack, stack, out);
                    lowlink[v] = lowlink[v].min(lowlink[w]);
                } else if on_stack[w] {
                    lowlink[v] = lowlink[v].min(indices[w].unwrap());
                }
            }
            if Some(lowlink[v]) == indices[v] {
                let mut comp = BTreeSet::new();
                while let Some(w) = stack.pop() {
                    on_stack[w] = false;
                    comp.insert(Arena::<ClosureId, ()>::id_at(w));
                    if w == v {
                        break;
                    }
                }
                let first = *comp.iter().next().unwrap();
                if comp.len() > 1 || adj[first.index()].contains(&first.index()) {
                    out.push(comp);
                }
            }
        }

        for i in 0..n {
            if indices[i].is_none() {
                dfs(
                    i,
                    &adj,
                    &mut idx,
                    &mut indices,
                    &mut lowlink,
                    &mut on_stack,
                    &mut stack,
                    &mut out,
                );
            }
        }
        out
    }

    pub fn recursive_group_of(&self, cid: ClosureId) -> Option<BTreeSet<ClosureId>> {
        self.cyclic_closure_sccs(&self.closure_calls)
            .into_iter()
            .find(|comp| comp.contains(&cid))
    }

    pub fn group_placings(&self, group: &BTreeSet<ClosureId>, within: &[usize]) -> Vec<usize> {
        within
            .iter()
            .copied()
            .filter(|&pid| group.contains(&self.placings[pid]))
            .collect()
    }

    /// Merges instances of the same closure created within one placing of a newly
    /// discovered recursive group (`P5`).
    pub fn share_within_closure_groups(&mut self, graph: &mut ConstraintGraph, origin: OriginId) {
        for idx in 0..self.instances.len() {
            let inst = self.instances[idx].clone();
            let Some(group) = self.recursive_group_of(inst.closure) else {
                continue;
            };
            let parent_within = &inst.within[..inst.within.len().saturating_sub(1)];
            let mine = self.group_placings(&group, parent_within);
            let earlier = self.instances[..idx]
                .iter()
                .find(|other| {
                    other.closure == inst.closure && mine.iter().any(|id| other.within.contains(id))
                })
                .cloned();
            let Some(earlier) = earlier else {
                continue;
            };
            for (&a, &b) in earlier.params.iter().zip(&inst.params) {
                graph.unite_vertices(a, b, origin);
            }
            graph.unite_vertices(earlier.result, inst.result, origin);
        }
    }

    /// Synchronizes `P4` capture guards and `P5` recursive-instance guards
    /// after lower-bound equivalence classes unite (`S2-1`).
    pub fn flush_quotient_observers(&mut self, graph: &mut ConstraintGraph) {
        let merges = mem::take(&mut graph.lower_merges);
        for (kept_raw, absorbed) in merges {
            let kept = graph.lower_classes.find(kept_raw);
            if kept == absorbed {
                continue;
            }
            if let Some(abs_bucket) = self.p4_buckets.remove(&absorbed) {
                let had_p4 = !abs_bucket.closures_in_class.is_empty()
                    || !abs_bucket.capturing_closures.is_empty()
                    || !abs_bucket.consumer_tasks.is_empty();
                let dst = self.p4_buckets.entry(kept).or_default();
                dst.closures_in_class.extend(abs_bucket.closures_in_class);
                dst.capturing_closures.extend(abs_bucket.capturing_closures);
                dst.consumer_tasks.extend(abs_bucket.consumer_tasks);
                if had_p4
                    && (!dst.closures_in_class.is_empty() || !dst.capturing_closures.is_empty())
                {
                    self.p4_dirty = true;
                }
            }
        }

        if !self.p4_dirty {
            return;
        }
        self.p4_dirty = false;

        // Fixpoint transitive capture propagation (`P4`).
        loop {
            let mut grew = false;
            for bucket in self.p4_buckets.values() {
                if bucket.closures_in_class.is_empty() || bucket.capturing_closures.is_empty() {
                    continue;
                }
                let mut inner_effs: BTreeMap<VertexId, u8> = BTreeMap::new();
                let mut inner_called: BTreeSet<VertexId> = BTreeSet::new();
                for &inner in &bucket.closures_in_class {
                    let ic = self.closures.get(inner);
                    for (&v, &f) in &ic.effective_capture_effects {
                        *inner_effs.entry(v).or_insert(0) |= f;
                    }
                    inner_called.extend(ic.effective_called_captures.iter().copied());
                }
                if inner_effs.is_empty() && inner_called.is_empty() {
                    continue;
                }
                for &outer in &bucket.capturing_closures {
                    let oc = self.closures.get_mut(outer);
                    for (&v, &f) in &inner_effs {
                        match oc.effective_capture_effects.entry(v) {
                            std::collections::btree_map::Entry::Vacant(vac) => {
                                vac.insert(f);
                                grew = true;
                            }
                            std::collections::btree_map::Entry::Occupied(mut occ) => {
                                if (*occ.get() | f) != *occ.get() {
                                    *occ.get_mut() |= f;
                                    grew = true;
                                }
                            }
                        }
                    }
                    for &cv in &inner_called {
                        if oc.effective_called_captures.insert(cv) {
                            grew = true;
                        }
                    }
                }
            }
            if !grew {
                break;
            }
        }

        const SUBTREE_TAG: u8 = 16;
        const CALLED_TAG: u8 = 32;

        let mut guards_to_wire: Vec<(VertexId, TaskId, u8)> = Vec::new();
        let mut called_to_wire: Vec<(VertexId, TaskId)> = Vec::new();
        let mut potential_calls = self.closure_calls.clone();

        for bucket in self.p4_buckets.values_mut() {
            bucket.consumer_tasks.retain(|&t| !graph.scheduler.is_done(t));
            if bucket.closures_in_class.is_empty() {
                continue;
            }
            for &outer in &bucket.capturing_closures {
                for &inner in &bucket.closures_in_class {
                    potential_calls.insert((outer, inner));
                }
            }
            for &rtask_raw in &bucket.consumer_tasks {
                let rtask = graph.scheduler.find(rtask_raw);
                if let Some(&caller) = self.task_callers.get(&rtask) {
                    for &cid in &bucket.closures_in_class {
                        potential_calls.insert((caller, cid));
                    }
                }
                for &cid in &bucket.closures_in_class {
                    let cdata = self.closures.get(cid);
                    for (&cap_raw, &flags) in &cdata.effective_capture_effects {
                        let cap = graph.find_vertex(cap_raw);
                        if self.guarded_pairs.insert((cap, rtask, flags | SUBTREE_TAG)) {
                            guards_to_wire.push((cap, rtask, flags));
                        }
                    }
                    for &called_raw in &cdata.effective_called_captures {
                        let called = graph.find_vertex(called_raw);
                        if self.guarded_pairs.insert((called, rtask, CALLED_TAG)) {
                            called_to_wire.push((called, rtask));
                        }
                    }
                    if let Some(ng_ret_raw) = cdata.non_gen_ret {
                        let ng_ret = graph.find_vertex(ng_ret_raw);
                        let flags = eff::UPPER | eff::CLASS;
                        if self
                            .guarded_pairs
                            .insert((ng_ret, rtask, flags | SUBTREE_TAG))
                        {
                            guards_to_wire.push((ng_ret, rtask, flags));
                        }
                    }
                }
            }
        }

        // `P5`: Guard existing instances of recursive closure SCCs against pending
        // calls inside the same SCC that may share or merge their vertices.
        if !self.instances.is_empty() {
            let cyclic_sccs = self.cyclic_closure_sccs(&potential_calls);
            for scc in cyclic_sccs {
                let mut open_scc_tasks = Vec::new();
                for bucket in self.p4_buckets.values() {
                    if bucket.closures_in_class.iter().any(|c| scc.contains(c)) {
                        for &t_raw in &bucket.consumer_tasks {
                            let t = graph.scheduler.find(t_raw);
                            if !graph.scheduler.is_done(t) {
                                open_scc_tasks.push(t);
                            }
                        }
                    }
                }
                if open_scc_tasks.is_empty() {
                    continue;
                }
                for inst in &self.instances {
                    if !scc.contains(&inst.closure) {
                        continue;
                    }
                    for &rtask in &open_scc_tasks {
                        for &p_raw in &inst.params {
                            let p = graph.find_vertex(p_raw);
                            let pf = eff::LOWER | eff::CLASS;
                            if self.guarded_pairs.insert((p, rtask, pf | SUBTREE_TAG)) {
                                guards_to_wire.push((p, rtask, pf));
                            }
                        }
                        let r = graph.find_vertex(inst.result);
                        if self.guarded_pairs.insert((r, rtask, eff::ANY | SUBTREE_TAG)) {
                            guards_to_wire.push((r, rtask, eff::ANY));
                        }
                    }
                }
            }
        }

        for (v, rtask, flags) in guards_to_wire {
            graph.reach_effect(v, flags, rtask);
        }
        for (called, rtask) in called_to_wire {
            if graph.constructor_of(called) != ConstructorState::Some(Constructor::Scheme) {
                graph.guard_subtree_lower(called, rtask);
                graph.guard_subtree_upper(called, rtask);
            }
            if graph.constructor_of(called) == ConstructorState::Undecided
                && !graph.vertices.get(called).has_explicit_head
            {
                if graph.vertices.get(called).domain.kind == VertexKind::TypeVertex {
                    graph.mark_effect(called, eff::MERGE | eff::CLASS, rtask);
                } else {
                    graph
                        .vertices
                        .get_mut(called)
                        .callee_apply_guards
                        .push(rtask);
                    graph.mark_effect(called, eff::CLASS, rtask);
                }
            }
        }
    }
}

/// Emits closure creation (`|p1, ..| body`) onto `expr_vertex` (`P2-2`, `P4`, `P5`).
pub fn emit_make_closure(
    solver: &mut Solver<'_>,
    lambda: LambdaId,
    captures: Vec<VertexId>,
    expr_vertex: VertexId,
    origin: OriginId,
) {
    if let Some(ref mut list) = solver.recording_ext_rules {
        list.push(ExtRuleKind::MakeClosure {
            lambda,
            captures,
            expr_vertex,
            origin,
        });
        return;
    }

    let expr_root = solver.graph.find_vertex(expr_vertex);
    let enclosing_scope = solver.graph.vertices.get(expr_root).scope;
    let canon_captures: Vec<VertexId> = captures
        .into_iter()
        .map(|v| solver.graph.find_vertex(v))
        .collect();

    let scheme = solver.closures.templates.get(lambda).clone();
    let mut effective_capture_effects: BTreeMap<VertexId, u8> = BTreeMap::new();
    let mut effective_called_captures: BTreeSet<VertexId> = BTreeSet::new();

    for (&slot, &flags) in &scheme.gen_capture_effects {
        if let Some(&cv) = canon_captures.get(slot) {
            *effective_capture_effects.entry(cv).or_insert(0) |= flags;
        }
    }
    for &slot in &scheme.gen_called_slots {
        if let Some(&cv) = canon_captures.get(slot) {
            effective_called_captures.insert(cv);
        }
    }
    if !scheme.gen_called_names.is_empty() {
        for (&scid, (sparams, sret)) in &solver.shared_candidates {
            if scheme
                .gen_called_names
                .contains(&solver.env.candidates.get(scid).name)
            {
                for &sp in sparams {
                    *effective_capture_effects
                        .entry(solver.graph.find_vertex(sp))
                        .or_insert(0) |= eff::ANY;
                }
                *effective_capture_effects
                    .entry(solver.graph.find_vertex(*sret))
                    .or_insert(0) |= eff::ANY;
            }
        }
    }

    let mut all_captured_vs: BTreeSet<VertexId> =
        effective_capture_effects.keys().copied().collect();
    all_captured_vs.extend(effective_called_captures.iter().copied());

    let cid = solver.closures.closures.push(ClosureData {
        lambda,
        origin,
        captures: canon_captures.clone(),
        non_gen_map: BTreeMap::new(),
        non_gen_ret: None,
        effective_capture_effects,
        effective_called_captures,
    });

    let mut vmap: BTreeMap<VertexId, VertexId> = BTreeMap::new();
    for (&proxy, &cap_v) in scheme.capture_proxies.iter().zip(&canon_captures) {
        vmap.insert(proxy, cap_v);
    }

    // Replay `P2-2` non-generalized body subgraph once into the enclosing graph
    // as a placing of `cid` (`P5`).
    if !scheme.non_gen_vertices.is_empty()
        || !scheme.non_gen_rules.is_empty()
        || has_partition_edges(&scheme, false)
    {
        let own = solver.closures.new_placing(cid);
        solver.current_ctx.chain.push((cid, own));
        solver.begin_placing();
        let (scope_map, brand_map) = build_scope_and_brand_maps(solver, &scheme, enclosing_scope);
        materialize_partition_vertices(
            solver,
            &scheme,
            &scheme.non_gen_vertices,
            &mut vmap,
            &scope_map,
            &brand_map,
        );
        replay_partition_edges_and_rules(solver, &scheme, false, &vmap);
        solver.end_placing();
        solver.current_ctx.chain.pop();
    }

    let mut non_gen_map = BTreeMap::new();
    for &ngv in &scheme.non_gen_vertices {
        if let Some(&mapped) = vmap.get(&ngv) {
            non_gen_map.insert(ngv, mapped);
        }
    }
    let non_gen_ret = non_gen_map.get(&scheme.ret_vertex).copied();
    let cdata = solver.closures.closures.get_mut(cid);
    cdata.non_gen_map = non_gen_map;
    cdata.non_gen_ret = non_gen_ret;

    solver
        .graph
        .write_head(expr_root, Head::Scheme(BTreeSet::from([cid])), origin);

    let expr_lc = solver.graph.find_lower_class(expr_root);
    solver
        .closures
        .p4_buckets
        .entry(expr_lc)
        .or_default()
        .closures_in_class
        .insert(cid);
    for cap_v in all_captured_vs {
        let cap_lc = solver.graph.find_lower_class(cap_v);
        solver
            .closures
            .p4_buckets
            .entry(cap_lc)
            .or_default()
            .capturing_closures
            .insert(cid);
    }
    solver.closures.p4_dirty = true;
    solver.closures.flush_quotient_observers(solver.graph);
}

/// Instantiates `cid` for a `P3` scheme call or `P1-2` `Fn` upper bound,
/// sharing instances within recursive closure binding groups (`P5`).
pub fn instantiate_closure_for_call(
    solver: &mut Solver<'_>,
    cid: ClosureId,
    args: &[VertexId],
    result: VertexId,
    origin: OriginId,
) {
    let arity = solver.closures.arity(cid);
    let cdata = solver.closures.closures.get(cid).clone();
    if arity != args.len() {
        solver.emit_contextual_refusal(
            Refusal {
                kind: RefusalKind::Unassignable,
                site: origin,
                causes: BTreeSet::from([origin, cdata.origin]),
                detail: format!(
                    "closure expects {arity} arguments, got {} (P3, P1-2)",
                    args.len()
                ),
            },
            false,
        );
        return;
    }

    if let Some(&(caller_cid, _)) = solver.current_ctx.chain.last()
        && solver.closures.closure_calls.insert((caller_cid, cid))
    {
        solver
            .closures
            .share_within_closure_groups(solver.graph, origin);
        solver.closures.p4_dirty = true;
    }

    let chain_ids: Vec<usize> = solver.current_ctx.chain.iter().map(|&(_, id)| id).collect();
    let shared = solver.closures.recursive_group_of(cid).and_then(|group| {
        let anchors = solver.closures.group_placings(&group, &chain_ids);
        solver
            .closures
            .instances
            .iter()
            .find(|i| i.closure == cid && anchors.iter().any(|a| i.within.contains(a)))
            .map(|i| (i.params.clone(), i.result))
    });

    let (params, body_result) = match shared {
        Some(existing) => existing,
        None => {
            let call_scope = solver
                .graph
                .vertices
                .get(solver.graph.find_vertex(result))
                .scope;
            let scheme = solver.closures.templates.get(cdata.lambda).clone();
            let mut vmap: BTreeMap<VertexId, VertexId> = BTreeMap::new();
            for (&proxy, &cap_v) in scheme.capture_proxies.iter().zip(&cdata.captures) {
                vmap.insert(proxy, solver.graph.find_vertex(cap_v));
            }
            for (&ngv, &mapped) in &cdata.non_gen_map {
                vmap.insert(ngv, solver.graph.find_vertex(mapped));
            }

            let (scope_map, brand_map) = build_scope_and_brand_maps(solver, &scheme, call_scope);
            materialize_partition_vertices(
                solver,
                &scheme,
                &scheme.gen_vertices,
                &mut vmap,
                &scope_map,
                &brand_map,
            );

            let inst_params: Vec<VertexId> =
                scheme.param_vertices.iter().map(|pv| vmap[pv]).collect();
            let inst_ret = vmap[&scheme.ret_vertex];

            let own = solver.closures.new_placing(cid);
            let within: Vec<usize> = chain_ids.into_iter().chain([own]).collect();
            solver.closures.instances.push(ClosureInstance {
                closure: cid,
                params: inst_params.clone(),
                result: inst_ret,
                within,
            });
            solver.closures.p4_dirty = true;

            solver.current_ctx.chain.push((cid, own));
            solver.begin_placing();
            replay_partition_edges_and_rules(solver, &scheme, true, &vmap);
            solver.end_placing();
            solver.current_ctx.chain.pop();

            (inst_params, inst_ret)
        }
    };

    for (&arg, &param) in args.iter().zip(&params) {
        solver.emit_value_to_target(arg, param, origin);
    }
    solver.emit_value_to_target(body_result, result, origin);
    solver.closures.flush_quotient_observers(solver.graph);
}

fn build_scope_and_brand_maps(
    solver: &mut Solver<'_>,
    scheme: &LambdaScheme,
    base_scope: ScopeId,
) -> (BTreeMap<ScopeId, ScopeId>, BTreeMap<BrandId, BrandId>) {
    let mut scope_map = BTreeMap::new();
    scope_map.insert(scheme.body_graph.scopes.root(), base_scope);
    for idx in 1..scheme.body_graph.scopes.scope_count() {
        let sid = Arena::<ScopeId, ()>::id_at(idx);
        let parent_sid = scheme
            .body_graph
            .scopes
            .parent(sid)
            .expect("non-root scope has parent");
        let mapped_parent = scope_map[&parent_sid];
        scope_map.insert(sid, solver.graph.scopes.child(mapped_parent));
    }

    let mut brand_map = BTreeMap::new();
    for b_idx in 0..scheme.body_graph.scopes.brand_count() {
        let bid = Arena::<BrandId, ()>::id_at(b_idx);
        let orig_b_scope = scheme.body_graph.scopes.brand_scope(bid);
        let mapped_b_scope = scope_map[&orig_b_scope];
        brand_map.insert(bid, solver.graph.scopes.new_brand(mapped_b_scope));
    }

    (scope_map, brand_map)
}

fn materialize_partition_vertices(
    solver: &mut Solver<'_>,
    scheme: &LambdaScheme,
    vertices: &BTreeSet<VertexId>,
    vmap: &mut BTreeMap<VertexId, VertexId>,
    scope_map: &BTreeMap<ScopeId, ScopeId>,
    brand_map: &BTreeMap<BrandId, BrandId>,
) {
    for &v in vertices {
        if vmap.contains_key(&v) {
            continue;
        }
        let vd = scheme.body_graph.vertices.get(v);
        let mapped_scope = scope_map[&vd.scope];
        let nv = solver
            .graph
            .new_vertex(mapped_scope, vd.domain.kind, vd.primary_origin);
        for (dc, orig) in &vd.domain.entries {
            let mapped_dc = match dc {
                DomainConstraint::BrandScope(s) => DomainConstraint::BrandScope(scope_map[s]),
                other => other.clone(),
            };
            solver.graph.add_domain(nv, mapped_dc, *orig);
        }
        for (head, origins) in &vd.written_heads {
            let mapped_head = match head {
                Head::Brand(b) => Head::Brand(brand_map[b]),
                other => other.clone(),
            };
            for &orig in origins {
                solver.graph.write_head(nv, mapped_head.clone(), orig);
            }
        }
        vmap.insert(v, nv);
    }
}

fn replay_partition_edges_and_rules(
    solver: &mut Solver<'_>,
    scheme: &LambdaScheme,
    is_gen_pass: bool,
    vmap: &BTreeMap<VertexId, VertexId>,
) {
    let roots = scheme.body_graph.vertices.roots();
    for u in roots {
        let Some(&mu) = vmap.get(&u) else {
            continue;
        };
        let ud = scheme.body_graph.vertices.get(u);
        let u_gen = scheme.gen_vertices.contains(&u);

        for (key, &c_raw) in &ud.children {
            let c = scheme.body_graph.find_vertex(c_raw);
            let touches_gen = u_gen || scheme.gen_vertices.contains(&c);
            if touches_gen == is_gen_pass
                && let Some(&mc) = vmap.get(&c)
            {
                solver
                    .graph
                    .link_parent_child(mu, key.clone(), mc, ud.primary_origin);
            }
        }

        for &(lv_raw, orig) in &ud.general_lowers {
            let lv = scheme.body_graph.find_vertex(lv_raw);
            if lv == u {
                continue;
            }
            let touches_gen = u_gen || scheme.gen_vertices.contains(&lv);
            if touches_gen == is_gen_pass
                && let Some(&mlv) = vmap.get(&lv)
            {
                solver.graph.record_general_lower(mlv, mu, orig);
            }
        }

        for &(iv_raw, orig) in &ud.as_underscore_lowers {
            let iv = scheme.body_graph.find_vertex(iv_raw);
            if iv == u {
                continue;
            }
            let touches_gen = u_gen || scheme.gen_vertices.contains(&iv);
            if touches_gen == is_gen_pass
                && let Some(&miv) = vmap.get(&iv)
            {
                solver.graph.record_as_underscore(miv, mu, orig);
            }
        }

        for &(pu_raw, orig) in &ud.param_uppers {
            let pu = scheme.body_graph.find_vertex(pu_raw);
            if pu == u {
                continue;
            }
            let touches_gen = u_gen || scheme.gen_vertices.contains(&pu);
            if touches_gen == is_gen_pass
                && let Some(&mpu) = vmap.get(&pu)
            {
                solver.record_param_upper(mu, mpu, orig);
            }
        }
    }

    let rules = if is_gen_pass {
        &scheme.gen_rules
    } else {
        &scheme.non_gen_rules
    };
    for rule in rules {
        rule.instantiate(solver, vmap);
    }
}

fn has_partition_edges(scheme: &LambdaScheme, is_gen_pass: bool) -> bool {
    scheme.body_graph.vertices.roots().into_iter().any(|u| {
        let ud = scheme.body_graph.vertices.get(u);
        let u_gen = scheme.gen_vertices.contains(&u);
        ud.children.values().any(|&c| {
            (u_gen || scheme.gen_vertices.contains(&scheme.body_graph.find_vertex(c)))
                == is_gen_pass
        }) || ud.general_lowers.iter().any(|&(lv, _)| {
            let lv = scheme.body_graph.find_vertex(lv);
            lv != u && (u_gen || scheme.gen_vertices.contains(&lv)) == is_gen_pass
        }) || ud.as_underscore_lowers.iter().any(|&(iv, _)| {
            let iv = scheme.body_graph.find_vertex(iv);
            iv != u && (u_gen || scheme.gen_vertices.contains(&iv)) == is_gen_pass
        }) || ud.param_uppers.iter().any(|&(pu, _)| {
            let pu = scheme.body_graph.find_vertex(pu);
            pu != u && (u_gen || scheme.gen_vertices.contains(&pu)) == is_gen_pass
        })
    })
}

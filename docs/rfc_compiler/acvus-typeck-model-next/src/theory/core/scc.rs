//! Unified strongly connected component resolution (`S9-1`, `S9-2`, `S9-3`, `S7`, `S4`).

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::Head;
use crate::store::id::Arena;
use crate::theory::core::CoreDelegate;
use crate::theory::core::graph::{
    ConstraintGraph, ConstructorState, CoreRuleKind, ExtRuleId, TaskId, TaskKind, VertexDecision,
    VertexId,
};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum S9Node {
    Dec(VertexId),
    Task(TaskId),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum S9DepKind {
    Lower,
    Upper,
    Structure,
    Other,
}

impl ConstraintGraph {
    /// Global `S9-1` equivalence merge across the full `S5` dependency graph (`S9-1(a)`, `S9-1(b)`).
    /// Merging evaluates neither properties nor rules, so it applies to every qualifying
    /// cyclic component regardless of external dependencies or `S7` knot membership.
    pub(crate) fn merge_all_s9_1_components(&mut self) -> bool {
        let mut nodes: Vec<S9Node> = Vec::new();
        let mut dec_idx: BTreeMap<VertexId, usize> = BTreeMap::new();
        let mut dec_task_indices: BTreeMap<TaskId, Vec<usize>> = BTreeMap::new();

        for v in self.vertices.roots() {
            if matches!(self.vertices.get(v).decision, VertexDecision::Undecided) {
                let idx = nodes.len();
                nodes.push(S9Node::Dec(v));
                dec_idx.insert(v, idx);
                let dt = self.scheduler.find(self.vertices.get(v).decision_task);
                dec_task_indices.entry(dt).or_default().push(idx);
            }
        }
        if dec_idx.len() < 2 {
            return false;
        }

        let mut task_idx: BTreeMap<TaskId, usize> = BTreeMap::new();
        for raw_i in 0..self.task_kinds.len() {
            let tid = Arena::<TaskId, TaskKind>::id_at(raw_i);
            let canon = self.scheduler.find(tid);
            if canon != tid || self.scheduler.is_done(canon) {
                continue;
            }
            match *self.task_kinds.get(canon) {
                TaskKind::Decision(_) => continue,
                TaskKind::CoreRule(cid)
                    if matches!(
                        self.core_rules.get(cid).kind,
                        CoreRuleKind::StructuralProp { .. }
                    ) =>
                {
                    continue;
                }
                _ => {}
            }
            let idx = nodes.len();
            nodes.push(S9Node::Task(canon));
            task_idx.insert(canon, idx);
        }

        let mut adj: Vec<Vec<(usize, S9DepKind)>> = vec![Vec::new(); nodes.len()];
        for (idx, &node) in nodes.iter().enumerate() {
            match node {
                S9Node::Dec(v) => {
                    let vd = self.vertices.get(v);
                    let lowers_bottom = vd
                        .general_lowers
                        .iter()
                        .chain(&vd.as_underscore_lowers)
                        .all(|&(lv_raw, _)| {
                            let lv = self.find_vertex(lv_raw);
                            lv == v
                                || matches!(
                                    self.vertices.get(lv).decision,
                                    VertexDecision::Decided {
                                        head: Head::Never,
                                        ..
                                    }
                                )
                        });
                    let has_open_lower_guard = vd
                        .self_lower_guards
                        .iter()
                        .any(|&g| !self.scheduler.is_done(g));
                    let reads_uppers =
                        vd.written_heads.is_empty() && lowers_bottom && !has_open_lower_guard;

                    let guard_iter = vd.self_lower_guards.iter().chain(
                        if reads_uppers {
                            vd.self_upper_guards.as_slice()
                        } else {
                            &[]
                        },
                    );
                    let mut seen_guards = BTreeSet::new();
                    for &g_raw in guard_iter {
                        let g = self.scheduler.find(g_raw);
                        if self.scheduler.is_done(g) || !seen_guards.insert(g) {
                            continue;
                        }
                        if let TaskKind::CoreRule(cid) = *self.task_kinds.get(g)
                            && let CoreRuleKind::StructuralProp { lower, upper, .. } =
                                self.core_rules.get(cid).kind
                        {
                            for ep_raw in [lower, upper] {
                                let ep = self.find_vertex(ep_raw);
                                if ep != v
                                    && let Some(&ep_i) = dec_idx.get(&ep)
                                {
                                    adj[idx].push((ep_i, S9DepKind::Structure));
                                }
                            }
                        } else if let Some(&ti) = task_idx.get(&g) {
                            adj[idx].push((ti, S9DepKind::Other));
                        }
                    }

                    for &(p_raw, _, _) in &vd.parents {
                        let p = self.find_vertex(p_raw);
                        if p != v
                            && let Some(&pi) = dec_idx.get(&p)
                        {
                            adj[idx].push((pi, S9DepKind::Other));
                        }
                    }
                    for &(lv_raw, _) in &vd.general_lowers {
                        let lv = self.find_vertex(lv_raw);
                        if lv != v
                            && let Some(&li) = dec_idx.get(&lv)
                        {
                            adj[idx].push((li, S9DepKind::Lower));
                        }
                    }
                    for &(iv_raw, _) in &vd.as_underscore_lowers {
                        let iv = self.find_vertex(iv_raw);
                        if iv != v
                            && let Some(&ii) = dec_idx.get(&iv)
                        {
                            adj[idx].push((ii, S9DepKind::Other));
                        }
                    }
                    if reads_uppers {
                        for &(uv_raw, _) in &vd.general_uppers {
                            let uv = self.find_vertex(uv_raw);
                            if uv != v
                                && let Some(&ui) = dec_idx.get(&uv)
                            {
                                adj[idx].push((ui, S9DepKind::Upper));
                            }
                        }
                        for &(pu_raw, _) in &vd.param_uppers {
                            let pu = self.find_vertex(pu_raw);
                            if pu != v
                                && let Some(&pui) = dec_idx.get(&pu)
                            {
                                adj[idx].push((pui, S9DepKind::Other));
                            }
                        }
                    }
                }
                S9Node::Task(t) => {
                    for dep in self.scheduler.open_deps_of(t) {
                        match *self.task_kinds.get(dep) {
                            TaskKind::Decision(_) => {
                                if let Some(dis) = dec_task_indices.get(&dep) {
                                    for &di in dis {
                                        adj[idx].push((di, S9DepKind::Other));
                                    }
                                }
                            }
                            TaskKind::CoreRule(cid)
                                if matches!(
                                    self.core_rules.get(cid).kind,
                                    CoreRuleKind::StructuralProp { .. }
                                ) =>
                            {
                                let CoreRuleKind::StructuralProp { lower, upper, .. } =
                                    self.core_rules.get(cid).kind
                                else {
                                    unreachable!();
                                };
                                for ep_raw in [lower, upper] {
                                    let ep = self.find_vertex(ep_raw);
                                    if let Some(&ei) = dec_idx.get(&ep) {
                                        adj[idx].push((ei, S9DepKind::Other));
                                    }
                                }
                            }
                            _ => {
                                if let Some(&ti) = task_idx.get(&dep) {
                                    adj[idx].push((ti, S9DepKind::Other));
                                }
                            }
                        }
                    }
                }
            }
        }

        let sccs = tarjan_sccs(&adj);
        let mut any_merged = false;
        for comp in sccs {
            if comp.len() < 2 {
                continue;
            }
            let comp_set: BTreeSet<usize> = comp.iter().copied().collect();
            let has_edge = |from: usize, to: usize, want: S9DepKind| -> bool {
                adj[from]
                    .iter()
                    .any(|&(dst, k)| dst == to && k == want)
            };

            let mergeable = comp.iter().all(|&i| {
                let S9Node::Dec(vi_raw) = nodes[i] else {
                    return false;
                };
                let vi = self.find_vertex(vi_raw);
                adj[i].iter().all(|&(j, kind)| {
                    if j == i || !comp_set.contains(&j) {
                        return true;
                    }
                    let S9Node::Dec(vj_raw) = nodes[j] else {
                        return false;
                    };
                    let vj = self.find_vertex(vj_raw);
                    match kind {
                        S9DepKind::Lower => true,
                        S9DepKind::Upper => has_edge(j, i, S9DepKind::Lower),
                        S9DepKind::Structure => {
                            self.vertices.get(vi).written_heads.is_empty()
                                && self.vertices.get(vj).written_heads.is_empty()
                        }
                        S9DepKind::Other => false,
                    }
                })
            });
            if !mergeable {
                continue;
            }

            let vs: Vec<VertexId> = comp
                .iter()
                .filter_map(|&i| match nodes[i] {
                    S9Node::Dec(v) => Some(v),
                    S9Node::Task(_) => None,
                })
                .collect();
            let first = vs[0];
            let orig = self.vertices.get(self.find_vertex(first)).primary_origin;
            for &w_raw in &vs[1..] {
                let f = self.find_vertex(first);
                let w = self.find_vertex(w_raw);
                if f != w {
                    let pair_orig = self
                        .vertices
                        .get(w)
                        .general_lowers
                        .iter()
                        .find(|&&(lv, _)| self.find_vertex(lv) == f)
                        .or_else(|| {
                            self.vertices
                                .get(f)
                                .general_lowers
                                .iter()
                                .find(|&&(lv, _)| self.find_vertex(lv) == w)
                        })
                        .map_or(orig, |&(_, o)| o);
                    self.unite_vertices(f, w, pair_orig);
                    any_merged = true;
                }
            }
            if any_merged {
                return true;
            }
        }
        false
    }

    /// Fast non-evaluating resolution of a ready cyclic strongly connected component via
    /// `S4` (failure absorption) or `S7` (occurs knot).
    pub(crate) fn try_absorb_or_merge_scc<D>(&mut self, members: &[TaskId], delegate: &mut D) -> bool
    where
        D: CoreDelegate,
    {
        let scc_set: BTreeSet<TaskId> = members
            .iter()
            .map(|&t| self.scheduler.find(t))
            .filter(|&t| !self.scheduler.is_done(t))
            .collect();
        if scc_set.is_empty() {
            return true;
        }
        if self.scc_has_failed_participant(&scc_set, delegate) {
            self.mark_scc_failed(&scc_set, delegate);
            return true;
        }
        if self.is_pure_occurs_knot_scc(&scc_set) {
            let knot_tasks: Vec<(VertexId, TaskId)> = scc_set
                .iter()
                .filter_map(|&t| match *self.task_kinds.get(t) {
                    TaskKind::Decision(v_raw) => {
                        let v = self.find_vertex(v_raw);
                        self.is_in_knot(v).then_some((v, t))
                    }
                    _ => None,
                })
                .collect();
            for (v, kt) in knot_tasks {
                self.decide_occurs_knot(v, kt, false);
            }
            self.mark_scc_failed(&scc_set, delegate);
            return true;
        }
        false
    }

    fn is_pure_occurs_knot_scc(&self, scc_set: &BTreeSet<TaskId>) -> bool {
        let mut has_knot_dec = false;
        for &t in scc_set {
            match *self.task_kinds.get(t) {
                TaskKind::Decision(v_raw) => {
                    if !self.is_in_knot(v_raw) {
                        return false;
                    }
                    has_knot_dec = true;
                }
                TaskKind::Complete(v_raw) => {
                    if !self.is_in_knot(v_raw) {
                        return false;
                    }
                }
                TaskKind::CoreRule(_) => {}
                TaskKind::Constructor(_) | TaskKind::ExtRule(_) => return false,
            }
        }
        has_knot_dec
    }

    /// Evaluates a deferred cyclic strongly connected component via Stage-2 `S7`,
    /// `S9-2` (finite alternative elimination), or `S9-3` (deadlock refusal).
    pub(crate) fn resolve_s9_2_or_deadlock<D>(&mut self, members: &[TaskId], delegate: &mut D)
    where
        D: CoreDelegate,
    {
        if self.try_absorb_or_merge_scc(members, delegate) {
            return;
        }
        let scc_set: BTreeSet<TaskId> = members
            .iter()
            .map(|&t| self.scheduler.find(t))
            .filter(|&t| !self.scheduler.is_done(t))
            .collect();
        if scc_set.is_empty() {
            return;
        }

        if self.try_establish_stage2_s7_uppers(&scc_set) {
            let remaining: Vec<TaskId> = scc_set
                .iter()
                .copied()
                .filter(|&t| !self.scheduler.is_done(t))
                .collect();
            self.scheduler.requeue_open(&remaining);
            return;
        }

        let ext_rules: Vec<(ExtRuleId, TaskId)> = scc_set
            .iter()
            .filter_map(|&t| match *self.task_kinds.get(t) {
                TaskKind::ExtRule(eid) if !delegate.is_ext_rule_done(eid) => Some((eid, t)),
                _ => None,
            })
            .collect();

        let mut any_resolved = false;
        for (eid, rtask) in ext_rules {
            if delegate.try_partial_eval_ext_rule(self, eid, rtask, &scc_set) {
                self.scheduler.mark_done(rtask);
                any_resolved = true;
            }
        }
        if any_resolved {
            let remaining: Vec<TaskId> = scc_set
                .iter()
                .copied()
                .filter(|&t| !self.scheduler.is_done(t))
                .collect();
            self.scheduler.requeue_open(&remaining);
            return;
        }

        let mut causes = BTreeSet::new();
        let mut primary_site = None;
        for &t in &scc_set {
            match *self.task_kinds.get(t) {
                TaskKind::Constructor(lc) => {
                    let lc = self.lower_classes.find(lc);
                    let o = self.lower_classes.get(lc).primary_origin;
                    primary_site.get_or_insert(o);
                    causes.insert(o);
                }
                TaskKind::Decision(v) | TaskKind::Complete(v) => {
                    let v = self.find_vertex(v);
                    let o = self.vertices.get(v).primary_origin;
                    primary_site.get_or_insert(o);
                    causes.insert(o);
                }
                TaskKind::CoreRule(cid) => {
                    let (CoreRuleKind::StructuralProp { origin, .. }
                    | CoreRuleKind::AsUnderscoreProp { origin, .. }) = self.core_rules.get(cid).kind;
                    primary_site = Some(origin);
                    causes.insert(origin);
                }
                TaskKind::ExtRule(eid) => {
                    let o = delegate.ext_rule_origin(eid);
                    primary_site = Some(o);
                    causes.insert(o);
                }
            }
        }
        let site = primary_site.expect("non-empty SCC has an origin");
        self.emit_refusal(Refusal {
            kind: RefusalKind::Deadlock,
            site,
            causes,
            detail: "dependency strongly connected component deadlocked (S9-3)".to_owned(),
        });
        self.mark_scc_failed(&scc_set, delegate);
    }

    fn scc_has_failed_participant<D>(&self, scc_set: &BTreeSet<TaskId>, delegate: &D) -> bool
    where
        D: CoreDelegate,
    {
        scc_set.iter().any(|&t| match *self.task_kinds.get(t) {
            TaskKind::Constructor(lc) => {
                let lc = self.lower_classes.find(lc);
                self.lower_classes.get(lc).failed || self.lower_classes.get(lc).sources.len() >= 2
            }
            TaskKind::Decision(v) | TaskKind::Complete(v) => {
                let v = self.find_vertex(v);
                matches!(self.vertices.get(v).decision, VertexDecision::Failed)
            }
            TaskKind::CoreRule(cid) => match self.core_rules.get(cid).kind {
                CoreRuleKind::StructuralProp { lower, upper, .. } => {
                    matches!(
                        self.vertices.get(self.find_vertex(lower)).decision,
                        VertexDecision::Failed
                    ) || matches!(
                        self.vertices.get(self.find_vertex(upper)).decision,
                        VertexDecision::Failed
                    )
                }
                CoreRuleKind::AsUnderscoreProp { operand, .. } => matches!(
                    self.vertices.get(self.find_vertex(operand)).decision,
                    VertexDecision::Failed
                ),
            },
            TaskKind::ExtRule(eid) => delegate.ext_rule_has_failed_input(self, eid),
        })
    }

    fn mark_scc_failed<D>(&mut self, scc_set: &BTreeSet<TaskId>, delegate: &mut D)
    where
        D: CoreDelegate,
    {
        let mut call_results = Vec::new();
        for &t in scc_set {
            match *self.task_kinds.get(t) {
                TaskKind::Constructor(lc) => {
                    let lc = self.lower_classes.find(lc);
                    if self.lower_classes.get(lc).sources.is_empty() {
                        self.lower_classes.get_mut(lc).failed = true;
                        self.give_class_constructor(lc, ConstructorState::Failed);
                    }
                }
                TaskKind::Decision(v) | TaskKind::Complete(v) => {
                    let v = self.find_vertex(v);
                    if matches!(self.vertices.get(v).decision, VertexDecision::Undecided) {
                        self.mark_vertex_failed(v);
                    }
                }
                TaskKind::CoreRule(cid) => {
                    self.core_rules.get_mut(cid).done = true;
                }
                TaskKind::ExtRule(eid) => {
                    if !delegate.is_ext_rule_done(eid)
                        && let Some(res) = delegate.ext_rule_result_vertex(eid)
                    {
                        call_results.push(res);
                    }
                    delegate.mark_ext_rule_done(eid);
                }
            }
            self.scheduler.mark_done(t);
        }
        for res in call_results {
            self.fail_call_result(res);
        }
    }

    /// Stage-2 `S7` within a closed cyclic component (`DEFINITION.md` §4.3 `S7`):
    /// activates parameter-upper flow edges `(B -> A)` for any vertex `A` in `scc_set`
    /// whose Stage-1 lower bounds are all `!` and whose only remaining lower-bound
    /// recorders lie within `scc_set`. Returns `true` if an `S7` knot formed or grew.
    fn try_establish_stage2_s7_uppers(&mut self, scc_set: &BTreeSet<TaskId>) -> bool {
        let within_scc = |this: &Self, rtask_raw: TaskId| -> bool {
            let rt = this.scheduler.find(rtask_raw);
            if this.scheduler.is_done(rt) || scc_set.contains(&rt) {
                return true;
            }
            matches!(*this.task_kinds.get(rt), TaskKind::CoreRule(_))
                && this
                    .scheduler
                    .open_deps_of(rt)
                    .into_iter()
                    .all(|d| scc_set.contains(&d))
        };

        let mut candidates = BTreeSet::new();
        for &t in scc_set {
            if let TaskKind::Decision(v_raw) = *self.task_kinds.get(t) {
                let v = self.find_vertex(v_raw);
                if self.is_in_knot(v) {
                    candidates.extend(self.knot_vertices(v));
                } else {
                    candidates.insert(v);
                }
            }
        }

        let mut any_knot_grew = false;
        for v_raw in candidates {
            let v = self.find_vertex(v_raw);
            if !self.vertices.get(v).written_heads.is_empty() {
                continue;
            }
            let lowers_bottom = self
                .vertices
                .get(v)
                .general_lowers
                .iter()
                .chain(&self.vertices.get(v).as_underscore_lowers)
                .all(|&(lv_raw, _)| {
                    let lv = self.find_vertex(lv_raw);
                    lv == v
                        || matches!(
                            self.vertices.get(lv).decision,
                            VertexDecision::Decided {
                                head: Head::Never,
                                ..
                            }
                        )
                });
            if !lowers_bottom {
                continue;
            }
            let guards_within = self
                .vertices
                .get(v)
                .self_lower_guards
                .iter()
                .all(|&g| within_scc(self, g));
            if !guards_within {
                continue;
            }

            self.vertices.get_mut(v).upper_phase_activated = true;
            let param_uppers = self.vertices.get(v).param_uppers.clone();
            for (pu_raw, orig) in param_uppers {
                any_knot_grew |= self.record_stage2_upper_flow(pu_raw, v, orig);
            }
        }
        any_knot_grew
    }
}

fn tarjan_sccs(adj: &[Vec<(usize, S9DepKind)>]) -> Vec<Vec<usize>> {
    struct Tarjan<'a> {
        adj: &'a [Vec<(usize, S9DepKind)>],
        index: Vec<Option<usize>>,
        low: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        next_idx: usize,
        out: Vec<Vec<usize>>,
    }

    fn dfs(st: &mut Tarjan<'_>, v: usize) {
        st.index[v] = Some(st.next_idx);
        st.low[v] = st.next_idx;
        st.next_idx += 1;
        st.stack.push(v);
        st.on_stack[v] = true;

        for &(w, _) in &st.adj[v] {
            match st.index[w] {
                None => {
                    dfs(st, w);
                    st.low[v] = st.low[v].min(st.low[w]);
                }
                Some(wi) if st.on_stack[w] => {
                    st.low[v] = st.low[v].min(wi);
                }
                Some(_) => {}
            }
        }

        if st.index[v] == Some(st.low[v]) {
            let mut comp = Vec::new();
            while let Some(w) = st.stack.pop() {
                st.on_stack[w] = false;
                comp.push(w);
                if w == v {
                    break;
                }
            }
            st.out.push(comp);
        }
    }

    let n = adj.len();
    let mut st = Tarjan {
        adj,
        index: vec![None; n],
        low: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        next_idx: 0,
        out: Vec::new(),
    };
    for v in 0..n {
        if st.index[v].is_none() {
            dfs(&mut st, v);
        }
    }
    st.out
}

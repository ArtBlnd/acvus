//! Equivalence class merging on vertices (`S1`) and lower-bound classes (`S2-1`).

use std::collections::BTreeSet;
use std::mem;

use crate::primitive::domain::VertexKind;
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::{OriginId, ScopeId};
use crate::store::union_find::Merge;
use crate::theory::core::graph::{
    CompleteState, ConstraintGraph, ConstructorState, DecisionStage, LowerClassId, TaskId,
    TraceEvent, VertexData, VertexDecision, VertexId, eff,
};

impl ConstraintGraph {
    /// Merges two lower-bound equivalence classes (`S2-1`).
    pub fn unite_lower_classes(&mut self, a: LowerClassId, b: LowerClassId) -> LowerClassId {
        let a = self.lower_classes.find(a);
        let b = self.lower_classes.find(b);
        if a == b {
            return a;
        }
        let task_a = self.lower_classes.get(a).constructor_task;
        let task_b = self.lower_classes.get(b).constructor_task;

        let outcome = self.lower_classes.unite(a, b).expect("a != b");
        let kept = outcome.kept;
        self.lower_merges.push((outcome.kept, outcome.absorbed));

        if !self.lower_classes.get(kept).sources.is_empty()
            || self.lower_classes.get(kept).failed
        {
            self.scheduler.clear_deps(task_a);
            self.scheduler.clear_deps(task_b);
            self.scheduler.mark_done(task_a);
            self.scheduler.mark_done(task_b);
            self.scheduler.merge_tasks(task_a, task_b);
            self.lower_classes.get_mut(kept).constructor_task = self.scheduler.find(task_a);
            self.newly_sourced_lcs.push(kept);
        } else {
            let a_done = self.scheduler.is_done(task_a);
            let b_done = self.scheduler.is_done(task_b);
            let canon_task = match (a_done, b_done) {
                (false, false) => {
                    self.scheduler.merge_tasks(task_a, task_b);
                    self.scheduler.find(task_a)
                }
                (true, false) => self.scheduler.find(task_b),
                (false, true) | (true, true) => self.scheduler.find(task_a),
            };
            self.lower_classes.get_mut(kept).constructor_task = canon_task;
        }

        kept
    }

    /// Syntactic vertex equivalence (`S1`): unites `a_raw` and `b_raw` and shares
    /// their directly written heads and child positions (`§1.2`).
    pub fn same_text(&mut self, a_raw: VertexId, b_raw: VertexId, origin: OriginId) -> VertexId {
        let mut pairs = vec![(a_raw, b_raw)];
        while let Some((x_id, y_id)) = pairs.pop() {
            if x_id == y_id {
                continue;
            }
            let mut x = self.own_syntax.get(x_id).clone();
            let mut y = self.own_syntax.get(y_id).clone();
            let clash = x.clash
                || y.clash
                || matches!((&x.head, &y.head), (Some(h1), Some(h2)) if h1 != h2);
            x.clash = clash;
            y.clash = clash;
            if x.head.is_none() {
                x.head = y.head.clone();
            }
            if y.head.is_none() {
                y.head = x.head.clone();
            }
            for (pos, &xc) in &x.children.clone() {
                match y.children.get(pos) {
                    Some(&yc) if yc != xc => pairs.push((xc, yc)),
                    Some(_) => {}
                    None => {
                        y.children.insert(pos.clone(), xc);
                    }
                }
            }
            for (pos, &yc) in &y.children {
                x.children.entry(pos.clone()).or_insert(yc);
            }
            *self.own_syntax.get_mut(x_id) = x;
            *self.own_syntax.get_mut(y_id) = y;
        }
        self.unite_vertices(a_raw, b_raw, origin)
    }

    /// Merges two vertex equivalence classes and recursively merges children
    /// at common child positions (`S1`, `S6`, `T5`, `T6-3`).
    pub fn unite_vertices(&mut self, a: VertexId, b: VertexId, origin: OriginId) -> VertexId {
        let mut queue = vec![(a, b, origin)];
        let mut first_root = self.find_vertex(a);

        while let Some((u_raw, v_raw, why)) = queue.pop() {
            let u = self.find_vertex(u_raw);
            let v = self.find_vertex(v_raw);
            if u == v {
                if queue.is_empty() {
                    first_root = u;
                }
                continue;
            }

            let lc_u = self.find_lower_class(u);
            let lc_v = self.find_lower_class(v);
            let merged_lc = self.unite_lower_classes(lc_u, lc_v);

            let occ_u = self.vertices.get(u).occ_node;
            let occ_v = self.vertices.get(v).occ_node;
            let scope_joined = self
                .scopes
                .outer(self.vertices.get(u).scope, self.vertices.get(v).scope);

            let outcome =
                self.unite_vertex_slots(u, v, scope_joined, merged_lc, why, &mut queue);
            first_root = outcome;

            self.trace.push(TraceEvent::MergeVertices {
                kept: outcome,
                absorbed: if outcome == u { v } else { u },
            });

            if self.occurs.merge_nodes(occ_u, occ_v, why) {
                self.sync_occurs_knot(outcome);
            }
        }
        self.find_vertex(first_root)
    }

    fn unite_vertex_slots(
        &mut self,
        u: VertexId,
        v: VertexId,
        scope_joined: ScopeId,
        merged_lc: LowerClassId,
        why: OriginId,
        child_merge_queue: &mut Vec<(VertexId, VertexId, OriginId)>,
    ) -> VertexId {
        let preview = self.vertices.peek_unite(u, v).expect("u != v");
        let kept = preview.kept;
        let absorbed = preview.absorbed;

        let kept_dec = self.vertices.get(kept).decision_task;
        let abs_dec = self.vertices.get(absorbed).decision_task;
        let kept_comp = self.vertices.get(kept).complete_task;
        let abs_comp = self.vertices.get(absorbed).complete_task;
        let dec_kept = self.vertices.get(kept).decision.clone();
        let dec_abs = self.vertices.get(absorbed).decision.clone();
        let open_brings =
            |vd: &VertexData, head: &crate::primitive::ty::Head, stage: DecisionStage, other: VertexId| -> bool {
                if vd.written_heads.keys().any(|wh| wh != head) {
                    return true;
                }
                let bad_lower = vd
                    .general_lowers
                    .iter()
                    .chain(&vd.as_underscore_lowers)
                    .any(|&(l, _)| {
                        let lv = self.find_vertex(l);
                        if lv == other {
                            return false;
                        }
                        match self.vertices.get(lv).decision {
                            VertexDecision::Decided { head: ref lh, .. } => {
                                !lh.le(head)
                                    || (matches!(
                                        stage,
                                        DecisionStage::Stage2Upper | DecisionStage::Stage3Default
                                    ) && *lh != crate::primitive::ty::Head::Never)
                            }
                            VertexDecision::Undecided => true,
                            VertexDecision::Failed => false,
                        }
                    });
                let bad_upper = matches!(
                    stage,
                    DecisionStage::Stage2Upper | DecisionStage::Stage3Default
                ) && vd
                    .general_uppers
                    .iter()
                    .chain(&vd.param_uppers)
                    .any(|&(u, _)| {
                        let uv = self.find_vertex(u);
                        if uv == other {
                            return false;
                        }
                        match self.vertices.get(uv).decision {
                            VertexDecision::Decided { head: ref uh, .. } => {
                                stage == DecisionStage::Stage3Default || uh != head
                            }
                            VertexDecision::Undecided => true,
                            VertexDecision::Failed => false,
                        }
                    });
                bad_lower || bad_upper
            };
        let late_conflict = match (&dec_kept, &dec_abs) {
            (
                VertexDecision::Decided { head: h1, .. },
                VertexDecision::Decided { head: h2, .. },
            ) => h1 != h2,
            (VertexDecision::Decided { head, stage }, VertexDecision::Undecided) => {
                open_brings(self.vertices.get(absorbed), head, *stage, kept)
            }
            (VertexDecision::Undecided, VertexDecision::Decided { head, stage }) => {
                open_brings(self.vertices.get(kept), head, *stage, absorbed)
            }
            _ => false,
        };

        let mut abs_slg = mem::take(&mut self.vertices.get_mut(absorbed).self_lower_guards);
        self.prune_open_tasks(&mut abs_slg);
        self.vertices.get_mut(absorbed).self_lower_guards = abs_slg;

        let mut abs_sub_lg = mem::take(&mut self.vertices.get_mut(absorbed).subtree_lower_guards);
        self.prune_open_tasks(&mut abs_sub_lg);
        self.vertices.get_mut(absorbed).subtree_lower_guards = abs_sub_lg.clone();

        let mut abs_sug = mem::take(&mut self.vertices.get_mut(absorbed).self_upper_guards);
        self.prune_open_tasks(&mut abs_sug);
        self.vertices.get_mut(absorbed).self_upper_guards = abs_sug;

        let mut abs_sub_ug = mem::take(&mut self.vertices.get_mut(absorbed).subtree_upper_guards);
        self.prune_open_tasks(&mut abs_sub_ug);
        self.vertices.get_mut(absorbed).subtree_upper_guards = abs_sub_ug.clone();

        let origin_for_children = self.vertices.get(kept).primary_origin;
        let abs_children = self.vertices.get(absorbed).children.clone();
        let mut only_abs_children = Vec::new();
        for (k, &cv) in &abs_children {
            if let Some(&ck) = self.vertices.get(kept).children.get(k) {
                child_merge_queue.push((ck, cv, origin_for_children));
            } else {
                only_abs_children.push(cv);
            }
        }
        let only_kept_children: Vec<VertexId> =
            if !abs_sub_lg.is_empty() || !abs_sub_ug.is_empty() {
                self.vertices
                    .get(kept)
                    .children
                    .iter()
                    .filter_map(|(k, &ck)| (!abs_children.contains_key(k)).then_some(ck))
                    .collect()
            } else {
                Vec::new()
            };

        let kept_sub_guards = if !only_abs_children.is_empty() {
            let mut k_slg = mem::take(&mut self.vertices.get_mut(kept).subtree_lower_guards);
            self.prune_open_tasks(&mut k_slg);
            self.vertices.get_mut(kept).subtree_lower_guards = k_slg.clone();

            let mut k_sug = mem::take(&mut self.vertices.get_mut(kept).subtree_upper_guards);
            self.prune_open_tasks(&mut k_sug);
            self.vertices.get_mut(kept).subtree_upper_guards = k_sug.clone();
            Some((k_slg, k_sug))
        } else {
            None
        };

        let any_was_upper = self.vertices.get(kept).upper_phase_activated
            || self.vertices.get(absorbed).upper_phase_activated;
        let outcome = self.vertices.unite(u, v).expect("u != v");
        debug_assert_eq!(outcome.kept, kept);

        let is_decided = matches!(
            self.vertices.get(kept).decision,
            VertexDecision::Decided { .. } | VertexDecision::Failed
        );
        if is_decided {
            self.scheduler.mark_done(kept_dec);
            self.scheduler.mark_done(abs_dec);
        }
        self.scheduler.merge_tasks(kept_dec, abs_dec);
        let canon_dec = self.scheduler.find(kept_dec);

        let canon_comp: Option<TaskId> = match (kept_comp, abs_comp) {
            (Some(kc), Some(ac)) => {
                let kc_done = self.scheduler.is_done(kc);
                let ac_done = self.scheduler.is_done(ac);
                Some(match (kc_done, ac_done) {
                    (false, false) => {
                        self.scheduler.merge_tasks(kc, ac);
                        self.scheduler.find(kc)
                    }
                    (true, false) => self.scheduler.find(ac),
                    (false, true) | (true, true) => self.scheduler.find(kc),
                })
            }
            (Some(c), None) | (None, Some(c)) => {
                let c = self.scheduler.find(c);
                if !self.scheduler.is_done(c) {
                    self.scheduler.add_dep(c, canon_dec);
                }
                Some(c)
            }
            (None, None) => None,
        };

        {
            let k_data = self.vertices.get_mut(kept);
            k_data.scope = scope_joined;
            k_data.lower_class = merged_lc;
            k_data.decision_task = canon_dec;
            k_data.complete_task = canon_comp;
        }
        if !is_decided && any_was_upper && !self.vertices.get(kept).upper_phase_activated {
            self.rebuild_stage1_deps(kept);
        }

        if late_conflict || self.vertices.get(kept).written_heads.len() > 1
            && is_decided
        {
            let site = self.vertices.get(kept).primary_origin;
            let mut causes = BTreeSet::from([site, why]);
            for origins in self.vertices.get(kept).written_heads.values() {
                causes.extend(origins.iter().copied());
            }
            for &(_, orig) in &self.vertices.get(kept).general_lowers {
                causes.insert(orig);
            }
            self.emit_refusal(Refusal {
                kind: RefusalKind::HeadConflict,
                site,
                causes,
                detail: "merged vertices disagree on decided or written heads (S1, S6)".to_owned(),
            });
            self.mark_vertex_failed(kept);
            return kept;
        }

        if let VertexDecision::Decided { ref head, .. } = self.vertices.get(kept).decision.clone()
            && !self.vertices.get(kept).domain.admits_head(head, &self.scopes)
        {
            let site = self.vertices.get(kept).primary_origin;
            let mut causes = self.vertices.get(kept).domain.origins();
            causes.insert(site);
            causes.insert(why);
            for origins in self.vertices.get(kept).written_heads.values() {
                causes.extend(origins.iter().copied());
            }
            self.emit_refusal(Refusal {
                kind: RefusalKind::DomainViolation,
                site,
                causes,
                detail: format!("decided head `{head}` violates merged domain (T5, T6-3)"),
            });
            self.mark_vertex_failed(kept);
            return kept;
        }

        if matches!(self.vertices.get(kept).decision, VertexDecision::Failed) {
            self.mark_vertex_failed(kept);
            return kept;
        }

        if let Some((k_slg, k_sug)) = kept_sub_guards {
            for c_raw in only_abs_children {
                let c = self.find_vertex(c_raw);
                let c_dec = self.vertices.get(c).decision_task;
                self.scheduler.add_dep(c_dec, canon_dec);
                for &g in &k_slg {
                    self.guard_vertex_lower(c, g, true);
                    self.guard_subtree_lower(c, g);
                }
                for &g in &k_sug {
                    self.guard_vertex_upper(c, g);
                    self.guard_subtree_upper(c, g);
                }
            }
        }

        for c_raw in only_kept_children {
            let c = self.find_vertex(c_raw);
            for &g in &abs_sub_lg {
                self.guard_vertex_lower(c, g, true);
                self.guard_subtree_lower(c, g);
            }
            for &g in &abs_sub_ug {
                self.guard_vertex_upper(c, g);
                self.guard_subtree_upper(c, g);
            }
        }

        if self.vertices.get(kept).domain.kind == VertexKind::TypeVertex
            && !self.vertices.get(kept).has_explicit_head
            && !self.vertices.get(kept).callee_apply_guards.is_empty()
        {
            let mut apply_guards = mem::take(&mut self.vertices.get_mut(kept).callee_apply_guards);
            self.prune_open_tasks(&mut apply_guards);
            self.vertices.get_mut(kept).callee_apply_guards = apply_guards.clone();
            for g in apply_guards {
                self.mark_effect(kept, eff::MERGE | eff::CLASS, g);
            }
        }

        kept
    }
}

impl Merge for VertexData {
    fn merge(&mut self, other: Self) {
        self.primary_origin = self.primary_origin.min(other.primary_origin);
        self.domain.merge(other.domain);
        self.has_explicit_head |= other.has_explicit_head;
        for (head, origins) in other.written_heads {
            self.written_heads.entry(head).or_default().extend(origins);
        }
        for (k, child) in other.children {
            self.children.entry(k).or_insert(child);
        }
        self.parents.extend(other.parents);
        self.general_lowers.extend(other.general_lowers);
        self.general_uppers.extend(other.general_uppers);
        self.as_underscore_lowers.extend(other.as_underscore_lowers);
        self.param_uppers.extend(other.param_uppers);
        self.upper_phase_activated &= other.upper_phase_activated;
        self.self_lower_guards.extend(other.self_lower_guards);
        self.subtree_lower_guards.extend(other.subtree_lower_guards);
        self.self_upper_guards.extend(other.self_upper_guards);
        self.subtree_upper_guards.extend(other.subtree_upper_guards);
        self.callee_apply_guards.extend(other.callee_apply_guards);
        if self.settled_ctor == ConstructorState::Undecided {
            self.settled_ctor = other.settled_ctor;
        }

        if matches!(self.decision, VertexDecision::Failed)
            || matches!(other.decision, VertexDecision::Failed)
        {
            self.decision = VertexDecision::Failed;
        } else if matches!(self.decision, VertexDecision::Undecided) {
            self.decision = other.decision;
        }
        if self.complete == CompleteState::Failed || other.complete == CompleteState::Failed {
            self.complete = CompleteState::Failed;
        } else if self.complete == CompleteState::Incomplete {
            self.complete = other.complete;
        }
    }
}

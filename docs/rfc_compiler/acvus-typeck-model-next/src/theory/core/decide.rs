//! Single-vertex monotone properties (`S3`, `S4`, `S6`) and fixpoint driver.

use std::collections::{BTreeMap, BTreeSet};
use std::mem;

use crate::primitive::OriginId;
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::Head;
use crate::theory::core::CoreDelegate;
use crate::theory::core::graph::{
    CompleteState, ConstraintGraph, ConstructorState, CoreRuleId, CoreRuleKind, DecisionStage,
    LowerClassId, TaskId, TaskKind, TraceEvent, VertexDecision, VertexId,
};

impl ConstraintGraph {
    /// Runs the Dimension 2 fixpoint loop to completion (`G1`–`G4`, `S1`–`S9`).
    pub fn solve_to_fixpoint<D>(&mut self, delegate: &mut D)
    where
        D: CoreDelegate,
    {
        self.settle_sourced_constructors();
        delegate.on_quotients_updated(self);
        let mut deferred_sccs: Vec<Vec<TaskId>> = Vec::new();
        loop {
            while self.merge_all_s9_1_components() {
                self.scheduler.unblock_all();
                deferred_sccs.clear();
                self.settle_sourced_constructors();
                if !self.lower_merges.is_empty() {
                    delegate.on_quotients_updated(self);
                }
            }
            if let Some(scc) = self.scheduler.next_ready_scc() {
                if !scc.has_cycle {
                    self.scheduler.unblock_all();
                    deferred_sccs.clear();
                    self.execute_singleton_task(scc.members[0], delegate);
                } else if self.try_absorb_or_merge_scc(&scc.members, delegate) {
                    self.scheduler.unblock_all();
                    deferred_sccs.clear();
                } else {
                    self.scheduler.defer_scc(&scc.members);
                    deferred_sccs.push(scc.members);
                    continue;
                }
            } else if !deferred_sccs.is_empty() {
                self.scheduler.unblock_all();
                let members = deferred_sccs.remove(0);
                self.resolve_s9_2_or_deadlock(&members, delegate);
            } else {
                break;
            }
            self.settle_sourced_constructors();
            if !self.lower_merges.is_empty() {
                delegate.on_quotients_updated(self);
            }
        }
        self.emit_occurs_refusals();
        self.finalize_complete_states();
    }

    fn execute_singleton_task<D>(&mut self, task_raw: TaskId, delegate: &mut D)
    where
        D: CoreDelegate,
    {
        let task = self.scheduler.find(task_raw);
        if self.scheduler.is_done(task) {
            return;
        }
        match *self.task_kinds.get(task) {
            TaskKind::Constructor(lc) => self.settle_constructor_task(lc, task),
            TaskKind::Decision(v) => self.settle_decision_task(v, task),
            TaskKind::Complete(v) => self.settle_complete_task(v, task),
            TaskKind::CoreRule(cid) => self.execute_core_rule(cid, task, delegate),
            TaskKind::ExtRule(eid) => {
                if delegate.is_ext_rule_done(eid) {
                    self.scheduler.mark_done(task);
                    return;
                }
                let completed = delegate.execute_ext_rule(self, eid, task);
                if completed {
                    self.scheduler.mark_done(task);
                }
            }
        }
    }

    fn execute_core_rule<D>(&mut self, cid: CoreRuleId, task: TaskId, delegate: &mut D)
    where
        D: CoreDelegate,
    {
        if self.core_rules.get(cid).done {
            self.scheduler.mark_done(task);
            return;
        }
        match self.core_rules.get(cid).kind {
            CoreRuleKind::StructuralProp {
                lower,
                upper,
                is_param_upper,
                origin,
            } => {
                self.run_structural_prop(cid, lower, upper, is_param_upper, origin, delegate);
                self.finish_core_rule(cid, task, "S8 structural propagation");
            }
            CoreRuleKind::AsUnderscoreProp {
                operand,
                target,
                origin,
            } => {
                self.run_as_underscore_prop(operand, target, origin);
                self.finish_core_rule(cid, task, "B4 as _ propagation");
            }
        }
    }

    pub(crate) fn finish_core_rule(&mut self, cid: CoreRuleId, task: TaskId, summary: &str) {
        self.core_rules.get_mut(cid).done = true;
        self.scheduler.mark_done(task);
        self.trace.push(TraceEvent::RuleApplied {
            summary: summary.to_owned(),
        });
    }

    fn settle_constructor_task(&mut self, lc_raw: LowerClassId, task: TaskId) {
        let lc = self.lower_classes.find(lc_raw);
        let mut failed = self.lower_classes.get(lc).failed;
        if self.lower_classes.get(lc).sources.is_empty() && !failed {
            let as_inputs = self.lower_classes.get(lc).as_underscore_inputs.clone();
            failed = as_inputs.into_iter().any(|(inp, _)| {
                let r = self.find_vertex(inp);
                matches!(self.vertices.get(r).decision, VertexDecision::Failed)
            });
            if failed {
                self.lower_classes.get_mut(lc).failed = true;
            }
        }
        let state = match self.lower_classes.get(lc).sources.len() {
            0 if failed => ConstructorState::Failed,
            0 => ConstructorState::None,
            1 => ConstructorState::Some(
                self.lower_classes.get(lc).sources.keys().next().unwrap().clone(),
            ),
            _ => ConstructorState::Conflict,
        };
        self.scheduler.mark_done(task);
        self.give_class_constructor(lc, state);
    }

    fn collect_external_general_lowers(&self, v: VertexId) -> Vec<(VertexId, OriginId)> {
        let v = self.find_vertex(v);
        self.vertices
            .get(v)
            .general_lowers
            .iter()
            .map(|&(lv, orig)| (self.find_vertex(lv), orig))
            .filter(|&(lv, _)| lv != v)
            .collect()
    }

    fn collect_external_as_lowers(&self, v: VertexId) -> Vec<(VertexId, OriginId)> {
        let v = self.find_vertex(v);
        self.vertices
            .get(v)
            .as_underscore_lowers
            .iter()
            .map(|&(lv, orig)| (self.find_vertex(lv), orig))
            .filter(|&(lv, _)| lv != v)
            .collect()
    }

    fn collect_external_uppers(&self, v: VertexId) -> Vec<(VertexId, OriginId)> {
        let v = self.find_vertex(v);
        self.vertices
            .get(v)
            .general_uppers
            .iter()
            .chain(&self.vertices.get(v).param_uppers)
            .map(|&(uv, orig)| (self.find_vertex(uv), orig))
            .filter(|&(uv, _)| uv != v)
            .collect()
    }

    fn settle_decision_task(&mut self, v_raw: VertexId, task: TaskId) {
        let v = self.find_vertex(v_raw);
        if !matches!(self.vertices.get(v).decision, VertexDecision::Undecided) {
            self.scheduler.mark_done(task);
            return;
        }
        if self.is_in_knot(v) {
            self.decide_occurs_knot(v, task, true);
            return;
        }

        let parents: Vec<VertexId> = self
            .vertices
            .get(v)
            .parents
            .iter()
            .map(|&(p, _, _)| self.find_vertex(p))
            .collect();
        for p in parents {
            if p != v && matches!(self.vertices.get(p).decision, VertexDecision::Failed) {
                self.mark_vertex_failed(v);
                return;
            }
        }

        let as_lowers = self.collect_external_as_lowers(v);
        let mut pending_as_deps = Vec::new();
        for &(iv, _) in &as_lowers {
            match self.vertices.get(iv).decision {
                VertexDecision::Failed => {
                    self.mark_vertex_failed(v);
                    return;
                }
                VertexDecision::Undecided => {
                    pending_as_deps.push(self.vertices.get(iv).decision_task);
                }
                VertexDecision::Decided { .. } => {}
            }
        }
        if !pending_as_deps.is_empty() {
            for dep in pending_as_deps {
                self.scheduler.add_dep(task, dep);
            }
            self.scheduler.requeue_open(&[task]);
            return;
        }

        let gen_lowers = self.collect_external_general_lowers(v);
        for &(lv, _) in &gen_lowers {
            if matches!(self.vertices.get(lv).decision, VertexDecision::Failed) {
                self.mark_vertex_failed(v);
                return;
            }
        }

        let site = self.vertices.get(v).primary_origin;
        if self.vertices.get(v).domain.is_empty(&self.scopes) {
            let mut causes = self.vertices.get(v).domain.origins();
            if causes.is_empty() {
                causes.insert(site);
            }
            self.emit_refusal(Refusal {
                kind: RefusalKind::DomainViolation,
                site,
                causes,
                detail: "vertex domain intersection is empty (T5)".to_owned(),
            });
            self.mark_vertex_failed(v);
            return;
        }

        let written = self.vertices.get(v).written_heads.clone();
        if !written.is_empty() {
            let mut pending_lower_deps = Vec::new();
            for &(lv, _) in &gen_lowers {
                if matches!(self.vertices.get(lv).decision, VertexDecision::Undecided) {
                    pending_lower_deps.push(self.vertices.get(lv).decision_task);
                }
            }
            if !pending_lower_deps.is_empty() {
                for dep in pending_lower_deps {
                    self.scheduler.add_dep(task, dep);
                }
                self.scheduler.requeue_open(&[task]);
                return;
            }

            let mut lower_heads = Vec::new();
            let mut lower_origins = BTreeSet::new();
            for (lv, orig) in gen_lowers.into_iter().chain(as_lowers) {
                if let VertexDecision::Decided { ref head, .. } = self.vertices.get(lv).decision {
                    lower_origins.insert(orig);
                    lower_origins.insert(self.vertices.get(lv).primary_origin);
                    lower_heads.push(head.clone());
                }
            }

            let mut all_written_origins = BTreeSet::new();
            for origins in written.values() {
                all_written_origins.extend(origins.iter().copied());
            }
            if written.len() >= 2 {
                let mut causes = all_written_origins;
                causes.extend(lower_origins);
                self.emit_refusal(Refusal {
                    kind: RefusalKind::HeadConflict,
                    site,
                    causes,
                    detail: "multiple distinct heads written on one vertex (S6)".to_owned(),
                });
                self.mark_vertex_failed(v);
                return;
            }
            let head = written.keys().next().unwrap().clone();
            if !self.vertices.get(v).domain.admits_head(&head, &self.scopes) {
                let mut causes = self.vertices.get(v).domain.origins();
                causes.extend(all_written_origins);
                self.emit_refusal(Refusal {
                    kind: RefusalKind::DomainViolation,
                    site,
                    causes,
                    detail: format!("written head `{head}` lies outside vertex domain (S6)"),
                });
                self.mark_vertex_failed(v);
                return;
            }
            if lower_heads.iter().any(|lh| !lh.le(&head)) {
                let mut causes = all_written_origins;
                causes.extend(lower_origins);
                self.emit_refusal(Refusal {
                    kind: RefusalKind::HeadConflict,
                    site,
                    causes,
                    detail: format!("lower-bound head is not `<=` written head `{head}` (S6)"),
                });
                self.mark_vertex_failed(v);
                return;
            }
            self.commit_decision(v, head, DecisionStage::Written, task);
            return;
        }

        let mut pending_lower_deps = Vec::new();
        for &(lv, _) in &gen_lowers {
            if matches!(self.vertices.get(lv).decision, VertexDecision::Undecided) {
                pending_lower_deps.push(self.vertices.get(lv).decision_task);
            }
        }
        if !pending_lower_deps.is_empty() {
            for dep in pending_lower_deps {
                self.scheduler.add_dep(task, dep);
            }
            self.scheduler.requeue_open(&[task]);
            return;
        }

        let mut lower_heads = Vec::new();
        let mut lower_origins = BTreeSet::new();
        for (lv, orig) in gen_lowers.into_iter().chain(as_lowers) {
            lower_origins.insert(orig);
            lower_origins.insert(self.vertices.get(lv).primary_origin);
            if let VertexDecision::Decided { ref head, .. } = self.vertices.get(lv).decision {
                lower_heads.push(head.clone());
            }
        }

        let Some(joined_lower) = Head::join_all(lower_heads.iter()) else {
            let mut causes = lower_origins;
            if causes.is_empty() {
                causes.insert(site);
            }
            self.emit_refusal(Refusal {
                kind: RefusalKind::HeadConflict,
                site,
                causes,
                detail: "lower-bound heads have no least upper bound (S6 Stage 1)".to_owned(),
            });
            self.mark_vertex_failed(v);
            return;
        };

        if joined_lower != Head::Never {
            if !self
                .vertices
                .get(v)
                .domain
                .admits_head(&joined_lower, &self.scopes)
            {
                let mut causes = self.vertices.get(v).domain.origins();
                causes.extend(lower_origins);
                self.emit_refusal(Refusal {
                    kind: RefusalKind::DomainViolation,
                    site,
                    causes,
                    detail: format!(
                        "Stage-1 joined head `{joined_lower}` lies outside vertex domain (S6)"
                    ),
                });
                self.mark_vertex_failed(v);
                return;
            }
            self.commit_decision(v, joined_lower, DecisionStage::Stage1Lower, task);
            return;
        }

        // Stage 2 activation (`S5-1(c)`): wire open upper guards, `S7` param_upper
        // edges, and any undecided upper bounds before deciding Stage 2 / Stage 3.
        let newly_activated = !self.vertices.get(v).upper_phase_activated;
        self.vertices.get_mut(v).upper_phase_activated = true;

        let mut sug = mem::take(&mut self.vertices.get_mut(v).self_upper_guards);
        self.prune_open_tasks(&mut sug);
        self.vertices.get_mut(v).self_upper_guards = sug.clone();

        if newly_activated {
            let param_uppers = self.vertices.get(v).param_uppers.clone();
            for (pu_raw, orig) in param_uppers {
                let _ = self.record_stage2_upper_flow(pu_raw, v, orig);
            }
            if self.is_in_knot(v) {
                let kt = self.vertices.get(v).decision_task;
                self.decide_occurs_knot(v, kt, true);
                return;
            }
        }

        let uppers = self.collect_external_uppers(v);
        let mut pending_upper_deps = sug;
        for &(uv, _) in &uppers {
            match self.vertices.get(uv).decision {
                VertexDecision::Failed => {
                    self.mark_vertex_failed(v);
                    return;
                }
                VertexDecision::Undecided => {
                    pending_upper_deps.push(self.vertices.get(uv).decision_task);
                }
                VertexDecision::Decided { .. } => {}
            }
        }
        if !pending_upper_deps.is_empty() {
            for dep in pending_upper_deps {
                self.scheduler.add_dep(task, dep);
            }
            self.scheduler.requeue_open(&[task]);
            return;
        }

        let mut upper_heads = BTreeSet::new();
        let mut upper_origins = BTreeSet::new();
        for (uv, orig) in uppers {
            upper_origins.insert(orig);
            upper_origins.insert(self.vertices.get(uv).primary_origin);
            if let VertexDecision::Decided { ref head, .. } = self.vertices.get(uv).decision {
                upper_heads.insert(head.clone());
            }
        }

        if !upper_heads.is_empty() {
            let valid_uppers: Vec<Head> = upper_heads
                .into_iter()
                .filter(|u| self.vertices.get(v).domain.admits_head(u, &self.scopes))
                .collect();
            if valid_uppers.len() == 1 {
                self.commit_decision(v, valid_uppers[0].clone(), DecisionStage::Stage2Upper, task);
                return;
            }
            let mut causes = self.vertices.get(v).domain.origins();
            causes.extend(upper_origins);
            if causes.is_empty() {
                causes.insert(site);
            }
            self.emit_refusal(Refusal {
                kind: RefusalKind::AmbiguousUpperBounds,
                site,
                causes,
                detail: "valid upper-bound heads in Stage 2 do not have cardinality 1 (S6)"
                    .to_owned(),
            });
            self.mark_vertex_failed(v);
            return;
        }

        let Some(default_head) = self.vertices.get(v).domain.default_head(&self.scopes) else {
            let mut causes = self.vertices.get(v).domain.origins();
            if causes.is_empty() {
                causes.insert(site);
            }
            self.emit_refusal(Refusal {
                kind: RefusalKind::DomainViolation,
                site,
                causes,
                detail: "domain has no valid default type in Stage 3 (S6)".to_owned(),
            });
            self.mark_vertex_failed(v);
            return;
        };
        self.commit_decision(v, default_head, DecisionStage::Stage3Default, task);
    }

    /// Judges own bounds of every vertex inside an `S7` occurs-check knot before
    /// marking all knot members failed (`S6`, `S7`, `G1`).
    pub(crate) fn decide_occurs_knot(&mut self, rep_raw: VertexId, task: TaskId, allow_defer: bool) {
        let rep = self.find_vertex(rep_raw);
        let members = self.knot_vertices(rep);
        let open: Vec<VertexId> = members
            .iter()
            .copied()
            .filter(|&m| matches!(self.vertices.get(m).decision, VertexDecision::Undecided))
            .collect();

        if allow_defer {
            let canon_task = self.scheduler.find(task);
            let mut ext_deps = Vec::new();
            for &m in &open {
                for &(p_raw, _, _) in &self.vertices.get(m).parents {
                    let p = self.find_vertex(p_raw);
                    if !members.contains(&p)
                        && matches!(self.vertices.get(p).decision, VertexDecision::Undecided)
                    {
                        ext_deps.push(self.vertices.get(p).decision_task);
                    }
                }
                for &(lv_raw, _) in self
                    .vertices
                    .get(m)
                    .general_lowers
                    .iter()
                    .chain(&self.vertices.get(m).as_underscore_lowers)
                {
                    let lv = self.find_vertex(lv_raw);
                    if !members.contains(&lv)
                        && matches!(self.vertices.get(lv).decision, VertexDecision::Undecided)
                    {
                        ext_deps.push(self.vertices.get(lv).decision_task);
                    }
                }
            }
            let mut added = false;
            for raw_dep in ext_deps {
                let dep = self.scheduler.find(raw_dep);
                if dep != canon_task && !self.scheduler.is_done(dep) {
                    self.scheduler.add_dep(canon_task, dep);
                    added = true;
                }
            }
            if added {
                self.scheduler.requeue_open(&[canon_task]);
                return;
            }
        }

        let mut known: BTreeMap<VertexId, Option<Head>> = BTreeMap::new();
        loop {
            let mut progress = false;
            for &m in &open {
                if known.contains_key(&m) {
                    continue;
                }
                let vd = self.vertices.get(m).clone();
                let mut inputs = Vec::new();
                let mut ready = true;
                for (lv_raw, orig) in vd
                    .general_lowers
                    .iter()
                    .copied()
                    .chain(vd.as_underscore_lowers.iter().copied())
                {
                    let lv = self.find_vertex(lv_raw);
                    if lv == m {
                        continue;
                    }
                    let val = match self.vertices.get(lv).decision {
                        VertexDecision::Decided { ref head, .. } => Some(Some(head.clone())),
                        VertexDecision::Failed => Some(None),
                        VertexDecision::Undecided => known.get(&lv).cloned(),
                    };
                    let Some(resolved) = val else {
                        ready = false;
                        break;
                    };
                    inputs.push((lv, orig, resolved));
                }
                if !ready {
                    continue;
                }
                progress = true;
                let parent_failed = vd.parents.iter().any(|&(p, _, _)| {
                    let pr = self.find_vertex(p);
                    pr != m && matches!(self.vertices.get(pr).decision, VertexDecision::Failed)
                });
                if parent_failed || inputs.iter().any(|(_, _, r)| r.is_none()) {
                    known.insert(m, None);
                    continue;
                }
                let site = vd.primary_origin;
                if vd.domain.is_empty(&self.scopes) {
                    let mut causes = vd.domain.origins();
                    if causes.is_empty() {
                        causes.insert(site);
                    }
                    self.emit_refusal(Refusal {
                        kind: RefusalKind::DomainViolation,
                        site,
                        causes,
                        detail: "vertex domain intersection is empty (T5)".to_owned(),
                    });
                    known.insert(m, None);
                    continue;
                }
                let lower_heads: Vec<Head> = inputs
                    .iter()
                    .filter_map(|(_, _, r)| r.clone())
                    .collect();
                let mut lower_origins = BTreeSet::new();
                for (lv, orig, _) in &inputs {
                    lower_origins.insert(*orig);
                    lower_origins.insert(self.vertices.get(*lv).primary_origin);
                }

                if !vd.written_heads.is_empty() {
                    let mut written_origins = BTreeSet::new();
                    for os in vd.written_heads.values() {
                        written_origins.extend(os.iter().copied());
                    }
                    let head = vd.written_heads.keys().next().unwrap().clone();
                    if vd.written_heads.len() >= 2 || lower_heads.iter().any(|lh| !lh.le(&head)) {
                        let mut causes = written_origins;
                        causes.extend(lower_origins);
                        self.emit_refusal(Refusal {
                            kind: RefusalKind::HeadConflict,
                            site,
                            causes,
                            detail: "head conflict on knot vertex (S6)".to_owned(),
                        });
                        known.insert(m, None);
                    } else if !vd.domain.admits_head(&head, &self.scopes) {
                        let mut causes = vd.domain.origins();
                        causes.extend(written_origins);
                        self.emit_refusal(Refusal {
                            kind: RefusalKind::DomainViolation,
                            site,
                            causes,
                            detail: format!("written head `{head}` outside domain (S6)"),
                        });
                        known.insert(m, None);
                    } else {
                        known.insert(m, Some(head));
                    }
                } else {
                    match Head::join_all(lower_heads.iter()) {
                        None => {
                            let mut causes = lower_origins;
                            if causes.is_empty() {
                                causes.insert(site);
                            }
                            self.emit_refusal(Refusal {
                                kind: RefusalKind::HeadConflict,
                                site,
                                causes,
                                detail: "lower-bound heads have no least upper bound (S6 Stage 1)"
                                    .to_owned(),
                            });
                            known.insert(m, None);
                        }
                        Some(j) if j != Head::Never && !vd.domain.admits_head(&j, &self.scopes) => {
                            let mut causes = vd.domain.origins();
                            causes.extend(lower_origins);
                            self.emit_refusal(Refusal {
                                kind: RefusalKind::DomainViolation,
                                site,
                                causes,
                                detail: format!("Stage-1 joined head `{j}` outside domain (S6)"),
                            });
                            known.insert(m, None);
                        }
                        Some(j) => {
                            known.insert(m, Some(j));
                        }
                    }
                }
            }
            if !progress {
                break;
            }
        }

        for m in open {
            self.mark_vertex_failed(m);
        }
        self.scheduler.mark_done(task);
    }

    fn commit_decision(&mut self, v: VertexId, head: Head, stage: DecisionStage, task: TaskId) {
        let v = self.find_vertex(v);
        let orig = self.vertices.get(v).primary_origin;
        self.vertices.get_mut(v).decision = VertexDecision::Decided {
            head: head.clone(),
            stage,
        };
        let opt_comp = self.vertices.get(v).complete_task;
        for key in head.parts() {
            let child = self.ensure_child(v, key, orig);
            if let Some(v_comp) = opt_comp {
                let child_comp = self.ensure_complete_task(child);
                self.scheduler.add_dep(v_comp, child_comp);
            }
        }
        if let Head::Enum(ref ename, _) = head {
            self.apply_declared_enum_payloads(v, ename, orig);
        }
        self.scheduler.mark_done(task);
        self.trace.push(TraceEvent::HeadDecided {
            vertex: v,
            head,
            stage,
        });
    }

    fn settle_complete_task(&mut self, v_raw: VertexId, task: TaskId) {
        let v = self.find_vertex(v_raw);
        let VertexDecision::Decided { ref head, .. } = self.vertices.get(v).decision else {
            self.vertices.get_mut(v).complete = CompleteState::Failed;
            self.scheduler.mark_done(task);
            return;
        };
        let parts = head.parts();
        let any_failed = parts.iter().any(|key| {
            self.vertices
                .get(v)
                .children
                .get(key)
                .is_some_and(|&c_raw| {
                    let c = self.find_vertex(c_raw);
                    self.vertices.get(c).complete == CompleteState::Failed
                })
        });
        self.vertices.get_mut(v).complete = if any_failed {
            CompleteState::Failed
        } else {
            CompleteState::Complete
        };
        self.scheduler.mark_done(task);
    }

    fn emit_occurs_refusals(&mut self) {
        for cycle in self.occurs.failed_cycles() {
            let mut cycle_vertices = BTreeSet::new();
            for &occ in &cycle.nodes {
                cycle_vertices.insert(self.find_vertex(*self.occ_to_vertex.get(occ)));
            }
            let Some(site) = cycle_vertices
                .iter()
                .map(|&v| self.vertices.get(v).primary_origin)
                .min()
            else {
                continue;
            };
            let mut causes = cycle.labels;
            if causes.is_empty() {
                causes.insert(site);
            }
            self.emit_refusal(Refusal {
                kind: RefusalKind::OccursCycle,
                site,
                causes,
                detail: "infinite type detected by occurs check (S7)".to_owned(),
            });
        }
    }

    fn finalize_complete_states(&mut self) {
        let roots = self.vertices.roots();
        let mut visiting = BTreeSet::new();
        for r in roots {
            let _ = self.compute_complete_state(r, &mut visiting);
        }
    }

    fn compute_complete_state(
        &mut self,
        v_raw: VertexId,
        visiting: &mut BTreeSet<VertexId>,
    ) -> CompleteState {
        let v = self.find_vertex(v_raw);
        let cur = self.vertices.get(v).complete;
        if cur != CompleteState::Incomplete {
            return cur;
        }
        if !visiting.insert(v) {
            self.vertices.get_mut(v).complete = CompleteState::Failed;
            return CompleteState::Failed;
        }
        let VertexDecision::Decided { ref head, .. } = self.vertices.get(v).decision.clone() else {
            visiting.remove(&v);
            self.vertices.get_mut(v).complete = CompleteState::Failed;
            return CompleteState::Failed;
        };
        let mut state = CompleteState::Complete;
        for key in head.parts() {
            let Some(&child) = self.vertices.get(v).children.get(&key) else {
                state = CompleteState::Failed;
                break;
            };
            if self.compute_complete_state(child, visiting) == CompleteState::Failed {
                state = CompleteState::Failed;
                break;
            }
        }
        visiting.remove(&v);
        self.vertices.get_mut(v).complete = state;
        state
    }
}

//! Fixpoint phases run once the inference worklist is empty:
//!
//! 1. [`Solver::merge_cycles`]: collapse strongly connected components of
//!    unsigned lower-bound edges.
//! 2. [`Solver::ask_tasks_at_fixpoint`]: snapshot-ask all instances and
//!    generalizations resting until [`Stage::Fixpoint`], then apply answers
//!    and commit ready signatures.
//! 3. [`Solver::decide_at_fixpoint`]: snapshot-decide all valueless classes
//!    waiting for [`Stage::Fixpoint`], then commit the resulting quotients.
//! 4. [`Solver::decide_at_last_fixpoint`]: snapshot-decide all remaining
//!    valueless classes at [`Stage::AtLastFixpoint`] (e.g., defaulting to `!`)
//!    and re-solve before forcing generalizations or instances.
//! 5. [`Solver::generalize_at_last_fixpoint`]: once `decide` has nothing left,
//!    snapshot-ask all generalizations resting for [`Stage::AtLastFixpoint`],
//!    commit ready signatures, and re-solve before forcing instances.
//! 6. [`Solver::instantiate_at_last_fixpoint`]: once neither `decide` nor
//!    `generalize` has work left, snapshot-ask all instances resting for
//!    [`Stage::AtLastFixpoint`] and apply their answers.

use super::Solver;
use super::ask::Answer;
use super::task::{Fixpoint, GeneralizeId, InstanceId, Phase, TaskId};
use crate::graph::ClassId;
use crate::model::{Decided, TypeModel};

/// Quotient returned for a valueless class during a fixpoint snapshot, before
/// any answers from that round are applied.
struct PendingDecision<Q> {
    class: ClassId,
    member_len: usize,
    decided: Decided<Q>,
}

impl<M> Solver<M>
where
    M: TypeModel,
{
    /// Collapses each strongly connected component of unsigned classes under
    /// lower-bound edges into a single equivalence class.
    ///
    /// Only searches downward from classes whose lower bounds changed since
    /// the last cycle check (`cycle_roots`), skipping signed classes.
    pub(super) fn merge_cycles(&mut self) -> bool {
        let mut roots = Vec::new();
        for id in self.worklist.take_cycle_roots() {
            let class = self.graph.find(id);
            if self.classes.of_mut(class).take_dirty_for_cycles() {
                roots.push(class);
            }
        }
        if roots.is_empty() {
            return false;
        }

        let groups = self
            .graph
            .below_one_another(roots, |class| !self.classes.of(class).has_signature());
        if groups.is_empty() {
            return false;
        }

        for group in groups {
            for pair in group.windows(2) {
                self.union(pair[0], pair[1]);
            }
        }
        // Merging SCCs cannot introduce a new cycle among unsigned classes, so
        // clear the cycle-root flags set by the merges above.
        for id in self.worklist.take_cycle_roots() {
            let class = self.graph.find(id);
            self.classes.of_mut(class).clear_dirty_for_cycles();
        }
        true
    }

    /// Asks every instance and generalization resting for [`Stage::Fixpoint`]
    /// against the current snapshot graph, then applies all answers and
    /// commits any ready signatures.
    pub(super) fn ask_tasks_at_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let instances = self.collect_resting_instances(Fixpoint::Next, context);
        let signatures = self.collect_resting_generalizations(Fixpoint::Next, context);
        let mut changed = !signatures.is_empty();
        changed |= self.apply_instance_answers(instances, context);
        self.apply_ready_signatures(signatures);
        changed
    }

    /// Asks [`TypeModel::decide`] for every valueless class waiting for
    /// [`Stage::Fixpoint`] against the current snapshot graph, then commits
    /// the resulting quotients.
    pub(super) fn decide_at_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let decisions = self.collect_valueless_decisions(Fixpoint::Next, context);
        let changed = !decisions.is_empty();
        self.apply_decisions(decisions);
        changed
    }

    /// Priority 1 at [`Stage::AtLastFixpoint`]: asks [`TypeModel::decide`] for
    /// all remaining valueless classes against one snapshot graph and commits
    /// any resulting quotients so inference re-runs before generalizations.
    pub(super) fn decide_at_last_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let decisions = self.collect_valueless_decisions(Fixpoint::Last, context);
        let changed = !decisions.is_empty();
        self.apply_decisions(decisions);
        changed
    }

    /// Priority 2 at [`Stage::AtLastFixpoint`]: once `decide` has nothing left,
    /// asks all generalizations resting for [`Stage::AtLastFixpoint`] against
    /// one snapshot graph and commits ready signatures so inference re-runs
    /// before instances are forced.
    pub(super) fn generalize_at_last_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let signatures = self.collect_resting_generalizations(Fixpoint::Last, context);
        let changed = !signatures.is_empty();
        self.apply_ready_signatures(signatures);
        changed
    }

    /// Priority 3 at [`Stage::AtLastFixpoint`]: once neither `decide` nor
    /// `generalize` has work left, asks all instances resting for
    /// [`Stage::AtLastFixpoint`] against one snapshot graph and applies them.
    pub(super) fn instantiate_at_last_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let instances = self.collect_resting_instances(Fixpoint::Last, context);
        self.apply_instance_answers(instances, context)
    }

    fn collect_resting_instances(
        &mut self,
        fixpoint: Fixpoint,
        context: &mut M::Context,
    ) -> Vec<(InstanceId, Answer<M>)> {
        let stage = fixpoint.stage();
        let mut answers = Vec::new();
        for inst in self.worklist.take_resting_instances(fixpoint) {
            if self.instances.get(inst).phase() != Phase::Resting(fixpoint) {
                continue;
            }
            self.forget_reads(TaskId::Instance(inst));
            if let Some(answer) = self.try_ask_instance(inst, stage, context) {
                answers.push((inst, answer));
            }
        }
        answers
    }

    fn collect_resting_generalizations(
        &mut self,
        fixpoint: Fixpoint,
        context: &mut M::Context,
    ) -> Vec<(GeneralizeId, M::Signature)> {
        let stage = fixpoint.stage();
        let mut signatures = Vec::new();
        for sig in self.worklist.take_resting_generalizations(fixpoint) {
            if self.generalizations.get(sig).phase() != Phase::Resting(fixpoint) {
                continue;
            }
            self.forget_reads(TaskId::Generalize(sig));
            if let Some(signature) = self.try_ask_generalize(sig, stage, context) {
                signatures.push((sig, signature));
            }
        }
        signatures
    }

    /// Snapshot-asks `decide` for every valueless class waiting at `fixpoint`.
    fn collect_valueless_decisions(
        &mut self,
        fixpoint: Fixpoint,
        context: &mut M::Context,
    ) -> Vec<PendingDecision<M::Quotient>> {
        let stage = fixpoint.stage();
        let mut decisions = Vec::new();
        for id in self.worklist.take_valueless(fixpoint) {
            let class = self.graph.find(id);
            if !self.classes.of_mut(class).take_fixpoint_decide(fixpoint) {
                continue;
            }
            match self.ask_decide(class, None, stage, context) {
                Some(decided) => decisions.push(PendingDecision {
                    class,
                    member_len: self.classes.of(class).members().len(),
                    decided,
                }),
                None if fixpoint == Fixpoint::Next => {
                    self.schedule_decide_at_last(class);
                }
                None => {}
            }
        }
        decisions
    }

    fn apply_instance_answers(
        &mut self,
        answers: Vec<(InstanceId, Answer<M>)>,
        context: &mut M::Context,
    ) -> bool {
        let mut changed = false;
        for (inst, answer) in answers {
            changed |= answer.has_effect();
            self.apply_instance(inst, answer, context);
        }
        changed
    }

    fn apply_ready_signatures(&mut self, signatures: Vec<(GeneralizeId, M::Signature)>) {
        for (sig, signature) in signatures {
            let class = self.graph.find(self.generalizations.get(sig).class());
            self.commit_signature(class, signature);
        }
    }

    /// Commits each snapshot decision whose class has neither been merged nor
    /// decided by an earlier answer in the same fixpoint round.
    fn apply_decisions(&mut self, decisions: Vec<PendingDecision<M::Quotient>>) {
        for PendingDecision {
            class,
            member_len,
            decided,
        } in decisions
        {
            if self.classes.is_class(class) {
                let members = self.classes.of(class).members();
                if members.len() == member_len && members.quotient().is_none() {
                    self.commit_quotient(class, decided);
                }
            }
        }
    }
}

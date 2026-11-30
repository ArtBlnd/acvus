//! Fixpoint phases run once the inference worklist is empty:
//!
//! 1. [`Solver::merge_cycles`]: collapse strongly connected components of
//!    unsigned lower-bound edges.
//! 2. [`Solver::ask_instances_at_fixpoint`]: snapshot-ask all instances resting
//!    until [`Stage::Fixpoint`], then apply their answers.
//! 3. [`Solver::decide_at_fixpoint`]: snapshot-decide all valueless classes
//!    waiting for [`Stage::Fixpoint`], then commit the resulting quotients.
//! 4. [`Solver::ask_at_last_fixpoint`]: snapshot-ask all remaining instances
//!    and valueless classes at [`Stage::AtLastFixpoint`], then apply all
//!    answers and decisions.

use super::Solver;
use super::ask::Answer;
use super::instance::{Fixpoint, InstanceId, InstancePhase};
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

    /// Asks every instance resting for [`Stage::Fixpoint`] against the current
    /// snapshot graph, then applies all answers.
    pub(super) fn ask_instances_at_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let answers = self.collect_resting_answers(Fixpoint::Next, context);
        self.apply_answers(answers, context)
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

    /// Asks all remaining resting instances and undecided valueless classes
    /// against one snapshot graph at [`Stage::AtLastFixpoint`], then applies
    /// all instance answers followed by all valueless decisions.
    pub(super) fn ask_at_last_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let answers = self.collect_resting_answers(Fixpoint::Last, context);
        let decisions = self.collect_valueless_decisions(Fixpoint::Last, context);

        let mut changed = !decisions.is_empty();
        changed |= self.apply_answers(answers, context);
        self.apply_decisions(decisions);
        changed
    }

    /// Snapshot-asks every instance currently in `Resting(fixpoint)`.
    fn collect_resting_answers(
        &mut self,
        fixpoint: Fixpoint,
        context: &mut M::Context,
    ) -> Vec<(InstanceId, Answer<M>)> {
        let stage = fixpoint.stage();
        let mut answers = Vec::new();
        for inst in self.worklist.take_resting(fixpoint) {
            if self.instances.get(inst).phase() != InstancePhase::Resting(fixpoint) {
                continue;
            }
            self.forget_reads(inst);
            if let Some(answer) = self.try_ask_instance(inst, stage, context) {
                answers.push((inst, answer));
            }
        }
        answers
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

    fn apply_answers(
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

//! Fixpoint phases run once the inference worklist is empty:
//!
//! 1. [`Solver::merge_cycles`]: collapse strongly connected components of
//!    unsigned lower-bound edges.
//! 2. [`Solver::ask_tasks_at_fixpoint`]: snapshot-ask all instances and
//!    generalizations resting until [`Stage::Fixpoint`], then apply answers
//!    and commit ready signatures.
//! 3. [`Solver::decide_at_fixpoint`]: snapshot-decide all valueless classes
//!    waiting for [`Stage::Fixpoint`], then commit the resulting quotients.
//! 4. [`Solver::generalize_at_last_fixpoint`]: snapshot-ask all
//!    generalizations resting for [`Stage::AtLastFixpoint`], commit ready
//!    signatures, and re-solve before forcing instances.
//! 5. [`Solver::instantiate_at_last_fixpoint`]: once `generalize` has nothing
//!    left, snapshot-ask all instances resting for [`Stage::AtLastFixpoint`],
//!    apply their answers, and re-solve before a class takes its default.
//! 6. [`Solver::decide_at_last_fixpoint`]: once neither `generalize` nor
//!    `instantiate` has work left, snapshot-decide all remaining valueless
//!    classes at [`Stage::AtLastFixpoint`] (e.g., defaulting a literal). So a
//!    class takes a default only when no signature and no instance is left
//!    that could still say what it is; what that changes is inferred from,
//!    and then the generalizations are asked first again.

use std::collections::HashSet;

use super::Solver;
use super::ask::Answer;
use super::class::DecideState;
use super::task::{Fixpoint, GeneralizeId, InstanceId, Phase, TaskId};
use crate::graph::ClassId;
use crate::model::{Decided, Stage, TypeModel};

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
    /// Makes one class of each group of unsigned classes that wait for one
    /// another.
    ///
    /// A class waits for the classes below it; and a class that is held up
    /// (no quotient, and no instance or signature of its own still to
    /// answer) with every lower bound of its value decided waits for the
    /// undecided values above it, as they wait for it: inferring has
    /// stopped, so it was asked with all that is below it, and had nothing
    /// to answer. Classes that wait for one another are one type, and none
    /// of them is decided before the others: so they are one class. A class
    /// that has a signature is in no group: what is above it is instantiated
    /// from it, and waits for it in that way.
    ///
    /// Only searches from classes whose lower bounds changed since the last
    /// check (`cycle_roots`), and from what was made one here: a class that
    /// was made of a group may have nothing undecided below it, and then
    /// waits for what is above it.
    pub(super) fn merge_cycles(&mut self) -> bool {
        let mut roots = Vec::new();
        for id in self.worklist.take_cycle_roots() {
            let class = self.graph.find(id);
            if self.classes.of_mut(class).take_dirty_for_cycles() {
                roots.push(class);
            }
        }

        let mut is_any_made_one = false;
        while !roots.is_empty() {
            let groups = self.graph.waiting_for_one_another(
                roots,
                |class| !self.classes.of(class).has_signature(),
                |class| self.classes.of(class).is_held_up(),
                |class| self.classes.is_undecided_value(class),
            );
            roots = Vec::with_capacity(groups.len());
            for group in groups {
                for pair in group.windows(2) {
                    self.union(pair[0], pair[1]);
                }
                let made = self.graph.find(group[0]);
                self.queue_decide_once_below_is_decided(made);
                roots.push(made);
                is_any_made_one = true;
            }
        }
        // The classes that were made one were searched from here: the
        // cycle-root flags their merges set are cleared.
        for id in self.worklist.take_cycle_roots() {
            let class = self.graph.find(id);
            self.classes.of_mut(class).clear_dirty_for_cycles();
        }
        is_any_made_one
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
        let decisions = self.collect_fixpoint_decisions(context);
        let changed = !decisions.is_empty();
        self.apply_decisions(decisions);
        changed
    }

    /// Priority 3 at [`Stage::AtLastFixpoint`]: once neither `generalize` nor
    /// `instantiate` has work left, asks [`TypeModel::decide`] for all
    /// remaining valueless classes against one snapshot graph and commits any
    /// resulting quotients, so inference re-runs and the generalizations are
    /// asked first again.
    pub(super) fn decide_at_last_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let decisions = self.collect_last_fixpoint_decisions(context);
        let changed = !decisions.is_empty();
        self.apply_decisions(decisions);
        changed
    }

    /// Priority 1 at [`Stage::AtLastFixpoint`]: asks all generalizations
    /// resting for [`Stage::AtLastFixpoint`] against one snapshot graph and
    /// commits ready signatures so inference re-runs before instances are
    /// forced.
    pub(super) fn generalize_at_last_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let signatures = self.collect_resting_generalizations(Fixpoint::Last, context);
        let changed = !signatures.is_empty();
        self.apply_ready_signatures(signatures);
        changed
    }

    /// Priority 2 at [`Stage::AtLastFixpoint`]: once `generalize` has nothing
    /// left, asks all instances resting for [`Stage::AtLastFixpoint`] against
    /// one snapshot graph and applies them, so inference re-runs before a
    /// class takes its default.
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

    /// Asks `decide` in [`Stage::Fixpoint`] of the valueless classes that
    /// were held up while inferring, from the lowest up, against one
    /// snapshot graph.
    ///
    /// A class is asked once none of its lower bounds is still to be asked
    /// here. One that has no lower bound is not asked: nothing below gives it
    /// a quotient, and what is above it is asked with it as a lower bound.
    /// Where a class answers nothing, the classes above it are asked in
    /// turn; where there is none above it, it waits for
    /// [`Stage::AtLastFixpoint`]. A class above one that was decided here is
    /// not asked: it is asked once that decision is applied.
    fn collect_fixpoint_decisions(
        &mut self,
        context: &mut M::Context,
    ) -> Vec<PendingDecision<M::Quotient>> {
        let mut waiting: Vec<ClassId> = Vec::new();
        for id in self.worklist.take_valueless(Fixpoint::Next) {
            let class = self.graph.find(id);
            let is_waiting = self.classes.of(class).decide_state() == DecideState::AtFixpoint;
            if is_waiting && !waiting.contains(&class) {
                waiting.push(class);
            }
        }

        let mut decisions = Vec::new();
        let mut decided: HashSet<ClassId> = HashSet::new();
        loop {
            let mut held_up = Vec::with_capacity(waiting.len());
            for class in &waiting {
                if self.is_below_still_to_be_asked(*class, &decided) {
                    held_up.push(*class);
                    continue;
                }
                let was_waiting = self
                    .classes
                    .of_mut(*class)
                    .take_fixpoint_decide(Fixpoint::Next);
                debug_assert!(was_waiting, "a class that waits is at the fixpoint");
                let has_above = !self.graph.above(*class).is_empty();
                if !self.below(*class).has_value() {
                    if !has_above {
                        self.schedule_decide_at_last(*class);
                    }
                    continue;
                }
                match self.ask_decide(*class, None, Stage::Fixpoint, context) {
                    Some(answer) => {
                        decided.insert(*class);
                        decisions.push(PendingDecision {
                            class: *class,
                            member_len: self.classes.of(*class).members().len(),
                            decided: answer,
                        });
                    }
                    None if !has_above => self.schedule_decide_at_last(*class),
                    None => {}
                }
            }
            let is_any_gone_through = held_up.len() < waiting.len();
            waiting = held_up;
            if !is_any_gone_through {
                break;
            }
        }
        // What is still held up waits for the next fixpoint.
        for class in waiting {
            self.worklist.push_valueless(Fixpoint::Next, class);
        }
        decisions
    }

    /// Whether a lower bound of the value of `class` is still to be asked at
    /// this fixpoint, or was decided at it and has not got its quotient yet.
    fn is_below_still_to_be_asked(&self, class: ClassId, decided: &HashSet<ClassId>) -> bool {
        self.below(class).values().any(|lower| {
            decided.contains(&lower)
                || self.classes.of(lower).decide_state() == DecideState::AtFixpoint
        })
    }

    /// Asks `decide` in [`Stage::AtLastFixpoint`] of every class that waits
    /// for it, against one snapshot graph.
    fn collect_last_fixpoint_decisions(
        &mut self,
        context: &mut M::Context,
    ) -> Vec<PendingDecision<M::Quotient>> {
        let mut decisions = Vec::new();
        for id in self.worklist.take_valueless(Fixpoint::Last) {
            let class = self.graph.find(id);
            if !self
                .classes
                .of_mut(class)
                .take_fixpoint_decide(Fixpoint::Last)
            {
                continue;
            }
            if let Some(decided) = self.ask_decide(class, None, Stage::AtLastFixpoint, context) {
                decisions.push(PendingDecision {
                    class,
                    member_len: self.classes.of(class).members().len(),
                    decided,
                });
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

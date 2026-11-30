//! Worklists for inference, fixpoint rounds, and cycle detection.
//!
//! Each buffer here is a plain queue or list with **lazy deduplication**:
//! authoritative state lives on [`super::class::ClassState`] and
//! [`super::task::Task`]. When an entry is popped, the solver checks whether
//! the target's current state still matches the buffer it came from, avoiding
//! removals and migrations across sets on every transition or class merge.

use std::collections::VecDeque;
use std::mem;

use super::task::{Fixpoint, GeneralizeId, InstanceId, TaskId};
use crate::graph::ClassId;

/// Pure worklist buffers for [`super::Solver`].
#[derive(Default)]
pub(super) struct Worklist {
    /// Classes queued for `decide` in `Stage::Infer` (drained before `to_ask`).
    to_decide: VecDeque<ClassId>,
    /// Instances and generalizations queued for `Stage::Infer`.
    to_ask: VecDeque<TaskId>,
    /// Instances resting until `Stage::Fixpoint`.
    resting_instances_next: Vec<InstanceId>,
    /// Instances resting until `Stage::AtLastFixpoint`.
    resting_instances_last: Vec<InstanceId>,
    /// Generalizations resting until `Stage::Fixpoint`.
    resting_gens_next: Vec<GeneralizeId>,
    /// Generalizations resting until `Stage::AtLastFixpoint`.
    resting_gens_last: Vec<GeneralizeId>,
    /// Valueless classes waiting for `Stage::Fixpoint`.
    valueless_next: Vec<ClassId>,
    /// Valueless classes waiting for `Stage::AtLastFixpoint`.
    valueless_last: Vec<ClassId>,
    /// Classes whose lower bounds changed since the last SCC cycle check.
    cycle_roots: Vec<ClassId>,
}

impl Worklist {
    pub(super) fn push_decide(&mut self, class: ClassId) {
        self.to_decide.push_back(class);
    }

    pub(super) fn pop_decide(&mut self) -> Option<ClassId> {
        self.to_decide.pop_front()
    }

    pub(super) fn push_ask(&mut self, task: TaskId) {
        self.to_ask.push_back(task);
    }

    pub(super) fn pop_ask(&mut self) -> Option<TaskId> {
        self.to_ask.pop_front()
    }

    pub(super) fn push_resting_instance(&mut self, fixpoint: Fixpoint, inst: InstanceId) {
        match fixpoint {
            Fixpoint::Next => self.resting_instances_next.push(inst),
            Fixpoint::Last => self.resting_instances_last.push(inst),
        }
    }

    pub(super) fn take_resting_instances(&mut self, fixpoint: Fixpoint) -> Vec<InstanceId> {
        match fixpoint {
            Fixpoint::Next => mem::take(&mut self.resting_instances_next),
            Fixpoint::Last => mem::take(&mut self.resting_instances_last),
        }
    }

    pub(super) fn push_resting_generalization(&mut self, fixpoint: Fixpoint, sig: GeneralizeId) {
        match fixpoint {
            Fixpoint::Next => self.resting_gens_next.push(sig),
            Fixpoint::Last => self.resting_gens_last.push(sig),
        }
    }

    pub(super) fn take_resting_generalizations(&mut self, fixpoint: Fixpoint) -> Vec<GeneralizeId> {
        match fixpoint {
            Fixpoint::Next => mem::take(&mut self.resting_gens_next),
            Fixpoint::Last => mem::take(&mut self.resting_gens_last),
        }
    }

    pub(super) fn push_valueless(&mut self, fixpoint: Fixpoint, class: ClassId) {
        match fixpoint {
            Fixpoint::Next => self.valueless_next.push(class),
            Fixpoint::Last => self.valueless_last.push(class),
        }
    }

    pub(super) fn take_valueless(&mut self, fixpoint: Fixpoint) -> Vec<ClassId> {
        match fixpoint {
            Fixpoint::Next => mem::take(&mut self.valueless_next),
            Fixpoint::Last => mem::take(&mut self.valueless_last),
        }
    }

    pub(super) fn push_cycle_root(&mut self, class: ClassId) {
        self.cycle_roots.push(class);
    }

    pub(super) fn take_cycle_roots(&mut self) -> Vec<ClassId> {
        mem::take(&mut self.cycle_roots)
    }

    // Inspection helpers for coherence checks.

    pub(super) fn decide_entries(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.to_decide.iter().copied()
    }

    pub(super) fn ask_entries(&self) -> impl Iterator<Item = TaskId> + '_ {
        self.to_ask.iter().copied()
    }

    pub(super) fn resting_entries(&self, fixpoint: Fixpoint) -> impl Iterator<Item = TaskId> + '_ {
        let (insts, gens) = match fixpoint {
            Fixpoint::Next => (&self.resting_instances_next, &self.resting_gens_next),
            Fixpoint::Last => (&self.resting_instances_last, &self.resting_gens_last),
        };
        insts
            .iter()
            .copied()
            .map(TaskId::Instance)
            .chain(gens.iter().copied().map(TaskId::Generalize))
    }

    pub(super) fn valueless_entries(
        &self,
        fixpoint: Fixpoint,
    ) -> impl Iterator<Item = ClassId> + '_ {
        match fixpoint {
            Fixpoint::Next => self.valueless_next.iter().copied(),
            Fixpoint::Last => self.valueless_last.iter().copied(),
        }
    }

    pub(super) fn cycle_root_entries(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.cycle_roots.iter().copied()
    }
}

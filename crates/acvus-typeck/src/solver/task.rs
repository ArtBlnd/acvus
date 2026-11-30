//! Shared lifecycle state machine for solver tasks (instances and generalizations).
//!
//! Both [`crate::Solver::instance`] and [`crate::Solver::signature`] attach a
//! task to a class with a permanent id ([`InstanceId`] or [`GeneralizeId`]).
//! Every task shares the same explicit [`Phase`] state machine:
//!
//! | From | Trigger | Guard | To |
//! |---|---|---|---|
//! | (created) | `Solver::instance` / `Solver::signature` | gate holds / fails | `Queued` / `Blocked` |
//! | `Queued` | popped in `Infer` | gate holds / fails | `InFlight` / `Blocked` |
//! | `Resting(Next)` | popped in `Fixpoint` | gate holds / fails | `InFlight` / `Blocked` |
//! | `Resting(Last)` | popped in `AtLastFixpoint` | gate holds / fails | `InFlight` / `Blocked` |
//! | `InFlight` | `Ready` | — | `Ready` |
//! | `InFlight` | `Pending` | `Infer` / `Fixpoint` / `AtLastFixpoint` | `Resting(Next)` / `Resting(Last)` / `Stalled` |
//! | `Blocked` | precondition newly holds | gate holds | `Queued` |
//! | `Resting(_)` / `Stalled` | watched class changed, holes added, or lower/instance changed | gate holds / fails | `Queued` / `Blocked` |
//! | `Ready` (instance only) | lower bounds changed | `unsigned_below == 0` / `> 0` | `Queued` / `Blocked` |
//!
//! Gate conditions:
//! - `Instance`: `all_below_signed()` (`unsigned_below == 0`).
//! - `Generalize`: `can_generalize()` (`unsigned_below == 0 && pending_instances.is_empty()`).
//!
//! `Blocked` never transitions directly to `InFlight`: it must first wake to
//! `Queued` once its gate holds. A `Ready` generalization is permanent and
//! never restarts; its signature moves into the class's signature list.

use std::mem;

use crate::graph::ClassId;
use crate::model::Stage;

/// Identifier of an instance attached via [`crate::Solver::instance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct InstanceId(usize);

/// Identifier of a signature attached via [`crate::Solver::signature`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct GeneralizeId(usize);

/// Unified identifier for scheduling and read-watching across both task kinds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum TaskId {
    Instance(InstanceId),
    Generalize(GeneralizeId),
}

/// Which fixpoint round a resting task or valueless class waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fixpoint {
    /// The next [`Stage::Fixpoint`] round.
    Next,
    /// The final [`Stage::AtLastFixpoint`] round.
    Last,
}

impl Fixpoint {
    pub(super) fn stage(self) -> Stage {
        match self {
            Self::Next => Stage::Fixpoint,
            Self::Last => Stage::AtLastFixpoint,
        }
    }
}

/// Mutually exclusive lifecycle and scheduling phase of one task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Phase {
    /// On the `to_ask` worklist, ready to be tried in [`Stage::Infer`].
    Queued,
    /// Waiting because its ordering precondition does not currently hold.
    Blocked,
    /// Returned `Pending` in `Infer` or `Fixpoint`; watches `reads` and waits
    /// until the indicated fixpoint round.
    Resting(Fixpoint),
    /// Returned `Pending` in `AtLastFixpoint`; watches `reads` only.
    Stalled,
    /// Temporarily checked out while the [`crate::TypeModel`] callback executes.
    InFlight,
    /// Returned `Ready`. Instances stay here for `generalize` and restart if
    /// lower bounds change; generalizations are permanent once `Ready`.
    Ready,
}

/// Payload owned by an instance between [`crate::TypeModel::instantiate`] calls.
pub(super) struct InstanceData<I> {
    pub(super) so_far: I,
    pub(super) holes: Vec<ClassId>,
}

/// Encapsulated task record shared by [`Instances`] and [`Generalizations`].
///
/// Invariants:
/// - `reads` is empty whenever `phase` is not `Resting(_)` or `Stalled`.
/// - `payload` is `Some` in `Queued`, `Blocked`, `Resting(_)`, `Stalled`, and
///   (for instances) `Ready`; it is `None` in `InFlight` and (for completed
///   generalizations) `Ready`.
pub(super) struct Task<P> {
    class: ClassId,
    phase: Phase,
    payload: Option<P>,
    reads: Vec<ClassId>,
}

impl<P> Task<P> {
    fn new(class: ClassId, payload: P) -> Self {
        Self {
            class,
            phase: Phase::Queued,
            payload: Some(payload),
            reads: Vec::new(),
        }
    }

    pub(super) fn class(&self) -> ClassId {
        self.class
    }

    pub(super) fn phase(&self) -> Phase {
        self.phase
    }

    pub(super) fn reads(&self) -> &[ClassId] {
        &self.reads
    }

    pub(super) fn is_watching_reads(&self) -> bool {
        matches!(self.phase, Phase::Resting(_) | Phase::Stalled)
    }

    pub(super) fn payload(&self) -> &P {
        self.payload
            .as_ref()
            .expect("task in this phase holds a payload")
    }

    pub(super) fn payload_mut(&mut self) -> &mut P {
        self.payload
            .as_mut()
            .expect("task in this phase holds a payload")
    }

    pub(super) fn take_reads(&mut self) -> Vec<ClassId> {
        mem::take(&mut self.reads)
    }

    pub(super) fn record_read(&mut self, class: ClassId) {
        debug_assert!(
            self.is_watching_reads(),
            "only Resting/Stalled tasks watch reads"
        );
        self.reads.push(class);
    }

    /// Transitions `Queued` or `Resting(_)` to `InFlight` and hands out `payload`.
    pub(super) fn checkout(&mut self) -> P {
        debug_assert!(
            matches!(self.phase, Phase::Queued | Phase::Resting(_)),
            "unexpected phase {:?} on checkout",
            self.phase
        );
        debug_assert!(
            self.reads.is_empty(),
            "reads must be forgotten before checkout"
        );
        self.phase = Phase::InFlight;
        self.payload.take().expect("checked-out task held payload")
    }

    /// Transitions `InFlight` to `Ready`, retaining `payload` on the task
    /// (used by instances).
    pub(super) fn finish_ready_with(&mut self, payload: P) {
        debug_assert_eq!(self.phase, Phase::InFlight);
        self.phase = Phase::Ready;
        self.payload = Some(payload);
    }

    /// Transitions `InFlight` to `Ready` with no retained payload
    /// (used by generalizations whose ready signature moves to the class).
    pub(super) fn finish_ready_consumed(&mut self) {
        debug_assert_eq!(self.phase, Phase::InFlight);
        self.phase = Phase::Ready;
    }

    /// Transitions `InFlight` to `Resting(Next)`, `Resting(Last)`, or `Stalled`
    /// depending on `stage`.
    #[must_use]
    pub(super) fn finish_pending(&mut self, payload: P, stage: Stage) -> Option<Fixpoint> {
        debug_assert_eq!(self.phase, Phase::InFlight);
        let next = match stage {
            Stage::Infer => Some(Fixpoint::Next),
            Stage::Fixpoint => Some(Fixpoint::Last),
            Stage::AtLastFixpoint => None,
        };
        self.phase = match next {
            Some(fixpoint) => Phase::Resting(fixpoint),
            None => Phase::Stalled,
        };
        self.payload = Some(payload);
        next
    }

    /// Moves a non-`InFlight` task with forgotten reads to `Blocked`.
    pub(super) fn set_blocked(&mut self) {
        debug_assert_ne!(self.phase, Phase::InFlight);
        debug_assert!(
            self.reads.is_empty(),
            "reads must be forgotten before blocking"
        );
        self.phase = Phase::Blocked;
    }

    /// Moves a non-`Queued`, non-`InFlight` task with forgotten reads to `Queued`.
    /// Returns `true` iff the transition occurred and caller should enqueue it.
    #[must_use]
    pub(super) fn set_queued(&mut self) -> bool {
        debug_assert_ne!(self.phase, Phase::InFlight);
        debug_assert!(
            self.reads.is_empty(),
            "reads must be forgotten before queuing"
        );
        if self.phase == Phase::Queued {
            return false;
        }
        self.phase = Phase::Queued;
        true
    }
}

impl<I> Task<InstanceData<I>> {
    pub(super) fn ready_so_far(&self) -> &I {
        debug_assert_eq!(self.phase, Phase::Ready, "instance must be ready");
        &self.payload().so_far
    }

    pub(super) fn add_hole(&mut self, hole: ClassId) {
        debug_assert!(
            !matches!(self.phase, Phase::InFlight | Phase::Ready),
            "only a pending instance requests holes"
        );
        self.payload_mut().holes.push(hole);
    }
}

/// Arena of all instances belonging to a solver.
pub(super) struct Instances<I> {
    all: Vec<Task<InstanceData<I>>>,
}

impl<I> Default for Instances<I> {
    fn default() -> Self {
        Self { all: Vec::new() }
    }
}

impl<I> Instances<I> {
    pub(super) fn add(&mut self, class: ClassId, so_far: I) -> InstanceId {
        let id = InstanceId(self.all.len());
        self.all.push(Task::new(
            class,
            InstanceData {
                so_far,
                holes: Vec::new(),
            },
        ));
        id
    }

    pub(super) fn get(&self, id: InstanceId) -> &Task<InstanceData<I>> {
        &self.all[id.0]
    }

    pub(super) fn get_mut(&mut self, id: InstanceId) -> &mut Task<InstanceData<I>> {
        &mut self.all[id.0]
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (InstanceId, &Task<InstanceData<I>>)> {
        self.all
            .iter()
            .enumerate()
            .map(|(index, task)| (InstanceId(index), task))
    }
}

/// Arena of all generalizations belonging to a solver.
pub(super) struct Generalizations<S> {
    all: Vec<Task<S>>,
}

impl<S> Default for Generalizations<S> {
    fn default() -> Self {
        Self { all: Vec::new() }
    }
}

impl<S> Generalizations<S> {
    pub(super) fn add(&mut self, class: ClassId, so_far: S) -> GeneralizeId {
        let id = GeneralizeId(self.all.len());
        self.all.push(Task::new(class, so_far));
        id
    }

    pub(super) fn get(&self, id: GeneralizeId) -> &Task<S> {
        &self.all[id.0]
    }

    pub(super) fn get_mut(&mut self, id: GeneralizeId) -> &mut Task<S> {
        &mut self.all[id.0]
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (GeneralizeId, &Task<S>)> {
        self.all
            .iter()
            .enumerate()
            .map(|(index, task)| (GeneralizeId(index), task))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;

    #[test]
    fn instance_transitions_preserve_payload_and_reuse_id() {
        let mut graph = Graph::default();
        let class = graph.add();
        let hole = graph.add();
        let mut instances = Instances::default();
        let id = instances.add(class, 10u32);

        let inst = instances.get_mut(id);
        assert_eq!(inst.phase(), Phase::Queued);

        let mut data = inst.checkout();
        assert_eq!(inst.phase(), Phase::InFlight);
        data.so_far += 5;
        assert_eq!(
            inst.finish_pending(data, Stage::Infer),
            Some(Fixpoint::Next)
        );
        assert_eq!(inst.phase(), Phase::Resting(Fixpoint::Next));

        inst.add_hole(hole);
        assert!(inst.set_queued());
        assert!(!inst.set_queued());

        let data = inst.checkout();
        assert_eq!(data.so_far, 15);
        assert_eq!(data.holes, [hole]);
        inst.finish_ready_with(data);
        assert_eq!(inst.phase(), Phase::Ready);
        assert_eq!(*inst.ready_so_far(), 15);

        // Restarting reuses the same InstanceId and preserves so_far + holes.
        assert!(inst.set_queued());
        let data = inst.checkout();
        assert_eq!(data.so_far, 15);
        assert_eq!(data.holes, [hole]);
    }

    #[test]
    fn generalization_transitions_through_pending_stages_to_permanent_ready() {
        let mut graph = Graph::default();
        let class = graph.add();
        let mut gens = Generalizations::default();
        let id = gens.add(class, 1u32);

        let sig = gens.get_mut(id);
        let state = sig.checkout();
        assert_eq!(state, 1);
        assert_eq!(
            sig.finish_pending(state + 1, Stage::Infer),
            Some(Fixpoint::Next)
        );
        assert_eq!(sig.phase(), Phase::Resting(Fixpoint::Next));

        let state = sig.checkout();
        assert_eq!(state, 2);
        assert_eq!(
            sig.finish_pending(state + 1, Stage::Fixpoint),
            Some(Fixpoint::Last)
        );
        assert_eq!(sig.phase(), Phase::Resting(Fixpoint::Last));

        let state = sig.checkout();
        assert_eq!(state, 3);
        sig.finish_ready_consumed();
        assert_eq!(sig.phase(), Phase::Ready);
    }
}

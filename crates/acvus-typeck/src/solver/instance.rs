//! Instance lifecycle state machine.
//!
//! Every instance given to [`crate::Solver::instance`] gets a permanent
//! [`InstanceId`] that is reused whenever its class's lower bounds change.
//! Its lifecycle phase is represented by [`InstancePhase`], with transitions:
//!
//! | From | Trigger | Guard | To |
//! |---|---|---|---|
//! | (created) | `Solver::instance` | `unsigned_below == 0` / `> 0` | `Queued` / `Blocked` |
//! | `Queued` | popped in `Infer` | `unsigned_below == 0` / `> 0` | `InFlight` / `Blocked` |
//! | `Resting(Next)` | popped in `Fixpoint` | `unsigned_below == 0` / `> 0` | `InFlight` / `Blocked` |
//! | `Resting(Last)` | popped in `AtLastFixpoint` | `unsigned_below == 0` / `> 0` | `InFlight` / `Blocked` |
//! | `InFlight` | `Instantiated::Ready` | — | `Ready` |
//! | `InFlight` | `Instantiated::Pending` | `Infer` / `Fixpoint` / `AtLastFixpoint` | `Resting(Next)` / `Resting(Last)` / `Stalled` |
//! | `Blocked` | `union` unblocks or lower signed | `unsigned_below == 0` | `Queued` |
//! | `Resting(_)` / `Stalled` | watched class changed, holes added, or lower changed | `unsigned_below == 0` / `> 0` | `Queued` / `Blocked` |
//! | `Ready` | lower bounds changed | `unsigned_below == 0` / `> 0` | `Queued` / `Blocked` |
//!
//! `Blocked` never transitions directly to `InFlight`: it must first wake to
//! `Queued` once `unsigned_below == 0`.

use std::mem;

use crate::graph::ClassId;
use crate::model::Stage;

/// Identifier of an instance owned by a solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct InstanceId(usize);

/// Which fixpoint round a resting instance or valueless class waits for.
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

/// Mutually exclusive lifecycle and scheduling phase of one instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum InstancePhase {
    /// On the `to_ask` worklist, ready to be tried in [`Stage::Infer`].
    Queued,
    /// Waiting because its class still has unsigned lower bounds (`unsigned_below > 0`).
    Blocked,
    /// Returned `Pending` in `Infer` or `Fixpoint`; watches `reads` and waits
    /// until the indicated fixpoint round.
    Resting(Fixpoint),
    /// Returned `Pending` in `AtLastFixpoint`; watches `reads` only.
    Stalled,
    /// Temporarily checked out while `TypeModel::instantiate` is executing.
    InFlight,
    /// Returned `Ready`; preserved for `generalize` and restarted if lower bounds change.
    Ready,
}

/// Payload owned by an instance between `TypeModel::instantiate` calls.
pub(super) struct InstanceData<I> {
    pub(super) so_far: I,
    pub(super) holes: Vec<ClassId>,
}

/// One instance and its complete scheduling state.
///
/// Invariants maintained by this type:
/// - `data.is_some() == (phase != InstancePhase::InFlight)`
/// - `reads` is empty whenever `phase` is not `Resting(_)` or `Stalled`.
pub(super) struct Instance<I> {
    /// An id of the class this instance belongs to (canonicalized via `Graph::find`).
    class: ClassId,
    phase: InstancePhase,
    data: Option<InstanceData<I>>,
    /// Classes registered as watched by this instance during its last `instantiate` call.
    reads: Vec<ClassId>,
}

impl<I> Instance<I> {
    fn new(class: ClassId, so_far: I) -> Self {
        Self {
            class,
            phase: InstancePhase::Queued,
            data: Some(InstanceData {
                so_far,
                holes: Vec::new(),
            }),
            reads: Vec::new(),
        }
    }

    pub(super) fn class(&self) -> ClassId {
        self.class
    }

    pub(super) fn phase(&self) -> InstancePhase {
        self.phase
    }

    pub(super) fn reads(&self) -> &[ClassId] {
        &self.reads
    }

    pub(super) fn is_watching_reads(&self) -> bool {
        matches!(
            self.phase,
            InstancePhase::Resting(_) | InstancePhase::Stalled
        )
    }

    /// Borrows `so_far` of a `Ready` instance (for `TypeModel::generalize`).
    pub(super) fn ready_so_far(&self) -> &I {
        debug_assert_eq!(self.phase, InstancePhase::Ready, "instance must be ready");
        &self
            .data
            .as_ref()
            .expect("non-InFlight instance holds data")
            .so_far
    }

    /// Appends a newly allocated hole id for a pending instance.
    pub(super) fn add_hole(&mut self, hole: ClassId) {
        debug_assert!(
            !matches!(self.phase, InstancePhase::InFlight | InstancePhase::Ready),
            "only a pending instance requests holes"
        );
        self.data
            .as_mut()
            .expect("non-InFlight instance holds data")
            .holes
            .push(hole);
    }

    /// Removes and returns all recorded read classes of this instance.
    pub(super) fn take_reads(&mut self) -> Vec<ClassId> {
        mem::take(&mut self.reads)
    }

    /// Records `class` as watched by this instance.
    pub(super) fn record_read(&mut self, class: ClassId) {
        debug_assert!(
            self.is_watching_reads(),
            "only Resting/Stalled instances watch reads"
        );
        self.reads.push(class);
    }

    /// Transitions `Queued` or `Resting(_)` to `InFlight` and hands out its data.
    pub(super) fn checkout(&mut self) -> InstanceData<I> {
        debug_assert!(
            matches!(
                self.phase,
                InstancePhase::Queued | InstancePhase::Resting(_)
            ),
            "unexpected phase {:?} on checkout",
            self.phase
        );
        debug_assert!(
            self.reads.is_empty(),
            "reads must be forgotten before checkout"
        );
        self.phase = InstancePhase::InFlight;
        self.data.take().expect("checked-out instance held data")
    }

    /// Transitions `InFlight` to `Ready` with its updated payload.
    pub(super) fn finish_ready(&mut self, data: InstanceData<I>) {
        debug_assert_eq!(self.phase, InstancePhase::InFlight);
        self.phase = InstancePhase::Ready;
        self.data = Some(data);
    }

    /// Transitions `InFlight` to `Resting(Next)`, `Resting(Last)`, or `Stalled`
    /// depending on the stage it was just asked in.
    #[must_use]
    pub(super) fn finish_pending(
        &mut self,
        data: InstanceData<I>,
        stage: Stage,
    ) -> Option<Fixpoint> {
        debug_assert_eq!(self.phase, InstancePhase::InFlight);
        let next = match stage {
            Stage::Infer => Some(Fixpoint::Next),
            Stage::Fixpoint => Some(Fixpoint::Last),
            Stage::AtLastFixpoint => None,
        };
        self.phase = match next {
            Some(fixpoint) => InstancePhase::Resting(fixpoint),
            None => InstancePhase::Stalled,
        };
        self.data = Some(data);
        next
    }

    /// Moves a `Queued` or `Resting(_)` or `Stalled` or `Ready` instance to `Blocked`.
    pub(super) fn set_blocked(&mut self) {
        debug_assert_ne!(self.phase, InstancePhase::InFlight);
        debug_assert!(
            self.reads.is_empty(),
            "reads must be forgotten before blocking"
        );
        self.phase = InstancePhase::Blocked;
    }

    /// Moves a non-`Queued`, non-`InFlight` instance to `Queued`.
    /// Returns `true` if the transition happened (so caller should enqueue it).
    #[must_use]
    pub(super) fn set_queued(&mut self) -> bool {
        debug_assert_ne!(self.phase, InstancePhase::InFlight);
        debug_assert!(
            self.reads.is_empty(),
            "reads must be forgotten before queuing"
        );
        if self.phase == InstancePhase::Queued {
            return false;
        }
        self.phase = InstancePhase::Queued;
        true
    }
}

/// Arena of all instances belonging to a solver.
pub(super) struct Instances<I> {
    all: Vec<Instance<I>>,
}

impl<I> Default for Instances<I> {
    fn default() -> Self {
        Self { all: Vec::new() }
    }
}

impl<I> Instances<I> {
    /// Allocates a new `Queued` instance for `class`.
    pub(super) fn add(&mut self, class: ClassId, so_far: I) -> InstanceId {
        let id = InstanceId(self.all.len());
        self.all.push(Instance::new(class, so_far));
        id
    }

    pub(super) fn get(&self, id: InstanceId) -> &Instance<I> {
        &self.all[id.0]
    }

    pub(super) fn get_mut(&mut self, id: InstanceId) -> &mut Instance<I> {
        &mut self.all[id.0]
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = (InstanceId, &Instance<I>)> {
        self.all
            .iter()
            .enumerate()
            .map(|(index, instance)| (InstanceId(index), instance))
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
        assert_eq!(inst.phase(), InstancePhase::Queued);

        let mut data = inst.checkout();
        assert_eq!(inst.phase(), InstancePhase::InFlight);
        data.so_far += 5;
        assert_eq!(
            inst.finish_pending(data, Stage::Infer),
            Some(Fixpoint::Next)
        );
        assert_eq!(inst.phase(), InstancePhase::Resting(Fixpoint::Next));

        inst.add_hole(hole);
        assert!(inst.set_queued());
        assert!(!inst.set_queued());

        let data = inst.checkout();
        assert_eq!(data.so_far, 15);
        assert_eq!(data.holes, [hole]);
        inst.finish_ready(data);
        assert_eq!(inst.phase(), InstancePhase::Ready);
        assert_eq!(*inst.ready_so_far(), 15);

        // Restarting reuses the same InstanceId and preserves so_far + holes.
        assert!(inst.set_queued());
        let data = inst.checkout();
        assert_eq!(data.so_far, 15);
        assert_eq!(data.holes, [hole]);
    }
}

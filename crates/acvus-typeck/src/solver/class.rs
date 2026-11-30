//! Unified per-class state and lower-bound signature accounting.
//!
//! Every equivalence class has a single [`ClassState`] entry indexed by its
//! canonical representative [`ClassId`] inside [`ClassTable`]. All fields of
//! [`ClassState`] are private so that invariants coupling `unsigned_below`,
//! `pending_instances`, `ready_instances`, `generalize_state`, and
//! `decide_state` are enforced in this module alone.

use std::collections::HashSet;
use std::mem;

use super::instance::{Fixpoint, InstanceId};
use super::members::{ClassMembers, Ring, Rings};
use super::per_class::PerClass;
use crate::graph::{ClassId, Graph, Merged};

/// Scheduling state of `TypeModel::decide` for one equivalence class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecideState {
    /// Not scheduled on any queue or fixpoint list.
    Idle,
    /// On the `to_decide` queue (has at least one value, decided in `Stage::Infer`).
    Queued,
    /// Valueless; waiting to be asked at the next `Stage::Fixpoint`.
    AtFixpoint,
    /// Valueless and undecided at `Stage::Fixpoint`; waiting for `Stage::AtLastFixpoint`.
    AtLastFixpoint,
}

impl DecideState {
    pub(super) fn for_fixpoint(fixpoint: Fixpoint) -> Self {
        match fixpoint {
            Fixpoint::Next => Self::AtFixpoint,
            Fixpoint::Last => Self::AtLastFixpoint,
        }
    }
}

/// Which worklist [`ClassState::schedule_decide`] transitioned a class onto.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DecideSchedule {
    /// Enqueue on `to_decide` (`Stage::Infer`).
    Infer,
    /// Enqueue on `valueless_next` (`Stage::Fixpoint`).
    Fixpoint,
}

/// Scheduling state of `TypeModel::generalize` for one equivalence class.
///
/// Invariants (outside the brief window between `ask_instance` and `apply_instance`):
/// - `Queued`  => `unsigned_below == 0 && pending_instances.is_empty()`
/// - `Waiting` => `unsigned_below > 0 || !pending_instances.is_empty()`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GeneralizeState {
    /// No signature is currently pending (none requested, or already produced).
    Idle,
    /// A signature is needed, waiting for `unsigned_below == 0 && pending_instances.is_empty()`.
    Waiting,
    /// Preconditions hold; queued on `to_ask` via `WorkItem::Generalize`.
    Queued,
}

/// Complete solver state kept for one equivalence class representative.
pub(super) struct ClassState<S> {
    members: ClassMembers,
    decide_state: DecideState,
    generalize_state: GeneralizeState,
    /// Number of classes strictly below this class that have no signature yet.
    unsigned_below: usize,
    /// Signatures already produced for this class (immutable once pushed).
    signatures: Vec<S>,
    /// Instances of this class that are not `Ready`.
    pending_instances: HashSet<InstanceId>,
    /// Instances of this class that are currently `Ready`.
    ready_instances: Vec<InstanceId>,
    /// `Resting` or `Stalled` instances currently watching this class.
    readers: HashSet<InstanceId>,
    /// Whether this class is queued as a starting point for SCC cycle detection.
    dirty_for_cycles: bool,
}

impl<S> ClassState<S> {
    fn new(id: ClassId, is_value: bool) -> Self {
        Self {
            members: ClassMembers::singleton(id, is_value),
            decide_state: DecideState::Idle,
            generalize_state: GeneralizeState::Idle,
            unsigned_below: 0,
            signatures: Vec::new(),
            pending_instances: HashSet::new(),
            ready_instances: Vec::new(),
            readers: HashSet::new(),
            dirty_for_cycles: false,
        }
    }

    // -- Read-only accessors -------------------------------------------------

    pub(super) fn members(&self) -> &ClassMembers {
        &self.members
    }

    pub(super) fn decide_state(&self) -> DecideState {
        self.decide_state
    }

    pub(super) fn generalize_state(&self) -> GeneralizeState {
        self.generalize_state
    }

    pub(super) fn has_signature(&self) -> bool {
        !self.signatures.is_empty()
    }

    pub(super) fn signatures(&self) -> &[S] {
        &self.signatures
    }

    pub(super) fn all_below_signed(&self) -> bool {
        self.unsigned_below == 0
    }

    pub(super) fn can_generalize(&self) -> bool {
        self.unsigned_below == 0 && self.pending_instances.is_empty()
    }

    pub(super) fn pending_instances(&self) -> &HashSet<InstanceId> {
        &self.pending_instances
    }

    pub(super) fn ready_instances(&self) -> &[InstanceId] {
        &self.ready_instances
    }

    pub(super) fn readers(&self) -> &HashSet<InstanceId> {
        &self.readers
    }

    pub(super) fn is_dirty_for_cycles(&self) -> bool {
        self.dirty_for_cycles
    }

    // -- Decide transitions --------------------------------------------------

    /// Transitions `decide_state` to `Queued` (if this class has a value) or
    /// `AtFixpoint` (if valueless). Returns `Some` iff the state changed and
    /// the caller should enqueue this class on the corresponding worklist.
    #[must_use]
    pub(super) fn schedule_decide(&mut self) -> Option<DecideSchedule> {
        if self.members.has_value() {
            if self.decide_state != DecideState::Queued {
                self.decide_state = DecideState::Queued;
                return Some(DecideSchedule::Infer);
            }
        } else if self.decide_state != DecideState::AtFixpoint {
            self.decide_state = DecideState::AtFixpoint;
            return Some(DecideSchedule::Fixpoint);
        }
        None
    }

    /// Transitions `decide_state` to `AtLastFixpoint`, returning `true` iff
    /// the state changed and the caller should enqueue it.
    #[must_use]
    pub(super) fn schedule_decide_at_last(&mut self) -> bool {
        if self.decide_state == DecideState::AtLastFixpoint {
            return false;
        }
        self.decide_state = DecideState::AtLastFixpoint;
        true
    }

    /// Consumes `DecideState::Queued` -> `Idle`; returns `true` iff it was queued.
    #[must_use]
    pub(super) fn take_queued_decide(&mut self) -> bool {
        if self.decide_state != DecideState::Queued {
            return false;
        }
        self.decide_state = DecideState::Idle;
        true
    }

    /// Consumes `DecideState::for_fixpoint(fixpoint)` -> `Idle`; returns `true`
    /// iff this class was waiting for that fixpoint stage.
    #[must_use]
    pub(super) fn take_fixpoint_decide(&mut self, fixpoint: Fixpoint) -> bool {
        if self.decide_state != DecideState::for_fixpoint(fixpoint) {
            return false;
        }
        self.decide_state = DecideState::Idle;
        true
    }

    /// Fast-path commitment of a singleton value class without calling `decide`.
    #[must_use]
    pub(super) fn commit_singleton(&mut self) -> bool {
        self.members.commit_singleton()
    }

    // -- Lower-bound, instance, and generalization transitions ---------------

    /// Records a newly added unsigned lower bound, demoting queued
    /// generalization back to `Waiting`.
    pub(super) fn add_unsigned_below(&mut self) {
        self.unsigned_below += 1;
        self.demote_generalize();
    }

    /// Registers a new pending instance on this class, demoting queued
    /// generalization back to `Waiting`.
    pub(super) fn add_pending_instance(&mut self, inst: InstanceId) {
        self.pending_instances.insert(inst);
        self.demote_generalize();
    }

    /// Moves `inst` from `pending_instances` to `ready_instances`.
    pub(super) fn finish_instance(&mut self, inst: InstanceId) {
        let was_pending = self.pending_instances.remove(&inst);
        debug_assert!(was_pending, "completed instance must have been pending");
        self.ready_instances.push(inst);
    }

    /// Moves every `Ready` instance back to `pending_instances`, demoting
    /// queued generalization back to `Waiting` if any were restarted.
    #[must_use]
    pub(super) fn restart_ready_instances(&mut self) -> Vec<InstanceId> {
        let ready = mem::take(&mut self.ready_instances);
        if !ready.is_empty() {
            self.demote_generalize();
            self.pending_instances.extend(ready.iter().copied());
        }
        ready
    }

    /// Requests generalization if currently `Idle`. Returns `true` iff this
    /// class transitioned to `Queued` and should be pushed onto `to_ask`.
    #[must_use]
    pub(super) fn request_generalize(&mut self) -> bool {
        if self.generalize_state != GeneralizeState::Idle {
            return false;
        }
        if self.can_generalize() {
            self.generalize_state = GeneralizeState::Queued;
            true
        } else {
            self.generalize_state = GeneralizeState::Waiting;
            false
        }
    }

    /// Promotes `GeneralizeState::Waiting` to `Queued` if preconditions hold.
    /// Returns `true` iff the caller should push `WorkItem::Generalize`.
    #[must_use]
    pub(super) fn promote_generalize(&mut self) -> bool {
        if self.generalize_state == GeneralizeState::Waiting && self.can_generalize() {
            self.generalize_state = GeneralizeState::Queued;
            true
        } else {
            false
        }
    }

    /// Single gate checked before calling `TypeModel::generalize`.
    ///
    /// Returns `true` (transitioning `Queued` -> `Idle`) only when this class
    /// is both `Queued` and satisfies `can_generalize()`. If a precondition no
    /// longer holds, demotes back to `Waiting` in O(1) and returns `false`.
    #[must_use]
    pub(super) fn take_generalize(&mut self) -> bool {
        if self.generalize_state != GeneralizeState::Queued {
            return false;
        }
        if !self.can_generalize() {
            self.generalize_state = GeneralizeState::Waiting;
            return false;
        }
        self.generalize_state = GeneralizeState::Idle;
        true
    }

    fn demote_generalize(&mut self) {
        if self.generalize_state == GeneralizeState::Queued {
            self.generalize_state = GeneralizeState::Waiting;
        }
    }

    // -- Readers and cycle roots ---------------------------------------------

    #[must_use]
    pub(super) fn add_reader(&mut self, inst: InstanceId) -> bool {
        self.readers.insert(inst)
    }

    pub(super) fn remove_reader(&mut self, inst: InstanceId) {
        self.readers.remove(&inst);
    }

    #[must_use]
    pub(super) fn take_readers(&mut self) -> HashSet<InstanceId> {
        mem::take(&mut self.readers)
    }

    #[must_use]
    pub(super) fn mark_dirty_for_cycles(&mut self) -> bool {
        !mem::replace(&mut self.dirty_for_cycles, true)
    }

    #[must_use]
    pub(super) fn take_dirty_for_cycles(&mut self) -> bool {
        mem::replace(&mut self.dirty_for_cycles, false)
    }

    pub(super) fn clear_dirty_for_cycles(&mut self) {
        self.dirty_for_cycles = false;
    }
}

/// Information produced by merging two classes inside `Graph::union`'s pre-merge hook.
pub(super) struct MergeOutcome {
    /// Readers that were watching either of the two merged classes.
    pub(super) readers_into: HashSet<InstanceId>,
    pub(super) readers_from: HashSet<InstanceId>,
    /// Upper classes that gained at least one signature below them due to this merge.
    pub(super) signed_for: Vec<ClassId>,
    /// Whether either side had `unsigned_below > 0` before the merge and the
    /// merged class now has `unsigned_below == 0`.
    pub(super) became_unblocked: bool,
    /// Whether the merged class transitioned into `GeneralizeState::Queued`
    /// and should be pushed onto `to_ask`.
    pub(super) queue_generalize: bool,
}

/// Owns the per-class state table and the shared member [`Rings`].
pub(super) struct ClassTable<S> {
    rings: Rings,
    classes: PerClass<ClassState<S>>,
}

impl<S> Default for ClassTable<S> {
    fn default() -> Self {
        Self {
            rings: Rings::default(),
            classes: PerClass::default(),
        }
    }
}

impl<S> ClassTable<S> {
    pub(super) fn add(&mut self, id: ClassId, is_value: bool) {
        self.rings.add(id);
        self.classes.add(id, ClassState::new(id, is_value));
    }

    pub(super) fn is_class(&self, id: ClassId) -> bool {
        self.classes.is_class(id)
    }

    pub(super) fn of(&self, class: ClassId) -> &ClassState<S> {
        self.classes.of(class)
    }

    pub(super) fn of_mut(&mut self, class: ClassId) -> &mut ClassState<S> {
        self.classes.of_mut(class)
    }

    pub(super) fn member_ids(&self, class: ClassId) -> Ring<'_> {
        self.rings.iter(self.classes.of(class).members.head())
    }

    pub(super) fn commit_quotient(&mut self, class: ClassId, quotient: ClassId) {
        let state = self.classes.of_mut(class);
        state.members.commit_quotient(&mut self.rings, quotient);
        state.decide_state = DecideState::Idle;
    }

    /// Updates `unsigned_below` counts and merges `from`'s [`ClassState`] into `into`.
    ///
    /// Must be called from [`Graph::union`]'s `before` callback while `graph`'s
    /// bounds still reflect the pre-merge state.
    pub(super) fn merge(&mut self, graph: &Graph, merged: Merged) -> MergeOutcome {
        let Merged { into, from } = merged;
        let into_signed = self.classes.of(into).has_signature();
        let from_signed = self.classes.of(from).has_signature();
        let had_unsigned_below =
            self.classes.of(into).unsigned_below > 0 || self.classes.of(from).unsigned_below > 0;

        let signed_for = self.update_above_on_merge(graph, merged, into_signed, from_signed);
        let counted_twice = self.count_duplicate_below(graph, merged, into_signed, from_signed);

        let (kept, mut moved) = self.classes.merge(merged);
        kept.unsigned_below = kept.unsigned_below + moved.unsigned_below - counted_twice;
        kept.members.merge(&mut self.rings, moved.members);

        merge_hash_set(&mut kept.pending_instances, moved.pending_instances);
        merge_vec(&mut kept.ready_instances, &mut moved.ready_instances);
        merge_vec(&mut kept.signatures, &mut moved.signatures);

        let readers_into = mem::take(&mut kept.readers);
        let readers_from = moved.readers;
        let wants_generalize = kept.generalize_state != GeneralizeState::Idle
            || moved.generalize_state != GeneralizeState::Idle;
        let queue_generalize = if wants_generalize {
            if kept.can_generalize() {
                let was_queued = kept.generalize_state == GeneralizeState::Queued;
                kept.generalize_state = GeneralizeState::Queued;
                !was_queued
            } else {
                kept.generalize_state = GeneralizeState::Waiting;
                false
            }
        } else {
            false
        };
        let became_unblocked = had_unsigned_below && kept.unsigned_below == 0;

        MergeOutcome {
            readers_into,
            readers_from,
            signed_for,
            became_unblocked,
            queue_generalize,
        }
    }

    /// Updates `unsigned_below` for every class strictly above `into` or `from`,
    /// returning the upper classes that now see a signature they did not before.
    fn update_above_on_merge(
        &mut self,
        graph: &Graph,
        Merged { into, from }: Merged,
        into_signed: bool,
        from_signed: bool,
    ) -> Vec<ClassId> {
        let (above_into, above_from) = (graph.above(into), graph.above(from));
        let is_external = |class: &&ClassId| **class != into && **class != from;

        let mut signed_for = Vec::new();
        if into_signed && from_signed {
            // Both had signatures: no unsigned_below count changes, but classes
            // above only one side now gain the other side's signatures.
            signed_for.extend(
                above_into
                    .symmetric_difference(above_from)
                    .filter(is_external)
                    .copied(),
            );
        } else if into_signed != from_signed {
            // Exactly one side was signed: every external class above the unsigned
            // side loses one unsigned lower bound and gains the signed side's signatures.
            let above_unsigned = if into_signed { above_from } else { above_into };
            for upper in above_unsigned.iter().filter(is_external) {
                self.classes.of_mut(*upper).unsigned_below -= 1;
                signed_for.push(*upper);
            }
        } else {
            // Neither was signed: a class above both counted two unsigned lower
            // bounds and now counts one.
            for upper in above_from
                .iter()
                .filter(|upper| above_into.contains(*upper))
            {
                self.classes.of_mut(*upper).unsigned_below -= 1;
            }
        }
        signed_for
    }

    /// Counts unsigned lower bounds that were counted by both `into` and `from`,
    /// or that become self-loops eliminated by the merge.
    fn count_duplicate_below(
        &self,
        graph: &Graph,
        Merged { into, from }: Merged,
        into_signed: bool,
        from_signed: bool,
    ) -> usize {
        let (below_into, below_from) = (graph.below(into), graph.below(from));
        let mut duplicate = below_from
            .iter()
            .filter(|lower| {
                below_into.contains(*lower) && !self.classes.of(**lower).has_signature()
            })
            .count();
        duplicate += usize::from(below_into.contains(&from) && !from_signed);
        duplicate += usize::from(below_from.contains(&into) && !into_signed);
        duplicate
    }

    /// Records a newly committed signature for `class` and decrements
    /// `unsigned_below` for every class above `class` if this was its first.
    pub(super) fn record_signature(&mut self, graph: &Graph, class: ClassId, signature: S) {
        let is_first = !self.classes.of(class).has_signature();
        self.classes.of_mut(class).signatures.push(signature);
        if is_first {
            for upper in graph.above(class) {
                self.classes.of_mut(*upper).unsigned_below -= 1;
            }
        }
    }

    /// Verifies `members` and `unsigned_below` coherence for all live classes.
    pub(super) fn is_members_and_counts_coherent<F>(
        &self,
        graph: &Graph,
        names: &[ClassId],
        is_value: F,
    ) -> bool
    where
        F: Fn(ClassId) -> bool,
    {
        names.iter().all(|&class| {
            let state = self.classes.of(class);
            let actual_unsigned = graph
                .below(class)
                .iter()
                .filter(|&&lower| !self.classes.of(lower).has_signature())
                .count();
            state.members.is_coherent(&self.rings, &is_value)
                && state.unsigned_below == actual_unsigned
        })
    }
}

/// Small-to-large merge of two `HashSet`s.
fn merge_hash_set<T>(kept: &mut HashSet<T>, mut moved: HashSet<T>)
where
    T: Eq + std::hash::Hash,
{
    if kept.len() < moved.len() {
        mem::swap(kept, &mut moved);
    }
    kept.extend(moved);
}

/// Small-to-large merge of two `Vec`s.
fn merge_vec<T>(kept: &mut Vec<T>, moved: &mut Vec<T>) {
    if kept.len() < moved.len() {
        mem::swap(kept, moved);
    }
    kept.append(moved);
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    struct Fixture {
        graph: Graph,
        classes: ClassTable<u8>,
    }

    fn setup<const N: usize>(below: &[(usize, usize)]) -> (Fixture, [ClassId; N]) {
        let mut fixture = Fixture {
            graph: Graph::default(),
            classes: ClassTable::default(),
        };
        let ids = [(); N].map(|()| {
            let id = fixture.graph.add();
            fixture.classes.add(id, false);
            id
        });
        for &(lower, upper) in below {
            fixture.put_below(ids[lower], ids[upper]);
        }
        (fixture, ids)
    }

    impl Fixture {
        fn put_below(&mut self, lower: ClassId, upper: ClassId) {
            assert!(self.graph.put_below(lower, upper));
            if !self.classes.of(lower).has_signature() {
                self.classes.of_mut(upper).add_unsigned_below();
            }
        }

        fn sign(&mut self, class: ClassId) {
            self.classes.record_signature(&self.graph, class, 1);
        }

        fn merge(&mut self, a: ClassId, b: ClassId) -> (ClassId, HashSet<ClassId>) {
            let classes = &mut self.classes;
            let (Merged { into, .. }, outcome) = self
                .graph
                .union(a, b, |graph, merged| classes.merge(graph, merged))
                .expect("two distinct classes");
            let unique: HashSet<ClassId> = outcome.signed_for.iter().copied().collect();
            assert_eq!(unique.len(), outcome.signed_for.len());
            (into, unique)
        }

        fn is_coherent(&self, names: &[ClassId]) -> bool {
            self.classes
                .is_members_and_counts_coherent(&self.graph, names, |_| false)
        }
    }

    #[test]
    fn unsigned_below_tracks_first_signature_of_each_lower_bound() {
        let (mut f, [a, b, upper]) = setup(&[(0, 2), (1, 2)]);
        assert!(!f.classes.of(upper).all_below_signed());

        f.sign(a);
        assert!(!f.classes.of(upper).all_below_signed());
        f.sign(b);
        assert!(f.classes.of(upper).all_below_signed());
        assert!(f.is_coherent(&[a, b, upper]));
    }

    #[test]
    fn merging_two_unsigned_classes_deduplicates_shared_upper_counts() {
        let (mut f, [a, b, both, only_a]) = setup(&[(0, 2), (1, 2), (0, 3)]);

        let (class, gained) = f.merge(a, b);
        assert!(gained.is_empty());
        assert!(f.is_coherent(&[class, both, only_a]));

        f.sign(class);
        assert!(f.classes.of(both).all_below_signed());
        assert!(f.classes.of(only_a).all_below_signed());
    }

    #[test]
    fn merging_signed_with_unsigned_decrements_and_reports_above_unsigned() {
        for signed_first in [true, false] {
            let (mut f, [a, b, both, only_a]) = setup(&[(0, 2), (1, 2), (0, 3)]);
            f.sign(b);

            let (class, gained) = if signed_first {
                f.merge(b, a)
            } else {
                f.merge(a, b)
            };

            assert_eq!(gained, HashSet::from([both, only_a]));
            assert!(f.classes.of(both).all_below_signed());
            assert!(f.classes.of(only_a).all_below_signed());
            assert!(f.is_coherent(&[class, both, only_a]));
        }
    }

    #[test]
    fn merging_two_signed_classes_reports_symmetric_difference_above() {
        let (mut f, [a, b, both, only_a, only_b]) = setup(&[(0, 2), (1, 2), (0, 3), (1, 4)]);
        f.sign(a);
        f.sign(b);

        let (class, gained) = f.merge(a, b);
        assert_eq!(gained, HashSet::from([only_a, only_b]));
        assert!(f.is_coherent(&[class, both, only_a, only_b]));
    }

    #[test]
    fn merging_classes_with_shared_and_internal_lower_bounds_stays_coherent() {
        let (mut f, [lower, a, b]) = setup(&[(0, 1), (0, 2), (1, 2)]);

        let (class, gained) = f.merge(a, b);
        assert!(gained.is_empty());
        assert!(f.is_coherent(&[lower, class]));

        f.sign(lower);
        assert!(f.classes.of(class).all_below_signed());
    }

    #[test]
    fn merging_signed_lower_into_unsigned_upper_removes_internal_edge() {
        let (mut f, [a, b, upper]) = setup(&[(0, 1), (1, 2)]);
        f.sign(a);

        let (class, gained) = f.merge(a, b);
        assert_eq!(gained, HashSet::from([upper]));
        assert!(f.classes.of(class).all_below_signed());
        assert!(f.classes.of(upper).all_below_signed());
        assert!(f.is_coherent(&[class, upper]));
    }

    #[test]
    fn take_generalize_demotes_to_waiting_if_precondition_does_not_hold() {
        let (mut f, [a]) = setup(&[]);
        let state = f.classes.of_mut(a);
        assert!(state.request_generalize());
        assert_eq!(state.generalize_state(), GeneralizeState::Queued);

        // Simulate a stale Queued state where unsigned_below > 0.
        state.unsigned_below = 1;
        assert!(!state.take_generalize());
        assert_eq!(state.generalize_state(), GeneralizeState::Waiting);
    }
}

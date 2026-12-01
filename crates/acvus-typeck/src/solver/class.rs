//! Unified per-class state and lower-bound signature accounting.
//!
//! Every equivalence class has a single [`ClassState`] entry indexed by its
//! canonical representative [`ClassId`] inside [`ClassTable`]. All fields of
//! [`ClassState`] are private so coupled updates stay localized in this module.

use std::collections::HashSet;
use std::mem;

use super::below::{BelowCounts, Counted};
use super::members::{ClassMembers, Ring, Rings};
use super::per_class::PerClass;
use super::task::{Fixpoint, GeneralizeId, InstanceId, TaskId};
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

/// Complete solver state kept for one equivalence class representative.
pub(super) struct ClassState<S> {
    members: ClassMembers,
    decide_state: DecideState,
    /// Derived counts of the classes strictly below this class: see
    /// [`BelowCounts`].
    below: BelowCounts,
    /// Whether a signature was ever asked of this class.
    is_generalized: bool,
    /// Ready signatures committed for this class (permanent; merged classes keep both).
    signatures: Vec<S>,
    /// Derived index: instances of this class whose phase is not `Ready`.
    pending_instances: HashSet<InstanceId>,
    /// Derived index: instances of this class whose phase is `Ready`.
    ready_instances: Vec<InstanceId>,
    /// Derived index: generalizations of this class whose phase is not `Ready`.
    pending_generalizations: HashSet<GeneralizeId>,
    /// Derived index: `Resting` or `Stalled` tasks currently watching this class.
    readers: HashSet<TaskId>,
    /// Whether this class is queued as a starting point for SCC cycle detection.
    dirty_for_cycles: bool,
}

impl<S> ClassState<S> {
    fn new(id: ClassId, is_value: bool) -> Self {
        Self {
            members: ClassMembers::singleton(id, is_value),
            decide_state: DecideState::Idle,
            below: BelowCounts::default(),
            is_generalized: false,
            signatures: Vec::new(),
            pending_instances: HashSet::new(),
            ready_instances: Vec::new(),
            pending_generalizations: HashSet::new(),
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

    pub(super) fn has_signature(&self) -> bool {
        !self.signatures.is_empty()
    }

    pub(super) fn signatures(&self) -> &[S] {
        &self.signatures
    }

    /// Whether a signature is of this class: one it has, or one that is
    /// still to answer. Such a class is made of what is above it.
    pub(super) fn is_generalized(&self) -> bool {
        self.is_generalized
    }

    pub(super) fn below_counts(&self) -> &BelowCounts {
        &self.below
    }

    pub(super) fn below_counts_mut(&mut self) -> &mut BelowCounts {
        &mut self.below
    }

    pub(super) fn all_below_signed(&self) -> bool {
        self.below.of(Counted::Unsigned) == 0
    }

    /// Whether this class has no quotient and nothing of its own is still to
    /// answer: no instance of it and no signature of it is pending. Where
    /// nothing is below such a class, nothing will give it a quotient.
    pub(super) fn is_held_up(&self) -> bool {
        self.members.quotient().is_none()
            && self.pending_instances.is_empty()
            && self.pending_generalizations.is_empty()
    }

    pub(super) fn can_generalize(&self) -> bool {
        self.all_below_signed() && self.pending_instances.is_empty()
    }

    pub(super) fn pending_instances(&self) -> &HashSet<InstanceId> {
        &self.pending_instances
    }

    pub(super) fn ready_instances(&self) -> &[InstanceId] {
        &self.ready_instances
    }

    pub(super) fn pending_generalizations(&self) -> &HashSet<GeneralizeId> {
        &self.pending_generalizations
    }

    pub(super) fn readers(&self) -> &HashSet<TaskId> {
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

    /// Transitions `decide_state` to `Queued` whatever the class holds: a
    /// class below it was decided. Returns `true` iff the state changed and
    /// the caller should enqueue this class on `to_decide`.
    #[must_use]
    pub(super) fn queue_decide(&mut self) -> bool {
        if self.decide_state == DecideState::Queued {
            return false;
        }
        self.decide_state = DecideState::Queued;
        true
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

    // -- Lower-bound, instance, and generalization indices -------------------

    pub(super) fn add_pending_instance(&mut self, inst: InstanceId) {
        self.pending_instances.insert(inst);
    }

    pub(super) fn finish_instance(&mut self, inst: InstanceId) {
        let was_pending = self.pending_instances.remove(&inst);
        debug_assert!(was_pending, "completed instance must have been pending");
        self.ready_instances.push(inst);
    }

    #[must_use]
    pub(super) fn restart_ready_instances(&mut self) -> Vec<InstanceId> {
        let ready = mem::take(&mut self.ready_instances);
        if !ready.is_empty() {
            self.pending_instances.extend(ready.iter().copied());
        }
        ready
    }

    pub(super) fn add_pending_generalization(&mut self, sig: GeneralizeId) {
        self.pending_generalizations.insert(sig);
        self.is_generalized = true;
    }

    pub(super) fn finish_generalization(&mut self, sig: GeneralizeId) {
        let was_pending = self.pending_generalizations.remove(&sig);
        debug_assert!(
            was_pending,
            "completed generalization must have been pending"
        );
    }

    // -- Readers and cycle roots ---------------------------------------------

    #[must_use]
    pub(super) fn add_reader(&mut self, task: TaskId) -> bool {
        self.readers.insert(task)
    }

    pub(super) fn remove_reader(&mut self, task: TaskId) {
        self.readers.remove(&task);
    }

    #[must_use]
    pub(super) fn take_readers(&mut self) -> HashSet<TaskId> {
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
    /// Tasks that were watching either of the two merged classes.
    pub(super) readers_into: HashSet<TaskId>,
    pub(super) readers_from: HashSet<TaskId>,
    /// Upper classes that gained at least one ready signature below them due to this merge.
    pub(super) signed_for: Vec<ClassId>,
    /// Whether either side had a class without a signature below it before
    /// the merge and the merged class now has none.
    pub(super) became_unblocked: bool,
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

    pub(super) fn commit_quotient(&mut self, graph: &Graph, class: ClassId, quotient: ClassId) {
        let held = self.held(class);
        let state = self.classes.of_mut(class);
        state.members.commit_quotient(&mut self.rings, quotient);
        state.decide_state = DecideState::Idle;
        self.uncount_lost(graph, class, held);
    }

    /// Updates the counts of what is below and merges `from`'s [`ClassState`] into `into`.
    ///
    /// Must be called from [`Graph::union`]'s `before` callback while `graph`'s
    /// bounds still reflect the pre-merge state.
    #[must_use]
    pub(super) fn merge(&mut self, graph: &Graph, merged: Merged) -> MergeOutcome {
        let Merged { into, from } = merged;
        let into_signed = self.classes.of(into).has_signature();
        let from_signed = self.classes.of(from).has_signature();
        let had_unsigned_below =
            !self.classes.of(into).all_below_signed() || !self.classes.of(from).all_below_signed();

        let signed_for = newly_signed_above(graph, merged, into_signed, from_signed);
        let below = self.counts_once_merged(graph, merged);

        let (kept, mut moved) = self.classes.merge(merged);
        kept.below = below;
        kept.is_generalized |= moved.is_generalized;
        kept.members.merge(&mut self.rings, moved.members);

        merge_hash_set(&mut kept.pending_instances, moved.pending_instances);
        merge_vec(&mut kept.ready_instances, &mut moved.ready_instances);
        merge_hash_set(
            &mut kept.pending_generalizations,
            moved.pending_generalizations,
        );
        merge_vec(&mut kept.signatures, &mut moved.signatures);

        let readers_into = mem::take(&mut kept.readers);
        let readers_from = moved.readers;
        let became_unblocked = had_unsigned_below && kept.all_below_signed();

        MergeOutcome {
            readers_into,
            readers_from,
            signed_for,
            became_unblocked,
        }
    }

    /// Records a newly committed ready signature for `class`.
    pub(super) fn record_signature(&mut self, graph: &Graph, class: ClassId, signature: S) {
        self.changing(graph, class, |state| state.signatures.push(signature));
    }

    /// Verifies `members` and the counts of what is below for all live classes.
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
            state.members.is_coherent(&self.rings, &is_value)
                && state.below == self.recounted(graph.below(class))
        })
    }
}

/// The classes above `into` or `from` that see a signature below them once
/// the two are one class, and saw none before. `graph` is as before the merge.
fn newly_signed_above(
    graph: &Graph,
    Merged { into, from }: Merged,
    into_signed: bool,
    from_signed: bool,
) -> Vec<ClassId> {
    let (above_into, above_from) = (graph.above(into), graph.above(from));
    let is_neither = |class: &&ClassId| **class != into && **class != from;
    match (into_signed, from_signed) {
        (true, true) => above_into
            .symmetric_difference(above_from)
            .filter(is_neither)
            .copied()
            .collect(),
        (true, false) => above_from.iter().filter(is_neither).copied().collect(),
        (false, true) => above_into.iter().filter(is_neither).copied().collect(),
        (false, false) => Vec::new(),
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

    use super::super::task::Generalizations;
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
            self.classes.count_below(lower, upper);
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

        /// Whether the counts kept of each of `names` are what going
        /// through the classes below it gives.
        fn are_counts_as_recounted(&self, names: &[ClassId]) -> bool {
            names.iter().all(|class| {
                let recounted = self.classes.recounted(self.graph.below(*class));
                *self.classes.of(*class).below_counts() == recounted
            })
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

    /// `a` and `b` are below `upper`. A class that gets its quotient is no
    /// longer waited for by the value above, and one that a signature is
    /// asked of is no lower bound of that value at all.
    #[test]
    fn the_counts_of_the_value_follow_a_quotient_and_a_signature_that_is_asked() {
        let (mut f, [a, b, upper]) = setup(&[(0, 2), (1, 2)]);
        let counts = |f: &Fixture| {
            let below = f.classes.of(upper).below_counts();
            (below.of(Counted::Value), below.of(Counted::UndecidedValue))
        };
        assert_eq!(counts(&f), (2, 2));

        let quotient = f.graph.add();
        f.classes.commit_quotient(&f.graph, a, quotient);
        assert_eq!(counts(&f), (2, 1));

        let asked = Generalizations::default().add(b, 1);
        f.classes.changing(&f.graph, b, |state| {
            state.add_pending_generalization(asked);
        });
        assert_eq!(counts(&f), (1, 0));
        assert!(f.are_counts_as_recounted(&[a, b, upper]));
    }

    /// `a`, which has its quotient, and `b`, which has none, are below
    /// `both`, and `a` is below `only_a`. Made one class, they are one lower
    /// bound of each, and it is decided.
    #[test]
    fn merging_a_decided_class_with_an_undecided_one_leaves_one_decided_lower_bound() {
        for decided_first in [true, false] {
            let (mut f, [a, b, both, only_a]) = setup(&[(0, 2), (1, 2), (0, 3)]);
            let quotient = f.graph.add();
            f.classes.commit_quotient(&f.graph, a, quotient);

            let (class, _) = if decided_first {
                f.merge(a, b)
            } else {
                f.merge(b, a)
            };

            for upper in [both, only_a] {
                let below = f.classes.of(upper).below_counts();
                assert_eq!(below.of(Counted::Value), 1);
                assert_eq!(below.of(Counted::UndecidedValue), 0);
            }
            assert!(f.are_counts_as_recounted(&[class, both, only_a]));
        }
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
}

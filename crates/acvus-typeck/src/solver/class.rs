//! Per-class state and O(1) readiness accounting.
//!
//! Every live equivalence class in [`Graph`] has one [`ClassState`] entry
//! indexed by its canonical [`ClassId`] inside [`ClassTable`]. While undecided,
//! a class tracks:
//!
//! - its accumulated `below` quotients and `above` domains (both already folded
//!   into [`Joined`] and newly buffered waiting to be folded with `context`),
//! - the `gather` edges it is a source of, each told once it is decided
//!   (S6), and `settle` edges to ask,
//! - `undecided_below`: undecided `bound`-lower-bounds, all of the same
//!   component, for finding cycles (S1);
//! - three O(1) wait counters, of what comes from outside its component, that
//!   must all be `0` for every class of a component before the component is
//!   decided:
//!   1. `pending_incoming_gather`: unevaluated `gather` edges onto it (§3, §4),
//!   2. `pending_incoming_settle`: `settle` edges onto this class not ready,
//!   3. `pending_part_components`: unfinished `bound`-components owning a
//!      `part` in this class (S2).

use std::mem;

use super::edges::{GatherId, SettleId};
use super::per_class::PerClass;
use crate::graph::{ClassId, Graph, Merged};
use crate::model::{Joined, TypeModel};

/// Solver state owned by one live equivalence class representative.
pub(super) struct ClassState<M>
where
    M: TypeModel,
{
    /// Decided quotient of this class. Once `Some`, it never changes (§5.2).
    quotient: Option<M::Quotient>,
    /// Folded lower/upper accumulation while undecided.
    joined: Joined<M>,
    /// Quotients placed on the lower side not yet folded via `join`.
    pending_below: Vec<M::Quotient>,
    /// Domains placed on the upper side not yet folded via `meet`.
    pending_above: Vec<M::Domain>,
    /// Unevaluated `gather` edges this class is a source of, each as often
    /// as it is one.
    outgoing_gather: Vec<GatherId>,
    /// `settle` edges not ready that are asked once this class is decided.
    outgoing_settle: Vec<SettleId>,
    /// Count of undecided `bound`-lower-bounds of this class.
    undecided_below: usize,
    /// Count of unevaluated `gather` edges onto this class.
    pending_incoming_gather: usize,
    /// Count of `settle` edges onto this class that are not ready.
    pending_incoming_settle: usize,
    /// Count of `(unfinished bound-component, raw part id)` pairs targeting
    /// this class.
    pending_part_components: usize,
    /// Whether this class is a part of what a committed partition is
    /// decided as, and the solver has come to it: it waits for no component
    /// as a part.
    scheduled: bool,
    /// Whether this class is counted among its component's blocked classes.
    counted_blocked: bool,
    /// Lazy deduplication flag for `Worklist::cycle_roots`.
    dirty_for_cycles: bool,
}

impl<M> Default for ClassState<M>
where
    M: TypeModel,
{
    fn default() -> Self {
        Self {
            quotient: None,
            joined: Joined::default(),
            pending_below: Vec::new(),
            pending_above: Vec::new(),
            outgoing_gather: Vec::new(),
            outgoing_settle: Vec::new(),
            undecided_below: 0,
            pending_incoming_gather: 0,
            pending_incoming_settle: 0,
            pending_part_components: 0,
            scheduled: false,
            counted_blocked: false,
            dirty_for_cycles: false,
        }
    }
}

impl<M> ClassState<M>
where
    M: TypeModel,
{
    // -- Read-only accessors -------------------------------------------------

    pub(super) fn quotient(&self) -> Option<&M::Quotient> {
        self.quotient.as_ref()
    }

    pub(super) fn is_decided(&self) -> bool {
        self.quotient.is_some()
    }

    pub(super) fn is_undecided(&self) -> bool {
        self.quotient.is_none()
    }

    /// Whether this class waits for something from outside its component.
    pub(super) fn is_blocked(&self) -> bool {
        self.is_undecided()
            && (self.pending_incoming_gather > 0
                || self.pending_incoming_settle > 0
                || (self.pending_part_components > 0 && !self.scheduled))
    }

    /// Whether this class is a part of what a committed partition is decided
    /// as.
    pub(super) fn is_scheduled(&self) -> bool {
        self.scheduled
    }

    /// This class is a part of what a committed partition is decided as.
    pub(super) fn schedule(&mut self) {
        self.scheduled = true;
    }

    pub(super) fn is_counted_blocked(&self) -> bool {
        self.counted_blocked
    }

    pub(super) fn set_counted_blocked(&mut self, counted: bool) {
        self.counted_blocked = counted;
    }

    /// What was gathered on this class, folded.
    pub(super) fn joined(&self) -> &Joined<M> {
        &self.joined
    }

    pub(super) fn undecided_below(&self) -> usize {
        self.undecided_below
    }

    pub(super) fn pending_incoming_gather(&self) -> usize {
        self.pending_incoming_gather
    }

    pub(super) fn pending_incoming_settle(&self) -> usize {
        self.pending_incoming_settle
    }

    pub(super) fn pending_part_components(&self) -> usize {
        self.pending_part_components
    }

    pub(super) fn outgoing_gather(&self) -> &[GatherId] {
        &self.outgoing_gather
    }

    pub(super) fn outgoing_settle(&self) -> &[SettleId] {
        &self.outgoing_settle
    }

    pub(super) fn is_dirty_for_cycles(&self) -> bool {
        self.dirty_for_cycles
    }

    pub(super) fn has_pending_constraints(&self) -> bool {
        !self.pending_below.is_empty() || !self.pending_above.is_empty()
    }

    // -- Accumulation & decision transitions ---------------------------------

    pub(super) fn push_below(&mut self, quotient: M::Quotient) {
        if self.is_undecided() {
            self.pending_below.push(quotient);
        }
    }

    pub(super) fn push_above(&mut self, domain: M::Domain) {
        if self.is_undecided() {
            self.pending_above.push(domain);
        }
    }

    /// The quotients placed on the lower side that are not folded yet.
    pub(super) fn pending_below(&self) -> &[M::Quotient] {
        &self.pending_below
    }

    pub(super) fn take_pending_below(&mut self) -> Vec<M::Quotient> {
        mem::take(&mut self.pending_below)
    }

    pub(super) fn take_pending_above(&mut self) -> Vec<M::Domain> {
        mem::take(&mut self.pending_above)
    }

    pub(super) fn take_joined(&mut self) -> Joined<M> {
        mem::take(&mut self.joined)
    }

    pub(super) fn restore_joined(&mut self, joined: Joined<M>) {
        debug_assert!(
            self.joined.below.is_none() && self.joined.above.is_none(),
            "joined must be empty while checked out"
        );
        self.joined = joined;
    }

    /// Commits `quotient` as the permanent quotient of this class and returns
    /// the `gather` edges it is a source of, to tell under S6, and the
    /// `settle` edges to ask.
    pub(super) fn commit_quotient(
        &mut self,
        quotient: M::Quotient,
    ) -> (Vec<GatherId>, Vec<SettleId>) {
        debug_assert!(self.is_undecided(), "a class is decided at most once");
        self.quotient = Some(quotient);
        self.joined = Joined::default();
        self.pending_below.clear();
        self.pending_above.clear();
        self.counted_blocked = false;
        self.dirty_for_cycles = false;
        (
            mem::take(&mut self.outgoing_gather),
            mem::take(&mut self.outgoing_settle),
        )
    }

    // -- Edge and wait-counter transitions -----------------------------------

    pub(super) fn add_outgoing_gather(&mut self, id: GatherId) {
        debug_assert!(self.is_undecided());
        self.outgoing_gather.push(id);
    }

    pub(super) fn add_outgoing_settle(&mut self, id: SettleId) {
        debug_assert!(self.is_undecided());
        self.outgoing_settle.push(id);
    }

    /// Takes `id` out once: the edge no longer waits on this class.
    pub(super) fn remove_outgoing_settle(&mut self, id: SettleId) {
        if let Some(at) = self.outgoing_settle.iter().position(|other| *other == id) {
            self.outgoing_settle.swap_remove(at);
        }
    }

    pub(super) fn inc_undecided_below(&mut self) {
        self.undecided_below += 1;
    }

    pub(super) fn dec_undecided_below(&mut self) {
        debug_assert!(self.undecided_below > 0);
        self.undecided_below -= 1;
    }

    pub(super) fn inc_pending_incoming_gather(&mut self) {
        self.pending_incoming_gather += 1;
    }

    pub(super) fn dec_pending_incoming_gather(&mut self) {
        debug_assert!(self.pending_incoming_gather > 0);
        self.pending_incoming_gather -= 1;
    }

    pub(super) fn inc_pending_incoming_settle(&mut self) {
        self.pending_incoming_settle += 1;
    }

    pub(super) fn dec_pending_incoming_settle(&mut self) {
        debug_assert!(self.pending_incoming_settle > 0);
        self.pending_incoming_settle -= 1;
    }

    pub(super) fn inc_pending_part_components(&mut self) {
        self.pending_part_components += 1;
    }

    pub(super) fn dec_pending_part_components(&mut self) {
        debug_assert!(self.pending_part_components > 0);
        self.pending_part_components -= 1;
    }

    // -- Worklist flags ------------------------------------------------------

    #[must_use]
    pub(super) fn mark_dirty_for_cycles(&mut self) -> bool {
        !mem::replace(&mut self.dirty_for_cycles, true)
    }

    #[must_use]
    pub(super) fn take_dirty_for_cycles(&mut self) -> bool {
        mem::replace(&mut self.dirty_for_cycles, false)
    }
}

/// Table of [`ClassState`] indexed by live canonical [`ClassId`].
pub(super) struct ClassTable<M>
where
    M: TypeModel,
{
    classes: PerClass<ClassState<M>>,
}

impl<M> Default for ClassTable<M>
where
    M: TypeModel,
{
    fn default() -> Self {
        Self {
            classes: PerClass::default(),
        }
    }
}

impl<M> ClassTable<M>
where
    M: TypeModel,
{
    pub(super) fn add(&mut self, id: ClassId) {
        self.classes.add(id, ClassState::default());
    }

    pub(super) fn is_class(&self, id: ClassId) -> bool {
        self.classes.is_class(id)
    }

    pub(super) fn of(&self, class: ClassId) -> &ClassState<M> {
        self.classes.of(class)
    }

    pub(super) fn of_mut(&mut self, class: ClassId) -> &mut ClassState<M> {
        self.classes.of_mut(class)
    }

    /// Merges two undecided classes `from` into `into` inside [`Graph::union`]'s
    /// pre-merge hook, updating `undecided_below` on affected upper classes and
    /// on `into`. Returns how many of the two were counted among their
    /// component's blocked classes: the merged class is counted as none.
    #[must_use]
    pub(super) fn merge_undecided(&mut self, graph: &Graph, merged: Merged) -> usize {
        let Merged { into, from } = merged;
        debug_assert!(
            self.of(into).is_undecided() && self.of(from).is_undecided(),
            "only undecided classes are merged"
        );

        let (above_into, above_from) = (graph.above(into), graph.above(from));
        let (below_into, below_from) = (graph.below(into), graph.below(from));

        // Any undecided upper class above both `into` and `from` counted them
        // twice; after the merge it sees only one undecided class (`into`).
        let shared_above: Vec<ClassId> = above_from
            .iter()
            .filter(|upper| above_into.contains(*upper) && self.of(**upper).is_undecided())
            .copied()
            .collect();
        for upper in shared_above {
            self.of_mut(upper).dec_undecided_below();
        }

        // Compute `into`'s post-merge `undecided_below`: shared undecided lower
        // bounds are deduplicated, and internal edges between `into` and `from`
        // vanish.
        let shared_undecided_below = below_from
            .iter()
            .filter(|lower| below_into.contains(*lower) && self.of(**lower).is_undecided())
            .count();
        let internal_edges =
            usize::from(below_into.contains(&from)) + usize::from(below_from.contains(&into));
        let new_undecided_below = self.of(into).undecided_below + self.of(from).undecided_below
            - shared_undecided_below
            - internal_edges;

        let (kept, mut moved) = self.classes.merge(merged);
        let counted = usize::from(kept.counted_blocked) + usize::from(moved.counted_blocked);
        kept.counted_blocked = false;
        kept.undecided_below = new_undecided_below;
        if let Some(q) = moved.joined.below.take() {
            kept.pending_below.push(q);
        }
        merge_vec(&mut kept.pending_below, &mut moved.pending_below);
        if let Some(d) = moved.joined.above.take() {
            kept.pending_above.push(d);
        }
        merge_vec(&mut kept.pending_above, &mut moved.pending_above);
        merge_vec(&mut kept.outgoing_gather, &mut moved.outgoing_gather);
        merge_vec(&mut kept.outgoing_settle, &mut moved.outgoing_settle);
        kept.pending_incoming_gather += moved.pending_incoming_gather;
        kept.pending_incoming_settle += moved.pending_incoming_settle;
        kept.pending_part_components += moved.pending_part_components;
        kept.scheduled |= moved.scheduled;

        counted
    }
}

/// Small-to-large append of two vectors.
fn merge_vec<T>(kept: &mut Vec<T>, moved: &mut Vec<T>) {
    if kept.len() < moved.len() {
        mem::swap(kept, moved);
    }
    kept.append(moved);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Draw, Settled, Step};
    use crate::solver::{Decided, Prefix, SemiLatticeJoin, SemiLatticeMeet};

    struct UnitModel;

    impl SemiLatticeJoin<UnitModel> for () {
        fn join(self, _other: &Self, _context: &()) -> Self {}
    }

    impl SemiLatticeMeet<UnitModel> for () {
        fn meet(self, _other: &Self, _context: &()) -> Self {}
    }

    impl TypeModel for UnitModel {
        type Quotient = ();
        type Domain = ();
        type Mapping = ();
        type Demand = ();
        type Context = ();

        fn gather<D>(_m: &(), _f: &[(ClassId, &())], _o: &[ClassId], _d: &mut D, _c: &())
        where
            D: Draw<Self>,
        {
        }

        fn settle(
            _d: &(),
            from: &[ClassId],
            _decided: &Decided<'_, Self>,
            _c: &(),
        ) -> Settled<Self> {
            Settled::Ready {
                mapping: (),
                from: from.to_vec(),
            }
        }

        fn decide<'c, D>(prefix: &Prefix<'c, Self>, _d: &mut D, _c: &()) -> Step<'c, Self>
        where
            D: Draw<Self>,
        {
            Step::Decide(prefix.undecided().map(|v| (v, ())).collect())
        }

        fn parts(_q: &()) -> impl Iterator<Item = ClassId> {
            std::iter::empty()
        }
    }

    #[test]
    fn merge_undecided_deduplicates_shared_bounds_and_drops_internal_edges() {
        let mut graph = Graph::default();
        let mut classes = ClassTable::<UnitModel>::default();
        let [lower, a, b, upper] = [(); 4].map(|()| {
            let id = graph.add();
            classes.add(id);
            id
        });
        for (l, u) in [(lower, a), (lower, b), (a, b), (a, upper), (b, upper)] {
            assert!(graph.put_below(l, u));
            classes.of_mut(u).inc_undecided_below();
        }
        assert_eq!(classes.of(a).undecided_below(), 1);
        assert_eq!(classes.of(b).undecided_below(), 2);
        assert_eq!(classes.of(upper).undecided_below(), 2);

        let (Merged { into, .. }, counted) = graph
            .union(a, b, |g, m| classes.merge_undecided(g, m))
            .expect("distinct classes");

        assert_eq!(counted, 0);
        assert_eq!(classes.of(into).undecided_below(), 1);
        assert_eq!(classes.of(upper).undecided_below(), 1);
    }
}

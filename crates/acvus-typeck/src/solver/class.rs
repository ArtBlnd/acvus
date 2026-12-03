//! Per-class state and O(1) readiness accounting.
//!
//! Every live equivalence class in [`Graph`] has one [`ClassState`] entry
//! indexed by its canonical [`ClassId`] inside [`ClassTable`]. While undecided,
//! a class tracks:
//!
//! - its accumulated `below` quotients and `above` domains (both already folded
//!   into [`Joined`] and newly buffered waiting to be folded with `context`),
//! - outgoing `apply` and `expect` edges to fire once decided (S6),
//! - four O(1) wait counters that must all be `0` before the class may be asked
//!   in [`TypeModel::decide`]:
//!   1. `undecided_below`: undecided `bound`-lower-bounds (S3),
//!   2. `pending_incoming_apply`: unevaluated incoming `apply` edges (§3, §4),
//!   3. `pending_incoming_expect`: unevaluated incoming `expect` edges (§3, §4),
//!   4. `pending_part_components`: unfinished `bound`-components owning a
//!      `part` in this class (S2).

use std::mem;

use super::edges::{ApplyId, ExpectId};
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
    /// Unevaluated `apply` edges whose source is this class.
    outgoing_apply: Vec<ApplyId>,
    /// Unevaluated `expect` edges whose source (`upper`) is this class.
    outgoing_expect: Vec<ExpectId>,
    /// Count of undecided `bound`-lower-bounds of this class.
    undecided_below: usize,
    /// Count of unevaluated `apply` edges targeting this class.
    pending_incoming_apply: usize,
    /// Count of unevaluated `expect` edges targeting this class.
    pending_incoming_expect: usize,
    /// Count of `(unfinished bound-component, raw part id)` pairs targeting
    /// this class.
    pending_part_components: usize,
    /// Lazy deduplication flag for `Worklist::ready_to_decide`.
    queued_decide: bool,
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
            outgoing_apply: Vec::new(),
            outgoing_expect: Vec::new(),
            undecided_below: 0,
            pending_incoming_apply: 0,
            pending_incoming_expect: 0,
            pending_part_components: 0,
            queued_decide: false,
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

    /// Whether this class is undecided and all four wait conditions are clear.
    pub(super) fn is_ready(&self) -> bool {
        self.is_undecided()
            && self.undecided_below == 0
            && self.pending_incoming_apply == 0
            && self.pending_incoming_expect == 0
            && self.pending_part_components == 0
    }

    pub(super) fn undecided_below(&self) -> usize {
        self.undecided_below
    }

    pub(super) fn pending_incoming_apply(&self) -> usize {
        self.pending_incoming_apply
    }

    pub(super) fn pending_incoming_expect(&self) -> usize {
        self.pending_incoming_expect
    }

    pub(super) fn pending_part_components(&self) -> usize {
        self.pending_part_components
    }

    pub(super) fn outgoing_apply(&self) -> &[ApplyId] {
        &self.outgoing_apply
    }

    pub(super) fn outgoing_expect(&self) -> &[ExpectId] {
        &self.outgoing_expect
    }

    pub(super) fn is_queued_decide(&self) -> bool {
        self.queued_decide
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
    /// its outgoing `apply` and `expect` edges to fire under S6.
    pub(super) fn commit_quotient(
        &mut self,
        quotient: M::Quotient,
    ) -> (Vec<ApplyId>, Vec<ExpectId>) {
        debug_assert!(self.is_undecided(), "a class is decided at most once");
        self.quotient = Some(quotient);
        self.joined = Joined::default();
        self.pending_below.clear();
        self.pending_above.clear();
        self.queued_decide = false;
        self.dirty_for_cycles = false;
        (
            mem::take(&mut self.outgoing_apply),
            mem::take(&mut self.outgoing_expect),
        )
    }

    // -- Edge and wait-counter transitions -----------------------------------

    pub(super) fn add_outgoing_apply(&mut self, id: ApplyId) {
        debug_assert!(self.is_undecided());
        self.outgoing_apply.push(id);
    }

    pub(super) fn add_outgoing_expect(&mut self, id: ExpectId) {
        debug_assert!(self.is_undecided());
        self.outgoing_expect.push(id);
    }

    pub(super) fn inc_undecided_below(&mut self) {
        self.undecided_below += 1;
    }

    pub(super) fn dec_undecided_below(&mut self) {
        debug_assert!(self.undecided_below > 0);
        self.undecided_below -= 1;
    }

    pub(super) fn inc_pending_incoming_apply(&mut self) {
        self.pending_incoming_apply += 1;
    }

    pub(super) fn dec_pending_incoming_apply(&mut self) {
        debug_assert!(self.pending_incoming_apply > 0);
        self.pending_incoming_apply -= 1;
    }

    pub(super) fn inc_pending_incoming_expect(&mut self) {
        self.pending_incoming_expect += 1;
    }

    pub(super) fn dec_pending_incoming_expect(&mut self) {
        debug_assert!(self.pending_incoming_expect > 0);
        self.pending_incoming_expect -= 1;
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
    pub(super) fn mark_queued_decide(&mut self) -> bool {
        !mem::replace(&mut self.queued_decide, true)
    }

    #[must_use]
    pub(super) fn take_queued_decide(&mut self) -> bool {
        mem::replace(&mut self.queued_decide, false)
    }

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
    /// on `into`.
    ///
    /// Returns the undecided upper classes whose `undecided_below` dropped to
    /// `0` and are now ready to decide.
    #[must_use]
    pub(super) fn merge_undecided(&mut self, graph: &Graph, merged: Merged) -> Vec<ClassId> {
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
        let mut newly_ready_above = Vec::new();
        for upper in shared_above {
            let state = self.of_mut(upper);
            state.dec_undecided_below();
            if state.is_ready() {
                newly_ready_above.push(upper);
            }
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
        kept.undecided_below = new_undecided_below;
        if let Some(q) = moved.joined.below.take() {
            kept.pending_below.push(q);
        }
        merge_vec(&mut kept.pending_below, &mut moved.pending_below);
        if let Some(d) = moved.joined.above.take() {
            kept.pending_above.push(d);
        }
        merge_vec(&mut kept.pending_above, &mut moved.pending_above);
        merge_vec(&mut kept.outgoing_apply, &mut moved.outgoing_apply);
        merge_vec(&mut kept.outgoing_expect, &mut moved.outgoing_expect);
        kept.pending_incoming_apply += moved.pending_incoming_apply;
        kept.pending_incoming_expect += moved.pending_incoming_expect;
        kept.pending_part_components += moved.pending_part_components;

        newly_ready_above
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
    use crate::model::{Draw, Step};
    use crate::solver::{SemiLatticeJoin, SemiLatticeMeet};

    struct UnitModel;

    impl SemiLatticeJoin<UnitModel> for () {
        fn join<D>(self, _other: &Self, _draw: &mut D, _context: &()) -> Self
        where
            D: Draw<UnitModel>,
        {
        }
    }

    impl SemiLatticeMeet<UnitModel> for () {
        fn meet<D>(self, _other: &Self, _draw: &mut D, _context: &()) -> Self
        where
            D: Draw<UnitModel>,
        {
        }
    }

    impl TypeModel for UnitModel {
        type Quotient = ();
        type Domain = ();
        type Mapping = ();
        type Demand = ();
        type Context = ();

        fn apply<D>(_m: &(), _l: &(), _d: &mut D, _c: &())
        where
            D: Draw<Self>,
        {
        }

        fn expect<D>(_d: &(), _u: &(), _dr: &mut D, _c: &())
        where
            D: Draw<Self>,
        {
        }

        fn within(_u: &(), _c: &()) {}

        fn decide<D>(_j: &Joined<Self>, _d: &mut D, _c: &()) -> Step<()>
        where
            D: Draw<Self>,
        {
            Step::Decide(())
        }

        fn fallback<D>(_j: &Joined<Self>, _d: &mut D, _c: &())
        where
            D: Draw<Self>,
        {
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

        let (Merged { into, .. }, newly_ready) = graph
            .union(a, b, |g, m| classes.merge_undecided(g, m))
            .expect("distinct classes");

        assert!(newly_ready.is_empty());
        assert_eq!(classes.of(into).undecided_below(), 1);
        assert_eq!(classes.of(upper).undecided_below(), 1);
    }
}

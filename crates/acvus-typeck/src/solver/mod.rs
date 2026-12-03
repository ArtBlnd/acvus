//! Constraint-graph solver driven by a [`TypeModel`].
//!
//! # Relations and phase order
//!
//! Variables ([`ClassId`]) are linked by four relations:
//!
//! - `bound(l, u)`: within a phase. `u` waits for `l`; if `l` does not decide
//!   alone, `l` expands upward into `u` as a group (S3–S5). Strongly connected
//!   components of undecided `bound` edges collapse into one class (S1).
//! - `apply(mapping, l, u)`: across phases. Once `l` is decided,
//!   [`TypeModel::apply`] places a quotient on `u`'s `below` side (S6).
//! - `expect(demand, l, u)`: across phases. Once `u` is decided,
//!   [`TypeModel::expect`] places a domain on `l`'s `above` side (S6).
//! - `part(v, p)`: across phases. `p` waits until every variable in `v`'s
//!   `bound`-connected component (phase) is decided (S2, S7).
//!
//! # State layout
//!
//! | Owner | Primary state | Derived O(1) indices |
//! |---|---|---|
//! | [`Graph`] | equivalence classes (`Classes`), `bound` edges (`Bounds`), Tarjan SCC | — |
//! | [`BoundComponents`] | `bound`-connected components (phase quotient graph) | per-component `undecided_count`, `waiting_parts` |
//! | [`Edges`] | `apply` and `expect` edge arenas (consumed once on firing) | — |
//! | [`ClassTable`] / [`ClassState`](class::ClassState) | `quotient`, `joined`, buffered `below`/`above`, outgoing `apply`/`expect` | `undecided_below`, `pending_incoming_apply`, `pending_incoming_expect`, `pending_part_components` |
//! | [`Worklist`] | `pending_within`, `ready_applies`, `ready_expects`, `cycle_roots`, `ready_to_decide` | lazily deduplicated against [`ClassState`](class::ClassState) |

mod class;
mod components;
mod edges;
mod lattice;
mod per_class;
#[cfg(test)]
mod tests;
mod worklist;

use std::collections::HashMap;

use class::ClassTable;
use components::BoundComponents;
use edges::{ApplyId, Edges, ExpectId};
pub use lattice::{SemiLatticeJoin, SemiLatticeMeet};
use worklist::Worklist;

use crate::graph::{ClassId, Graph, Merged};
use crate::model::{Draw, Step, TypeModel};

/// A constraint graph over [`ClassId`]s and the solver state for a [`TypeModel`].
///
/// Build a graph using [`Draw`] methods (`variable`, `below`, `above`, `bound`,
/// `apply`, `expect`), then run [`Solver::solve`]. A solved graph can be
/// extended via [`Draw`] and solved again; already-decided quotients remain
/// unchanged.
///
/// # Panics
///
/// Nothing is drawn onto a decided variable: its quotient is what it is. The
/// [`Draw`] methods panic where what is drawn would be placed on one:
///
/// - `below` and `above` on a decided variable;
/// - `apply` whose upper variable is decided, and `expect` whose lower
///   variable is decided;
/// - `bound` between two decided variables.
///
/// A `bound` with one decided end places on the undecided end only, and is
/// drawn.
pub struct Solver<M>
where
    M: TypeModel,
{
    graph: Graph,
    classes: ClassTable<M>,
    components: BoundComponents,
    edges: Edges<M>,
    worklist: Worklist,
    /// Number of live undecided equivalence classes.
    undecided_total: usize,
}

impl<M> Default for Solver<M>
where
    M: TypeModel,
{
    fn default() -> Self {
        Self {
            graph: Graph::default(),
            classes: ClassTable::default(),
            components: BoundComponents::default(),
            edges: Edges::default(),
            worklist: Worklist::default(),
            undecided_total: 0,
        }
    }
}

impl<M> Draw<M> for Solver<M>
where
    M: TypeModel,
{
    fn variable(&mut self) -> ClassId {
        let id = self.graph.add();
        self.classes.add(id);
        self.components.add(id);
        self.undecided_total += 1;
        self.enqueue_if_ready(id);
        id
    }

    fn below(&mut self, variable: ClassId, quotient: M::Quotient) {
        let class = self.graph.find(variable);
        assert!(
            self.classes.of(class).is_undecided(),
            "a quotient is placed below {variable:?}, which is decided"
        );
        self.place_below_on_undecided(class, quotient);
    }

    fn above(&mut self, variable: ClassId, domain: M::Domain) {
        let class = self.graph.find(variable);
        assert!(
            self.classes.of(class).is_undecided(),
            "a domain is placed above {variable:?}, which is decided"
        );
        self.classes.of_mut(class).push_above(domain);
    }

    fn bound(&mut self, lower: ClassId, upper: ClassId) {
        let (lower, upper) = (self.graph.find(lower), self.graph.find(upper));
        if !self.graph.put_below(lower, upper) {
            return;
        }
        let lower_decided = self.classes.of(lower).is_decided();
        let upper_decided = self.classes.of(upper).is_decided();
        match (lower_decided, upper_decided) {
            (false, false) => {
                let deduplicated = self.components.union(lower, upper);
                for part in deduplicated {
                    self.release_part_wait(part);
                }
                self.classes.of_mut(upper).inc_undecided_below();
                // The bound closes a cycle only where `upper` is below
                // `lower` already: by way of a class above `upper` and of a
                // class below `lower`.
                if !self.graph.above(upper).is_empty() && !self.graph.below(lower).is_empty() {
                    self.mark_cycle_root(upper);
                }
            }
            (true, false) => {
                let quotient = self
                    .classes
                    .of(lower)
                    .quotient()
                    .expect("decided class has a quotient")
                    .clone();
                self.place_below_on_undecided(upper, quotient);
            }
            (false, true) => {
                self.worklist.push_within(lower, upper);
            }
            (true, true) => {
                panic!("a bound is drawn from {lower:?} to {upper:?}, which are both decided")
            }
        }
    }

    fn apply(&mut self, mapping: M::Mapping, lower: ClassId, upper: ClassId) {
        let (lower_class, upper_class) = (self.graph.find(lower), self.graph.find(upper));
        assert!(
            self.classes.of(upper_class).is_undecided(),
            "an apply is drawn to {upper:?}, which is decided"
        );
        let id = self.edges.add_apply(mapping, lower, upper);
        self.classes
            .of_mut(upper_class)
            .inc_pending_incoming_apply();
        if self.classes.of(lower_class).is_decided() {
            self.worklist.push_apply(id);
        } else {
            self.classes.of_mut(lower_class).add_outgoing_apply(id);
        }
    }

    fn expect(&mut self, demand: M::Demand, lower: ClassId, upper: ClassId) {
        let (lower_class, upper_class) = (self.graph.find(lower), self.graph.find(upper));
        assert!(
            self.classes.of(lower_class).is_undecided(),
            "an expect is drawn to {lower:?}, which is decided"
        );
        let id = self.edges.add_expect(demand, lower, upper);
        self.classes
            .of_mut(lower_class)
            .inc_pending_incoming_expect();
        if self.classes.of(upper_class).is_decided() {
            self.worklist.push_expect(id);
        } else {
            self.classes.of_mut(upper_class).add_outgoing_expect(id);
        }
    }
}

impl<M> Solver<M>
where
    M: TypeModel,
{
    // -- Reading a graph -----------------------------------------------------

    /// Returns the canonical representative of `id`'s equivalence class.
    pub fn find(&mut self, id: ClassId) -> ClassId {
        self.graph.find(id)
    }

    /// Returns the decided quotient of `id`'s equivalence class, if decided.
    pub fn quotient(&mut self, id: ClassId) -> Option<&M::Quotient> {
        let class = self.graph.find(id);
        self.classes.of(class).quotient()
    }

    // -- Solving -------------------------------------------------------------

    /// Runs the solver to completion.
    ///
    /// Returns `Ok(())` when every variable has been decided. Returns
    /// `Err(remaining)` (canonical [`ClassId`]s in ascending id order) when
    /// undecided variables remain with no runnable variable or edge, which by
    /// rule S8 / Argument A.6 indicates a cycle in `apply`, `expect`, or
    /// `part`.
    ///
    /// A solved graph can be extended via [`Draw`] and solved again.
    pub fn solve(&mut self, context: &M::Context) -> Result<(), Vec<ClassId>> {
        loop {
            if self.drain_edges(context) {
                continue;
            }
            if self.merge_bound_cycles() {
                continue;
            }
            if let Some(class) = self.pop_ready_to_decide() {
                self.step_decide(class, context);
                continue;
            }
            break;
        }

        debug_assert!(self.is_coherent(), "solver state must remain coherent");

        if self.undecided_total == 0 {
            return Ok(());
        }

        let mut remaining = Vec::with_capacity(self.undecided_total);
        for id in self.graph.ids() {
            if self.classes.is_class(id) && self.classes.of(id).is_undecided() {
                remaining.push(id);
            }
        }
        Err(remaining)
    }

    // -- Edge evaluation (S6 & §5.7 downward bound) --------------------------

    /// Evaluates all queued `within`, `apply`, and `expect` transfers.
    /// Returns `true` if any work was performed.
    fn drain_edges(&mut self, context: &M::Context) -> bool {
        let mut progressed = false;

        if self.worklist.has_pending_within() {
            for (lower, upper) in self.worklist.take_within() {
                let (lower, upper) = (self.graph.find(lower), self.graph.find(upper));
                if self.classes.of(lower).is_undecided()
                    && let Some(upper_quotient) = self.classes.of(upper).quotient()
                {
                    let domain = M::within(upper_quotient, context);
                    self.classes.of_mut(lower).push_above(domain);
                }
            }
            progressed = true;
        }

        while let Some(id) = self.worklist.pop_apply() {
            self.eval_apply(id, context);
            progressed = true;
        }

        while let Some(id) = self.worklist.pop_expect() {
            self.eval_expect(id, context);
            progressed = true;
        }

        progressed
    }

    fn eval_apply(&mut self, id: ApplyId, context: &M::Context) {
        let edge = self.edges.apply_mut(id);
        let Some(mapping) = edge.take_mapping() else {
            return;
        };
        let (lower, upper) = (edge.lower(), edge.upper());
        let lower_class = self.graph.find(lower);
        let lower_quotient = self
            .classes
            .of(lower_class)
            .quotient()
            .expect("ready apply edge must have a decided lower source")
            .clone();

        let produced = M::apply(&mapping, &lower_quotient, self, context);

        // The target waited for this edge, so it is undecided.
        let upper_class = self.graph.find(upper);
        debug_assert!(self.classes.of(upper_class).is_undecided());
        self.place_below_on_undecided(upper_class, produced);
        let state = self.classes.of_mut(upper_class);
        state.dec_pending_incoming_apply();
        if state.is_ready() {
            self.enqueue_if_ready(upper_class);
        }
    }

    fn eval_expect(&mut self, id: ExpectId, context: &M::Context) {
        let edge = self.edges.expect_mut(id);
        let Some(demand) = edge.take_demand() else {
            return;
        };
        let (lower, upper) = (edge.lower(), edge.upper());
        let upper_class = self.graph.find(upper);
        let upper_quotient = self
            .classes
            .of(upper_class)
            .quotient()
            .expect("ready expect edge must have a decided upper source")
            .clone();

        let produced = M::expect(&demand, &upper_quotient, self, context);

        // The target waited for this edge, so it is undecided.
        let lower_class = self.graph.find(lower);
        debug_assert!(self.classes.of(lower_class).is_undecided());
        let state = self.classes.of_mut(lower_class);
        state.push_above(produced);
        state.dec_pending_incoming_expect();
        if state.is_ready() {
            self.enqueue_if_ready(lower_class);
        }
    }

    // -- S1: bound SCC merging -----------------------------------------------

    /// Collapses strongly connected components of undecided `bound` edges
    /// reachable downward from `cycle_roots`. Returns `true` if any classes
    /// were merged.
    fn merge_bound_cycles(&mut self) -> bool {
        if !self.worklist.has_cycle_roots() {
            return false;
        }
        let mut roots = Vec::new();
        for id in self.worklist.take_cycle_roots() {
            let class = self.graph.find(id);
            if self.classes.of_mut(class).take_dirty_for_cycles()
                && self.classes.of(class).is_undecided()
            {
                roots.push(class);
            }
        }
        if roots.is_empty() {
            return false;
        }

        // A class on a cycle has an undecided class below it: the one before
        // it on the cycle. One whose lower bounds are all decided is on none,
        // and no cycle is looked for by way of it.
        let groups = self.graph.below_one_another(roots, |class| {
            let state = self.classes.of(class);
            state.is_undecided() && state.undecided_below() > 0
        });
        if groups.is_empty() {
            return false;
        }

        for group in groups {
            let mut members = group.into_iter();
            let Some(mut representative) = members.next() else {
                continue;
            };
            for member in members {
                representative = self.merge_undecided(representative, member);
            }
            self.enqueue_if_ready(representative);
        }
        true
    }

    // -- S3–S5: group decision, upward expansion, and fallback ---------------

    fn pop_ready_to_decide(&mut self) -> Option<ClassId> {
        while let Some(id) = self.worklist.pop_decide() {
            let class = self.graph.find(id);
            if !self.classes.of_mut(class).take_queued_decide() {
                continue;
            }
            if self.classes.of(class).is_ready() {
                return Some(class);
            }
        }
        None
    }

    fn step_decide(&mut self, class: ClassId, context: &M::Context) {
        self.fold_class(class, context);
        let class = self.graph.find(class);
        if !self.classes.of(class).is_ready() {
            return;
        }

        let joined = self.classes.of_mut(class).take_joined();
        let step = M::decide(&joined, self, context);
        let class = self.graph.find(class);

        match step {
            Step::Decide(quotient) => {
                self.commit_quotient(class, quotient);
            }
            Step::Next => {
                self.classes.of_mut(class).restore_joined(joined);
                let undecided_above: Vec<ClassId> = self
                    .graph
                    .above(class)
                    .iter()
                    .copied()
                    .filter(|&upper| self.classes.of(upper).is_undecided())
                    .collect();

                if undecided_above.is_empty() {
                    // S5: top of the bound chain with Next -> fallback.
                    self.fold_class(class, context);
                    let joined = self.classes.of_mut(class).take_joined();
                    let quotient = M::fallback(&joined, self, context);
                    let class = self.graph.find(class);
                    self.commit_quotient(class, quotient);
                } else {
                    // S4: expand the group to all undecided upper bound neighbors.
                    // Making the group one with a single class above it
                    // closes no cycle: a cycle would leave by a class above
                    // that one and come back by a class below it, and so be
                    // a cycle that was there. With two or more, one of them
                    // may be below another.
                    let is_cycle_possible = undecided_above.len() > 1;
                    let mut group = class;
                    for upper in undecided_above {
                        group = self.merge_undecided(group, upper);
                    }
                    if is_cycle_possible && !self.graph.below(group).is_empty() {
                        self.mark_cycle_root(group);
                    }
                    self.enqueue_if_ready(group);
                }
            }
        }
    }

    /// Folds all buffered `below` quotients (via `join`) and `above` domains
    /// (via `meet`) into `class`'s [`Joined`].
    fn fold_class(&mut self, class: ClassId, context: &M::Context) {
        while self.classes.of(class).has_pending_constraints() {
            let pending_below = self.classes.of_mut(class).take_pending_below();
            let pending_above = self.classes.of_mut(class).take_pending_above();
            let mut joined = self.classes.of_mut(class).take_joined();

            for quotient in pending_below {
                joined.below = Some(match joined.below {
                    None => quotient,
                    Some(acc) => {
                        let combined = acc.join(&quotient, self, context);
                        let parts: Vec<ClassId> = M::parts(&combined).collect();
                        for part in parts {
                            self.register_part(class, part);
                        }
                        combined
                    }
                });
            }

            for domain in pending_above {
                joined.above = Some(match joined.above {
                    None => domain,
                    Some(acc) => acc.meet(&domain, self, context),
                });
            }

            self.classes.of_mut(class).restore_joined(joined);
        }
    }

    // -- Core mutations ------------------------------------------------------

    /// Merges two undecided classes `a` and `b` belonging to the same
    /// `bound`-connected component, returning the surviving canonical id.
    fn merge_undecided(&mut self, a: ClassId, b: ClassId) -> ClassId {
        let classes = &mut self.classes;
        let merged = self
            .graph
            .union(a, b, |graph, merged| classes.merge_undecided(graph, merged));
        let Some((Merged { into, .. }, newly_ready_above)) = merged else {
            return self.graph.find(a);
        };

        debug_assert!(self.undecided_total > 0);
        self.undecided_total -= 1;

        let released = self.components.dec_undecided(into);
        debug_assert!(
            released.is_empty(),
            "merging two undecided classes leaves at least one undecided class in the component"
        );

        for upper in newly_ready_above {
            self.enqueue_if_ready(upper);
        }
        into
    }

    /// Commits `quotient` as the permanent quotient of `class`, updates its
    /// `bound`-component (S2), registers its parts (S7), propagates upward
    /// along `bound` (§5.7), and queues outgoing `apply`/`expect` edges (S6).
    fn commit_quotient(&mut self, class: ClassId, quotient: M::Quotient) {
        let class = self.graph.find(class);
        debug_assert!(
            self.graph
                .below(class)
                .iter()
                .all(|lower| self.classes.of(*lower).is_decided()),
            "every bound lower bound must be decided when committing a quotient"
        );

        let parts: Vec<ClassId> = M::parts(&quotient).collect();
        let (outgoing_apply, outgoing_expect) =
            self.classes.of_mut(class).commit_quotient(quotient.clone());

        debug_assert!(self.undecided_total > 0);
        self.undecided_total -= 1;

        // S2: mark this class decided within its bound-connected component.
        let released_parts = self.components.dec_undecided(class);
        for part in released_parts {
            self.release_part_wait(part);
        }

        // S7: register the decided quotient's parts on this variable's component.
        for part in parts {
            self.register_part(class, part);
        }

        // §5.7 upward bound: copy quotient to undecided upper neighbors.
        let undecided_above: Vec<ClassId> = self
            .graph
            .above(class)
            .iter()
            .copied()
            .filter(|&upper| self.classes.of(upper).is_undecided())
            .collect();
        for upper in undecided_above {
            self.place_below_on_undecided(upper, quotient.clone());
            let state = self.classes.of_mut(upper);
            state.dec_undecided_below();
            if state.is_ready() {
                self.enqueue_if_ready(upper);
            }
        }

        // S6: queue outgoing apply and expect edges for evaluation.
        for id in outgoing_apply {
            self.worklist.push_apply(id);
        }
        for id in outgoing_expect {
            self.worklist.push_expect(id);
        }
    }

    fn place_below_on_undecided(&mut self, class: ClassId, quotient: M::Quotient) {
        let parts: Vec<ClassId> = M::parts(&quotient).collect();
        self.classes.of_mut(class).push_below(quotient);
        for part in parts {
            self.register_part(class, part);
        }
    }

    fn register_part(&mut self, owner: ClassId, part: ClassId) {
        let part_class = self.graph.find(part);
        if self.classes.of(part_class).is_decided() {
            return;
        }
        if self.components.add_waiting_part(owner, part) {
            self.classes
                .of_mut(part_class)
                .inc_pending_part_components();
        }
    }

    fn release_part_wait(&mut self, part: ClassId) {
        let part_class = self.graph.find(part);
        debug_assert!(
            self.classes.of(part_class).is_undecided(),
            "a part waiting on an unfinished component cannot already be decided"
        );
        let state = self.classes.of_mut(part_class);
        state.dec_pending_part_components();
        if state.is_ready() {
            self.enqueue_if_ready(part_class);
        }
    }

    fn enqueue_if_ready(&mut self, class: ClassId) {
        let state = self.classes.of_mut(class);
        if state.is_ready() && state.mark_queued_decide() {
            self.worklist.push_decide(class);
        }
    }

    fn mark_cycle_root(&mut self, class: ClassId) {
        if self.classes.of_mut(class).mark_dirty_for_cycles() {
            self.worklist.push_cycle_root(class);
        }
    }

    // -- Coherence verification (debug builds) -------------------------------

    /// Verifies every solver state-machine invariant at a quiescent point.
    fn is_coherent(&mut self) -> bool {
        if self.worklist.has_pending_within()
            || self.worklist.has_ready_applies()
            || self.worklist.has_ready_expects()
            || self.worklist.has_cycle_roots()
        {
            return false;
        }

        let mut live_classes = Vec::new();
        let mut undecided_classes = Vec::new();
        for id in self.graph.ids() {
            let is_rep = self.graph.find(id) == id;
            if self.classes.is_class(id) != is_rep {
                return false;
            }
            if is_rep {
                live_classes.push(id);
                if self.classes.of(id).is_undecided() {
                    undecided_classes.push(id);
                }
            }
        }
        if undecided_classes.len() != self.undecided_total {
            return false;
        }

        // No undecided bound SCC of size >= 2 may remain.
        if !self
            .graph
            .below_one_another(undecided_classes.iter().copied(), |class| {
                self.classes.of(class).is_undecided()
            })
            .is_empty()
        {
            return false;
        }

        // Recount pending incoming applies and expects.
        let mut expected_incoming_apply: HashMap<ClassId, usize> = HashMap::new();
        let mut expected_outgoing_apply: HashMap<ClassId, usize> = HashMap::new();
        for (_, edge) in self.edges.applies() {
            if !edge.is_pending() {
                continue;
            }
            let lower = self.graph.find(edge.lower());
            let upper = self.graph.find(edge.upper());
            if self.classes.of(lower).is_decided() {
                return false;
            }
            *expected_outgoing_apply.entry(lower).or_default() += 1;
            if self.classes.of(upper).is_undecided() {
                *expected_incoming_apply.entry(upper).or_default() += 1;
            }
        }

        let mut expected_incoming_expect: HashMap<ClassId, usize> = HashMap::new();
        let mut expected_outgoing_expect: HashMap<ClassId, usize> = HashMap::new();
        for (_, edge) in self.edges.expects() {
            if !edge.is_pending() {
                continue;
            }
            let lower = self.graph.find(edge.lower());
            let upper = self.graph.find(edge.upper());
            if self.classes.of(upper).is_decided() {
                return false;
            }
            *expected_outgoing_expect.entry(upper).or_default() += 1;
            if self.classes.of(lower).is_undecided() {
                *expected_incoming_expect.entry(lower).or_default() += 1;
            }
        }

        // Recount per-component undecided counts and part wait counts.
        let mut expected_comp_undecided: HashMap<ClassId, usize> = HashMap::new();
        for &class in &undecided_classes {
            let comp = self.components.find(class);
            *expected_comp_undecided.entry(comp).or_default() += 1;
        }

        let mut expected_part_waits: HashMap<ClassId, usize> = HashMap::new();
        for id in self.graph.ids() {
            if !self.components.is_canonical(id) {
                continue;
            }
            let expected = expected_comp_undecided.get(&id).copied().unwrap_or(0);
            if self.components.undecided_count(id) != expected {
                return false;
            }
            let waiting = self.components.waiting_parts(id);
            if expected == 0 {
                if !waiting.is_empty() {
                    return false;
                }
            } else {
                for &part in waiting {
                    let part_class = self.graph.find(part);
                    *expected_part_waits.entry(part_class).or_default() += 1;
                }
            }
        }

        // Verify per-class counters and quiescence.
        for &class in &live_classes {
            let state = self.classes.of(class);
            if state.is_decided() {
                if !state.outgoing_apply().is_empty() || !state.outgoing_expect().is_empty() {
                    return false;
                }
                continue;
            }
            if state.is_ready() || state.is_queued_decide() || state.is_dirty_for_cycles() {
                return false;
            }
            let undecided_below = self
                .graph
                .below(class)
                .iter()
                .filter(|lower| self.classes.of(**lower).is_undecided())
                .count();
            if state.undecided_below() != undecided_below {
                return false;
            }
            let incoming_apply = expected_incoming_apply.get(&class).copied().unwrap_or(0);
            if state.pending_incoming_apply() != incoming_apply {
                return false;
            }
            let outgoing_apply = expected_outgoing_apply.get(&class).copied().unwrap_or(0);
            if state.outgoing_apply().len() != outgoing_apply {
                return false;
            }
            let incoming_expect = expected_incoming_expect.get(&class).copied().unwrap_or(0);
            if state.pending_incoming_expect() != incoming_expect {
                return false;
            }
            let outgoing_expect = expected_outgoing_expect.get(&class).copied().unwrap_or(0);
            if state.outgoing_expect().len() != outgoing_expect {
                return false;
            }
            let part_waits = expected_part_waits.get(&class).copied().unwrap_or(0);
            if state.pending_part_components() != part_waits {
                return false;
            }
        }

        true
    }
}

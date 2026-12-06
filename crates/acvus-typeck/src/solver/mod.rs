//! Constraint-graph solver driven by a [`TypeModel`].
//!
//! # Relations and phase order
//!
//! Variables ([`ClassId`]) are linked by four relations:
//!
//! - `bound(l, u)`: within a phase. Strongly connected components of undecided
//!   `bound` edges collapse into one class (S1). A `bound`-connected component
//!   of undecided classes is decided as one step, once none of its classes
//!   waits for anything from outside it (S3): the solver gives it to
//!   [`TypeModel::decide`] once its layers are all observed, lower ones
//!   first, and the model cuts it into partitions, deciding each at once. Nothing is drawn onto a class of the component while
//!   it is decided.
//! - `gather(mapping, from, onto)`: across phases. Once every variable of
//!   `from` is decided, [`TypeModel::gather`] is given what each is, at
//!   once, and draws; no variable of `onto` is decided before (S6).
//! - `settle(demand, from, onto)`: across phases. `onto` waits until each
//!   of `from` is decided, and as far in as `demand` asks
//!   ([`TypeModel::settle`], asked each time more of what it reads is
//!   decided); then the `gather` it is
//!   settled at, of a mapping and of variables it read, is drawn onto
//!   `onto`.
//! - `part(v, p)`: across phases. `p` waits until every variable in `v`'s
//!   `bound`-connected component (phase) is decided (S2, S7).
//!
//! # Where the phases wait for one another
//!
//! Where no edge and no component is ready and variables are left, the
//! phases wait in a cycle. A cycle is not all of one kind: a type that has
//! itself as a part is one, and so is a component some class of which waits
//! for what only a lower class of the same component can let go. Two steps
//! are taken there, and nowhere else, so what is solved without them is
//! solved as it was:
//!
//! 1. **A component is of undecided classes** (S9). The lowest classes of a
//!    component that wait for nothing, have no part of the component, and
//!    have nothing below them but such classes, are given to the model by
//!    layers, never as the last layer: it decides them where that is said
//!    whatever is above them, and skips otherwise. What is left undecided is
//!    then split into the components it is: classes that were connected by
//!    way of a decided class alone are connected no more.
//! 2. **The parts of what a committed partition is are scheduled** (S10).
//!    The model says of a partition it decides whether it is committed
//!    ([`Step::Commit`]), which it does in such a step. The parts of what the
//!    classes of a committed partition are decided as are scheduled once
//!    nothing else can be decided: they wait no more as parts, neither for
//!    the rest of the component, nor for a class above that has what one of
//!    these is. What is decided is taken to be all that is said of its
//!    parts from above, and a class above it is to put nothing below a part
//!    of it.
//!
//! What is left after both waits in a cycle that neither opens: a class
//! that has, as a part of what is below it, a class of its own component, as
//! `x` has where `x ≥ &x`.
//!
//! # State layout
//!
//! | Owner | Primary state | Derived O(1) indices |
//! |---|---|---|
//! | [`Graph`] | equivalence classes (`Classes`), `bound` edges (`Bounds`), Tarjan SCC | — |
//! | [`BoundComponents`] | `bound`-connected components (phase quotient graph) | per-component `undecided_count`, `waiting_parts` |
//! | [`Edges`] | `gather` edge arena (consumed once on firing, counting its undecided sources) and `settle` edge arena (asked until ready) | — |
//! | [`ClassTable`] / [`ClassState`](class::ClassState) | `quotient`, `joined`, buffered `below`/`above`, outgoing `gather`/`settle` | `undecided_below`, `pending_incoming_gather`, `pending_incoming_settle`, `pending_part_components` |
//! | [`Worklist`] | `ready_gathers`, `ready_settles`, `cycle_roots`, `ready_components` | lazily deduplicated against [`ClassState`](class::ClassState) |

mod class;
mod components;
mod edges;
mod lattice;
mod per_class;
mod prefix;
#[cfg(test)]
mod tests;
mod worklist;

use std::collections::{HashMap, HashSet};

use class::ClassTable;
use components::BoundComponents;
use edges::{Edges, GatherId, SettleId};
pub use lattice::{SemiLatticeJoin, SemiLatticeMeet};
pub use prefix::{Decided, Observed, Prefix};
use prefix::{Drawn, DrawnOne};
use worklist::Worklist;

use crate::graph::{ClassId, Graph, Merged};
use crate::model::{Draw, Settled, Step, TypeModel};

/// What a step decides: each class with its quotient, and whether the
/// partition is committed.
type Partition<M> = (Vec<(ClassId, <M as TypeModel>::Quotient)>, bool);

/// A constraint graph over [`ClassId`]s and the solver state for a [`TypeModel`].
///
/// Build a graph using [`Draw`] methods (`variable`, `below`, `above`, `bound`,
/// `gather`, `settle`), then run [`Solver::solve`]. A solved graph can be
/// extended via [`Draw`] and solved again; already-decided quotients remain
/// unchanged.
///
/// # Panics
///
/// Nothing is drawn onto a decided variable: its quotient is what it is. The
/// [`Draw`] methods panic where what is drawn would be placed on one:
///
/// - `below` and `above` on a decided variable;
/// - `gather` and `settle` onto a decided variable;
/// - `bound` between two decided variables.
///
/// A `bound` with one decided end is drawn, and places on the undecided end
/// only. A decided lower places what it is below the upper. A decided upper
/// is not changed: the lower is decided against it, which the model reads
/// ([`Prefix::decided_above`]).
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
    /// The component being decided, onto which nothing is drawn: what a step
    /// of deciding it draws is onto no class of it.
    deciding: Option<ClassId>,
    /// The parts of what committed partitions are decided as, which are
    /// scheduled once nothing else can be decided (S10).
    committed_parts: Vec<ClassId>,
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
            deciding: None,
            committed_parts: Vec::new(),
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
        self.enqueue_component_if_ready(id);
        id
    }

    fn below(&mut self, variable: ClassId, quotient: M::Quotient) {
        self.guard(variable, "a quotient");
        let class = self.graph.find(variable);
        assert!(
            self.classes.of(class).is_undecided(),
            "a quotient is placed below {variable:?}, which is decided"
        );
        self.place_below_on_undecided(class, quotient);
    }

    fn above(&mut self, variable: ClassId, domain: M::Domain) {
        self.guard(variable, "a domain");
        let class = self.graph.find(variable);
        assert!(
            self.classes.of(class).is_undecided(),
            "a domain is placed above {variable:?}, which is decided"
        );
        self.classes.of_mut(class).push_above(domain);
    }

    fn bound(&mut self, lower: ClassId, upper: ClassId) {
        self.guard(lower, "a bound");
        self.guard(upper, "a bound");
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
                self.enqueue_component_if_ready(upper);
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
            // What is decided is not changed by what is drawn below it: the
            // lower is decided against it, which the model reads
            // (`Prefix::decided_above`).
            (false, true) => {}
            (true, true) => {
                panic!("a bound is drawn from {lower:?} to {upper:?}, which is decided")
            }
        }
    }

    fn gather<F, O>(&mut self, mapping: M::Mapping, from: F, onto: O)
    where
        F: IntoIterator<Item = ClassId>,
        O: IntoIterator<Item = ClassId>,
    {
        let from: Vec<ClassId> = from.into_iter().collect();
        let onto: Vec<ClassId> = onto.into_iter().collect();
        for &target in &onto {
            self.guard(target, "a gather");
            let target_class = self.graph.find(target);
            assert!(
                self.classes.of(target_class).is_undecided(),
                "a gather is drawn onto {target:?}, which is decided"
            );
        }
        // The sources not decided, each as often as it is given: the edge
        // is told once for each as it is decided.
        let undecided: Vec<ClassId> = from
            .iter()
            .map(|source| self.graph.find(*source))
            .filter(|source| self.classes.of(*source).is_undecided())
            .collect();
        let id = self
            .edges
            .add_gather(mapping, from, onto.clone(), undecided.len());
        for target in onto {
            let target_class = self.graph.find(target);
            self.classes
                .of_mut(target_class)
                .inc_pending_incoming_gather();
            self.sync_blocked(target_class);
        }
        if undecided.is_empty() {
            self.worklist.push_gather(id);
        }
        for source in undecided {
            self.classes.of_mut(source).add_outgoing_gather(id);
        }
    }

    fn settle<F>(&mut self, demand: M::Demand, from: F, onto: ClassId)
    where
        F: IntoIterator<Item = ClassId>,
    {
        self.guard(onto, "a settle");
        let from: Vec<ClassId> = from.into_iter().collect();
        let onto_class = self.graph.find(onto);
        assert!(
            self.classes.of(onto_class).is_undecided(),
            "a settle is drawn onto {onto:?}, which is decided"
        );
        // The sources not decided, each once: it is asked once none is left.
        let mut undecided: Vec<ClassId> = Vec::new();
        for source in &from {
            let class = self.graph.find(*source);
            if self.classes.of(class).is_undecided() && !undecided.contains(&class) {
                undecided.push(class);
            }
        }
        let id = self.edges.add_settle(demand, from, onto);
        self.classes
            .of_mut(onto_class)
            .inc_pending_incoming_settle();
        self.sync_blocked(onto_class);
        if undecided.is_empty() {
            self.worklist.push_settle(id);
        }
        for class in undecided {
            self.edges.settle_mut(id).wait_on(class);
            self.classes.of_mut(class).add_outgoing_settle(id);
        }
    }
}

impl<M> Solver<M>
where
    M: TypeModel,
{
    // -- Reading a graph -----------------------------------------------------

    /// Returns the canonical representative of `id`'s equivalence class.
    #[cfg(test)]
    pub fn find(&mut self, id: ClassId) -> ClassId {
        self.graph.find(id)
    }

    /// Returns the decided quotient of `id`'s equivalence class, if decided.
    #[cfg(test)]
    pub fn quotient(&mut self, id: ClassId) -> Option<&M::Quotient> {
        let class = self.graph.find(id);
        self.classes.of(class).quotient()
    }

    /// The canonical representative of each id's class, by the index of the
    /// id. It is what `find` says of each, said once: while no
    /// class is merged after, as none is once solving is over, an id is read
    /// through it with no change to the graph ([`decided`](Self::decided)).
    pub fn names(&mut self) -> Vec<ClassId> {
        let ids: Vec<ClassId> = self.graph.ids().collect();
        ids.into_iter().map(|id| self.graph.find(id)).collect()
    }

    /// The decided quotient of the class `name` is the canonical
    /// representative of, if decided.
    pub fn decided(&self, name: ClassId) -> Option<&M::Quotient> {
        self.classes.of(name).quotient()
    }

    // -- Solving -------------------------------------------------------------

    /// Runs the solver to completion.
    ///
    /// Returns `Ok(())` when every variable has been decided. Returns
    /// `Err(remaining)` (canonical [`ClassId`]s in ascending id order) when
    /// undecided variables remain with no runnable variable or edge, which by
    /// rule S8 / Argument A.6 indicates a cycle in `gather`, `settle`, or
    /// `part`, that deciding the lower classes of a component (S9) and
    /// scheduling the parts of what the model commits (S10) do not open.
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
            if let Some(component) = self.pop_ready_component() {
                self.decide_component(component, context);
                continue;
            }
            if self.decide_below_what_waits(context) {
                continue;
            }
            if self.schedule_committed_parts() {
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

    // -- Edge evaluation (S6) ------------------------------------------------

    /// Evaluates all queued `gather` and `settle` edges.
    /// Returns `true` if any work was performed.
    fn drain_edges(&mut self, context: &M::Context) -> bool {
        let mut progressed = false;

        while let Some(id) = self.worklist.pop_gather() {
            self.eval_gather(id, context);
            progressed = true;
        }

        while let Some(id) = self.worklist.pop_settle() {
            self.eval_settle(id, context);
            progressed = true;
        }

        progressed
    }

    /// Evaluates a `gather` edge, every source of it decided: the model is
    /// given what each is, at once, and draws. Its targets wait for it no
    /// more.
    fn eval_gather(&mut self, id: GatherId, context: &M::Context) {
        let edge = self.edges.gather_mut(id);
        let Some(mapping) = edge.take_mapping() else {
            return;
        };
        debug_assert_eq!(
            edge.waiting(),
            0,
            "a gather is evaluated with a source undecided"
        );
        let (from, onto) = (edge.from().to_vec(), edge.onto().to_vec());
        let quotients: Vec<(ClassId, M::Quotient)> = from
            .iter()
            .map(|source| {
                let class = self.graph.find(*source);
                let quotient = self
                    .classes
                    .of(class)
                    .quotient()
                    .expect("every source of a ready gather is decided")
                    .clone();
                (class, quotient)
            })
            .collect();
        let read: Vec<(ClassId, &M::Quotient)> = quotients
            .iter()
            .map(|(class, quotient)| (*class, quotient))
            .collect();

        M::gather(&mapping, &read, &onto, self, context);

        // Each target waited for this edge, so it is undecided.
        for target in onto {
            let target_class = self.graph.find(target);
            debug_assert!(self.classes.of(target_class).is_undecided());
            self.classes
                .of_mut(target_class)
                .dec_pending_incoming_gather();
            self.sync_blocked(target_class);
        }
    }

    /// Asks a `settle` edge, a variable it waits on being decided. Where it
    /// is ready, the `gather` it is settled at is drawn onto the variable it
    /// is onto, which waits for that, and for the settle no more. Where it is pending, it is asked
    /// again once any of what is not decided of the variable and its parts
    /// is.
    fn eval_settle(&mut self, id: SettleId, context: &M::Context) {
        let edge = self.edges.settle_mut(id);
        let Some(demand) = edge.take_demand() else {
            return;
        };
        let (from, onto) = (edge.from().to_vec(), edge.onto());
        // What it waited on that is decided now is waited on no more.
        let waited = edge.take_waits_on();
        let mut waits_on: Vec<ClassId> = Vec::new();
        for class in waited {
            let class = self.graph.find(class);
            if self.classes.of(class).is_undecided() {
                waits_on.push(class);
            }
        }
        // It is first asked once every source is decided, as a gather is.
        let unread = from
            .iter()
            .any(|source| self.classes.of(self.graph.find(*source)).is_undecided());
        if unread {
            let edge = self.edges.settle_mut(id);
            edge.put_demand(demand);
            edge.set_waits_on(waits_on);
            return;
        }
        let settled = {
            let decided = Decided::new(&mut self.graph, &self.classes);
            M::settle(&demand, &from, &decided, context)
        };
        let (within, undecided) = self.read_of(&from);
        match settled {
            Settled::Pending => {
                assert!(
                    !undecided.is_empty(),
                    "the settle of {from:?} is pending, and all of it is decided"
                );
                for class in undecided {
                    if !waits_on.contains(&class) {
                        waits_on.push(class);
                        self.classes.of_mut(class).add_outgoing_settle(id);
                    }
                }
                let edge = self.edges.settle_mut(id);
                edge.put_demand(demand);
                edge.set_waits_on(waits_on);
            }
            Settled::Ready { mapping, from } => {
                for read in &from {
                    let class = self.graph.find(*read);
                    assert!(
                        within.contains(&class),
                        "the settle of {from:?} is ready at {read:?}, which is neither it nor a part of it, of any of them"
                    );
                    assert!(
                        self.classes.of(class).is_decided(),
                        "the settle of {from:?} is ready at {read:?}, which is not decided"
                    );
                }
                for class in waits_on {
                    self.classes.of_mut(class).remove_outgoing_settle(id);
                }
                // The target waited for this edge, so it is undecided; it
                // waits for the gather before it waits no more for this.
                debug_assert!(self.classes.of(self.graph.find(onto)).is_undecided());
                self.gather(mapping, from, [onto]);
                let onto_class = self.graph.find(onto);
                self.classes
                    .of_mut(onto_class)
                    .dec_pending_incoming_settle();
                self.sync_blocked(onto_class);
            }
        }
    }

    /// What a `settle` may read: the class of each of `roots`, what it is
    /// from, and of every part reached through what is decided; and those of
    /// them that are not decided.
    fn read_of(&mut self, roots: &[ClassId]) -> (HashSet<ClassId>, Vec<ClassId>) {
        let mut within: HashSet<ClassId> = HashSet::new();
        let mut undecided: Vec<ClassId> = Vec::new();
        let mut next = roots.to_vec();
        while let Some(id) = next.pop() {
            let class = self.graph.find(id);
            if !within.insert(class) {
                continue;
            }
            match self.classes.of(class).quotient() {
                Some(quotient) => next.extend(M::parts(quotient)),
                None => undecided.push(class),
            }
        }
        (within, undecided)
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
        }
        true
    }

    // -- S3: deciding a component -----------------------------------------

    fn pop_ready_component(&mut self) -> Option<ClassId> {
        while let Some(component) = self.worklist.pop_component() {
            if !self.components.take_queued(component) {
                continue;
            }
            if self.components.is_ready(component) {
                return Some(self.components.find(component));
            }
        }
        None
    }

    /// The undecided classes of `component`.
    fn undecided_members(&mut self, component: ClassId) -> Vec<ClassId> {
        let mut seen = HashSet::new();
        let mut members = Vec::new();
        for id in self.components.members(component) {
            let class = self.graph.find(id);
            if self.classes.of(class).is_undecided() && seen.insert(class) {
                members.push(class);
            }
        }
        members
    }

    /// Decides `component`: by layers, each class once every undecided class
    /// of it below is observed. The model is given it once every layer is
    /// observed, and decides every class of it: before, what is observed is
    /// not all that is above some of it. Returns whether a partition was
    /// decided.
    ///
    /// Its bound cycles are one class each already (S1), so its undecided
    /// classes and the bounds between them are acyclic, and the layers are
    /// those of a topological order of them: a class's count of undecided
    /// classes below, which every class keeps, is taken down as each of
    /// those is observed.
    ///
    /// Where a class of it waits (S9), the step is cut: a class that waits,
    /// or that has a part of the component, is not observed, nor is any
    /// class above one. The model is given each layer as it is observed, and
    /// no layer is the last, so it decides what is observed only where that
    /// is said whatever is above it, and skips otherwise. Once it decides,
    /// the component is split by what is left undecided.
    fn decide_component(&mut self, component: ClassId, context: &M::Context) -> bool {
        let members = self.undecided_members(component);
        let held = self.held(component, &members, context);
        let is_cut = !held.is_empty();
        let mut unobserved_below: HashMap<ClassId, usize> = members
            .iter()
            .map(|&class| (class, self.classes.of(class).undecided_below()))
            .collect();
        let mut layer: Vec<ClassId> = members
            .iter()
            .copied()
            .filter(|class| unobserved_below[class] == 0 && !held.contains(class))
            .collect();
        let mut left = members.len();
        let mut pending: Vec<ClassId> = Vec::new();
        // Where each class of `pending` is in it, kept as it grows, so that
        // what is observed is found at once.
        let mut position: HashMap<ClassId, usize> = HashMap::new();
        let mut is_any_decided = false;
        while !layer.is_empty() {
            left -= layer.len();
            let mut next = Vec::new();
            for &class in &layer {
                let uppers: Vec<ClassId> = self.graph.above(class).iter().copied().collect();
                for upper in uppers {
                    let upper = self.graph.find(upper);
                    let Some(count) = unobserved_below.get_mut(&upper) else {
                        continue;
                    };
                    *count -= 1;
                    if *count == 0 && !held.contains(&upper) {
                        next.push(upper);
                    }
                }
            }
            for class in layer.drain(..) {
                position.insert(class, pending.len());
                pending.push(class);
            }
            layer = next;
            // A step of a whole component is asked at its last layer alone:
            // what is observed holds all that is above each of it there and
            // nowhere before, the component being connected and each class
            // observed after every one below it.
            if !is_cut && !layer.is_empty() {
                continue;
            }
            let is_last = !is_cut && layer.is_empty();
            assert!(
                !is_last || left == 0,
                "a component has a bound cycle that is not one class"
            );
            for &class in &pending {
                self.fold_class(class, context);
            }
            let (decided, drawn) = {
                let prefix = Prefix::new(
                    &mut self.graph,
                    &self.classes,
                    &pending,
                    &position,
                    is_last,
                    is_cut,
                );
                let mut drawn = Drawn::new(&prefix);
                let decided = Self::decided_of(M::decide(&prefix, &mut drawn, context));
                (decided, drawn.into_drawn())
            };
            let Some((decided, is_committed)) = decided else {
                assert!(!is_last, "a component is skipped at its last layer");
                assert!(
                    drawn.is_empty(),
                    "a step that is skipped draws: nothing is decided in it"
                );
                continue;
            };
            self.draw_of_step(component, drawn);
            self.commit_partition(component, &pending, decided, is_committed, context);
            if is_cut {
                // What is left is of other components than it was.
                self.split(component);
                return true;
            }
            is_any_decided = true;
            pending.clear();
            position.clear();
        }
        is_any_decided
    }

    /// The classes of `component` that a step of deciding it does not
    /// observe: one that waits, and one that has a part of the component,
    /// which what decides it would draw onto. None where the component is
    /// ready.
    fn held(
        &mut self,
        component: ClassId,
        members: &[ClassId],
        context: &M::Context,
    ) -> HashSet<ClassId> {
        let mut held: HashSet<ClassId> = HashSet::new();
        if self.components.is_ready(component) {
            return held;
        }
        for &class in members {
            self.fold_class(class, context);
            let state = self.classes.of(class);
            let below = state.joined().below.iter();
            let parts: Vec<ClassId> = below.flat_map(|below| M::parts(below)).collect();
            let mut is_held = state.is_blocked();
            for part in parts {
                let part = self.graph.find(part);
                is_held |=
                    self.classes.of(part).is_undecided() && self.components.find(part) == component;
            }
            if is_held {
                held.insert(class);
            }
        }
        held
    }

    /// S9, where no component is ready: decides the lowest classes of a
    /// component some class of which waits, which wait for nothing
    /// themselves, and splits the component by what is left undecided.
    /// Returns whether any class was decided.
    fn decide_below_what_waits(&mut self, context: &M::Context) -> bool {
        let ids: Vec<ClassId> = self.graph.ids().collect();
        let mut tried: HashSet<ClassId> = HashSet::new();
        for id in ids {
            if !self.classes.is_class(id) || self.classes.of(id).is_decided() {
                continue;
            }
            let component = self.components.find(id);
            if tried.insert(component) && self.decide_component(component, context) {
                return true;
            }
        }
        false
    }

    /// S10, where nothing else can be decided: the parts of what committed
    /// partitions are decided as are scheduled. Each waits for no component
    /// as a part from now on. Returns whether any was scheduled.
    ///
    /// They are scheduled here and not where the partition is committed:
    /// whatever can be decided without them is decided first, and has drawn
    /// what it draws onto them. A use of a function draws so the edges that
    /// take its places, and a join draws so what is above a part.
    fn schedule_committed_parts(&mut self) -> bool {
        let mut is_any = false;
        for part in std::mem::take(&mut self.committed_parts) {
            let part = self.graph.find(part);
            let state = self.classes.of(part);
            if state.is_undecided() && !state.is_scheduled() {
                self.classes.of_mut(part).schedule();
                self.sync_blocked(part);
                is_any = true;
            }
        }
        is_any
    }

    /// Splits `component`, some classes of which were decided, by its
    /// classes that are not: those `bound`-connected by way of undecided
    /// classes are a component. What waited on `component` waits on each of
    /// them that has it as a part of what is below a class of it.
    fn split(&mut self, component: ClassId) {
        let raw = self.components.members(component);
        let mut left: Vec<ClassId> = Vec::new();
        let mut ids_of: HashMap<ClassId, Vec<ClassId>> = HashMap::new();
        let mut decided: Vec<ClassId> = Vec::new();
        for id in raw {
            let class = self.graph.find(id);
            if self.classes.of(class).is_decided() {
                decided.push(id);
                continue;
            }
            let ids = ids_of.entry(class).or_default();
            if ids.is_empty() {
                left.push(class);
            }
            ids.push(id);
        }
        if left.is_empty() {
            return;
        }
        for &class in &left {
            self.classes.of_mut(class).set_counted_blocked(false);
        }
        // The groups: each class with those it is bound to that are not
        // decided, and those they are.
        let mut grouped: HashSet<ClassId> = HashSet::new();
        let mut groups: Vec<(usize, Vec<ClassId>)> = Vec::new();
        for &start in &left {
            if !grouped.insert(start) {
                continue;
            }
            let (mut count, mut ids, mut stack) = (0, Vec::new(), vec![start]);
            while let Some(class) = stack.pop() {
                count += 1;
                ids.extend(ids_of[&class].iter().copied());
                let bounds: Vec<ClassId> = (self.graph.above(class).iter())
                    .chain(self.graph.below(class))
                    .copied()
                    .collect();
                for other in bounds {
                    let other = self.graph.find(other);
                    if self.classes.of(other).is_undecided() && grouped.insert(other) {
                        stack.push(other);
                    }
                }
            }
            groups.push((count, ids));
        }
        let released: Vec<ClassId> = self
            .components
            .split(component, groups, decided)
            .into_iter()
            .collect();
        for &part in &released {
            self.forget_part_wait(part);
        }
        for &class in &left {
            let state = self.classes.of(class);
            let below = state.joined().below.iter().chain(state.pending_below());
            let parts: Vec<ClassId> = below.flat_map(|below| M::parts(below)).collect();
            for part in parts {
                self.register_part(class, part);
            }
        }
        for class in left.into_iter().chain(released) {
            let class = self.graph.find(class);
            if self.classes.of(class).is_undecided() {
                self.sync_blocked(class);
            }
        }
    }

    /// Draws what a step of deciding `component` drew, in the order drawn. A
    /// variable it made is a variable now. Nothing of it is onto a class of
    /// the component.
    fn draw_of_step(&mut self, component: ClassId, drawn: Vec<DrawnOne<M>>) {
        self.deciding = Some(component);
        for one in drawn {
            match one {
                DrawnOne::Variable(id) => {
                    self.classes.add(id);
                    self.components.add(id);
                    self.undecided_total += 1;
                    self.enqueue_component_if_ready(id);
                }
                DrawnOne::Below(variable, quotient) => self.below(variable, quotient),
                DrawnOne::Above(variable, domain) => self.above(variable, domain),
                DrawnOne::Bound(lower, upper) => self.bound(lower, upper),
                DrawnOne::Gather(mapping, from, onto) => self.gather(mapping, from, onto),
                DrawnOne::Settle(demand, from, onto) => self.settle(demand, from, onto),
            }
        }
        self.deciding = None;
    }

    /// What a step decides, by class, and whether it commits the partition:
    /// nothing where it skips.
    fn decided_of(step: Step<'_, M>) -> Option<Partition<M>> {
        let (decided, is_committed) = match step {
            Step::Skip => return None,
            Step::Decide(decided) => (decided, false),
            Step::Commit(decided) => (decided, true),
        };
        let decided = decided.into_iter();
        let decided = decided.map(|(variable, quotient)| (variable.class(), quotient));
        Some((decided.collect(), is_committed))
    }

    /// Commits a partition of `component`: each class of `pending`, lower ones
    /// first, as it is decided. Where the model commits the partition
    /// (S10), the parts of what its classes are decided as are kept, to be
    /// scheduled once nothing else can be decided.
    fn commit_partition(
        &mut self,
        component: ClassId,
        pending: &[ClassId],
        decided: Vec<(ClassId, M::Quotient)>,
        is_committed: bool,
        context: &M::Context,
    ) {
        if is_committed {
            let parts = decided.iter().flat_map(|(_, quotient)| M::parts(quotient));
            self.committed_parts.extend(parts);
        }
        let mut by_class: HashMap<ClassId, M::Quotient> = HashMap::new();
        for (class, quotient) in decided {
            assert!(
                pending.contains(&class),
                "{class:?} is decided, and is not observed and undecided"
            );
            assert!(
                by_class.insert(class, quotient).is_none(),
                "{class:?} is decided twice"
            );
        }
        assert_eq!(
            by_class.len(),
            pending.len(),
            "a class observed and undecided is not decided"
        );
        self.deciding = Some(component);
        for &class in pending {
            let quotient = by_class.remove(&class).expect("every class is decided");
            self.fold_class(class, context);
            self.commit_quotient(class, quotient);
        }
        self.deciding = None;
    }

    /// Folds all buffered `below` quotients (via `join`) and `above` domains
    /// (via `meet`) into `class`'s [`Joined`](crate::model::Joined).
    fn fold_class(&mut self, class: ClassId, context: &M::Context) {
        while self.classes.of(class).has_pending_constraints() {
            let pending_below = self.classes.of_mut(class).take_pending_below();
            let pending_above = self.classes.of_mut(class).take_pending_above();
            let mut joined = self.classes.of_mut(class).take_joined();

            for quotient in pending_below {
                joined.below = Some(match joined.below {
                    None => quotient,
                    Some(acc) => {
                        let combined = acc.join(&quotient, context);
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
                    Some(acc) => acc.meet(&domain, context),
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
        let Some((Merged { into, .. }, counted)) = merged else {
            return self.graph.find(a);
        };

        debug_assert!(self.undecided_total > 0);
        self.undecided_total -= 1;

        let released = self.components.dec_undecided(into);
        debug_assert!(
            released.is_empty(),
            "merging two undecided classes leaves at least one undecided class in the component"
        );

        self.components.uncount_blocked(into, counted);
        self.sync_blocked(into);
        into
    }

    /// Commits `quotient` as the permanent quotient of `class`, updates its
    /// `bound`-component (S2), registers its parts (S7), propagates upward
    /// along `bound` (§5.7), and tells its `gather` and `settle` edges (S6).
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
        let (outgoing_gather, outgoing_settle) =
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
            self.classes.of_mut(upper).dec_undecided_below();
        }

        // S6: each gather edge this class is a source of is told, once for
        // each time it is one; one with no source left is evaluated. And the
        // settle edges are asked.
        for id in outgoing_gather {
            if self.edges.gather_mut(id).one_decided() {
                self.worklist.push_gather(id);
            }
        }
        for id in outgoing_settle {
            self.worklist.push_settle(id);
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
            // A part that waits for the component being decided from now on
            // would be a class of it that waits for itself: it would have
            // waited before the component was ready.
            debug_assert!(
                self.deciding.is_none_or(|deciding| {
                    self.components.find(part_class) != self.components.find(deciding)
                }),
                "a class of the component being decided is a part of it"
            );
            self.classes
                .of_mut(part_class)
                .inc_pending_part_components();
            self.sync_blocked(part_class);
        }
    }

    fn release_part_wait(&mut self, part: ClassId) {
        if self.forget_part_wait(part) {
            self.sync_blocked(part);
        }
    }

    /// Counts one wait of `part` on a component less; `false` where it is
    /// decided, and counts none. A part that is decided while a component it
    /// was registered on is not finished is one that was scheduled (S10).
    fn forget_part_wait(&mut self, part: ClassId) -> bool {
        let part_class = self.graph.find(part);
        let state = self.classes.of(part_class);
        if state.is_decided() {
            debug_assert!(
                state.is_scheduled(),
                "a part waiting on an unfinished component is decided, and was not scheduled"
            );
            return false;
        }
        self.classes
            .of_mut(part_class)
            .dec_pending_part_components();
        true
    }

    /// Counts `class` among its component's blocked classes where it waits for
    /// something from outside the component, and queues the component where
    /// none of its classes does.
    fn sync_blocked(&mut self, class: ClassId) {
        let class = self.graph.find(class);
        let state = self.classes.of(class);
        let blocked = state.is_blocked();
        if blocked != state.is_counted_blocked() {
            self.classes.of_mut(class).set_counted_blocked(blocked);
            self.components.count_blocked(class, blocked);
        }
        self.enqueue_component_if_ready(class);
    }

    fn enqueue_component_if_ready(&mut self, class: ClassId) {
        if self.components.is_ready(class) && self.components.mark_queued(class) {
            let component = self.components.find(class);
            self.worklist.push_component(component);
        }
    }

    /// Stops a drawing onto a class of the component being decided.
    fn guard(&mut self, id: ClassId, what: &str) {
        let Some(deciding) = self.deciding else {
            return;
        };
        if self.components.find(id) == self.components.find(deciding) {
            panic!("{what} is drawn onto {id:?}, a class of the component being decided");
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
        if self.worklist.has_ready_settles()
            || self.worklist.has_ready_gathers()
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

        // Recount the `gather` edges not evaluated: each counts its sources
        // that are not decided, which hold it once for each time they are
        // one, and its targets wait for it.
        let mut expected_incoming_gather: HashMap<ClassId, usize> = HashMap::new();
        let mut expected_outgoing_gather: HashMap<ClassId, usize> = HashMap::new();
        for (_, edge) in self.edges.gathers() {
            if !edge.is_pending() {
                continue;
            }
            let mut waiting = 0;
            for source in edge.from() {
                let source = self.graph.find(*source);
                if self.classes.of(source).is_undecided() {
                    waiting += 1;
                    *expected_outgoing_gather.entry(source).or_default() += 1;
                }
            }
            // One with no source undecided would have been evaluated.
            if waiting == 0 || edge.waiting() != waiting {
                return false;
            }
            for target in edge.onto() {
                let target = self.graph.find(*target);
                if self.classes.of(target).is_undecided() {
                    *expected_incoming_gather.entry(target).or_default() += 1;
                }
            }
        }

        // Recount the `settle` edges not ready: each waits on an undecided
        // class, and its target waits for it.
        let mut expected_incoming_settle: HashMap<ClassId, usize> = HashMap::new();
        let mut expected_outgoing_settle: HashMap<ClassId, usize> = HashMap::new();
        for (_, edge) in self.edges.settles() {
            if !edge.is_pending() {
                continue;
            }
            let onto = self.graph.find(edge.onto());
            for waits_on in edge.waits_on() {
                let waits_on = self.graph.find(*waits_on);
                if self.classes.of(waits_on).is_decided() {
                    return false;
                }
                *expected_outgoing_settle.entry(waits_on).or_default() += 1;
            }
            if self.classes.of(onto).is_undecided() {
                *expected_incoming_settle.entry(onto).or_default() += 1;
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
            // A component with an undecided class waits for something from
            // outside it: otherwise it would have been decided.
            if expected > 0 && self.components.blocked(id) == 0 {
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
                if !state.outgoing_gather().is_empty() || !state.outgoing_settle().is_empty() {
                    return false;
                }
                continue;
            }
            if state.is_dirty_for_cycles() || state.is_counted_blocked() != state.is_blocked() {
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
            let incoming_gather = expected_incoming_gather.get(&class).copied().unwrap_or(0);
            if state.pending_incoming_gather() != incoming_gather {
                return false;
            }
            let outgoing_gather = expected_outgoing_gather.get(&class).copied().unwrap_or(0);
            if state.outgoing_gather().len() != outgoing_gather {
                return false;
            }
            let incoming_settle = expected_incoming_settle.get(&class).copied().unwrap_or(0);
            if state.pending_incoming_settle() != incoming_settle {
                return false;
            }
            let outgoing_settle = expected_outgoing_settle.get(&class).copied().unwrap_or(0);
            if state.outgoing_settle().len() != outgoing_settle {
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

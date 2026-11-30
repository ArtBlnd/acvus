//! Constraint-graph solver driven by a [`TypeModel`].
//!
//! # State layout (primary state vs. derived indices)
//!
//! | Owner | Primary state | Derived indices (avoid scanning) |
//! |---|---|---|
//! | [`Graph`] | equivalence classes, lower/upper bounds, node parts | — |
//! | [`ClassTable`] / [`ClassState`](class::ClassState) | member ring & current quotient, `DecideState`, `GeneralizeState`, `signatures`, `dirty_for_cycles` | `unsigned_below` (count of unsigned lower bounds), `pending_instances`, `ready_instances`, `readers` |
//! | [`Instances`] / [`Instance`](instance::Instance) | permanent [`InstanceId`], [`InstancePhase`], payload (`so_far`, `holes`), watched `reads` | — |
//! | [`Worklist`] | FIFO queues (`to_decide`, `to_ask`) and fixpoint/cycle buffers | lazily deduplicated against `ClassState` and `Instance` on pop |
//!
//! All fields of [`ClassState`](class::ClassState) and
//! [`Instance`](instance::Instance) are private to their modules so coupled
//! transitions stay localized. Both asking paths funnel through a single O(1)
//! gate that re-verifies ordering preconditions before calling [`TypeModel`]:
//! - [`Solver::try_ask_instance`] checks `all_below_signed()`.
//! - [`ClassState::take_generalize`](class::ClassState::take_generalize)
//!   checks `can_generalize()`.
//!
//! # Generalization rule
//!
//! Each class has at most one pending generalization (`GeneralizeState`).
//! Merging two classes that both await generalization collapses them into a
//! single pending generalization (so `generalize` runs once on the merged
//! class). Merging an already-signed class with an unsigned class awaiting
//! generalization retains the pending generalization until the merged class
//! satisfies `can_generalize()`.
//!
//! # Complexity
//!
//! - Merging two classes moves the bounds of the lower-degree class (in
//!   [`Graph::union`]), joins member rings in O(1), small-to-large merges
//!   `pending_instances`, `ready_instances`, and `signatures`, updates
//!   `unsigned_below` on affected upper classes, and wakes readers of both
//!   classes.
//! - Each `ClassId` is passed to [`TypeModel::decide`] at most once; committing
//!   a quotient collapses its member ring to that single id.
//! - Whether every lower bound of a class has a signature is an O(1) counter
//!   (`unsigned_below == 0`).
//! - Restarting or waking instances on lower-bound changes visits only
//!   `ready_instances` (and `pending_instances` when `unsigned_below == 0`),
//!   reusing existing `InstanceId`s with no tombstone buildup.
//! - Forgetting an instance's reads touches only the classes it read during its
//!   previous `instantiate` call.
//! - Cycle merging searches downward only through unsigned classes reachable
//!   from `cycle_roots` (classes whose lower bounds changed since the last
//!   check).
//!
//! # Termination
//!
//! An instance is re-asked only after a monotonic change (two classes merged,
//! a quotient committed, a signature committed, or holes added for it), or
//! once per fixpoint stage (`Fixpoint`, then `AtLastFixpoint`). Two classes
//! merge fewer times than there are ids; a class is decided at most once per
//! added id, merge, or where clause; and a class generalizes at most once per
//! `flow` on an unsigned class. Solving therefore terminates whenever every
//! instance requests finitely many holes and emits finitely many where clauses
//! across all calls (see [`TypeModel`]).

mod ask;
mod class;
mod fixpoint;
mod instance;
mod members;
mod per_class;
mod worklist;

use std::collections::HashSet;

use class::{ClassTable, DecideSchedule, DecideState, GeneralizeState, MergeOutcome};
use instance::{Fixpoint, InstanceId, InstancePhase, Instances};
use worklist::{WorkItem, Worklist};

use crate::graph::{ClassId, Graph, Merged};
use crate::model::{Decided, Node, Stage, TypeModel};

/// A constraint graph over [`ClassId`]s and the solver state for a [`TypeModel`].
///
/// Build a graph with [`Solver::domain`], [`Solver::value`], [`Solver::same`],
/// [`Solver::flow`], and [`Solver::instance`], then run [`Solver::solve`].
/// A solved graph can be extended and solved again.
pub struct Solver<M>
where
    M: TypeModel,
{
    graph: Graph,
    /// Immutable creation node for each allocated `ClassId`.
    nodes: Vec<Node<M>>,
    classes: ClassTable<M::Signature>,
    instances: Instances<M::Instance>,
    worklist: Worklist,
}

impl<M> Default for Solver<M>
where
    M: TypeModel,
{
    fn default() -> Self {
        Self {
            graph: Graph::default(),
            nodes: Vec::new(),
            classes: ClassTable::default(),
            instances: Instances::default(),
            worklist: Worklist::default(),
        }
    }
}

impl<M> Solver<M>
where
    M: TypeModel,
{
    // -- Building a graph ----------------------------------------------------

    /// Adds a valueless node with `domain` as its own equivalence class.
    pub fn domain(&mut self, domain: M::Domain) -> ClassId {
        self.add(Node::Domain(domain))
    }

    /// Adds a constructor node with `value` and `parts` as its own class.
    pub fn value(&mut self, value: M::Quotient, parts: Vec<ClassId>) -> ClassId {
        let id = self.add(Node::Value(value));
        self.graph.set_parts(id, parts);
        id
    }

    /// Merges the equivalence classes of `a` and `b`.
    pub fn same(&mut self, a: ClassId, b: ClassId) {
        self.union(a, b);
    }

    /// Attaches `instance` to the class of `id`.
    ///
    /// [`TypeModel::instantiate`] is invoked once every class below this class
    /// has a signature, and re-invoked with its returned state whenever its
    /// lower bounds or watched classes change.
    pub fn instance(&mut self, id: ClassId, instance: M::Instance) {
        let class = self.graph.find(id);
        let inst = self.instances.add(class, instance);
        let state = self.classes.of_mut(class);
        state.add_pending_instance(inst);
        if state.all_below_signed() {
            self.worklist.push_ask(WorkItem::Instance(inst));
        } else {
            self.instances.get_mut(inst).set_blocked();
        }
    }

    /// Records a directed lower-bound edge from `lower` to `upper`.
    pub fn flow(&mut self, lower: ClassId, upper: ClassId) {
        let (lower, upper) = (self.graph.find(lower), self.graph.find(upper));
        if !self.graph.put_below(lower, upper) {
            return;
        }

        let lower_signed = self.classes.of(lower).has_signature();
        if !lower_signed {
            self.classes.of_mut(upper).add_unsigned_below();
        }

        self.mark_cycle_root(upper);
        if !lower_signed {
            self.request_generalize(lower);
        }
        self.notify_lower_changed(upper);
    }

    // -- Reading a graph -----------------------------------------------------

    /// Returns the canonical representative of `id`'s equivalence class.
    pub fn find(&mut self, id: ClassId) -> ClassId {
        self.graph.find(id)
    }

    /// Returns the current quotient and parts of `id`'s equivalence class.
    pub fn quotient(&mut self, id: ClassId) -> Option<(&M::Quotient, &[ClassId])> {
        let class = self.graph.find(id);
        let quotient = self.classes.of(class).members().quotient()?;
        Some((
            node_value(&self.nodes, quotient),
            self.graph.parts(quotient),
        ))
    }

    // -- Solving -------------------------------------------------------------

    /// Runs the solver to a global fixpoint.
    ///
    /// A solved graph can be extended and solved again.
    pub fn solve(&mut self, context: &mut M::Context) {
        loop {
            self.infer(context);
            let changed = self.merge_cycles()
                || self.ask_instances_at_fixpoint(context)
                || self.decide_at_fixpoint(context)
                || self.ask_at_last_fixpoint(context);
            if !changed {
                break;
            }
        }
        debug_assert!(self.is_coherent(), "solver state must remain coherent");
    }

    /// Drains `to_decide` before each item on `to_ask` until both are empty.
    fn infer(&mut self, context: &mut M::Context) {
        loop {
            if let Some(class) = self.next_class_to_decide() {
                self.decide(class, None, context);
            } else if let Some(item) = self.worklist.pop_ask() {
                match item {
                    WorkItem::Instance(inst) => self.run_queued_instance(inst, context),
                    WorkItem::Generalize(id) => self.run_queued_generalize(id, context),
                }
            } else {
                break;
            }
        }
    }

    fn next_class_to_decide(&mut self) -> Option<ClassId> {
        while let Some(id) = self.worklist.pop_decide() {
            let class = self.graph.find(id);
            if self.classes.of_mut(class).take_queued_decide() {
                return Some(class);
            }
        }
        None
    }

    fn run_queued_instance(&mut self, inst: InstanceId, context: &mut M::Context) {
        if self.instances.get(inst).phase() != InstancePhase::Queued {
            return;
        }
        if let Some(answer) = self.try_ask_instance(inst, Stage::Infer, context) {
            self.apply_instance(inst, answer, context);
        }
    }

    fn run_queued_generalize(&mut self, id: ClassId, context: &mut M::Context) {
        let class = self.graph.find(id);
        if !self.classes.of_mut(class).take_generalize() {
            return;
        }
        let signature = self.ask_signature(class, context);
        self.commit_signature(class, signature);
    }

    // -- Core graph mutations ------------------------------------------------

    fn add(&mut self, node: Node<M>) -> ClassId {
        let is_value = matches!(node, Node::Value(_));
        let id = self.graph.add();
        self.nodes.push(node);
        self.classes.add(id, is_value);
        self.schedule_decide(id);
        id
    }

    fn union(&mut self, a: ClassId, b: ClassId) -> bool {
        let classes = &mut self.classes;
        let merged = self
            .graph
            .union(a, b, |graph, merged| classes.merge(graph, merged));
        let Some((Merged { into, .. }, outcome)) = merged else {
            return false;
        };

        let MergeOutcome {
            readers_into,
            readers_from,
            signed_for,
            became_unblocked,
            queue_generalize,
        } = outcome;

        self.schedule_decide(into);
        if !self.graph.below(into).is_empty() {
            self.mark_cycle_root(into);
        }
        if queue_generalize {
            self.worklist.push_ask(WorkItem::Generalize(into));
        }

        for inst in readers_into {
            self.wake_instance(inst);
        }
        for inst in readers_from {
            self.wake_instance(inst);
        }
        if became_unblocked {
            let pending: Vec<InstanceId> = self
                .classes
                .of(into)
                .pending_instances()
                .iter()
                .copied()
                .collect();
            for inst in pending {
                if self.instances.get(inst).phase() == InstancePhase::Blocked {
                    self.wake_instance(inst);
                }
            }
        }
        for upper in signed_for {
            self.notify_lower_changed(upper);
        }
        true
    }

    /// Commits a newly decided quotient for `class`, wakes its readers, and
    /// merges the part classes at each position.
    fn commit_quotient(&mut self, class: ClassId, decided: Decided<M::Quotient>) {
        let Decided { quotient, parts } = decided;
        let id = self.graph.add();
        self.nodes.push(Node::Value(quotient));
        self.graph
            .set_parts(id, parts.iter().map(|same| same.first).collect());
        let linked = self.graph.union(class, id, |_, _| ());
        debug_assert!(
            linked.is_some_and(|(merged, ())| merged.into == class),
            "fresh quotient node has degree 0, so class keeps its representative"
        );
        self.classes.commit_quotient(class, id);

        self.wake_readers(class);
        for same in parts {
            for other in same.rest {
                self.union(same.first, other);
            }
        }
    }

    /// Fast-path commitment of a singleton value class without calling `decide`.
    fn commit_singleton(&mut self, class: ClassId) -> bool {
        if !self.classes.of_mut(class).commit_singleton() {
            return false;
        }
        self.wake_readers(class);
        true
    }

    /// Installs `signature` on `class` and notifies every class above `class`.
    fn commit_signature(&mut self, class: ClassId, signature: M::Signature) {
        self.classes.record_signature(&self.graph, class, signature);
        let above: Vec<ClassId> = self.graph.above(class).iter().copied().collect();
        for upper in above {
            self.notify_lower_changed(upper);
        }
    }

    // -- Scheduling helpers --------------------------------------------------

    /// Schedules `class` for `decide` in `Infer` (if it has a value) or
    /// `Fixpoint` (if valueless).
    fn schedule_decide(&mut self, class: ClassId) {
        match self.classes.of_mut(class).schedule_decide() {
            Some(DecideSchedule::Infer) => self.worklist.push_decide(class),
            Some(DecideSchedule::Fixpoint) => self.worklist.push_valueless(Fixpoint::Next, class),
            None => {}
        }
    }

    fn schedule_decide_at_last(&mut self, class: ClassId) {
        if self.classes.of_mut(class).schedule_decide_at_last() {
            self.worklist.push_valueless(Fixpoint::Last, class);
        }
    }

    fn mark_cycle_root(&mut self, class: ClassId) {
        if self.classes.of_mut(class).mark_dirty_for_cycles() {
            self.worklist.push_cycle_root(class);
        }
    }

    /// Requests generalization for `class` if none is currently pending.
    fn request_generalize(&mut self, class: ClassId) {
        if self.classes.of_mut(class).request_generalize() {
            self.worklist.push_ask(WorkItem::Generalize(class));
        }
    }

    /// Promotes `GeneralizeState::Waiting` to `Queued` if preconditions now hold.
    fn sync_generalize(&mut self, class: ClassId) {
        if self.classes.of_mut(class).promote_generalize() {
            self.worklist.push_ask(WorkItem::Generalize(class));
        }
    }

    /// Wakes every instance currently watching `class`.
    fn wake_readers(&mut self, class: ClassId) {
        let readers = self.classes.of_mut(class).take_readers();
        for inst in readers {
            self.wake_instance(inst);
        }
    }

    /// Removes `inst` from every class's `readers` set and clears `inst.reads`.
    fn forget_reads(&mut self, inst: InstanceId) {
        let reads = self.instances.get_mut(inst).take_reads();
        for id in reads {
            let class = self.graph.find(id);
            self.classes.of_mut(class).remove_reader(inst);
        }
    }

    /// Moves a `Blocked`, `Resting`, or `Stalled` instance to `Queued` (if its
    /// class's lower bounds are all signed) or `Blocked` (otherwise).
    /// Idempotent if already `Queued`.
    fn wake_instance(&mut self, inst: InstanceId) {
        if self.instances.get(inst).phase() == InstancePhase::Queued {
            return;
        }
        self.forget_reads(inst);
        let class = self.graph.find(self.instances.get(inst).class());
        if self.classes.of(class).all_below_signed() {
            if self.instances.get_mut(inst).set_queued() {
                self.worklist.push_ask(WorkItem::Instance(inst));
            }
        } else {
            self.instances.get_mut(inst).set_blocked();
        }
    }

    /// Handles a change to `class`'s lower bounds (a new lower bound was added
    /// or a lower bound gained a signature):
    ///
    /// - Restarts every `Ready` instance of `class` (reusing its `InstanceId`).
    /// - If every class below `class` now has a signature, wakes all pending
    ///   instances of `class` and promotes waiting generalization if ready.
    fn notify_lower_changed(&mut self, class: ClassId) {
        let ready = self.classes.of_mut(class).restart_ready_instances();
        let unblocked = self.classes.of(class).all_below_signed();

        for inst in ready {
            if unblocked {
                if self.instances.get_mut(inst).set_queued() {
                    self.worklist.push_ask(WorkItem::Instance(inst));
                }
            } else {
                self.instances.get_mut(inst).set_blocked();
            }
        }

        if unblocked {
            let pending: Vec<InstanceId> = self
                .classes
                .of(class)
                .pending_instances()
                .iter()
                .copied()
                .collect();
            for inst in pending {
                self.wake_instance(inst);
            }
            self.sync_generalize(class);
        }
    }

    // -- Coherence verification (debug builds) -------------------------------

    /// Verifies every internal state-machine invariant at a quiescent point.
    fn is_coherent(&mut self) -> bool {
        let mut names = Vec::new();
        for id in self.graph.ids() {
            let is_rep = self.graph.find(id) == id;
            if self.classes.is_class(id) != is_rep {
                return false;
            }
            if is_rep {
                names.push(id);
            }
        }

        let is_value = |id: ClassId| matches!(self.nodes[id.index()], Node::Value(_));
        if !self
            .classes
            .is_members_and_counts_coherent(&self.graph, &names, is_value)
        {
            return false;
        }

        // Collect canonicalized worklist reachability sets.
        let queued_decide: HashSet<ClassId> = self
            .worklist
            .decide_entries()
            .map(|id| self.graph.find(id))
            .collect();
        let valueless_next: HashSet<ClassId> = self
            .worklist
            .valueless_entries(Fixpoint::Next)
            .map(|id| self.graph.find(id))
            .collect();
        let valueless_last: HashSet<ClassId> = self
            .worklist
            .valueless_entries(Fixpoint::Last)
            .map(|id| self.graph.find(id))
            .collect();
        let mut queued_instances = HashSet::new();
        let mut queued_generalize = HashSet::new();
        for item in self.worklist.ask_entries() {
            match item {
                WorkItem::Instance(inst) => {
                    queued_instances.insert(inst);
                }
                WorkItem::Generalize(id) => {
                    queued_generalize.insert(self.graph.find(id));
                }
            }
        }
        let resting_next: HashSet<InstanceId> =
            self.worklist.resting_entries(Fixpoint::Next).collect();
        let resting_last: HashSet<InstanceId> =
            self.worklist.resting_entries(Fixpoint::Last).collect();
        let cycle_roots: HashSet<ClassId> = self
            .worklist
            .cycle_root_entries()
            .map(|id| self.graph.find(id))
            .collect();

        // Check per-class invariants.
        let mut total_pending_on_classes = 0usize;
        let mut total_ready_on_classes = 0usize;
        for &class in &names {
            let state = self.classes.of(class);
            total_pending_on_classes += state.pending_instances().len();
            total_ready_on_classes += state.ready_instances().len();

            if state.is_dirty_for_cycles() && !cycle_roots.contains(&class) {
                return false;
            }

            // DecideState matches worklists.
            let decide_ok = match state.decide_state() {
                DecideState::Idle => true,
                DecideState::Queued => queued_decide.contains(&class),
                DecideState::AtFixpoint => valueless_next.contains(&class),
                DecideState::AtLastFixpoint => valueless_last.contains(&class),
            };
            if !decide_ok {
                return false;
            }

            // GeneralizeState matches preconditions and worklist.
            let gen_ok = match state.generalize_state() {
                GeneralizeState::Idle => true,
                GeneralizeState::Waiting => !state.can_generalize(),
                GeneralizeState::Queued => {
                    state.can_generalize() && queued_generalize.contains(&class)
                }
            };
            if !gen_ok {
                return false;
            }

            // Every reader of `class` must be watching reads and list `class`.
            for &reader in state.readers() {
                let inst = self.instances.get(reader);
                if !inst.is_watching_reads()
                    || !inst.reads().iter().any(|&id| self.graph.find(id) == class)
                {
                    return false;
                }
            }
        }

        // Check per-instance invariants.
        let mut actual_pending = 0usize;
        let mut actual_ready = 0usize;
        for (id, inst) in self.instances.iter() {
            let class = self.graph.find(inst.class());
            let state = self.classes.of(class);
            match inst.phase() {
                InstancePhase::Ready => {
                    actual_ready += 1;
                    if !inst.reads().is_empty() || !state.ready_instances().contains(&id) {
                        return false;
                    }
                }
                InstancePhase::InFlight => return false,
                phase => {
                    actual_pending += 1;
                    if !state.pending_instances().contains(&id) {
                        return false;
                    }
                    let phase_ok = match phase {
                        InstancePhase::Queued => {
                            inst.reads().is_empty() && queued_instances.contains(&id)
                        }
                        InstancePhase::Blocked => {
                            inst.reads().is_empty() && !state.all_below_signed()
                        }
                        InstancePhase::Resting(Fixpoint::Next) => {
                            resting_next.contains(&id) && state.readers().contains(&id)
                        }
                        InstancePhase::Resting(Fixpoint::Last) => {
                            resting_last.contains(&id) && state.readers().contains(&id)
                        }
                        InstancePhase::Stalled => state.readers().contains(&id),
                        InstancePhase::InFlight | InstancePhase::Ready => unreachable!(),
                    };
                    if !phase_ok {
                        return false;
                    }
                    if inst.is_watching_reads() {
                        let watches_own_class = inst
                            .reads()
                            .iter()
                            .any(|&read_id| self.graph.find(read_id) == class);
                        if !watches_own_class {
                            return false;
                        }
                        for &read_id in inst.reads() {
                            let target = self.graph.find(read_id);
                            if !self.classes.of(target).readers().contains(&id) {
                                return false;
                            }
                        }
                    }
                }
            }
        }

        actual_pending == total_pending_on_classes && actual_ready == total_ready_on_classes
    }
}

/// Extracts the [`TypeModel::Quotient`] stored in a `Node::Value`.
fn node_value<M>(nodes: &[Node<M>], id: ClassId) -> &M::Quotient
where
    M: TypeModel,
{
    match &nodes[id.index()] {
        Node::Value(value) => value,
        Node::Domain(_) => unreachable!("a quotient node must be a value"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Held, Instantiated, Read, Stage};

    /// Minimal model tracking generalization and instantiation counts.
    struct Counter;

    #[derive(Default)]
    struct Counts {
        generalized: Vec<ClassId>,
        instantiated: Vec<(ClassId, Stage, usize)>,
        /// Classes whose instance stays pending until `Stage::Fixpoint`.
        late: HashSet<ClassId>,
        /// Classes whose instance never completes (reaches `Stalled`).
        never: HashSet<ClassId>,
    }

    impl TypeModel for Counter {
        type Domain = ();
        type Quotient = u32;
        type Signature = u32;
        type Instance = u32;
        type WhereClause = ();
        type Context = Counts;

        fn decide<'g, N>(nodes: N, _: Option<()>, _: Stage, _: &mut Counts) -> Option<Decided<u32>>
        where
            N: Iterator<Item = Held<'g, Counter>>,
        {
            let quotient = nodes
                .filter_map(|held| match held.node {
                    Node::Value(v) => Some(*v),
                    Node::Domain(()) => None,
                })
                .reduce(|a, b| a + b)?;
            Some(Decided {
                quotient,
                parts: Vec::new(),
            })
        }

        fn instantiate<'g, S, R>(
            so_far: u32,
            signatures: S,
            _: &[ClassId],
            read: &mut R,
            stage: Stage,
            counts: &mut Counts,
        ) -> Instantiated<Counter>
        where
            S: Iterator<Item = (ClassId, &'g u32)>,
            R: Read<'g, Counter>,
        {
            let me = read.class();
            let sig_count = signatures.count();
            counts.instantiated.push((me, stage, sig_count));
            let is_never = counts.never.iter().any(|&id| read.find(id) == me);
            let is_late = counts.late.iter().any(|&id| read.find(id) == me);
            if is_never || (is_late && stage == Stage::Infer) {
                return Instantiated::Pending {
                    so_far,
                    holes: Vec::new(),
                    where_clauses: Vec::new(),
                };
            }
            Instantiated::Ready {
                so_far,
                where_clauses: Vec::new(),
            }
        }

        fn generalize<'g, I, R>(instances: I, read: &mut R, counts: &mut Counts) -> u32
        where
            I: Iterator<Item = &'g u32>,
            R: Read<'g, Counter>,
        {
            let me = read.class();
            counts.generalized.push(me);
            instances.sum()
        }
    }

    /// Merging two classes that both await generalization generalizes the
    /// merged class once rather than redundantly twice.
    #[test]
    fn merged_classes_awaiting_generalization_generalize_once() {
        let mut solver = Solver::<Counter>::default();
        let mut counts = Counts::default();
        let [a, b, u1, u2] = [(); 4].map(|()| solver.domain(()));
        solver.instance(a, 1);
        solver.instance(b, 2);
        solver.flow(a, u1);
        solver.flow(b, u2);
        solver.same(a, b);

        solver.solve(&mut counts);

        let merged = solver.find(a);
        assert_eq!(counts.generalized, [merged]);
        assert_eq!(solver.classes.of(merged).signatures(), [3]);
    }

    /// Merging a signed class with an unsigned class whose instance is still
    /// pending still generalizes once that pending instance completes.
    #[test]
    fn merging_signed_with_unsigned_still_generalizes_when_ready() {
        let mut solver = Solver::<Counter>::default();
        let mut counts = Counts::default();
        let [signed, unsigned, u1, u2] = [(); 4].map(|()| solver.domain(()));
        solver.flow(signed, u1);
        solver.solve(&mut counts);
        assert_eq!(counts.generalized, [signed]);

        solver.instance(unsigned, 9);
        solver.flow(unsigned, u2);
        counts.late.insert(unsigned);
        solver.same(signed, unsigned);

        solver.solve(&mut counts);

        let merged = solver.find(signed);
        assert_eq!(counts.generalized, [signed, merged]);
        assert_eq!(solver.classes.of(merged).signatures(), [0, 9]);
    }

    /// A `Blocked` instance wakes immediately when `union` eliminates its only
    /// unsigned lower bound.
    #[test]
    fn blocked_instance_unblocks_when_merged_with_its_unsigned_lower_bound() {
        let mut solver = Solver::<Counter>::default();
        let mut counts = Counts::default();
        let [lower, upper] = [(); 2].map(|()| solver.domain(()));
        solver.instance(lower, 1);
        solver.instance(upper, 2);
        counts.late.insert(lower);
        solver.flow(lower, upper);
        solver.same(lower, upper);

        solver.solve(&mut counts);

        let merged = solver.find(upper);
        assert_eq!(solver.classes.of(merged).ready_instances().len(), 2);
        assert!(solver.classes.of(merged).pending_instances().is_empty());
    }

    /// A `Resting` instance whose class receives a new unsigned lower bound
    /// blocks until that lower bound is signed, then resumes.
    #[test]
    fn resting_instance_blocks_on_new_unsigned_lower_and_resumes_when_signed() {
        let mut solver = Solver::<Counter>::default();
        let mut counts = Counts::default();
        let [target, late_lower] = [(); 2].map(|()| solver.domain(()));
        solver.instance(target, 1);
        counts.late.insert(target);
        // Step through infer so `target` rests for Fixpoint.
        solver.infer(&mut counts);
        let target_inst = *solver
            .classes
            .of(target)
            .pending_instances()
            .iter()
            .next()
            .expect("target has one pending instance");
        assert_eq!(
            solver.instances.get(target_inst).phase(),
            InstancePhase::Resting(Fixpoint::Next)
        );

        // Put a new unsigned lower bound below `target`.
        solver.instance(late_lower, 2);
        counts.late.insert(late_lower);
        solver.flow(late_lower, target);

        // Now solve to completion: `late_lower` finishes at Fixpoint, signs,
        // and wakes `target` with 1 signature.
        solver.solve(&mut counts);

        assert!(
            counts
                .instantiated
                .iter()
                .any(|&(c, _, sigs)| c == target && sigs == 1)
        );
        assert!(solver.classes.of(target).pending_instances().is_empty());
        assert_eq!(solver.classes.of(target).ready_instances().len(), 1);
    }

    /// `is_coherent` rejects a `Stalled` instance that stopped watching its own class.
    #[test]
    fn coherence_requires_stalled_instance_to_watch_its_own_class() {
        let mut solver = Solver::<Counter>::default();
        let mut counts = Counts::default();
        let class = solver.domain(());
        solver.instance(class, 1);
        counts.never.insert(class);
        solver.solve(&mut counts);

        let inst = *solver
            .classes
            .of(class)
            .pending_instances()
            .iter()
            .next()
            .expect("one stalled instance");
        assert_eq!(solver.instances.get(inst).phase(), InstancePhase::Stalled);
        assert!(solver.is_coherent());

        // Break the invariant: drop `inst` from its own class's readers.
        solver.classes.of_mut(class).remove_reader(inst);
        assert!(!solver.is_coherent());
    }
}

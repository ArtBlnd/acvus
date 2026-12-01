//! Constraint-graph solver driven by a [`TypeModel`].
//!
//! # State layout (primary state vs. derived indices)
//!
//! | Owner | Primary state | Derived indices (avoid scanning) |
//! |---|---|---|
//! | [`Graph`] | equivalence classes, lower/upper bounds, node parts | — |
//! | [`ClassTable`] / [`ClassState`](class::ClassState) | member ring & current quotient, `DecideState`, `signatures`, `dirty_for_cycles` | `below` (counts of the classes below: without a signature, lower bounds of the value, undecided ones), `pending_instances`, `ready_instances`, `pending_generalizations`, `readers` |
//! | [`Instances`] & [`Generalizations`] ([`Task`](task::Task)) | permanent [`InstanceId`](task::InstanceId) / [`GeneralizeId`](task::GeneralizeId), [`Phase`], payload, watched `reads` | — |
//! | [`Worklist`] | FIFO queues (`to_decide`, `to_ask`) and fixpoint/cycle buffers | lazily deduplicated against `ClassState` and `Task` on pop |
//!
//! All fields of [`ClassState`](class::ClassState) and [`Task`](task::Task)
//! are private to their modules so coupled updates stay localized. Both asking
//! paths funnel through single O(1) gates that re-verify ordering preconditions
//! before calling [`TypeModel`]:
//! - [`Solver::try_ask_instance`] checks `all_below_signed()`.
//! - [`Solver::try_ask_generalize`] checks `can_generalize()`.
//!
//! # What is below a class
//!
//! A class that is below another is a lower bound of that one's value, or
//! what that one is instantiated from: a class a signature is of is the
//! second, and any other the first. [`below`] says which, in one place, and
//! whatever goes through the lower bounds of a value asks it.
//!
//! # Signatures and merging
//!
//! Signatures are attached explicitly via [`Solver::signature`] (symmetric to
//! [`Solver::instance`]). Each pending generalization advances through
//! `Stage::Infer` / `Fixpoint` / `AtLastFixpoint` via [`crate::Generalized`]
//! until it returns [`crate::Generalized::Ready`], at which point the signature
//! is permanent and never re-asked. Merging two classes preserves both their
//! ready signatures and their pending generalizations.
//!
//! # Complexity
//!
//! - Merging two classes moves the bounds of the lower-degree class (in
//!   [`Graph::union`]), joins member rings in O(1), small-to-large merges
//!   `pending_instances`, `ready_instances`, `pending_generalizations`, and
//!   `signatures`, updates the counts of what is below on affected upper
//!   classes, and wakes readers of both classes.
//! - Each `ClassId` is passed to [`TypeModel::decide`] at most once; committing
//!   a quotient collapses its member ring to that single id.
//! - Whether every class below a class has a ready signature, whether the
//!   value of a class has a lower bound, and whether each of those has its
//!   quotient, are O(1) counters ([`below`]).
//! - Restarting or waking instances on lower-bound changes visits only
//!   `ready_instances` (and `pending_instances` / `pending_generalizations`
//!   when preconditions hold), reusing existing ids with no tombstone buildup.
//! - Forgetting a task's reads touches only the classes it read during its
//!   previous callback.
//! - Cycle merging searches downward only through unsigned classes reachable
//!   from `cycle_roots` (classes whose lower bounds changed since the last
//!   check).
//!
//! # Termination
//!
//! A task is re-asked only after a monotonic change (two classes merged, a
//! quotient committed, a signature committed, or an instance completed), or
//! once per fixpoint stage (`Fixpoint`, then `AtLastFixpoint`). Two classes
//! merge fewer times than there are ids; a class is decided at most once per
//! added id, merge, or where clause; and each `Solver::signature` commits at
//! most once. Solving therefore terminates whenever every instance emits
//! finitely many where clauses across all calls (see [`TypeModel`]). Nothing
//! that is asked adds an id or a bound to the graph.

mod ask;
mod below;
mod class;
mod fixpoint;
mod members;
mod per_class;
mod task;
mod worklist;

use std::collections::HashSet;

use class::{ClassTable, DecideSchedule, DecideState, MergeOutcome};
use task::{Fixpoint, Generalizations, GeneralizeId, InstanceId, Instances, Phase, Task, TaskId};
use worklist::Worklist;

use crate::graph::{ClassId, Graph, Merged};
use crate::model::{Decided, Node, Stage, TypeModel};

/// A constraint graph over [`ClassId`]s and the solver state for a [`TypeModel`].
///
/// Build a graph with [`Solver::domain`], [`Solver::value`], [`Solver::same`],
/// [`Solver::flow`], [`Solver::instance`], and [`Solver::signature`], then run
/// [`Solver::solve`]. A solved graph can be extended and solved again.
pub struct Solver<M>
where
    M: TypeModel,
{
    graph: Graph,
    /// Immutable creation node for each allocated `ClassId`.
    nodes: Vec<Node<M>>,
    classes: ClassTable<M::Signature>,
    instances: Instances<M::Instance>,
    generalizations: Generalizations<M::Signature>,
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
            generalizations: Generalizations::default(),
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
    /// has a ready signature, and re-invoked with its returned state whenever
    /// its lower bounds or watched classes change.
    pub fn instance(&mut self, id: ClassId, instance: M::Instance) {
        let class = self.graph.find(id);
        let inst = self.instances.add(class, instance);
        let state = self.classes.of_mut(class);
        state.add_pending_instance(inst);
        if state.all_below_signed() {
            self.worklist.push_ask(TaskId::Instance(inst));
        } else {
            self.instances.get_mut(inst).set_blocked();
        }
    }

    /// Attaches an initial `signature` to the class of `id`.
    ///
    /// [`TypeModel::generalize`] is invoked once every class below this class
    /// has a ready signature and every instance of this class is ready, and
    /// re-invoked with its returned [`Generalized::Pending`](crate::Generalized::Pending)
    /// state whenever a class above this class gets its quotient, whenever a
    /// watched class changes, or at fixpoint stages, until it returns
    /// [`Generalized::Ready`](crate::Generalized::Ready). After that it is
    /// never invoked again, whatever happens above.
    pub fn signature(&mut self, id: ClassId, signature: M::Signature) {
        let class = self.graph.find(id);
        let sig = self.generalizations.add(class, signature);
        self.classes.changing(&self.graph, class, |state| {
            state.add_pending_generalization(sig)
        });
        if self.classes.of(class).can_generalize() {
            self.worklist.push_ask(TaskId::Generalize(sig));
        } else {
            self.generalizations.get_mut(sig).set_blocked();
        }
        // The class is read as what a signature is of from now on: a class
        // above it may thereby have every lower bound of its value decided.
        self.queue_decide_above(class);
    }

    /// Records a directed lower-bound edge from `lower` to `upper`.
    pub fn flow(&mut self, lower: ClassId, upper: ClassId) {
        let (lower, upper) = (self.graph.find(lower), self.graph.find(upper));
        if !self.graph.put_below(lower, upper) {
            return;
        }

        self.classes.count_below(lower, upper);

        self.mark_cycle_root(upper);
        self.notify_lower_changed(upper);
        // A class is asked with all that is below it: also where what is
        // below it was decided before it was put there.
        self.queue_decide_once_below_is_decided(upper);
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
                || self.ask_tasks_at_fixpoint(context)
                || self.decide_at_fixpoint(context)
                || self.generalize_at_last_fixpoint(context)
                || self.instantiate_at_last_fixpoint(context)
                || self.decide_at_last_fixpoint(context);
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
            } else if let Some(task) = self.worklist.pop_ask() {
                match task {
                    TaskId::Instance(inst) => self.run_queued_instance(inst, context),
                    TaskId::Generalize(sig) => self.run_queued_generalize(sig, context),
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
        if self.instances.get(inst).phase() != Phase::Queued {
            return;
        }
        if let Some(answer) = self.try_ask_instance(inst, Stage::Infer, context) {
            self.apply_instance(inst, answer, context);
        }
    }

    fn run_queued_generalize(&mut self, sig: GeneralizeId, context: &mut M::Context) {
        if self.generalizations.get(sig).phase() != Phase::Queued {
            return;
        }
        if let Some(signature) = self.try_ask_generalize(sig, Stage::Infer, context) {
            let class = self.graph.find(self.generalizations.get(sig).class());
            self.commit_signature(class, signature);
        }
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
        } = outcome;

        self.schedule_decide(into);
        if !self.graph.below(into).is_empty() {
            self.mark_cycle_root(into);
        }

        for task in readers_into {
            self.wake_task(task);
        }
        for task in readers_from {
            self.wake_task(task);
        }
        if became_unblocked {
            let pending_instances: Vec<InstanceId> = self
                .classes
                .of(into)
                .pending_instances()
                .iter()
                .copied()
                .collect();
            for inst in pending_instances {
                if self.instances.get(inst).phase() == Phase::Blocked {
                    self.wake_task(TaskId::Instance(inst));
                }
            }
            if self.classes.of(into).can_generalize() {
                let pending_gens: Vec<GeneralizeId> = self
                    .classes
                    .of(into)
                    .pending_generalizations()
                    .iter()
                    .copied()
                    .collect();
                for sig in pending_gens {
                    if self.generalizations.get(sig).phase() == Phase::Blocked {
                        self.wake_task(TaskId::Generalize(sig));
                    }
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
        self.classes.commit_quotient(&self.graph, class, id);

        self.wake_readers(class);
        self.notify_upper_decided(class);
        self.queue_decide_above(class);
        for same in parts {
            for other in same.rest {
                self.union(same.first, other);
            }
        }
    }

    /// Fast-path commitment of a singleton value class without calling `decide`.
    fn commit_singleton(&mut self, class: ClassId) -> bool {
        let is_committed = self
            .classes
            .changing(&self.graph, class, |state| state.commit_singleton());
        if !is_committed {
            return false;
        }
        self.wake_readers(class);
        self.notify_upper_decided(class);
        self.queue_decide_above(class);
        true
    }

    /// Installs a ready `signature` on `class` and notifies every class above `class`.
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

    /// Handles `class` having got its quotient, as the lower bound it is of
    /// every class above it: queues for `decide` in `Infer` each of those
    /// that has no quotient and whose lower bounds have now all got theirs.
    /// One that has its quotient is decided, and is not asked again. One
    /// that still has a lower bound without a quotient waits for that one,
    /// or for the fixpoint.
    fn queue_decide_above(&mut self, class: ClassId) {
        let above: Vec<ClassId> = self.graph.above(class).iter().copied().collect();
        for upper in above {
            self.queue_decide_once_below_is_decided(upper);
        }
    }

    /// Queues `class` for `decide` in `Infer` if it has no quotient, has a
    /// lower bound of its value, and every one of those has its quotient.
    fn queue_decide_once_below_is_decided(&mut self, class: ClassId) {
        if self.classes.of(class).members().quotient().is_some() {
            return;
        }
        let below = self.below(class);
        if !below.has_value() || !below.is_every_value_decided() {
            return;
        }
        if self.classes.of_mut(class).queue_decide() {
            self.worklist.push_decide(class);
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

    fn task_phase(&self, task: TaskId) -> Phase {
        match task {
            TaskId::Instance(inst) => self.instances.get(inst).phase(),
            TaskId::Generalize(sig) => self.generalizations.get(sig).phase(),
        }
    }

    /// Wakes every task currently watching `class`.
    fn wake_readers(&mut self, class: ClassId) {
        let readers = self.classes.of_mut(class).take_readers();
        for task in readers {
            self.wake_task(task);
        }
    }

    /// Removes `task` from every class's `readers` set and clears `task.reads`.
    fn forget_reads(&mut self, task: TaskId) {
        let reads = match task {
            TaskId::Instance(inst) => self.instances.get_mut(inst).take_reads(),
            TaskId::Generalize(sig) => self.generalizations.get_mut(sig).take_reads(),
        };
        for id in reads {
            let class = self.graph.find(id);
            self.classes.of_mut(class).remove_reader(task);
        }
    }

    /// Moves a `Blocked`, `Resting`, or `Stalled` task to `Queued` (if its
    /// precondition holds) or `Blocked` (otherwise). Idempotent if `Queued`.
    fn wake_task(&mut self, task: TaskId) {
        if self.task_phase(task) == Phase::Queued {
            return;
        }
        self.forget_reads(task);
        match task {
            TaskId::Instance(inst) => {
                let class = self.graph.find(self.instances.get(inst).class());
                if self.classes.of(class).all_below_signed() {
                    if self.instances.get_mut(inst).set_queued() {
                        self.worklist.push_ask(task);
                    }
                } else {
                    self.instances.get_mut(inst).set_blocked();
                }
            }
            TaskId::Generalize(sig) => {
                let class = self.graph.find(self.generalizations.get(sig).class());
                if self.classes.of(class).can_generalize() {
                    if self.generalizations.get_mut(sig).set_queued() {
                        self.worklist.push_ask(task);
                    }
                } else {
                    self.generalizations.get_mut(sig).set_blocked();
                }
            }
        }
    }

    /// Wakes every pending generalization of `class` when `can_generalize()` holds.
    fn wake_generalizations_if_ready(&mut self, class: ClassId) {
        if !self.classes.of(class).can_generalize() {
            return;
        }
        let pending: Vec<GeneralizeId> = self
            .classes
            .of(class)
            .pending_generalizations()
            .iter()
            .copied()
            .collect();
        for sig in pending {
            self.wake_task(TaskId::Generalize(sig));
        }
    }

    /// Handles `class` having got its quotient, as the upper bound it is of
    /// every class below it: wakes the pending generalizations of each of
    /// those, the twin of [`Solver::notify_lower_changed`]. A generalization
    /// that is ready is not pending, and is never asked again.
    fn notify_upper_decided(&mut self, class: ClassId) {
        let below: Vec<ClassId> = self.graph.below(class).iter().copied().collect();
        for lower in below {
            self.wake_generalizations_if_ready(lower);
        }
    }

    /// Handles a change to `class`'s lower bounds (a new lower bound was added
    /// or a lower bound gained a signature):
    ///
    /// - Restarts every `Ready` instance of `class` (reusing its `InstanceId`).
    /// - If every class below `class` now has a signature, wakes all pending
    ///   instances of `class` and any pending generalizations if `can_generalize()`.
    fn notify_lower_changed(&mut self, class: ClassId) {
        let ready = self.classes.of_mut(class).restart_ready_instances();
        let unblocked = self.classes.of(class).all_below_signed();

        for inst in ready {
            if unblocked {
                if self.instances.get_mut(inst).set_queued() {
                    self.worklist.push_ask(TaskId::Instance(inst));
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
                self.wake_task(TaskId::Instance(inst));
            }
            self.wake_generalizations_if_ready(class);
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
        let queued_tasks: HashSet<TaskId> = self.worklist.ask_entries().collect();
        let resting_next: HashSet<TaskId> = self.worklist.resting_entries(Fixpoint::Next).collect();
        let resting_last: HashSet<TaskId> = self.worklist.resting_entries(Fixpoint::Last).collect();
        let cycle_roots: HashSet<ClassId> = self
            .worklist
            .cycle_root_entries()
            .map(|id| self.graph.find(id))
            .collect();

        // Check per-class invariants.
        let mut total_pending_instances = 0usize;
        let mut total_ready_instances = 0usize;
        let mut total_pending_gens = 0usize;
        let mut total_signatures = 0usize;
        for &class in &names {
            let state = self.classes.of(class);
            total_pending_instances += state.pending_instances().len();
            total_ready_instances += state.ready_instances().len();
            total_pending_gens += state.pending_generalizations().len();
            total_signatures += state.signatures().len();

            if state.is_dirty_for_cycles() && !cycle_roots.contains(&class) {
                return false;
            }

            let decide_ok = match state.decide_state() {
                DecideState::Idle => true,
                DecideState::Queued => queued_decide.contains(&class),
                DecideState::AtFixpoint => valueless_next.contains(&class),
                DecideState::AtLastFixpoint => valueless_last.contains(&class),
            };
            if !decide_ok {
                return false;
            }

            for &reader in state.readers() {
                let (watching, reads) = match reader {
                    TaskId::Instance(id) => {
                        let task = self.instances.get(id);
                        (task.is_watching_reads(), task.reads())
                    }
                    TaskId::Generalize(id) => {
                        let task = self.generalizations.get(id);
                        (task.is_watching_reads(), task.reads())
                    }
                };
                if !watching || !reads.iter().any(|&id| self.graph.find(id) == class) {
                    return false;
                }
            }
        }

        // Check per-instance invariants.
        let mut actual_pending_instances = 0usize;
        let mut actual_ready_instances = 0usize;
        for (id, inst) in self.instances.iter() {
            let class = self.graph.find(inst.class());
            let state = self.classes.of(class);
            match inst.phase() {
                Phase::Ready => {
                    actual_ready_instances += 1;
                    if !inst.reads().is_empty() || !state.ready_instances().contains(&id) {
                        return false;
                    }
                }
                Phase::InFlight => return false,
                _ => {
                    actual_pending_instances += 1;
                    if !state.pending_instances().contains(&id) {
                        return false;
                    }
                    let gate_holds = state.all_below_signed();
                    if !is_pending_task_coherent(
                        &mut self.graph,
                        &self.classes,
                        TaskId::Instance(id),
                        inst,
                        class,
                        gate_holds,
                        &queued_tasks,
                        &resting_next,
                        &resting_last,
                    ) {
                        return false;
                    }
                }
            }
        }

        // Check per-generalization invariants.
        let mut actual_pending_gens = 0usize;
        let mut actual_ready_gens = 0usize;
        for (id, sig) in self.generalizations.iter() {
            let class = self.graph.find(sig.class());
            let state = self.classes.of(class);
            match sig.phase() {
                Phase::Ready => {
                    actual_ready_gens += 1;
                    if !sig.reads().is_empty() || state.pending_generalizations().contains(&id) {
                        return false;
                    }
                }
                Phase::InFlight => return false,
                _ => {
                    actual_pending_gens += 1;
                    if !state.pending_generalizations().contains(&id) {
                        return false;
                    }
                    let gate_holds = state.can_generalize();
                    if !is_pending_task_coherent(
                        &mut self.graph,
                        &self.classes,
                        TaskId::Generalize(id),
                        sig,
                        class,
                        gate_holds,
                        &queued_tasks,
                        &resting_next,
                        &resting_last,
                    ) {
                        return false;
                    }
                }
            }
        }

        actual_pending_instances == total_pending_instances
            && actual_ready_instances == total_ready_instances
            && actual_pending_gens == total_pending_gens
            && actual_ready_gens == total_signatures
    }
}

/// Shared coherence check for any non-`Ready`, non-`InFlight` task.
#[allow(clippy::too_many_arguments)]
fn is_pending_task_coherent<P, S>(
    graph: &mut Graph,
    classes: &ClassTable<S>,
    task_id: TaskId,
    task: &Task<P>,
    class: ClassId,
    gate_holds: bool,
    queued_tasks: &HashSet<TaskId>,
    resting_next: &HashSet<TaskId>,
    resting_last: &HashSet<TaskId>,
) -> bool {
    let state = classes.of(class);
    let phase_ok = match task.phase() {
        Phase::Queued => task.reads().is_empty() && queued_tasks.contains(&task_id),
        Phase::Blocked => task.reads().is_empty() && !gate_holds,
        Phase::Resting(Fixpoint::Next) => {
            resting_next.contains(&task_id) && state.readers().contains(&task_id)
        }
        Phase::Resting(Fixpoint::Last) => {
            resting_last.contains(&task_id) && state.readers().contains(&task_id)
        }
        Phase::Stalled => state.readers().contains(&task_id),
        Phase::InFlight | Phase::Ready => unreachable!(),
    };
    if !phase_ok {
        return false;
    }
    if task.is_watching_reads() {
        let watches_own_class = task
            .reads()
            .iter()
            .any(|&read_id| graph.find(read_id) == class);
        if !watches_own_class {
            return false;
        }
        for &read_id in task.reads() {
            let target = graph.find(read_id);
            if !classes.of(target).readers().contains(&task_id) {
                return false;
            }
        }
    }
    true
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
    use crate::model::{Generalized, Held, Instantiated, Read, Stage};

    /// Minimal model tracking generalization and instantiation calls.
    struct Counter;

    #[derive(Default)]
    struct Counts {
        generalized: Vec<(ClassId, Stage, u32)>,
        instantiated: Vec<(ClassId, Stage, usize)>,
        /// Classes whose instance stays pending until `Stage::Fixpoint`.
        late_instance: HashSet<ClassId>,
        /// Classes whose generalization stays pending until `Stage::Fixpoint`.
        late_generalize: HashSet<ClassId>,
        /// Classes whose instance never completes (reaches `Stalled`).
        never_instance: HashSet<ClassId>,
        /// Classes whose generalization never completes (reaches `Stalled`).
        never_generalize: HashSet<ClassId>,
    }

    impl TypeModel for Counter {
        type Domain = ();
        type Quotient = u32;
        type Signature = u32;
        type Instance = u32;
        type WhereClause = ();
        type Context = Counts;

        fn decide<'g, N, R>(
            nodes: N,
            _: Option<()>,
            _: &mut R,
            _: Stage,
            _: &mut Counts,
        ) -> Option<Decided<u32>>
        where
            N: Iterator<Item = Held<'g, Counter>>,
            R: Read<'g, Counter>,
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
            let is_never = counts.never_instance.iter().any(|&id| read.find(id) == me);
            let is_late = counts.late_instance.iter().any(|&id| read.find(id) == me);
            if is_never || (is_late && stage == Stage::Infer) {
                return Instantiated::Pending {
                    so_far,
                    where_clauses: Vec::new(),
                };
            }
            Instantiated::Ready {
                so_far,
                where_clauses: Vec::new(),
            }
        }

        fn generalize<'g, I, A, R>(
            so_far: u32,
            instances: I,
            _: A,
            read: &mut R,
            stage: Stage,
            counts: &mut Counts,
        ) -> Generalized<u32>
        where
            I: Iterator<Item = &'g u32>,
            A: Iterator<Item = ClassId>,
            R: Read<'g, Counter>,
        {
            let me = read.class();
            counts.generalized.push((me, stage, so_far));
            let is_never = counts
                .never_generalize
                .iter()
                .any(|&id| read.find(id) == me);
            let is_late = counts.late_generalize.iter().any(|&id| read.find(id) == me);
            if is_never || (is_late && stage == Stage::Infer) {
                return Generalized::Pending(so_far + 1);
            }
            Generalized::Ready(so_far + instances.sum::<u32>())
        }
    }

    #[test]
    fn blocked_instance_unblocks_when_merged_with_its_unsigned_lower_bound() {
        let mut solver = Solver::<Counter>::default();
        let mut counts = Counts::default();
        let [lower, upper] = [(); 2].map(|()| solver.domain(()));
        solver.instance(lower, 1);
        solver.signature(lower, 0);
        solver.instance(upper, 2);
        counts.late_instance.insert(lower);
        solver.flow(lower, upper);
        solver.same(lower, upper);

        solver.solve(&mut counts);

        let merged = solver.find(upper);
        assert_eq!(solver.classes.of(merged).ready_instances().len(), 2);
        assert!(solver.classes.of(merged).pending_instances().is_empty());
    }

    #[test]
    fn resting_instance_blocks_on_new_unsigned_lower_and_resumes_when_signed() {
        let mut solver = Solver::<Counter>::default();
        let mut counts = Counts::default();
        let [target, late_lower] = [(); 2].map(|()| solver.domain(()));
        solver.instance(target, 1);
        counts.late_instance.insert(target);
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
            Phase::Resting(Fixpoint::Next)
        );

        solver.instance(late_lower, 2);
        solver.signature(late_lower, 0);
        counts.late_instance.insert(late_lower);
        solver.flow(late_lower, target);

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

    #[test]
    fn coherence_requires_stalled_instance_and_generalization_to_watch_own_class() {
        let mut solver = Solver::<Counter>::default();
        let mut counts = Counts::default();
        let [inst_class, gen_class] = [(); 2].map(|()| solver.domain(()));
        solver.instance(inst_class, 1);
        solver.signature(gen_class, 0);
        counts.never_instance.insert(inst_class);
        counts.never_generalize.insert(gen_class);
        solver.solve(&mut counts);

        let inst = *solver
            .classes
            .of(inst_class)
            .pending_instances()
            .iter()
            .next()
            .expect("one stalled instance");
        let sig = *solver
            .classes
            .of(gen_class)
            .pending_generalizations()
            .iter()
            .next()
            .expect("one stalled generalization");
        assert_eq!(solver.instances.get(inst).phase(), Phase::Stalled);
        assert_eq!(solver.generalizations.get(sig).phase(), Phase::Stalled);
        assert!(solver.is_coherent());

        solver
            .classes
            .of_mut(inst_class)
            .remove_reader(TaskId::Instance(inst));
        assert!(!solver.is_coherent());
        assert!(
            solver
                .classes
                .of_mut(inst_class)
                .add_reader(TaskId::Instance(inst))
        );
        assert!(solver.is_coherent());

        solver
            .classes
            .of_mut(gen_class)
            .remove_reader(TaskId::Generalize(sig));
        assert!(!solver.is_coherent());
    }
}

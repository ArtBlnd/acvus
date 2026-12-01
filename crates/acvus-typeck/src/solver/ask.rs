//! Calling [`TypeModel`] methods (`decide`, `instantiate`, `generalize`) and
//! applying instance answers back into the solver graph.

use std::collections::HashSet;

use super::class::ClassTable;
use super::task::{GeneralizeId, InstanceData, InstanceId, TaskId};
use super::{Solver, node_value};
use crate::graph::{ClassId, Reader};
use crate::model::{Decided, Generalized, Held, Instantiated, Node, Read, Same, Stage, TypeModel};

/// Result returned by [`Solver::try_ask_instance`], ready to be applied to the graph.
pub(super) struct Answer<M>
where
    M: TypeModel,
{
    /// Whether the instance finished (`Instantiated::Ready`).
    pub(super) is_ready: bool,
    /// Domains for fresh hole ids requested by a pending instance.
    pub(super) holes: Vec<M::Domain>,
    /// Equivalence + where-clause constraints emitted by the instance.
    pub(super) where_clauses: Vec<(Same, M::WhereClause)>,
}

impl<M> Answer<M>
where
    M: TypeModel,
{
    /// Whether applying this answer mutates solver state.
    pub(super) fn has_effect(&self) -> bool {
        self.is_ready || !self.holes.is_empty() || !self.where_clauses.is_empty()
    }
}

impl<M> Solver<M>
where
    M: TypeModel,
{
    /// Decides `class` in [`Stage::Infer`], optionally with `where_clause`.
    /// Returns whether a new quotient was committed.
    ///
    /// Without a where clause, a singleton value commits directly without
    /// invoking [`TypeModel::decide`], and a class that needs no decision
    /// (valueless or already solely its own quotient) is skipped.
    pub(super) fn decide(
        &mut self,
        class: ClassId,
        where_clause: Option<M::WhereClause>,
        context: &mut M::Context,
    ) -> bool {
        if where_clause.is_none() {
            if !self.classes.of(class).members().needs_decide() {
                return false;
            }
            if self.commit_singleton(class) {
                return true;
            }
        }
        let Some(decided) = self.ask_decide(class, where_clause, Stage::Infer, context) else {
            return false;
        };
        self.commit_quotient(class, decided);
        true
    }

    /// Invokes [`TypeModel::decide`] on `class` without mutating the graph.
    ///
    /// It is given the members of `class`, every lower bound of `class`, each
    /// by its name, and the graph to read what each of those is.
    pub(super) fn ask_decide(
        &mut self,
        class: ClassId,
        where_clause: Option<M::WhereClause>,
        stage: Stage,
        context: &mut M::Context,
    ) -> Option<Decided<M::Quotient>> {
        let Self {
            graph,
            nodes,
            classes,
            ..
        } = self;
        let reader = graph.read();
        let still = reader.still();
        let classes = &*classes;
        let nodes = nodes.as_slice();
        let members = classes.member_ids(class).map(move |id| Held {
            node: &nodes[id.index()],
            parts: still.parts(id),
        });
        let below = still.below(class).iter().copied();
        // A decision is no task: what it read is not watched.
        let mut reads = HashSet::new();
        let mut view = View {
            class,
            graph: reader,
            nodes,
            classes,
            reads: &mut reads,
        };
        M::decide(members, below, where_clause, &mut view, stage, context)
    }

    /// Single gate checked before invoking [`TypeModel::instantiate`].
    ///
    /// If any class below `inst`'s class still lacks a ready signature, moves
    /// `inst` to `Blocked` and returns `None`.
    pub(super) fn try_ask_instance(
        &mut self,
        inst: InstanceId,
        stage: Stage,
        context: &mut M::Context,
    ) -> Option<Answer<M>> {
        let class = self.graph.find(self.instances.get(inst).class());
        if !self.classes.of(class).all_below_signed() {
            self.instances.get_mut(inst).set_blocked();
            return None;
        }
        Some(self.ask_instance(inst, class, stage, context))
    }

    fn ask_instance(
        &mut self,
        inst: InstanceId,
        class: ClassId,
        stage: Stage,
        context: &mut M::Context,
    ) -> Answer<M> {
        let Self {
            graph,
            nodes,
            classes,
            instances,
            worklist,
            ..
        } = self;

        let InstanceData { so_far, holes } = instances.get_mut(inst).checkout();

        // An instance always watches its own class in addition to any class it reads.
        let mut reads = HashSet::from([class]);
        let reader = graph.read();
        let classes_ref = &*classes;
        let signatures = reader.still().below(class).iter().flat_map(|&lower| {
            classes_ref
                .of(lower)
                .signatures()
                .iter()
                .map(move |signature| (lower, signature))
        });
        let mut view = View {
            class,
            graph: reader,
            nodes: nodes.as_slice(),
            classes: classes_ref,
            reads: &mut reads,
        };

        let result = M::instantiate(so_far, signatures, &holes, &mut view, stage, context);

        match result {
            Instantiated::Ready {
                so_far,
                where_clauses,
            } => {
                instances
                    .get_mut(inst)
                    .finish_ready_with(InstanceData { so_far, holes });
                classes.of_mut(class).finish_instance(inst);
                Answer {
                    is_ready: true,
                    holes: Vec::new(),
                    where_clauses,
                }
            }
            Instantiated::Pending {
                so_far,
                holes: wanted,
                where_clauses,
            } => {
                let next_fixpoint = instances
                    .get_mut(inst)
                    .finish_pending(InstanceData { so_far, holes }, stage);
                if let Some(fixpoint) = next_fixpoint {
                    worklist.push_resting_instance(fixpoint, inst);
                }
                for read_id in reads {
                    let target = graph.find(read_id);
                    if classes.of_mut(target).add_reader(TaskId::Instance(inst)) {
                        instances.get_mut(inst).record_read(target);
                    }
                }
                Answer {
                    is_ready: false,
                    holes: wanted,
                    where_clauses,
                }
            }
        }
    }

    /// Single gate checked before invoking [`TypeModel::generalize`].
    ///
    /// If `can_generalize()` (`unsigned_below == 0 && pending_instances.is_empty()`)
    /// does not hold, moves `sig` to `Blocked` and returns `None`. Otherwise
    /// invokes `generalize`, giving it the classes above `sig`'s class: returns `Some(signature)` on [`Generalized::Ready`]
    /// (to be committed via [`Solver::commit_signature`]), or records watched
    /// reads and returns `None` on [`Generalized::Pending`].
    pub(super) fn try_ask_generalize(
        &mut self,
        sig: GeneralizeId,
        stage: Stage,
        context: &mut M::Context,
    ) -> Option<M::Signature> {
        let class = self.graph.find(self.generalizations.get(sig).class());
        if !self.classes.of(class).can_generalize() {
            self.generalizations.get_mut(sig).set_blocked();
            return None;
        }
        self.ask_generalize(sig, class, stage, context)
    }

    fn ask_generalize(
        &mut self,
        sig: GeneralizeId,
        class: ClassId,
        stage: Stage,
        context: &mut M::Context,
    ) -> Option<M::Signature> {
        let Self {
            graph,
            nodes,
            classes,
            instances,
            generalizations,
            worklist,
        } = self;

        let so_far = generalizations.get_mut(sig).checkout();

        // The twin of the signatures an instance is given of what is below: the
        // classes above, each by its name.
        let above: Vec<ClassId> = graph.above(class).iter().copied().collect();

        // A pending generalization always watches its own class in addition to any class it reads.
        let mut reads = HashSet::from([class]);
        let mut view = View {
            class,
            graph: graph.read(),
            nodes: nodes.as_slice(),
            classes: &*classes,
            reads: &mut reads,
        };
        let ready = classes
            .of(class)
            .ready_instances()
            .iter()
            .map(|&id| instances.get(id).ready_so_far());

        match M::generalize(so_far, ready, above.into_iter(), &mut view, stage, context) {
            Generalized::Ready(signature) => {
                generalizations.get_mut(sig).finish_ready_consumed();
                classes.of_mut(class).finish_generalization(sig);
                Some(signature)
            }
            Generalized::Pending(so_far) => {
                let next_fixpoint = generalizations.get_mut(sig).finish_pending(so_far, stage);
                if let Some(fixpoint) = next_fixpoint {
                    worklist.push_resting_generalization(fixpoint, sig);
                }
                for read_id in reads {
                    let target = graph.find(read_id);
                    if classes.of_mut(target).add_reader(TaskId::Generalize(sig)) {
                        generalizations.get_mut(sig).record_read(target);
                    }
                }
                None
            }
        }
    }

    /// Applies an instance's [`Answer`]: allocates requested holes, merges and
    /// decides each where clause, and wakes either generalizations (if ready)
    /// or the instance itself (if it requested holes).
    pub(super) fn apply_instance(
        &mut self,
        inst: InstanceId,
        answer: Answer<M>,
        context: &mut M::Context,
    ) {
        let Answer {
            is_ready,
            holes,
            where_clauses,
        } = answer;

        let requested_holes = !holes.is_empty();
        for domain in holes {
            let hole = self.add(Node::Domain(domain));
            self.instances.get_mut(inst).add_hole(hole);
        }
        for (same, where_clause) in where_clauses {
            for other in same.rest {
                self.union(same.first, other);
            }
            let class = self.graph.find(same.first);
            self.decide(class, Some(where_clause), context);
        }

        if is_ready {
            let class = self.graph.find(self.instances.get(inst).class());
            self.wake_generalizations_if_ready(class);
        } else if requested_holes {
            self.wake_task(TaskId::Instance(inst));
        }
    }
}

/// Read-only view of the solver graph passed to `instantiate` and `generalize`.
struct View<'v, 'g, M>
where
    M: TypeModel,
{
    class: ClassId,
    graph: Reader<'g>,
    nodes: &'g [Node<M>],
    classes: &'g ClassTable<M::Signature>,
    /// Classes read during this call (each canonicalized via `find`).
    reads: &'v mut HashSet<ClassId>,
}

impl<'v, 'g, M> Read<'g, M> for View<'v, 'g, M>
where
    M: TypeModel,
{
    fn class(&self) -> ClassId {
        self.class
    }

    fn find(&mut self, id: ClassId) -> ClassId {
        let class = self.graph.find(id);
        self.reads.insert(class);
        class
    }

    fn quotient(&mut self, id: ClassId) -> Option<(&'g M::Quotient, &'g [ClassId])> {
        let class = self.find(id);
        let quotient = self.classes.of(class).members().quotient()?;
        let parts = self.graph.still().parts(quotient);
        Some((node_value(self.nodes, quotient), parts))
    }

    fn nodes(&mut self, id: ClassId) -> impl Iterator<Item = Held<'g, M>> + use<'v, 'g, M> {
        let class = self.find(id);
        let (nodes, still) = (self.nodes, self.graph.still());
        self.classes.member_ids(class).map(move |id| Held {
            node: &nodes[id.index()],
            parts: still.parts(id),
        })
    }
}

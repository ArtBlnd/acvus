//! Asking the type system, and applying what it answers.

use std::collections::HashSet;

use super::agenda::Agenda;
use super::members::Members;
use super::requests::{Kind, Making, RequestId, Requests};
use super::{Solver, value};
use crate::graph::{ClassId, Reader};
use crate::model::{Decided, Held, Instantiated, Node, Read, Same, Stage, Step, TypeModel};

/// What an instance answered.
pub(super) struct Answer<M>
where
    M: TypeModel,
{
    /// Whether it is ready. One that is is made once this is applied.
    pub(super) is_ready: bool,
    /// What the ids it asked for are to be made with.
    pub(super) holes: Vec<M::Domain>,
    pub(super) where_clauses: Vec<(Same, M::WhereClause)>,
}

impl<M> Answer<M>
where
    M: TypeModel,
{
    /// Whether applying it changes anything.
    pub(super) fn says_something(&self) -> bool {
        self.is_ready || !self.holes.is_empty() || !self.where_clauses.is_empty()
    }
}

impl<M> Solver<M>
where
    M: TypeModel,
{
    /// Asks the type system for the quotient of `class`, a name, and takes
    /// it; says whether it has one that it had not.
    ///
    /// A class that is one value alone is that value, which is its
    /// quotient without asking. One that has no value is asked about only
    /// with a where clause, or at the fixpoint.
    pub(super) fn decide(
        &mut self,
        class: ClassId,
        where_clause: Option<M::WhereClause>,
        stage: Stage,
        context: &mut M::Context,
    ) -> bool {
        if where_clause.is_none() {
            let is_asked_about = if self.members.has_value(class) {
                self.members.is_to_be_decided(class)
            } else {
                stage == Stage::Fixpoint
            };
            if !is_asked_about {
                return false;
            }
            if self.take_alone(class) {
                return true;
            }
        }
        let Self {
            graph,
            nodes,
            members,
            ..
        } = self;
        let held = members.ids(class).map(|id| Held {
            node: &nodes[id.index()],
            parts: graph.parts(id),
        });
        let Some(Decided { quotient, parts }) = M::decide(held, where_clause, stage, context)
        else {
            return false;
        };
        self.take(class, quotient, parts);
        true
    }

    /// Asks `request`, which was taken off the agenda, if it can be asked
    /// yet, and applies what it answers.
    pub(super) fn ask_now(&mut self, request: RequestId, context: &mut M::Context) {
        let pending = self.requests.pending(request);
        let kind = pending.expect("what is on the agenda is pending");
        let class = self.graph.find(self.requests.class(request));
        match kind {
            // It is put on the agenda when the last class below has its
            // signature.
            Kind::Instance if !self.signed.is_all_below_signed(class) => {
                self.agenda.wait_for_signature(request);
            }
            // A signature is made of a class that is instantiated; until
            // then, only at the fixpoint.
            Kind::Signature if self.requests.is_instantiating(class) => {
                self.agenda.rest(request, Kind::Signature);
            }
            Kind::Instance => {
                let (answer, reads) = self.ask_instance(request, Stage::Infer, context);
                self.apply_instance(request, answer, reads, Stage::Infer, context);
            }
            Kind::Signature => {
                let (signature, reads) = self.ask_signature(request, Stage::Infer, context);
                match signature {
                    Some(signature) => self.sign(request, signature),
                    None => self.wait(request, Kind::Signature, reads, Stage::Infer),
                }
            }
        }
    }

    /// Hands the instance `request` is for to the type system, and returns
    /// what it answered with the classes it read. One that is not ready is
    /// handed back to the request at once; one that is ready is made when
    /// what it answered is applied.
    pub(super) fn ask_instance(
        &mut self,
        request: RequestId,
        stage: Stage,
        context: &mut M::Context,
    ) -> (Answer<M>, HashSet<ClassId>) {
        let Self {
            graph,
            nodes,
            members,
            requests,
            signed,
            agenda,
        } = self;
        let class = graph.find(requests.class(request));
        debug_assert!(
            signed.is_counted(graph, class) && signed.is_all_below_signed(class),
            "an instance is asked for once every class below {class:?} has its signature"
        );
        let Making::Instance { so_far, holes } = requests.take(request) else {
            unreachable!("an instance is asked for as one");
        };
        let mut reads = HashSet::new();
        let (reader, made) = (graph.read(), &*requests);
        let below = reader.still().below(class).iter();
        let signatures = below.flat_map(|lower| {
            let of_lower = made.signatures(*lower);
            of_lower.map(move |signature| (*lower, signature))
        });
        let mut view = View {
            class,
            graph: reader,
            nodes: nodes.as_slice(),
            members: &*members,
            requests: made,
            agenda: &*agenda,
            reads: &mut reads,
        };
        let answer = match M::instantiate(so_far, signatures, &holes, &mut view, stage, context) {
            Instantiated::Ready { where_clauses } => Answer {
                is_ready: true,
                holes: Vec::new(),
                where_clauses,
            },
            Instantiated::Pending {
                so_far,
                holes: wanted,
                where_clauses,
            } => {
                requests.hand_back(request, Making::Instance { so_far, holes });
                Answer {
                    is_ready: false,
                    holes: wanted,
                    where_clauses,
                }
            }
        };
        (answer, reads)
    }

    /// Hands the signature `request` is for to the type system, and returns
    /// the classes it read, and the signature if it is ready: it is to be
    /// made, or handed back to the request. One that is not ready is handed
    /// back at once.
    pub(super) fn ask_signature(
        &mut self,
        request: RequestId,
        stage: Stage,
        context: &mut M::Context,
    ) -> (Option<M::Signature>, HashSet<ClassId>) {
        let Self {
            graph,
            nodes,
            members,
            requests,
            signed: _,
            agenda,
        } = self;
        let class = graph.find(requests.class(request));
        let Making::Signature(so_far) = requests.take(request) else {
            unreachable!("a signature is asked for as one");
        };
        let mut reads = HashSet::new();
        let mut view = View {
            class,
            graph: graph.read(),
            nodes: nodes.as_slice(),
            members: &*members,
            requests: &*requests,
            agenda: &*agenda,
            reads: &mut reads,
        };
        let signature = match M::generalize(so_far, &mut view, stage, context) {
            Step::Ready(signature) => Some(signature),
            Step::Pending(so_far) => {
                requests.hand_back(request, Making::Signature(so_far));
                None
            }
        };
        (signature, reads)
    }

    /// Applies what the instance `request` is for answered in `stage`: the
    /// ids it asked for are added, and each set of classes a where clause
    /// is said of is made one class and decided with it. One that is ready
    /// is made by this.
    ///
    /// One that is not ready is asked again at once if ids were added for
    /// it, and otherwise when a class it read changes: by what it said
    /// itself, too.
    pub(super) fn apply_instance(
        &mut self,
        request: RequestId,
        answer: Answer<M>,
        reads: HashSet<ClassId>,
        stage: Stage,
        context: &mut M::Context,
    ) {
        let Answer {
            is_ready,
            holes,
            where_clauses,
        } = answer;
        let asked_for_holes = !holes.is_empty();
        for domain in holes {
            let id = self.add(Node::Domain(domain));
            self.requests.add_hole(request, id);
        }
        if !is_ready {
            self.wait(request, Kind::Instance, reads, stage);
        }
        for (same, where_clause) in where_clauses {
            for other in same.rest {
                self.union(same.first, other);
            }
            let class = self.graph.find(same.first);
            self.decide(class, Some(where_clause), Stage::Infer, context);
        }
        if is_ready {
            let class = self.graph.find(self.requests.class(request));
            self.requests.instance_made(request, class);
            if !self.requests.is_instantiating(class) {
                // A signature is made of a class that is instantiated.
                self.wake_requests_of(class, Kind::Signature);
            }
        } else if asked_for_holes {
            self.wake(request);
        }
    }

    /// `request`, which is for `kind`, was asked in `stage` and is not
    /// ready: it is asked again when one of the classes it read changes.
    /// One that was asked while inferring rests, and is asked again at the
    /// fixpoint; one that was asked at the fixpoint has answered there.
    pub(super) fn wait(
        &mut self,
        request: RequestId,
        kind: Kind,
        reads: HashSet<ClassId>,
        stage: Stage,
    ) {
        let Self { graph, agenda, .. } = self;
        for read in reads {
            agenda.read(request, graph.find(read));
        }
        if stage == Stage::Infer {
            agenda.rest(request, kind);
        }
    }
}

/// A solver's graph, as the type system reads it for one answer.
struct View<'v, 'g, M>
where
    M: TypeModel,
{
    class: ClassId,
    graph: Reader<'g>,
    nodes: &'g [Node<M>],
    members: &'g Members,
    requests: &'g Requests<M::Instance, M::Signature>,
    agenda: &'g Agenda,
    /// The classes read so far, each by its name.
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
        let quotient = self.members.quotient(class)?;
        let parts = self.graph.still().parts(quotient);
        Some((value(self.nodes, quotient), parts))
    }

    fn nodes(&mut self, id: ClassId) -> impl Iterator<Item = Held<'g, M>> + use<'v, 'g, M> {
        let class = self.find(id);
        let (nodes, still) = (self.nodes, self.graph.still());
        let ids = self.members.ids(class);
        ids.map(move |id| Held {
            node: &nodes[id.index()],
            parts: still.parts(id),
        })
    }

    fn waiting(&mut self, id: ClassId) -> impl Iterator<Item = &'g M::Instance> + use<'v, 'g, M> {
        let class = self.find(id);
        let requests = self.requests;
        let readers = self.agenda.readers(class).iter();
        readers.filter_map(move |request| requests.so_far(*request))
    }
}

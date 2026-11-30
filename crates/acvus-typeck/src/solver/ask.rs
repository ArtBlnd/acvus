//! Asking the type system, and applying what it answers.

use std::collections::HashSet;

use super::agenda::Agenda;
use super::members::Members;
use super::requests::{Kind, Making, RequestId, Requests};
use super::{Solver, value};
use crate::graph::{ClassId, Graph, Reader};
use crate::model::{Decided, Held, Instantiated, Node, Read, Same, Stage, Step, TypeModel};

/// What an instance answered.
pub(super) struct Answer<M>
where
    M: TypeModel,
{
    /// Whether it is ready: its request is made, and its class has it as it
    /// was handed back.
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

/// That it is the turn of a request to be asked for, in a stage. Only
/// [`Solver::turn`] makes one, and nothing is asked for without one.
pub(super) struct Turn {
    request: RequestId,
    kind: Kind,
    stage: Stage,
}

impl<M> Solver<M>
where
    M: TypeModel,
{
    /// Asks the type system for the quotient of `class`, a name, and takes
    /// it; says whether it has one that it had not.
    ///
    /// A class that is one value alone is that value, which is its
    /// quotient without asking. One that has no value is asked about here
    /// only with a where clause: at a fixpoint it is asked with the others,
    /// about one graph.
    pub(super) fn decide(
        &mut self,
        class: ClassId,
        where_clause: Option<M::WhereClause>,
        context: &mut M::Context,
    ) -> bool {
        if where_clause.is_none() {
            if !self.members.is_to_be_decided(class) {
                return false;
            }
            if self.take_alone(class) {
                return true;
            }
        }
        let Some(Decided { quotient, parts }) =
            self.ask_decide(class, where_clause, Stage::Infer, context)
        else {
            return false;
        };
        self.take(class, quotient, parts);
        true
    }

    /// Asks the type system for the quotient of `class`, a name, and returns
    /// what it says, without taking it.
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
            members,
            ..
        } = self;
        let held = members.ids(class).map(|id| Held {
            node: &nodes[id.index()],
            parts: graph.parts(id),
        });
        M::decide(held, where_clause, stage, context)
    }

    /// Says whether it is the turn of `request`, which is pending and in no
    /// place, to be asked for in `stage`. Nothing is asked for but by way
    /// of this: what asks takes a [`Turn`].
    ///
    /// The bounds give the order, which is one for whatever a class is asked
    /// for and whenever it is asked:
    ///
    /// - A class is asked for nothing while a class below it has no
    ///   signature. A request of it waits as a reader of the class, and is
    ///   put on the agenda when the last class below has its signature, or
    ///   when the class is made one with another.
    /// - A class is asked for its signature after its instances have
    ///   answered. While inferring, that is when none is still being made:
    ///   until then the request rests, and is put on the agenda when the
    ///   last is made. At a fixpoint it is when the instances that rest
    ///   were asked and none had anything to say, which is when signatures
    ///   are asked for there; at one that is the last, everything is asked
    ///   about the one graph.
    pub(super) fn turn(&mut self, request: RequestId, stage: Stage) -> Option<Turn> {
        let pending = self.requests.pending(request);
        let kind = pending.expect("what comes up to be asked is pending");
        let class = self.graph.find(self.requests.class(request));
        if !self.unsigned_below.is_none(class) {
            self.agenda.read(request, class);
            return None;
        }
        let follows = kind == Kind::Signature && stage == Stage::Infer;
        if follows && self.requests.is_instantiating(class) {
            self.agenda.rest(request, Kind::Signature, Stage::Fixpoint);
            return None;
        }
        Some(Turn {
            request,
            kind,
            stage,
        })
    }

    /// Asks `request`, which was taken off the agenda, if it is its turn,
    /// and applies what it answers.
    pub(super) fn ask_now(&mut self, request: RequestId, context: &mut M::Context) {
        let Some(turn) = self.turn(request, Stage::Infer) else {
            return;
        };
        match turn.kind {
            Kind::Instance => {
                let answer = self.ask_instance(turn, context);
                self.apply_instance(request, answer, context);
            }
            Kind::Signature => {
                if let Some(signature) = self.ask_signature(turn, context) {
                    self.sign(request, signature);
                }
            }
        }
    }

    /// Hands the instance whose turn it is to the type system, and returns
    /// what it answered.
    ///
    /// The instance is handed back at once, before anything it answered is
    /// applied. One that is not ready is pending with its request, and
    /// waits: so whatever is applied after this, by this answer or by
    /// another that was asked for about the same graph, finds it waiting.
    /// One that is ready is made, and its class has it: so what comes below
    /// the class by then has a request begin as it.
    pub(super) fn ask_instance(&mut self, turn: Turn, context: &mut M::Context) -> Answer<M> {
        let Turn { request, stage, .. } = turn;
        let Self {
            graph,
            nodes,
            members,
            requests,
            unsigned_below,
            agenda,
        } = self;
        let class = graph.find(requests.class(request));
        debug_assert!(
            unsigned_below.is_none(class)
                && unsigned_below.is_counted(graph, class, |lower| requests.has_signature(lower)),
            "an instance is asked for once every class below {class:?} has its signature"
        );
        let Making::Instance { so_far, holes } = requests.take(request) else {
            unreachable!("an instance is asked for as one");
        };
        agenda.forget_reads(request, |id| graph.find(id));

        // The class it is of is one it read.
        let mut reads = HashSet::from([class]);
        let (reader, made) = (graph.read(), &*requests);
        let below = reader.still().below(class).iter();
        let signatures = below.flat_map(|lower| {
            let of_lower = made.signatures(*lower).iter();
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
        match M::instantiate(so_far, signatures, &holes, &mut view, stage, context) {
            Instantiated::Ready {
                so_far,
                where_clauses,
            } => {
                requests.instance_made(request, class, Making::Instance { so_far, holes });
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
                requests.hand_back(request, Making::Instance { so_far, holes });
                wait(graph, agenda, request, Kind::Instance, reads, stage);
                Answer {
                    is_ready: false,
                    holes: wanted,
                    where_clauses,
                }
            }
        }
    }

    /// Hands the signature whose turn it is to the type system, and returns
    /// it if it is ready: it is to be made. One that is not ready is handed
    /// back and waits, at once.
    pub(super) fn ask_signature(
        &mut self,
        turn: Turn,
        context: &mut M::Context,
    ) -> Option<M::Signature> {
        let Turn { request, stage, .. } = turn;
        let Self {
            graph,
            nodes,
            members,
            requests,
            unsigned_below: _,
            agenda,
        } = self;
        let class = graph.find(requests.class(request));
        let Making::Signature(so_far) = requests.take(request) else {
            unreachable!("a signature is asked for as one");
        };
        agenda.forget_reads(request, |id| graph.find(id));

        // The class it is of is one it read.
        let mut reads = HashSet::from([class]);
        let mut view = View {
            class,
            graph: graph.read(),
            nodes: nodes.as_slice(),
            members: &*members,
            requests: &*requests,
            agenda: &*agenda,
            reads: &mut reads,
        };
        match M::generalize(so_far, &mut view, stage, context) {
            Step::Ready(signature) => Some(signature),
            Step::Pending(so_far) => {
                requests.hand_back(request, Making::Signature(so_far));
                wait(graph, agenda, request, Kind::Signature, reads, stage);
                None
            }
        }
    }

    /// Applies what the instance `request` is for answered: the ids it
    /// asked for are added, and each set of classes a where clause is said
    /// of is made one class and decided with it.
    ///
    /// One that is not ready is asked again at once if ids were added for
    /// it, and otherwise when a class it read changes: by what it said
    /// itself, too.
    pub(super) fn apply_instance(
        &mut self,
        request: RequestId,
        answer: Answer<M>,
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
        for (same, where_clause) in where_clauses {
            for other in same.rest {
                self.union(same.first, other);
            }
            let class = self.graph.find(same.first);
            self.decide(class, Some(where_clause), context);
        }
        if is_ready {
            let class = self.graph.find(self.requests.class(request));
            if !self.requests.is_instantiating(class) {
                // A signature is made of a class that is instantiated.
                self.wake_requests_of(class, Kind::Signature);
            }
        } else if asked_for_holes {
            self.wake(request);
        }
    }
}

/// `request`, which is for `kind`, was asked in `stage`, was not ready, and
/// was handed back: it is asked again when one of the classes it read
/// changes. One that was asked while inferring rests until the next
/// fixpoint; one that was asked at a fixpoint rests until one that is the
/// last; and one that was asked at the last has answered.
fn wait(
    graph: &mut Graph,
    agenda: &mut Agenda,
    request: RequestId,
    kind: Kind,
    reads: HashSet<ClassId>,
    stage: Stage,
) {
    for read in reads {
        agenda.read(request, graph.find(read));
    }
    match stage {
        Stage::Infer => agenda.rest(request, kind, Stage::Fixpoint),
        Stage::Fixpoint => agenda.rest(request, kind, Stage::AtLastFixpoint),
        Stage::AtLastFixpoint => {}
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

    /// It goes through the readers of the class, which are all pending.
    fn waiting(&mut self, id: ClassId) -> impl Iterator<Item = &'g M::Instance> + use<'v, 'g, M> {
        let class = self.find(id);
        let requests = self.requests;
        let readers = self.agenda.readers(class).iter();
        readers.filter_map(move |request| requests.so_far(*request))
    }
}

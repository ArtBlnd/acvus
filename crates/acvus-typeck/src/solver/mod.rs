//! Solving a graph: making classes one, taking their quotients, and asking
//! the type system for what is not known to be one.
//!
//! # What a solver keeps
//!
//! The graph, what each id was made as, and four things of the classes,
//! each in a type of its own. What a type keeps so that nothing is gone
//! through, it keeps beside what that is found from, and nothing outside it
//! writes either: see each for what holds of it.
//!
//! | | what it says | what it keeps so as to go through nothing |
//! |---|---|---|
//! | `Members` | the ids `decide` is still to be given of a class, and its quotient | how many ids, and how many of them values |
//! | `Requests` | the instances and the signatures that are asked for, and the instances and the signatures that are made | the requests of each class that are still being made |
//! | `UnsignedBelow` | nothing of its own | how many classes below a class have no signature, from the bounds of the graph and the signatures of the requests |
//! | `Agenda` | what is done again, and when; which requests read which class | whether a class or a request is on its queue; the classes a request is a reader of |
//!
//! # What happens to it
//!
//! Five things, each of them one function of this file. Each begins by
//! naming everything a solver keeps, and what the thing that happened does
//! not change it names as `_`: so this table is read off them, and something
//! more cannot be kept of each class without saying what each does to it.
//!
//! | | graph, nodes | members | requests | unsigned below | agenda |
//! |---|---|---|---|---|---|
//! | `add`: an id is added | the id | a class of that id | a class with none | a class with none | a class |
//! | `union`: two classes are made one | one class, with the bounds of both | the ids of both | what both had | the counts above the two, and of the one class | what was kept of either |
//! | `flow`: a class is put below another | the bound | | | one more below the upper | |
//! | `take`, `take_alone`: a quotient is taken | the id that is the quotient | that id alone | | | |
//! | `sign`: a signature is made | | | the request is made, and its class has the signature | the counts above, if it is the first | |
//!
//! # What follows
//!
//! What follows from each comes after that in the function, and is that
//! something is done again: a request is begun, or a class or a request is
//! put on the agenda. It is all done by the functions after those five.
//! [`Solver::instance`] is none of the five: it begins a request, for the
//! instance a class is given, and does nothing else.
//!
//! ```text
//! union ──► the class is decided ──► take ──► union, of the parts at each place
//!   │                                 │
//!   └────────────────┬────────────────┘
//!                    ▼
//!     the requests that read the class are asked again
//!                    │
//!          ┌─────────┴──────────┐
//!     instantiate           generalize
//!          │                    │
//!     where clauses:          sign ──► each class above instantiates
//!     union, and decide
//!     with the clause
//! ```
//!
//! Asking, and applying what is answered, is in `ask`; what is asked when
//! the agenda is empty is in `fixpoint`.

mod agenda;
mod ask;
mod fixpoint;
mod members;
mod per_class;
mod requests;
mod unsigned_below;

use agenda::Agenda;
use members::Members;
use requests::{Kind, Making, RequestId, Requests};
use unsigned_below::UnsignedBelow;

use crate::graph::{ClassId, Graph, Merged};
use crate::model::{Node, Same, TypeModel};

/// A graph of the ids a type system `M` made, and what solving it has come
/// to.
///
/// It is built with [`Solver::domain`] and [`Solver::value`], which add ids;
/// [`Solver::instance`], which gives a class what it is of the classes
/// below it; [`Solver::same`], which makes two classes one; and
/// [`Solver::flow`], which puts a class below another. Whoever builds it
/// makes one class of whatever it knows to be one type: only what is not
/// known to be one is left to the type system to find.
///
/// # What solving does
///
/// The solver makes classes one and takes their quotients, and does nothing
/// else to the graph: it puts no class below another.
///
/// - **Deciding.** A class has a quotient once [`TypeModel::decide`] says
///   what its ids are, as one. The quotient then stands for those ids: an
///   id is given to `decide` once. The parts of the quotient are made one
///   class at each place, and those classes are decided next.
/// - **Instantiating.** A class is an instance of the classes below it:
///   the one it was given, for the solver makes none.
///   [`TypeModel::instantiate`] is asked with it once each class below has
///   its signature, and what it says holds of a set of classes makes them
///   one class, which is decided with it. When what is below the class is
///   not what it was, it is asked again, with the instance as it was handed
///   back.
/// - **Generalizing.** A class that is below a class has its signature made
///   by [`TypeModel::generalize`], once, after its instances have answered.
///
/// A quotient goes one way: a class has none, then a value, and, if a value
/// that is not that value is made one with it, whatever `decide` says of the
/// two, which is a failure.
///
/// # What is asked, and when
///
/// The bounds give the order, which is one for whatever a class is asked
/// for and whenever it is asked: a class is asked for nothing while a class
/// below it has no signature, and for its signature only after its
/// instances have answered. See [`TypeModel`].
///
/// Classes that are to be decided and requests that are to be asked are on
/// an agenda, and classes are taken first: a request is asked about
/// quotients that are taken. An instance that is not ready is put on the
/// agenda again when a class it read when it was last asked, or its own
/// class, is made one with another or has its quotient taken. A signature
/// is asked for once, and is made then.
///
/// When the agenda is empty, classes that have no signature and are below
/// one another are made one class: being below is an order, and each waits
/// for the next. When there are none, the graph is a fixpoint of inferring,
/// and what rests is asked in [`Stage::Fixpoint`](crate::Stage::Fixpoint):
/// see there. When that changes nothing either, the fixpoint is the last,
/// and each instance that is still not ready is asked once more, in
/// [`Stage::AtLastFixpoint`](crate::Stage::AtLastFixpoint). Solving ends
/// when that changes nothing.
///
/// # What it costs
///
/// - Making two classes one costs the bounds the lighter is an end of, the
///   less that the two have of requests, and the readers of both. A request
///   is a reader of a class once for each time it is asked and reads it,
///   and is one no more once the class has changed.
/// - An id is given to `decide` once.
/// - Whether everything below a class has its signature is a count.
/// - A signature is handed to each instance of a class above its class, and
///   is found without going through anything else.
/// - Having a class instantiate costs the requests of it that are still
///   being made, and its instances that are made. A request that is made is
///   gone through for nothing.
/// - Looking for classes that are below one another goes through the
///   classes without a signature that are below a class that was given a
///   bound or merged since the last look, and their bounds, once for each
///   look. Where no class was, it goes through nothing.
///
/// # What ends it
///
/// An instance is asked again only after a change: two classes are made
/// one, a quotient is taken, a signature is made, or ids are added for it. A
/// signature is asked for once. Two
/// classes are made one fewer times than there are ids. A class is decided
/// at most once for each id that is added, each time two classes are made
/// one, and each where clause. A signature is made once for each request
/// for one, and a request is begun only by [`Solver::flow`], by
/// [`Solver::instance`], or by one of those changes. So solving ends where
/// each instance, over all the times it is asked, asks for finitely many
/// ids and says finitely many where clauses: see [`TypeModel`].
pub struct Solver<M>
where
    M: TypeModel,
{
    graph: Graph,
    /// What each id was made as. It is written once, when the id is added.
    nodes: Vec<Node<M>>,
    members: Members,
    requests: Requests<M::Instance, M::Signature>,
    unsigned_below: UnsignedBelow,
    agenda: Agenda,
}

impl<M> Default for Solver<M>
where
    M: TypeModel,
{
    fn default() -> Self {
        Self {
            graph: Graph::default(),
            nodes: Vec::new(),
            members: Members::default(),
            requests: Requests::default(),
            unsigned_below: UnsignedBelow::default(),
            agenda: Agenda::default(),
        }
    }
}

impl<M> Solver<M>
where
    M: TypeModel,
{
    // Building a graph.

    /// Adds an id that has no value, a class of its own, of which `domain`
    /// is known.
    pub fn domain(&mut self, domain: M::Domain) -> ClassId {
        self.add(Node::Domain(domain))
    }

    /// Adds an id that is a constructor with `parts`, a class of its own.
    pub fn value(&mut self, value: M::Quotient, parts: Vec<ClassId>) -> ClassId {
        let id = self.add(Node::Value(value));
        self.graph.set_parts(id, parts);
        id
    }

    /// Makes the classes of `a` and `b` one class: they are one type.
    pub fn same(&mut self, a: ClassId, b: ClassId) {
        self.union(a, b);
    }

    /// Gives the class of `id` the instance it is of the classes below it.
    /// [`TypeModel::instantiate`] is asked with it once each class below has
    /// its signature, which is at once where nothing is below, and from then
    /// on with what it handed back.
    pub fn instance(&mut self, id: ClassId, instance: M::Instance) {
        let class = self.graph.find(id);
        let (so_far, holes) = (instance, Vec::new());
        self.begin(class, Making::Instance { so_far, holes });
    }

    // Reading a graph.

    /// The name of the class `id` is in. Two ids are of one class exactly
    /// when this is the same for both.
    pub fn find(&mut self, id: ClassId) -> ClassId {
        self.graph.find(id)
    }

    /// The quotient of the class `id` is in, if it has one: its value, and
    /// its parts in the order of their places.
    pub fn quotient(&mut self, id: ClassId) -> Option<(&M::Quotient, &[ClassId])> {
        let class = self.graph.find(id);
        let quotient = self.members.quotient(class)?;
        Some((value(&self.nodes, quotient), self.graph.parts(quotient)))
    }

    // Solving.

    /// Solves the graph: see [`Solver`].
    ///
    /// A graph that has been solved can be built further and solved again.
    pub fn solve(&mut self, context: &mut M::Context) {
        loop {
            self.infer(context);
            let changed = self.merge_cycles()
                || self.ask_instances_at_fixpoint(context)
                || self.ask_signatures_at_fixpoint(context)
                || self.decide_at_fixpoint(context)
                || self.ask_at_last_fixpoint(context);
            if !changed {
                break;
            }
        }
        debug_assert!(
            self.is_coherent(),
            "what is kept is what it is counted from"
        );
    }

    /// Takes classes and requests off the agenda until it is empty, classes
    /// first.
    fn infer(&mut self, context: &mut M::Context) {
        loop {
            let Self { graph, agenda, .. } = self;
            if let Some(class) = agenda.next_class(|id| graph.find(id)) {
                self.decide(class, None, context);
            } else if let Some(request) = agenda.next_request() {
                self.ask_now(request, context);
            } else {
                break;
            }
        }
    }

    // What happens to a solver: see the table of this file.

    /// An id is added, made as `node`: a class of its own.
    fn add(&mut self, node: Node<M>) -> ClassId {
        let Self {
            graph,
            nodes,
            members,
            requests,
            unsigned_below,
            agenda,
        } = self;
        let id = graph.add();
        members.add(id, matches!(node, Node::Value(_)));
        nodes.push(node);
        requests.add(id);
        unsigned_below.add(id);
        agenda.add(id);

        self.redecide(id);
        id
    }

    /// The classes of `a` and `b` are made one class; says whether they
    /// were two.
    ///
    /// It costs what the lighter of the two is an end of, as
    /// [`Graph::union`] does; the less that the two have of requests; and
    /// the readers of both, each of which is one for an answer that read
    /// the class. Where one of the two has a signature that classes above
    /// the other have not been given, it costs those classes too: each is
    /// to instantiate it, as when a signature is made.
    fn union(&mut self, a: ClassId, b: ClassId) -> bool {
        let Self {
            graph,
            nodes: _,
            members,
            requests,
            unsigned_below,
            agenda,
        } = self;
        let merged = graph.union(a, b, |graph, merged| {
            unsigned_below.merge(graph, merged, |class| requests.has_signature(class))
        });
        let Some((merged, signed_for)) = merged else {
            return false;
        };
        members.merge(merged);
        requests.merge(merged);
        let readers = agenda.merge(merged);

        let Merged { into, .. } = merged;
        self.redecide(into);
        if !self.graph.below(into).is_empty() {
            self.agenda.rebound(into);
        }
        // A request of the two that waits for its class to change is among
        // them: its own class is one it read.
        for request in readers {
            self.wake(request);
        }
        for upper in signed_for {
            self.instantiate(upper);
        }
        true
    }

    /// The class of `lower` is put below the class of `upper`: the lower is
    /// generalized for the upper, which is an instance of it as the instance
    /// it was given.
    pub fn flow(&mut self, lower: ClassId, upper: ClassId) {
        let Self {
            graph,
            nodes: _,
            members: _,
            requests,
            unsigned_below,
            agenda: _,
        } = self;
        let (lower, upper) = (graph.find(lower), graph.find(upper));
        if !graph.put_below(lower, upper) {
            return;
        }
        let is_signed = requests.has_signature(lower);
        if !is_signed {
            unsigned_below.put_below(upper);
        }

        self.agenda.rebound(upper);
        if !is_signed && !self.requests.is_generalizing(lower) {
            self.begin(lower, Making::Signature);
        }
        self.instantiate(upper);
    }

    /// The quotient of `class`, a name, is taken: `quotient`, with the
    /// first class of each of `parts` for its part at that place. It is one
    /// more id of the class, and stands for the ids `decide` was given.
    ///
    /// The classes at each place are made one, and are decided next.
    fn take(&mut self, class: ClassId, quotient: M::Quotient, parts: Vec<Same>) {
        let Self {
            graph,
            nodes,
            members,
            requests: _,
            unsigned_below: _,
            agenda: _,
        } = self;
        let id = graph.add();
        nodes.push(Node::Value(quotient));
        graph.set_parts(id, parts.iter().map(|same| same.first).collect());
        let linked = graph.union(class, id, |_, _| ());
        debug_assert!(
            linked.is_some_and(|(merged, ())| merged.into == class),
            "the class keeps its name: its quotient is an end of no bound"
        );
        members.take(class, id);

        self.agenda.decided(class);
        self.tell_readers(class);
        for same in parts {
            for other in same.rest {
                self.union(same.first, other);
            }
        }
    }

    /// Where `class`, a name, is one value alone, that value is taken for
    /// its quotient, without asking; says whether it was.
    fn take_alone(&mut self, class: ClassId) -> bool {
        let Self {
            graph: _,
            nodes: _,
            members,
            requests: _,
            unsigned_below: _,
            agenda: _,
        } = self;
        if !members.take_alone(class) {
            return false;
        }

        self.tell_readers(class);
        true
    }

    /// The signature `request` is for is made: `signature`, for good.
    fn sign(&mut self, request: RequestId, signature: M::Signature) {
        let Self {
            graph,
            nodes: _,
            members: _,
            requests,
            unsigned_below,
            agenda: _,
        } = self;
        let class = graph.find(requests.class(request));
        let is_first = !requests.has_signature(class);
        requests.signature_made(request, class, signature);
        if is_first {
            unsigned_below.signed(graph, class);
        }

        // Each class above is to instantiate it. They are kept aside while
        // requests are begun and put on the agenda.
        let above: Vec<ClassId> = graph.above(class).iter().copied().collect();
        for upper in above {
            self.instantiate(upper);
        }
    }

    // What follows: what is to be done again is put on the agenda.

    /// What `decide` is to be given of `class`, a name, has changed: it is
    /// decided now if it has a value, and is asked about at the fixpoint if
    /// it has none.
    fn redecide(&mut self, class: ClassId) {
        if self.members.has_value(class) {
            self.agenda.decide(class);
        } else {
            self.agenda.decide_at_fixpoint(class);
        }
    }

    /// `class`, a name, has changed: the requests that read it are asked
    /// again.
    fn tell_readers(&mut self, class: ClassId) {
        for request in self.agenda.take_readers(class) {
            self.wake(request);
        }
    }

    /// Puts `request`, which is pending, on the agenda.
    fn wake(&mut self, request: RequestId) {
        debug_assert!(
            self.requests.pending(request).is_some(),
            "{request:?} is asked again, and is not pending"
        );
        self.agenda.ask(request);
    }

    /// Puts the requests of `class`, a name, that are pending and for
    /// `kind` on the agenda. It costs the requests of the class for `kind`
    /// that are still being made.
    fn wake_requests_of(&mut self, class: ClassId, kind: Kind) {
        let Self {
            requests, agenda, ..
        } = self;
        for request in requests.pending_of(class, kind) {
            agenda.ask(request);
        }
    }

    /// What is below `class`, a name, is not what it was: a class was put
    /// below it, or a class below it has a signature it had not.
    ///
    /// Each instance of the class that is made is to be given it: a request
    /// begins as the instance was handed back. One that is still being made
    /// is given it when it is asked.
    ///
    /// And where every class below has its signature now, whatever the
    /// class is asked for comes up: its instances, to be given what is
    /// below, and its signatures, which waited for that.
    fn instantiate(&mut self, class: ClassId) {
        for instance in self.requests.take_instances(class) {
            self.begin(class, instance);
        }
        if self.unsigned_below.is_none(class) {
            self.wake_requests_of(class, Kind::Instance);
            self.wake_requests_of(class, Kind::Signature);
        }
    }

    /// Begins a request of `class`, a name, which is pending as `beginning`,
    /// and puts it on the agenda.
    fn begin(&mut self, class: ClassId, beginning: Making<M::Instance>) {
        let request = self.requests.begin(class, beginning);
        self.agenda.begin(request);
    }

    /// Whether what is kept beside what it is found from is what is found,
    /// in each of what a solver keeps; whether each of them keeps something
    /// of exactly the ids that name a class; whether every reader of a
    /// class is pending; and whether every request that is pending comes up
    /// to be asked again.
    fn is_coherent(&mut self) -> bool {
        let Self {
            graph,
            nodes,
            members,
            requests,
            unsigned_below,
            agenda,
        } = self;
        let mut names = Vec::new();
        for id in graph.ids() {
            let is_name = graph.find(id) == id;
            let kept = [
                members.is_class(id),
                requests.is_class(id),
                unsigned_below.is_class(id),
                agenda.is_class(id),
            ];
            if kept != [is_name; 4] {
                return false;
            }
            if is_name {
                names.push(id);
            }
        }
        let is_value = |id: ClassId| matches!(nodes[id.index()], Node::Value(_));
        let is_signed = |class: ClassId| requests.has_signature(class);
        let is_pending = |request: &RequestId| requests.pending(*request).is_some();
        let mut readers = names.iter().flat_map(|class| agenda.readers(*class));
        // A request that is pending comes up again: it is in a place, or
        // its class changing puts it in one.
        let comes_up = |class: ClassId, kind: Kind| {
            let mut pending = requests.pending_of(class, kind);
            let readers = agenda.readers(class);
            pending.all(|request| !agenda.is_in_no_place(request) || readers.contains(&request))
        };
        let is_in_order =
            |class: &ClassId| comes_up(*class, Kind::Instance) && comes_up(*class, Kind::Signature);
        members.is_coherent(is_value)
            && unsigned_below.is_coherent(graph, &names, is_signed)
            && readers.all(is_pending)
            && names.iter().all(is_in_order)
            && requests.is_coherent(&names, |id| graph.find(id))
            && agenda.is_coherent(&names, |id| graph.find(id))
    }
}

/// The value `id`, the quotient of a class, was made as.
fn value<M>(nodes: &[Node<M>], id: ClassId) -> &M::Quotient
where
    M: TypeModel,
{
    match &nodes[id.index()] {
        Node::Value(value) => value,
        Node::Domain(_) => unreachable!("a quotient is a value"),
    }
}

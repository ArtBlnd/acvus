//! Solving a graph: making classes one, taking their quotients, and asking
//! the type system for what is not known to be one.
//!
//! # What a solver keeps
//!
//! The graph, what each id was made as, and four things of the classes,
//! each in a type of its own. Each of the four keeps, beside what it says,
//! something that could be found by going through it or through the graph,
//! so that nothing is gone through. It keeps the two together, and nothing
//! outside it writes either: see each for what holds of it.
//!
//! | | what it says | what it keeps so as to go through nothing |
//! |---|---|---|
//! | `Members` | the ids `decide` is still to be given of a class, and its quotient | how many ids, and how many of them values |
//! | `Requests` | the instances and the signatures that are asked for | those of each class, and how many of them are still being made |
//! | `Signed` | whether a class has a signature | how many classes below a class have none |
//! | `Agenda` | what is done again, and when | whether a class or a request is on its queue |
//!
//! # What happens to it
//!
//! Five things, each of them one function of this file. Each begins by
//! naming everything a solver keeps, and what the thing that happened does
//! not change it names as `_`: so this table is read off them, and something
//! more cannot be kept of each class without saying what each does to it.
//!
//! | | graph, nodes | members | requests | signed | agenda |
//! |---|---|---|---|---|---|
//! | `add`: an id is added | the id | a class of that id | a class with none | a class with none | a class |
//! | `union`: two classes are made one | one class, with the bounds of both | the ids of both | the requests of both | a signature if either had one; the counts above the two, and of the one class | what was kept of either |
//! | `flow`: a class is put below another | the bound | | | one more below the upper | |
//! | `take`, `take_alone`: a quotient is taken | the id that is the quotient | that id alone | | | |
//! | `sign`: a signature is made | | | the request is made | a signature; the counts above | |
//!
//! # What follows
//!
//! What follows from each comes after that in the function, and is that
//! something is done again: a request is begun, or a class or a request is
//! put on the agenda. It is all done by the functions after those five.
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
mod signed;

use agenda::Agenda;
use members::Members;
use requests::{Kind, RequestId, Requests};
use signed::Signed;

use crate::graph::{ClassId, Graph, Merged};
use crate::model::{Node, Same, Stage, TypeModel};

/// A graph of the ids a type system `M` made, and what solving it has come
/// to.
///
/// It is built with [`Solver::domain`] and [`Solver::value`], which add ids;
/// [`Solver::same`], which makes two classes one; and [`Solver::flow`],
/// which puts a class below another. Whoever builds it makes one class of
/// whatever it knows to be one type: only what is not known to be one is
/// left to the type system to find.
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
/// - **Instantiating.** A class that classes are below is an instance of
///   them. [`TypeModel::instantiate`] is asked once each of them has its
///   signature, and what it says holds of a set of classes makes them one
///   class, which is decided with it.
/// - **Generalizing.** A class that is below a class has its signature made
///   by [`TypeModel::generalize`], once.
///
/// A quotient goes one way: a class has none, then a value, and, if a value
/// that is not that value is made one with it, whatever `decide` says of the
/// two, which is a failure.
///
/// # What is asked, and when
///
/// Classes that are to be decided and requests that are to be asked are on
/// an agenda, and classes are taken first: a request is asked about
/// quotients that are taken. A request that is not ready records the
/// classes it read, and is put on the agenda again when one of them is made
/// one with another or has its quotient taken.
///
/// When the agenda is empty, classes that are being instantiated and are
/// below one another are made one class: being below is an order. When
/// there are none, the graph is a fixpoint of inferring, and what rests is
/// asked in [`Stage::Fixpoint`]: see there. Solving ends when that changes
/// nothing.
///
/// # What it costs
///
/// Making two classes one costs the bounds the lighter is an end of, and the
/// requests that read either. An id is given to `decide` once. A request is
/// asked once for each time a class it read changed, and whether everything
/// below a class has its signature is a count.
///
/// Every change is one of: two classes are made one, which happens fewer
/// times than there are ids; a quotient is taken, which a class has done to
/// it at most once for each value that comes into it; a signature is made,
/// once for each class it is asked of. A request is asked only after one of
/// these, so solving ends if each request asks for finitely many ids.
pub struct Solver<M>
where
    M: TypeModel,
{
    graph: Graph,
    /// What each id was made as. It is written once, when the id is added.
    nodes: Vec<Node<M>>,
    members: Members,
    requests: Requests<M::Instance, M::Signature>,
    signed: Signed,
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
            signed: Signed::default(),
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
                || self.decide_at_fixpoint(context);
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
                self.decide(class, None, Stage::Infer, context);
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
            signed,
            agenda,
        } = self;
        let id = graph.add();
        members.add(id, matches!(node, Node::Value(_)));
        nodes.push(node);
        requests.add(id);
        signed.add(id);
        agenda.add(id);

        self.redecide(id);
        id
    }

    /// The classes of `a` and `b` are made one class; says whether they
    /// were two.
    ///
    /// It costs what the lighter of the two is an end of, as
    /// [`Graph::union`] does, and the readers and the requests of both.
    /// Where one of the two has a signature that classes above the other
    /// have not been given, it costs those classes too: each is to
    /// instantiate it, as when a signature is made.
    fn union(&mut self, a: ClassId, b: ClassId) -> bool {
        let Self {
            graph,
            nodes: _,
            members,
            requests,
            signed,
            agenda,
        } = self;
        let merged = graph.union(a, b, |graph, merged| signed.merge(graph, merged));
        let Some((merged, signed_for)) = merged else {
            return false;
        };
        members.merge(merged);
        requests.merge(merged);
        let readers = agenda.merge(merged);

        let Merged { into, .. } = merged;
        self.redecide(into);
        if self.requests.is_instantiating(into) {
            self.agenda.rebound(into);
        }
        for request in readers {
            self.wake(request);
        }
        for upper in signed_for {
            self.instantiate(upper);
        }
        // A signature is made of a class that is instantiated.
        let is_instantiating = self.requests.is_instantiating(into);
        let next = if is_instantiating {
            Kind::Instance
        } else {
            Kind::Signature
        };
        self.wake_requests_of(into, next);
        true
    }

    /// The class of `lower` is put below the class of `upper`: the upper is
    /// an instance of the lower, which is generalized for it.
    pub fn flow(&mut self, lower: ClassId, upper: ClassId) {
        let Self {
            graph,
            nodes: _,
            members: _,
            requests: _,
            signed,
            agenda: _,
        } = self;
        let (lower, upper) = (graph.find(lower), graph.find(upper));
        if !graph.put_below(lower, upper) {
            return;
        }
        signed.put_below(lower, upper);

        self.agenda.rebound(upper);
        if !self.signed.is_signed(lower) && !self.requests.is_generalizing(lower) {
            self.begin(lower, Kind::Signature);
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
            signed: _,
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
            signed: _,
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
            signed,
            agenda: _,
        } = self;
        let class = graph.find(requests.class(request));
        requests.signature_made(request, class, signature);
        signed.sign(graph, class);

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

    /// Puts `request` on the agenda, if it is pending.
    fn wake(&mut self, request: RequestId) {
        if self.requests.pending(request).is_some() {
            self.agenda.ask(request);
        }
    }

    /// Puts the requests of `class`, a name, that are pending and for
    /// `kind` on the agenda, and says whether there is one.
    fn wake_requests_of(&mut self, class: ClassId, kind: Kind) -> bool {
        let Self {
            requests, agenda, ..
        } = self;
        let mut is_one = false;
        for request in requests.pending_of(class, kind) {
            agenda.ask(request);
            is_one = true;
        }
        is_one
    }

    /// Has `class`, a name, instantiate what is below it: the instances it
    /// is being made as are asked again, and where none is pending, one is
    /// begun.
    ///
    /// An instance that has answered is not asked again, and while what it
    /// answered is being applied its class is still being instantiated: so
    /// what comes below the class by then is for an instance that begins.
    fn instantiate(&mut self, class: ClassId) {
        let is_asked =
            self.requests.is_instantiating(class) && self.wake_requests_of(class, Kind::Instance);
        if !is_asked {
            self.begin(class, Kind::Instance);
        }
    }

    /// Begins a request of `class`, a name, for `kind`, and puts it on the
    /// agenda.
    fn begin(&mut self, class: ClassId, kind: Kind) {
        let request = self.requests.begin(class, kind);
        self.agenda.begin(request);
    }

    /// Whether what is kept beside what it is counted from is what is
    /// counted, in each of what a solver keeps, and whether each of them
    /// keeps something of exactly the ids that name a class.
    fn is_coherent(&mut self) -> bool {
        let Self {
            graph,
            nodes,
            members,
            requests,
            signed,
            agenda,
        } = self;
        let mut names = Vec::new();
        for id in graph.ids() {
            let is_name = graph.find(id) == id;
            let kept = [
                members.is_class(id),
                requests.is_class(id),
                signed.is_class(id),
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
        let has_signature = |class: ClassId| requests.signatures(class).next().is_some();
        members.is_coherent(is_value)
            && signed.is_coherent(graph, &names, has_signature)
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

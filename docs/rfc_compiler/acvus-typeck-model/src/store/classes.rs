//! The classes: a graph whose nodes are equivalence classes of ids, kept as a
//! [`Class`] declares it.
//!
//! What is given the classes is facts: that a node is, that a record is in a
//! node, that an edge of a relation goes from a node to another, and every fact
//! of another recording, under new ids. The classes are the least state that
//! holds every fact given and is closed under the laws of the relations
//! ([`Law`]). That state is one, as the states closed under the laws are closed
//! under intersection, so it depends on neither the order the facts are given
//! in nor how often each is given.
//!
//! Facts are given in two places and no other. Before anything is decided they
//! are given a [`Recording`]. Once it is finished, the classes take them only
//! as what a decision gives ([`Effects`]), with that decision.
//!
//! Nothing of a node is read while it is in the classes. A node waits on the
//! nodes the paths of [`Class::WAITS`] lead to, and the nodes that wait on one
//! another are one group. [`Classes::decide`] takes a group whose members wait
//! on nothing undecided outside it, hands it out, and puts back a decision of
//! each member and the facts those decisions give, in one step: no state lies
//! between a group taken and the group decided, nor between a decision and what
//! it gives.
//!
//! What a node is handed, and so all its decision is of, is its record, the
//! edges it waits along, and the decisions of the nodes they lead to. It is
//! handed no edge it does not wait along: such an edge bears on nothing of it.
//! And what it is handed stays as it was handed. Once a node is decided, and
//! while it is being decided, no record is given it, no edge comes to be one
//! it waits along, none of those is given a label, and it is made one with no
//! node: the classes stop where a fact would do any of these. So a node is
//! decided once, and its decision is as it was put. What a node waits on only
//! keeps it from being taken before what reaches it has: where that is declared
//! wrong, the classes stop, and decide nothing wrongly.
//!
//! This is the definition, computed as it is stated: every law is looked for
//! over all the edges, every group over all the nodes, and what the decided
//! nodes wait along after every fact a decision gives.

use std::collections::btree_map::Entry as MapEntry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::mem;

use crate::primitive::id::{Arena, Id, Mint};

/// What two of a kind become where they are found to be of one thing.
///
/// `join` is associative, commutative and idempotent, and reads nothing besides
/// the two. It never fails: where the two disagree, the disagreement is what
/// they become.
pub trait Join {
    fn join(&mut self, other: Self);
}

/// The shapes of a relation's edges that make nodes one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Law {
    /// An edge makes its two ends one.
    pub edge: bool,
    /// Two edges of one key from one node make their targets one.
    pub key: bool,
    /// The edges of a cycle make every node on it one.
    pub cycle: bool,
}

/// The end of an edge a step goes to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Toward {
    Source,
    Target,
}

/// One step of a path: along an edge of `relation`, to the end `toward` names.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Step<R> {
    pub relation: R,
    pub toward: Toward,
}

/// The record of one node, and with it what the classes are a graph of: the
/// relations, their laws, and what waits on what.
///
/// The record of a node is the join of every record given it, and `default` is
/// the record of a node given none. A record names no node: what relates two
/// nodes is an edge.
pub trait Class: Join + Default + Clone + Eq + fmt::Debug {
    /// What a node is decided as. It is put once, and joined with nothing.
    type Decision: Clone + Eq + fmt::Debug;
    type Relation: Copy + Ord + fmt::Debug + 'static;
    /// What tells the edges of one relation from one node apart.
    type Key: Clone + Ord + fmt::Debug;
    /// What an edge holds: the join of every label it was given with.
    type Label: Join + Clone + Eq + fmt::Debug;

    /// The paths a node waits along: it waits on every node a path leads to
    /// from it. Every way by which something that bears on a node's decision
    /// may reach the node is among them: a node is handed the edges of these
    /// paths and no other, and once it is decided no edge comes to be of them.
    const WAITS: &'static [&'static [Step<Self::Relation>]];

    fn law(relation: Self::Relation) -> Law;
}

/// How what is recorded of `Source` is made anew among the classes of `Self`.
///
/// `record` and `label` keep joins: the image of a join is the join of the
/// images, under one context. `relation` gives a relation of the same law, and
/// `key` gives two keys one image only where they are one key.
pub trait Lift<Source>: Class
where
    Source: Class,
{
    /// What one embedding is made with, the same for every node of it.
    type Context;

    fn record(record: &Source, context: &Self::Context) -> Self;
    fn relation(relation: Source::Relation) -> Self::Relation;
    fn key(key: &Source::Key) -> Self::Key;
    fn label(label: &Source::Label, context: &Self::Context) -> Self::Label;
}

/// A node of the classes of `C`, as a handle. Once nodes are made one, several
/// handles name one node.
pub struct Node<C> {
    index: u32,
    class: PhantomData<fn() -> C>,
}

// Written out: a derive would ask each of these of `C`, which a handle holds
// none of.
impl<C> Clone for Node<C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C> Copy for Node<C> {}

impl<C> PartialEq for Node<C> {
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index
    }
}

impl<C> Eq for Node<C> {}

impl<C> PartialOrd for Node<C> {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<C> Ord for Node<C> {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.index.cmp(&other.index)
    }
}

impl<C> Hash for Node<C> {
    fn hash<H>(&self, state: &mut H)
    where
        H: Hasher,
    {
        self.index.hash(state);
    }
}

impl<C> fmt::Debug for Node<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Node({})", self.index)
    }
}

impl<C> Id for Node<C> {
    fn mint(index: u32, _: Mint) -> Self {
        Self {
            index,
            class: PhantomData,
        }
    }

    fn index(self) -> usize {
        self.index as usize
    }
}

/// An edge by what tells it from every other: its relation, its source, its
/// key and its target.
type EdgeKey<C> = (<C as Class>::Relation, Node<C>, <C as Class>::Key, Node<C>);

/// Where a node is in its one way from recorded to decided.
#[derive(Clone, Debug)]
enum State<C>
where
    C: Class,
{
    /// In the classes, to be decided.
    Open,
    /// Handed out by the [`Classes::decide`] that is deciding it.
    Taken,
    Decided(C::Decision),
}

#[derive(Clone, Debug)]
struct Entry<C>
where
    C: Class,
{
    /// What was given the node. It leaves when the node is taken.
    record: C,
    state: State<C>,
}

/// The node itself where the handle is its root, or the handle it was made one
/// with.
#[derive(Clone, Debug)]
enum Slot<C>
where
    C: Class,
{
    Root(Entry<C>),
    Link(Node<C>),
}

/// The nodes and the edges, closed under the laws: what a recording holds, and
/// the classes after it.
#[derive(Clone, Debug)]
struct Graph<C>
where
    C: Class,
{
    slots: Arena<Node<C>, Slot<C>>,
    /// Every edge, between roots.
    edges: BTreeMap<EdgeKey<C>, C::Label>,
}

/// Every node `next` leads to from `start`, in any number of steps and at
/// least one. `start` is among them only where it is led back to.
fn reach<N, F, I>(start: N, mut next: F) -> BTreeSet<N>
where
    N: Copy + Ord,
    F: FnMut(N) -> I,
    I: IntoIterator<Item = N>,
{
    let mut found = BTreeSet::new();
    let mut stack: Vec<N> = next(start).into_iter().collect();
    while let Some(node) = stack.pop() {
        if found.insert(node) {
            stack.extend(next(node));
        }
    }
    found
}

/// The edges of each relation at each node.
type Leads<C> = BTreeMap<(<C as Class>::Relation, Node<C>), BTreeSet<EdgeKey<C>>>;

/// The edges by the end a step leaves from.
struct Steps<C>
where
    C: Class,
{
    /// Those that leave the node.
    to_target: Leads<C>,
    /// Those that come to the node.
    to_source: Leads<C>,
}

/// What a node waits along: the edges of the paths of [`Class::WAITS`] from
/// it, and the nodes they lead to.
struct Along<C>
where
    C: Class,
{
    /// Every edge a path goes along from the node, whether or not the path
    /// goes on from the end of it: an edge that comes to lie further along is
    /// one more of these.
    edges: BTreeSet<EdgeKey<C>>,
    /// Where the paths lead, the node itself left out: what it waits on.
    ends: BTreeSet<Node<C>>,
}

impl<C> Steps<C>
where
    C: Class,
{
    fn of(edges: &BTreeMap<EdgeKey<C>, C::Label>) -> Self {
        let mut steps = Self {
            to_target: BTreeMap::new(),
            to_source: BTreeMap::new(),
        };
        for edge in edges.keys() {
            let (relation, source, _, target) = edge;
            steps.to_target.entry((*relation, *source)).or_default().insert(edge.clone());
            steps.to_source.entry((*relation, *target)).or_default().insert(edge.clone());
        }
        steps
    }

    fn along(&self, node: Node<C>) -> Along<C> {
        let mut along = Along {
            edges: BTreeSet::new(),
            ends: BTreeSet::new(),
        };
        for path in C::WAITS {
            let mut at = BTreeSet::from([node]);
            for step in *path {
                let mut next = BTreeSet::new();
                for from in &at {
                    let leaving = match step.toward {
                        Toward::Target => self.to_target.get(&(step.relation, *from)),
                        Toward::Source => self.to_source.get(&(step.relation, *from)),
                    };
                    for edge in leaving.into_iter().flatten() {
                        along.edges.insert(edge.clone());
                        next.insert(match step.toward {
                            Toward::Target => edge.3,
                            Toward::Source => edge.1,
                        });
                    }
                }
                at = next;
            }
            along.ends.extend(at);
        }
        along.ends.remove(&node);
        along
    }

    /// The nodes `node` waits on.
    fn waited(&self, node: Node<C>) -> BTreeSet<Node<C>> {
        self.along(node).ends
    }
}

impl<C> Graph<C>
where
    C: Class,
{
    fn new() -> Self {
        Self {
            slots: Arena::default(),
            edges: BTreeMap::new(),
        }
    }

    fn add(&mut self) -> Node<C> {
        self.slots.push(Slot::Root(Entry {
            record: C::default(),
            state: State::Open,
        }))
    }

    /// # Panics
    ///
    /// Panics where the node is decided, or is being decided: its decision is
    /// of the record it was taken with.
    fn join(&mut self, node: Node<C>, record: C) {
        let root = self.find(node);
        let entry = self.entry_mut(root);
        assert!(matches!(entry.state, State::Open), "{root:?} is decided, and is given a record");
        entry.record.join(record);
    }

    fn relate(&mut self, relation: C::Relation, source: Node<C>, key: C::Key, target: Node<C>, label: C::Label) {
        let edge = (relation, self.find(source), key, self.find(target));
        self.insert(edge, label);
        self.close();
    }

    /// # Panics
    ///
    /// Panics where a relation is lifted to one of another law.
    fn embed<S>(&mut self, source: &Graph<S>, context: &<C as Lift<S>>::Context) -> Embedding<S, C>
    where
        S: Class,
        C: Lift<S>,
    {
        let mut made = BTreeMap::new();
        for (root, entry) in source.roots() {
            let node = self.add();
            self.join(node, <C as Lift<S>>::record(&entry.record, context));
            made.insert(root, node);
        }
        for ((relation, from, key, to), label) in &source.edges {
            let lifted = <C as Lift<S>>::relation(*relation);
            assert!(S::law(*relation) == C::law(lifted), "{relation:?} is lifted to {lifted:?}, of another law");
            let edge = (lifted, made[from], <C as Lift<S>>::key(key), made[to]);
            self.insert(edge, <C as Lift<S>>::label(label, context));
        }
        // Nothing is made one here where the lift is as `Lift` states it. The
        // graph is closed whatever it is.
        self.close();
        Embedding {
            made: source.slots.iter().map(|(node, _)| made[&source.find(node)]).collect(),
            source: PhantomData,
        }
    }

    /// Makes nodes one until no law asks for more.
    fn close(&mut self) {
        while let Some((one, other)) = self.asked() {
            self.unite(one, other);
        }
    }

    /// Two nodes a law makes one that are not one yet.
    fn asked(&self) -> Option<(Node<C>, Node<C>)> {
        let mut before: Option<&EdgeKey<C>> = None;
        for edge in self.edges.keys() {
            let (relation, source, key, target) = edge;
            let law = C::law(*relation);
            if law.edge && source != target {
                return Some((*source, *target));
            }
            // The edges are in order, so those of one relation, one source and
            // one key lie side by side.
            if let Some((before_relation, before_source, before_key, before_target)) = before
                && law.key
                && (before_relation, before_source, before_key) == (relation, source, key)
            {
                return Some((*before_target, *target));
            }
            before = Some(edge);
        }
        let steps = Steps::of(&self.edges);
        for (relation, source, _, target) in self.edges.keys() {
            let along = |from: Node<C>| steps.to_target.get(&(*relation, from)).into_iter().flatten().map(|edge| edge.3);
            if C::law(*relation).cycle && source != target && reach(*target, along).contains(source) {
                return Some((*source, *target));
            }
        }
        None
    }

    /// Makes the nodes at the roots `one` and `other` one. Of the two the
    /// smaller is kept as the root, and the other links to it.
    ///
    /// # Panics
    ///
    /// Panics where either is decided, or is being decided: it would have what
    /// the other has, which its decision is not of.
    fn unite(&mut self, one: Node<C>, other: Node<C>) {
        for (node, with) in [(one, other), (other, one)] {
            assert!(matches!(self.entry(node).state, State::Open), "{node:?} is decided, and is made one with {with:?}");
        }
        let (kept, gone) = (one.min(other), one.max(other));
        let Slot::Root(left) = mem::replace(self.slots.get_mut(gone), Slot::Link(kept)) else {
            unreachable!("{gone:?} is a root");
        };
        self.entry_mut(kept).record.join(left.record);
        for ((relation, source, key, target), label) in mem::take(&mut self.edges) {
            let moved = |end: Node<C>| if end == gone { kept } else { end };
            self.insert((relation, moved(source), key, moved(target)), label);
        }
    }

    /// Holds `edge`, with `label` joined into the label it has.
    fn insert(&mut self, edge: EdgeKey<C>, label: C::Label) {
        match self.edges.entry(edge) {
            MapEntry::Occupied(mut held) => held.get_mut().join(label),
            MapEntry::Vacant(free) => {
                free.insert(label);
            }
        }
    }

    fn find(&self, mut node: Node<C>) -> Node<C> {
        while let Slot::Link(next) = self.slots.get(node) {
            node = *next;
        }
        node
    }

    fn roots(&self) -> impl Iterator<Item = (Node<C>, &Entry<C>)> {
        self.slots.iter().filter_map(|(node, slot)| match slot {
            Slot::Root(entry) => Some((node, entry)),
            Slot::Link(_) => None,
        })
    }

    fn entry(&self, root: Node<C>) -> &Entry<C> {
        let Slot::Root(entry) = self.slots.get(root) else {
            unreachable!("{root:?} is not a root");
        };
        entry
    }

    fn entry_mut(&mut self, root: Node<C>) -> &mut Entry<C> {
        let Slot::Root(entry) = self.slots.get_mut(root) else {
            unreachable!("{root:?} is not a root");
        };
        entry
    }

    /// `edges`, each with the label it has.
    fn labelled(&self, edges: BTreeSet<EdgeKey<C>>) -> BTreeMap<EdgeKey<C>, C::Label> {
        edges.into_iter().map(|edge| (edge.clone(), self.edges[&edge].clone())).collect()
    }

    fn decided(&self, root: Node<C>) -> Option<&C::Decision> {
        match &self.entry(root).state {
            State::Decided(decision) => Some(decision),
            State::Open | State::Taken => None,
        }
    }
}

/// The facts given before anything is decided.
#[derive(Clone, Debug)]
pub struct Recording<C>
where
    C: Class,
{
    graph: Graph<C>,
}

// Written out, as a derive would ask a class to have a default for an empty
// arena.
impl<C> Default for Recording<C>
where
    C: Class,
{
    fn default() -> Self {
        Self { graph: Graph::new() }
    }
}

impl<C> Recording<C>
where
    C: Class,
{
    /// Makes a node, given no record.
    pub fn add(&mut self) -> Node<C> {
        self.graph.add()
    }

    /// Gives `node` the record `record`.
    pub fn join(&mut self, node: Node<C>, record: C) {
        self.graph.join(node, record);
    }

    /// Gives the relation `relation` an edge from `source` to `target`, of the
    /// key `key`, with `label`.
    ///
    /// Making two nodes one is this, of a relation whose law is that an edge
    /// makes its ends one: the label is kept on the node, as what made it one.
    pub fn relate(&mut self, relation: C::Relation, source: Node<C>, key: C::Key, target: Node<C>, label: C::Label) {
        self.graph.relate(relation, source, key, target, label);
    }

    /// Makes every node of `source` anew, with its record, its edges and their
    /// labels as `C` lifts them under `context`, and returns which node each
    /// was made as. What is made is the facts of `source` given once more under
    /// new ids: the nodes made are one where those of `source` are, and are one
    /// with no node that was here.
    ///
    /// # Panics
    ///
    /// Panics where a relation is lifted to one of another law.
    pub fn embed<S>(&mut self, source: &Recording<S>, context: &<C as Lift<S>>::Context) -> Embedding<S, C>
    where
        S: Class,
        C: Lift<S>,
    {
        self.graph.embed(&source.graph, context)
    }

    /// The classes of what was recorded. From here on they are given a fact
    /// only by a decision.
    pub fn finish(self) -> Classes<C> {
        Classes { graph: self.graph }
    }
}

/// The classes, once what the text gives is recorded: each node is decided
/// once, a group at a time.
#[derive(Clone, Debug)]
pub struct Classes<C>
where
    C: Class,
{
    graph: Graph<C>,
}

impl<C> Classes<C>
where
    C: Class,
{
    /// Decides one group: undecided nodes that wait on one another, and on
    /// nothing undecided besides. `by` is handed the group, which is all that
    /// its members wait along, and gives what each member is decided as, by the
    /// member's node, and the facts those decisions give. The decisions and the
    /// facts are in the classes together when this returns. Returns false where
    /// every node is decided, and `by` is then not called.
    ///
    /// Where a node is undecided, a group is decided: the groups wait on one
    /// another in no cycle, so one of them waits on none.
    ///
    /// # Panics
    ///
    /// Panics where `by` gives no decision of a member, or a decision of a
    /// node that is no member; and where a fact it gives would give a record to
    /// a node that is decided or is a member, give such a node an edge to wait
    /// along or a label on one it waits along, or make it one with another
    /// node.
    pub fn decide<F>(&mut self, by: F) -> bool
    where
        F: FnOnce(&Group<C>, &mut Effects<'_, C>) -> BTreeMap<Node<C>, C::Decision>,
    {
        let steps = Steps::of(&self.graph.edges);
        let Some(members) = self.due(&steps) else {
            assert!(self.graph.roots().all(|(root, _)| self.graph.decided(root).is_some()), "a node is undecided, and no group is due");
            return false;
        };
        let (mut along, mut read) = (BTreeSet::new(), BTreeSet::new());
        for member in &members {
            let of_member = steps.along(*member);
            along.extend(of_member.edges);
            read.extend(of_member.ends.into_iter().filter(|on| !members.contains(on)));
        }
        let waited = read
            .into_iter()
            .map(|on| (on, self.graph.decided(on).expect("what a group that is due waits on outside it is decided").clone()))
            .collect();
        let edges = self
            .graph
            .labelled(along)
            .into_iter()
            .map(|((relation, source, key, target), label)| Edge {
                relation,
                source,
                key,
                target,
                label,
            })
            .collect();
        let taken = members.iter().map(|node| {
            let entry = self.graph.entry_mut(*node);
            entry.state = State::Taken;
            Member {
                node: *node,
                record: mem::take(&mut entry.record),
            }
        });
        let group = Group {
            members: taken.collect(),
            edges,
            waited,
        };
        // What each node that is decided, or is a member, waits along: what it
        // was handed, which stays as it is from here on.
        let decided: Vec<Node<C>> = self.graph.roots().filter(|(_, entry)| !matches!(entry.state, State::Open)).map(|(root, _)| root).collect();
        let held = decided.into_iter().map(|root| (root, self.graph.labelled(steps.along(root).edges))).collect();
        let mut effects = Effects {
            graph: &mut self.graph,
            held,
        };
        let mut decisions = by(&group, &mut effects);
        for member in &group.members {
            let Some(decision) = decisions.remove(&member.node) else {
                panic!("{:?} is taken, and is not decided", member.node);
            };
            self.graph.entry_mut(member.node).state = State::Decided(decision);
        }
        assert!(decisions.is_empty(), "{:?} are decided, and were not taken", decisions.keys());
        true
    }

    /// Everything the classes hold, to be looked at. It names a node by a
    /// number, which no operation takes.
    pub fn snapshot(&self) -> Snapshot<C> {
        let mut nodes: BTreeMap<usize, Seen<C>> = self
            .graph
            .roots()
            .map(|(root, entry)| {
                let seen = Seen {
                    ids: Vec::new(),
                    record: entry.record.clone(),
                    decision: self.graph.decided(root).cloned(),
                };
                (root.index(), seen)
            })
            .collect();
        for (node, _) in self.graph.slots.iter() {
            nodes.get_mut(&self.graph.find(node).index()).expect("a root is a node").ids.push(node.index());
        }
        let edges = self
            .graph
            .edges
            .iter()
            .map(|((relation, source, key, target), label)| SeenEdge {
                relation: *relation,
                source: source.index(),
                key: key.clone(),
                target: target.index(),
                label: label.clone(),
            })
            .collect();
        Snapshot { nodes, edges }
    }

    /// The group that is due, the first in the order of the roots.
    fn due(&self, steps: &Steps<C>) -> Option<BTreeSet<Node<C>>> {
        let decided = |node: Node<C>| self.graph.decided(node).is_some();
        // What an undecided node still waits on.
        let pending = |from: Node<C>| steps.waited(from).into_iter().filter(|on| !decided(*on));
        for (node, _) in self.graph.roots() {
            if decided(node) {
                continue;
            }
            let group: BTreeSet<Node<C>> = reach(node, pending)
                .into_iter()
                .filter(|other| reach(*other, pending).contains(&node))
                .chain([node])
                .collect();
            let ready = group.iter().all(|member| steps.waited(*member).into_iter().all(|on| group.contains(&on) || decided(on)));
            if ready {
                return Some(group);
            }
        }
        None
    }
}

/// The facts a decision gives: what [`Classes::decide`] puts in the classes
/// with the decisions of the group it is deciding.
pub struct Effects<'a, C>
where
    C: Class,
{
    graph: &'a mut Graph<C>,
    /// The edges each node that is decided, or is a member of the group, waits
    /// along, with their labels, as they were when the group was taken.
    held: BTreeMap<Node<C>, BTreeMap<EdgeKey<C>, C::Label>>,
}

impl<C> Effects<'_, C>
where
    C: Class,
{
    /// Makes a node, given no record.
    pub fn add(&mut self) -> Node<C> {
        self.graph.add()
    }

    /// Gives `node` the record `record`.
    ///
    /// # Panics
    ///
    /// Panics where the node is decided, or is a member of the group.
    pub fn join(&mut self, node: Node<C>, record: C) {
        self.graph.join(node, record);
    }

    /// Gives the relation `relation` an edge from `source` to `target`, of the
    /// key `key`, with `label`.
    ///
    /// # Panics
    ///
    /// Panics where the edge, or what the laws make one by it, gives a node
    /// that is decided or is a member of the group an edge to wait along or a
    /// label on one it waits along, or makes it one with another node.
    pub fn relate(&mut self, relation: C::Relation, source: Node<C>, key: C::Key, target: Node<C>, label: C::Label) {
        self.graph.relate(relation, source, key, target, label);
        self.hold();
    }

    /// Makes every node of `source` anew, as [`Recording::embed`] does.
    ///
    /// # Panics
    ///
    /// Panics where a relation is lifted to one of another law.
    pub fn embed<S>(&mut self, source: &Recording<S>, context: &<C as Lift<S>>::Context) -> Embedding<S, C>
    where
        S: Class,
        C: Lift<S>,
    {
        let embedding = self.graph.embed(&source.graph, context);
        self.hold();
        embedding
    }

    /// Stops where a node that is decided, or is a member of the group, does not
    /// wait along the edges it waited along when the group was taken, each as
    /// it was then.
    fn hold(&self) {
        let steps = Steps::of(&self.graph.edges);
        for (node, held) in &self.held {
            // The ends of an edge are named by their roots, and an end that is
            // not decided may have been made one with another node since.
            let mut before: BTreeMap<EdgeKey<C>, C::Label> = BTreeMap::new();
            for ((relation, source, key, target), label) in held {
                let edge = (*relation, self.graph.find(*source), key.clone(), self.graph.find(*target));
                match before.entry(edge) {
                    MapEntry::Occupied(mut one) => one.get_mut().join(label.clone()),
                    MapEntry::Vacant(free) => {
                        free.insert(label.clone());
                    }
                }
            }
            for (edge, label) in self.graph.labelled(steps.along(*node).edges) {
                match before.get(&edge) {
                    None => panic!("{node:?} is decided, and comes to wait along {edge:?}"),
                    Some(held) if *held != label => panic!("{node:?} is decided, and {edge:?}, which it waits along, is given a label"),
                    Some(_) => {}
                }
            }
        }
    }
}

/// Which node of the classes of `C` each node recorded of `S` was made as, by
/// one embedding.
pub struct Embedding<S, C> {
    made: Vec<Node<C>>,
    source: PhantomData<fn(S)>,
}

impl<S, C> Embedding<S, C> {
    pub fn of(&self, node: Node<S>) -> Node<C> {
        self.made[node.index()]
    }
}

/// What [`Classes::decide`] hands out: the members of one group, the edges
/// they wait along, and the decisions of what those lead to. It is all a
/// decision of a member is made of.
pub struct Group<C>
where
    C: Class,
{
    members: Vec<Member<C>>,
    edges: Vec<Edge<C>>,
    waited: BTreeMap<Node<C>, C::Decision>,
}

/// One node of a group.
pub struct Member<C>
where
    C: Class,
{
    pub node: Node<C>,
    /// Everything the node was given.
    pub record: C,
}

pub struct Edge<C>
where
    C: Class,
{
    pub relation: C::Relation,
    pub source: Node<C>,
    pub key: C::Key,
    pub target: Node<C>,
    pub label: C::Label,
}

impl<C> Group<C>
where
    C: Class,
{
    pub fn members(&self) -> &[Member<C>] {
        &self.members
    }

    /// Every edge a member waits along, each once: the edges of the paths of
    /// [`Class::WAITS`] from it. An edge that has a member as an end and is of
    /// none of them is not among these.
    pub fn edges(&self) -> &[Edge<C>] {
        &self.edges
    }

    /// What `node` is decided as, where a member waits on it and it is no
    /// member. Of a node no member waits on, nothing is told, decided or not.
    pub fn waited(&self, node: Node<C>) -> Option<&C::Decision> {
        self.waited.get(&node)
    }
}

/// The classes as [`Classes::snapshot`] gives them: each node by the least
/// number among its handles, and every edge.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Snapshot<C>
where
    C: Class,
{
    pub nodes: BTreeMap<usize, Seen<C>>,
    pub edges: Vec<SeenEdge<C>>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Seen<C>
where
    C: Class,
{
    /// The number of every handle that names the node.
    pub ids: Vec<usize>,
    /// What the node was given, where it is not decided yet.
    pub record: C,
    pub decision: Option<C::Decision>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct SeenEdge<C>
where
    C: Class,
{
    pub relation: C::Relation,
    pub source: usize,
    pub key: C::Key,
    pub target: usize,
    pub label: C::Label,
}

impl<C> Snapshot<C>
where
    C: Class,
{
    /// The node the handle of number `id` names.
    pub fn node(&self, id: usize) -> &Seen<C> {
        self.nodes.values().find(|seen| seen.ids.contains(&id)).expect("the number is of a handle of the classes")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A set of words, as a record, a label and a decision alike.
    #[derive(Clone, Default, PartialEq, Eq, Debug)]
    struct Words(BTreeSet<&'static str>);

    impl Join for Words {
        fn join(&mut self, other: Self) {
            self.0.extend(other.0);
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
    enum Relation {
        /// The two ends are one node.
        Same,
        /// The source has the target as its part of the key.
        Part,
        /// The source is a lower bound of the target.
        Enter,
        /// The source, a rule not applied yet, will give the parts of the target
        /// what bears on their decisions.
        Guards,
        /// The source, a rule not applied yet, is applied by what the target is
        /// decided as.
        Reads,
    }

    const fn step(relation: Relation, toward: Toward) -> Step<Relation> {
        Step { relation, toward }
    }

    impl Class for Words {
        type Decision = Words;
        type Relation = Relation;
        type Key = &'static str;
        type Label = Words;

        const WAITS: &'static [&'static [Step<Relation>]] = &[
            // A part waits on what has it.
            &[step(Relation::Part, Toward::Source)],
            // A part waits on each rule that guards what has it.
            &[step(Relation::Part, Toward::Source), step(Relation::Guards, Toward::Source)],
            // A class waits on its lower bounds.
            &[step(Relation::Enter, Toward::Source)],
            // A rule waits on what it reads.
            &[step(Relation::Reads, Toward::Target)],
        ];

        fn law(relation: Relation) -> Law {
            Law {
                edge: relation == Relation::Same,
                key: relation == Relation::Part,
                cycle: relation == Relation::Enter,
            }
        }
    }

    /// What is recorded made anew among its own kind, each record given the
    /// context as one more word.
    impl Lift<Words> for Words {
        type Context = &'static str;

        fn record(record: &Words, context: &&'static str) -> Words {
            let mut record = record.clone();
            record.0.insert(*context);
            record
        }

        fn relation(relation: Relation) -> Relation {
            relation
        }

        fn key(key: &&'static str) -> &'static str {
            key
        }

        fn label(label: &Words, _: &&'static str) -> Words {
            label.clone()
        }
    }

    fn words<const N: usize>(of: [&'static str; N]) -> Words {
        Words(BTreeSet::from(of))
    }

    fn nodes<const N: usize>(recording: &mut Recording<Words>) -> [Node<Words>; N] {
        std::array::from_fn(|_| recording.add())
    }

    /// What is recorded, to be looked at.
    fn seen(recording: &Recording<Words>) -> Snapshot<Words> {
        recording.clone().finish().snapshot()
    }

    /// Every member decided as `head`.
    fn each(group: &Group<Words>, head: &'static str) -> BTreeMap<Node<Words>, Words> {
        group.members().iter().map(|member| (member.node, words([head]))).collect()
    }

    /// Decides the group that is due as `head`, giving nothing more. Returns
    /// its members, or none where every node is decided.
    fn decide(classes: &mut Classes<Words>, head: &'static str) -> Option<Vec<Node<Words>>> {
        let mut members = Vec::new();
        let decided = classes.decide(|group, _| {
            members = group.members().iter().map(|member| member.node).collect();
            each(group, head)
        });
        decided.then_some(members)
    }

    #[derive(Clone, Copy, Debug)]
    enum Fact {
        Join(usize, &'static str),
        Relate(Relation, usize, &'static str, usize, &'static str),
    }

    /// What `count` nodes given `facts` in order are.
    fn given(count: usize, facts: &[Fact]) -> Snapshot<Words> {
        let mut recording = Recording::<Words>::default();
        let nodes: Vec<Node<Words>> = (0..count).map(|_| recording.add()).collect();
        for fact in facts {
            match *fact {
                Fact::Join(node, word) => recording.join(nodes[node], words([word])),
                Fact::Relate(relation, source, key, target, label) => {
                    recording.relate(relation, nodes[source], key, nodes[target], words([label]));
                }
            }
        }
        seen(&recording)
    }

    fn orders<T>(items: &[T]) -> Vec<Vec<T>>
    where
        T: Copy,
    {
        if items.is_empty() {
            return vec![Vec::new()];
        }
        let mut found = Vec::new();
        for first in 0..items.len() {
            let mut rest = items.to_vec();
            let item = rest.remove(first);
            for mut order in orders(&rest) {
                order.insert(0, item);
                found.push(order);
            }
        }
        found
    }

    #[test]
    fn an_edge_of_the_law_makes_its_ends_one_and_stays_as_what_made_them_one() {
        let mut recording = Recording::<Words>::default();
        let [a, b] = nodes(&mut recording);
        recording.relate(Relation::Same, a, "", b, words(["let"]));
        let snapshot = seen(&recording);
        assert_eq!(snapshot.node(a.index()).ids, [a.index(), b.index()]);
        let made_one = SeenEdge {
            relation: Relation::Same,
            source: a.index(),
            key: "",
            target: a.index(),
            label: words(["let"]),
        };
        assert_eq!(snapshot.edges, [made_one]);
    }

    #[test]
    fn two_edges_of_one_key_make_their_targets_one_and_those_of_two_keys_none() {
        let mut recording = Recording::<Words>::default();
        let [owner, first, second, other] = nodes(&mut recording);
        recording.relate(Relation::Part, owner, "x", first, words(["read"]));
        recording.relate(Relation::Part, owner, "x", second, words(["write"]));
        recording.relate(Relation::Part, owner, "y", other, words(["read"]));
        let snapshot = seen(&recording);
        assert_eq!(snapshot.node(first.index()).ids, [first.index(), second.index()]);
        assert_eq!(snapshot.node(other.index()).ids, [other.index()]);
        assert_eq!(snapshot.edges[0].label, words(["read", "write"]));
    }

    #[test]
    fn nodes_made_one_have_their_parts_of_one_key_made_one_at_any_depth() {
        let mut recording = Recording::<Words>::default();
        let [a, b, a_x, b_x, a_x_y, b_x_y] = nodes(&mut recording);
        recording.relate(Relation::Part, a, "x", a_x, words([]));
        recording.relate(Relation::Part, b, "x", b_x, words([]));
        recording.relate(Relation::Part, a_x, "y", a_x_y, words([]));
        recording.relate(Relation::Part, b_x, "y", b_x_y, words([]));
        recording.relate(Relation::Same, a, "", b, words(["let"]));
        let snapshot = seen(&recording);
        assert_eq!(snapshot.node(a_x.index()).ids, [a_x.index(), b_x.index()]);
        assert_eq!(snapshot.node(a_x_y.index()).ids, [a_x_y.index(), b_x_y.index()]);
    }

    #[test]
    fn a_cycle_of_the_law_is_one_node_and_a_path_is_not() {
        let mut recording = Recording::<Words>::default();
        let [a, b, c, d] = nodes(&mut recording);
        recording.relate(Relation::Enter, a, "", b, words([]));
        recording.relate(Relation::Enter, b, "", c, words([]));
        recording.relate(Relation::Enter, c, "", d, words([]));
        assert_eq!(seen(&recording).nodes.len(), 4);
        recording.relate(Relation::Enter, c, "", a, words([]));
        let snapshot = seen(&recording);
        assert_eq!(snapshot.node(a.index()).ids, [a.index(), b.index(), c.index()]);
        assert_eq!(snapshot.node(d.index()).ids, [d.index()]);
    }

    #[test]
    fn a_cycle_of_a_relation_of_no_such_law_stays_several_nodes() {
        let mut recording = Recording::<Words>::default();
        let [a, b] = nodes(&mut recording);
        recording.relate(Relation::Part, a, "x", b, words([]));
        recording.relate(Relation::Part, b, "x", a, words([]));
        assert_eq!(seen(&recording).nodes.len(), 2);
    }

    #[test]
    fn a_node_has_the_join_of_what_every_handle_of_it_was_given() {
        let mut recording = Recording::<Words>::default();
        let [a, b] = nodes(&mut recording);
        recording.join(a, words(["one"]));
        recording.relate(Relation::Same, a, "", b, words([]));
        recording.join(b, words(["two"]));
        assert_eq!(seen(&recording).node(a.index()).record, words(["one", "two"]));
    }

    #[test]
    fn what_is_recorded_is_the_same_in_whatever_order_and_however_often_the_facts_are_given() {
        // The parts of one key of 0 and 1 are made one as 0 and 1 are, which
        // closes a cycle of lower bounds through 4.
        let facts = [
            Fact::Relate(Relation::Part, 0, "x", 2, "a"),
            Fact::Relate(Relation::Part, 1, "x", 3, "b"),
            Fact::Relate(Relation::Same, 0, "", 1, "c"),
            Fact::Relate(Relation::Enter, 2, "", 4, "d"),
            Fact::Relate(Relation::Enter, 4, "", 3, "e"),
            Fact::Join(4, "n"),
            Fact::Join(3, "m"),
        ];
        let expected = given(6, &facts);
        assert_eq!(expected.node(2).ids, [2, 3, 4]);
        assert_eq!(expected.node(2).record, words(["m", "n"]));
        for order in orders(&facts) {
            assert_eq!(given(6, &order), expected, "given as {order:?}");
        }
        let twice: Vec<Fact> = facts.iter().chain(&facts).copied().collect();
        assert_eq!(given(6, &twice), expected);
    }

    #[test]
    fn a_node_that_waits_on_nothing_is_decided_and_then_what_waits_on_it() {
        let mut recording = Recording::<Words>::default();
        // The part is made first, so the order of the roots would have it
        // first.
        let [part, owner] = nodes(&mut recording);
        recording.relate(Relation::Part, owner, "x", part, words([]));
        let mut classes = recording.finish();
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![owner]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![part]));
        assert_eq!(decide(&mut classes, "none"), None);
    }

    #[test]
    fn a_group_is_handed_its_records_the_edges_it_waits_along_and_the_decisions_they_lead_to() {
        let mut recording = Recording::<Words>::default();
        let [owner, part, lower] = nodes(&mut recording);
        recording.relate(Relation::Part, owner, "x", part, words(["read"]));
        recording.relate(Relation::Enter, lower, "", part, words(["let"]));
        recording.join(part, words(["literal"]));
        let mut classes = recording.finish();
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![owner]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![lower]));

        let decided = classes.decide(|group, _| {
            let [member] = group.members() else {
                panic!("the part is a group of its own");
            };
            assert_eq!((member.node, &member.record), (part, &words(["literal"])));
            assert_eq!(group.waited(owner), Some(&words(["Vec"])));
            assert_eq!(group.waited(lower), Some(&words(["u8"])));
            let edges: Vec<_> = group.edges().iter().map(|edge| (edge.relation, edge.source, edge.target)).collect();
            assert_eq!(edges, [(Relation::Part, owner, part), (Relation::Enter, lower, part)]);
            each(group, "u8")
        });
        assert!(decided);
        let of_part = classes.snapshot().node(part.index()).clone();
        assert_eq!((of_part.record, of_part.decision), (Words::default(), Some(words(["u8"]))), "a record taken is in the classes no more");
    }

    #[test]
    fn a_group_is_told_only_of_what_it_waited_on() {
        let mut recording = Recording::<Words>::default();
        let [lower, owner, part] = nodes(&mut recording);
        recording.relate(Relation::Part, owner, "x", part, words([]));
        let mut classes = recording.finish();
        assert_eq!(decide(&mut classes, "u8"), Some(vec![lower]));
        // The owner waits on neither: it is told nothing of its part, which is
        // undecided, nor of the node decided before it. And the edge to its
        // part, which it does not wait along, is not handed it.
        assert!(classes.decide(|group, _| {
            assert_eq!(group.members()[0].node, owner);
            assert_eq!((group.waited(part), group.waited(lower)), (None, None));
            assert!(group.edges().is_empty());
            each(group, "Vec")
        }));
    }

    /// Neither relation has a cycle of its own here, so no law makes the two
    /// one: the part waits on what has it, which waits on the part as its lower
    /// bound.
    #[test]
    fn nodes_that_wait_on_one_another_along_two_relations_are_decided_together() {
        let mut recording = Recording::<Words>::default();
        let [owner, part, after] = nodes(&mut recording);
        recording.relate(Relation::Part, owner, "x", part, words([]));
        recording.relate(Relation::Enter, part, "", owner, words([]));
        recording.relate(Relation::Enter, owner, "", after, words([]));
        assert_eq!(seen(&recording).nodes.len(), 3);
        let mut classes = recording.finish();
        assert_eq!(decide(&mut classes, "T"), Some(vec![owner, part]));
        assert_eq!(decide(&mut classes, "T"), Some(vec![after]));
    }

    /// `recv(&mut buf)` under a lambda: the rule that gives the element of the
    /// vector its upper bound is applied only once the vector is decided, and
    /// until then no edge lies between the rule and the element. The element
    /// waits on the rule, and what the rule's decision gives it is there when
    /// the element is decided.
    #[test]
    fn a_part_waits_on_the_rule_that_guards_what_has_it() {
        let mut recording = Recording::<Words>::default();
        // The element is made before the rule, so the order of the roots would
        // have it first.
        let [vector, element, rule] = nodes(&mut recording);
        recording.relate(Relation::Part, vector, "T", element, words([]));
        recording.relate(Relation::Reads, rule, "", vector, words([]));
        recording.relate(Relation::Guards, rule, "", vector, words([]));
        let mut classes = recording.finish();
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![vector]));

        assert!(classes.decide(|group, effects| {
            assert_eq!(group.members().iter().map(|member| member.node).collect::<Vec<_>>(), [rule]);
            assert_eq!(group.waited(vector), Some(&words(["Vec"])));
            // The rule is applied: the element is given its upper bound.
            effects.join(element, words(["at most u8"]));
            each(group, "applied")
        }));
        assert!(classes.decide(|group, _| {
            let [member] = group.members() else {
                panic!("the element is a group of its own");
            };
            assert_eq!((member.node, &member.record), (element, &words(["at most u8"])));
            each(group, "u8")
        }));
        assert_eq!(decide(&mut classes, "none"), None);
    }

    #[test]
    fn every_node_is_decided_once_a_group_at_a_time_until_none_is_undecided() {
        let mut recording = Recording::<Words>::default();
        let [a, b, c, d, e, rule] = nodes(&mut recording);
        recording.relate(Relation::Part, a, "x", b, words([]));
        recording.relate(Relation::Enter, b, "", a, words([]));
        recording.relate(Relation::Enter, a, "", c, words([]));
        recording.relate(Relation::Part, c, "y", d, words([]));
        recording.relate(Relation::Part, d, "z", e, words([]));
        recording.relate(Relation::Reads, rule, "", c, words([]));
        recording.relate(Relation::Guards, rule, "", d, words([]));
        let mut classes = recording.finish();
        let mut decided_in = Vec::new();
        while let Some(members) = decide(&mut classes, "decided") {
            decided_in.push(members);
        }
        assert_eq!(decided_in, [vec![a, b], vec![c], vec![d], vec![rule], vec![e]]);
        assert!(classes.snapshot().nodes.values().all(|seen| seen.decision == Some(words(["decided"]))));
    }

    #[test]
    fn what_a_decision_gives_is_in_the_classes_with_the_decision() {
        let mut recording = Recording::<Words>::default();
        let [vector, element, rule] = nodes(&mut recording);
        recording.relate(Relation::Part, vector, "T", element, words([]));
        recording.relate(Relation::Reads, rule, "", vector, words([]));
        recording.relate(Relation::Guards, rule, "", vector, words([]));
        let mut classes = recording.finish();
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![vector]));
        let mut made = None;
        assert!(classes.decide(|group, effects| {
            // A node made here is a lower bound of the element, which waits on
            // it from here on.
            let lower = effects.add();
            effects.join(lower, words(["literal"]));
            effects.relate(Relation::Enter, lower, "", element, words(["let"]));
            made = Some(lower);
            each(group, "applied")
        }));
        let lower = made.expect("the rule was decided");
        let snapshot = classes.snapshot();
        assert_eq!(snapshot.node(rule.index()).decision, Some(words(["applied"])));
        assert_eq!(snapshot.node(lower.index()).record, words(["literal"]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![lower]));
        assert!(classes.decide(|group, _| {
            assert_eq!(group.members()[0].node, element);
            assert_eq!(group.waited(lower), Some(&words(["u8"])));
            each(group, "u8")
        }));
    }

    #[test]
    fn what_is_recorded_is_made_anew_as_it_is_and_one_with_nothing_here() {
        let mut source = Recording::<Words>::default();
        let [owner, part, alias] = nodes(&mut source);
        source.relate(Relation::Part, owner, "x", part, words(["read"]));
        source.relate(Relation::Same, part, "", alias, words(["let"]));
        source.join(alias, words(["literal"]));

        let mut recording = Recording::<Words>::default();
        let [here] = nodes(&mut recording);
        let first = recording.embed(&source, &"first use");
        let second = recording.embed(&source, &"second use");
        assert_eq!(first.of(part), first.of(alias));
        assert_ne!(first.of(owner), second.of(owner));

        let snapshot = seen(&recording);
        assert_eq!(snapshot.nodes.len(), 5);
        assert_eq!(snapshot.node(here.index()).ids, [here.index()]);
        assert_eq!(snapshot.node(first.of(part).index()).record, words(["literal", "first use"]));
        assert_eq!(snapshot.node(second.of(part).index()).record, words(["literal", "second use"]));
        let part_of_first = SeenEdge {
            relation: Relation::Part,
            source: first.of(owner).index(),
            key: "x",
            target: first.of(part).index(),
            label: words(["read"]),
        };
        assert!(snapshot.edges.contains(&part_of_first));
        assert_eq!(snapshot.edges.len(), 4);
        assert_eq!(seen(&source).nodes.len(), 2, "what was embedded is as it was");

        // What is made anew is of this recording as any node is.
        recording.relate(Relation::Same, here, "", first.of(owner), words(["call"]));
        assert_eq!(seen(&recording).node(here.index()).ids, [here.index(), first.of(owner).index()]);
    }

    #[test]
    fn a_decision_embeds_what_is_recorded_and_relates_it_to_what_waits_on_it() {
        let mut body = Recording::<Words>::default();
        let [result] = nodes(&mut body);
        body.join(result, words(["literal"]));

        let mut recording = Recording::<Words>::default();
        let [vector, element, call] = nodes(&mut recording);
        recording.relate(Relation::Part, vector, "T", element, words([]));
        recording.relate(Relation::Reads, call, "", vector, words([]));
        recording.relate(Relation::Guards, call, "", vector, words([]));
        let mut classes = recording.finish();
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![vector]));
        let mut made = None;
        assert!(classes.decide(|group, effects| {
            let instance = effects.embed(&body, &"this call");
            effects.relate(Relation::Enter, instance.of(result), "", element, words(["call"]));
            made = Some(instance.of(result));
            each(group, "called")
        }));
        let result = made.expect("the call was decided");
        assert!(classes.decide(|group, _| {
            let [member] = group.members() else {
                panic!("what was embedded waits on nothing");
            };
            assert_eq!((member.node, &member.record), (result, &words(["literal", "this call"])));
            each(group, "i32")
        }));
        assert!(classes.decide(|group, _| {
            assert_eq!(group.members()[0].node, element);
            assert_eq!(group.waited(result), Some(&words(["i32"])));
            each(group, "i32")
        }));
    }

    /// One node, decided, and one made after it by the decision of a second.
    /// `late` is given the effects of that second decision, the decided node
    /// and the second.
    fn after_a_decision<F>(late: F)
    where
        F: FnOnce(&mut Effects<'_, Words>, Node<Words>, Node<Words>),
    {
        let mut recording = Recording::<Words>::default();
        let [decided, second] = nodes(&mut recording);
        let mut classes = recording.finish();
        assert_eq!(decide(&mut classes, "u8"), Some(vec![decided]));
        classes.decide(|group, effects| {
            late(effects, decided, second);
            each(group, "u16")
        });
    }

    #[test]
    #[should_panic(expected = "is taken, and is not decided")]
    fn a_member_given_no_decision_stops_the_classes() {
        let mut recording = Recording::<Words>::default();
        recording.add();
        recording.finish().decide(|_, _| BTreeMap::new());
    }

    #[test]
    #[should_panic(expected = "are decided, and were not taken")]
    fn a_decision_of_a_node_that_was_not_taken_stops_the_classes() {
        let mut recording = Recording::<Words>::default();
        let [first, second] = nodes(&mut recording);
        recording.finish().decide(|group, _| {
            assert_eq!(group.members()[0].node, first);
            BTreeMap::from([(first, words(["u8"])), (second, words(["u8"]))])
        });
    }

    #[test]
    #[should_panic(expected = "is decided, and is given a record")]
    fn a_record_given_a_decided_node_stops_the_classes() {
        after_a_decision(|effects, decided, _| effects.join(decided, words(["late"])));
    }

    #[test]
    #[should_panic(expected = "is decided, and is given a record")]
    fn a_record_given_a_member_of_the_group_being_decided_stops_the_classes() {
        after_a_decision(|effects, _, second| effects.join(second, words(["late"])));
    }

    #[test]
    #[should_panic(expected = "is decided, and comes to wait along")]
    fn a_decided_node_that_comes_to_wait_along_an_edge_stops_the_classes() {
        after_a_decision(|effects, decided, _| {
            let lower = effects.add();
            effects.relate(Relation::Enter, lower, "", decided, words(["let"]));
        });
    }

    #[test]
    #[should_panic(expected = "is decided, and comes to wait along")]
    fn a_member_that_comes_to_wait_along_an_edge_stops_the_classes() {
        after_a_decision(|effects, _, second| {
            let lower = effects.add();
            effects.relate(Relation::Enter, lower, "", second, words(["let"]));
        });
    }

    #[test]
    #[should_panic(expected = "is decided, and is made one with")]
    fn a_decided_node_made_one_with_another_stops_the_classes() {
        after_a_decision(|effects, decided, _| {
            let other = effects.add();
            effects.relate(Relation::Same, decided, "", other, words(["let"]));
        });
    }

    /// A decided part has the edge from what has it, which it waits along,
    /// given once more with another label, by a third node's decision.
    #[test]
    #[should_panic(expected = "which it waits along, is given a label")]
    fn an_edge_a_decided_node_waits_along_given_a_label_stops_the_classes() {
        let mut recording = Recording::<Words>::default();
        let [owner, part, third] = nodes(&mut recording);
        recording.relate(Relation::Part, owner, "x", part, words(["read"]));
        let mut classes = recording.finish();
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![owner]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![part]));
        classes.decide(|group, effects| {
            assert_eq!(group.members()[0].node, third);
            effects.relate(Relation::Part, owner, "x", part, words(["write"]));
            each(group, "u16")
        });
    }

    /// An edge that leads further along a path a decided node waits along is
    /// one it comes to wait along, though it has no end at that node: a rule
    /// that comes to guard what has a decided part.
    #[test]
    #[should_panic(expected = "is decided, and comes to wait along")]
    fn an_edge_further_along_a_path_a_decided_node_waits_along_stops_the_classes() {
        let mut recording = Recording::<Words>::default();
        let [owner, part, third] = nodes(&mut recording);
        recording.relate(Relation::Part, owner, "x", part, words([]));
        let mut classes = recording.finish();
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![owner]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![part]));
        classes.decide(|group, effects| {
            let rule = effects.add();
            effects.relate(Relation::Guards, rule, "", owner, words([]));
            assert_eq!(group.members()[0].node, third);
            each(group, "u16")
        });
    }

    /// An edge a node does not wait along bears on nothing it is decided of,
    /// and it was not handed it: a decided node, and a member, are given a
    /// part.
    #[test]
    fn a_decided_node_is_given_an_edge_it_does_not_wait_along() {
        after_a_decision(|effects, decided, second| {
            let part = effects.add();
            effects.relate(Relation::Part, decided, "x", part, words([]));
            let of_second = effects.add();
            effects.relate(Relation::Part, second, "x", of_second, words([]));
        });
    }
}

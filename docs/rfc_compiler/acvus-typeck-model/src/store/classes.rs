//! The classes: a graph whose nodes are equivalence classes of ids, kept as a
//! [`Class`] declares it.
//!
//! What is given the classes is facts: that a node is ([`Classes::add`]), that
//! a record is in a node ([`Classes::join`]), that an edge of a relation goes
//! from a node to another ([`Classes::relate`]), and every fact of other
//! classes, under new ids ([`Classes::embed`]). The classes are the least state
//! that holds every fact given and is closed under the laws of the relations
//! ([`Law`]). A law asks, of nodes and edges that are there, that two nodes be
//! one or that an edge be there, and never that a node be made: so that state
//! is one, and depends on neither the order the facts are given in nor how
//! often each is given. Every operation leaves the classes closed.
//!
//! Nothing of a node is read while it is in the classes. A node waits on the
//! nodes the paths of [`Class::WAITS`] lead to, and the nodes that wait on one
//! another are one group. A group whose members wait on nothing undecided
//! outside it is taken ([`Classes::take`]): its records leave the classes, with
//! the decisions of what it waited on, and it is put back ([`Classes::put`]),
//! each member decided or as it was. A member is left as it was where what
//! decides it is not all there yet: where deciding another member gives the
//! classes something first. A decision is never taken back. Between the two
//! nothing is given the classes: what is decided is decided of classes that are
//! closed, and what a decision gives them, it gives once it is put back.
//!
//! A node also watches the nodes the paths of [`Class::WATCHES`] lead to: it
//! does not wait on them, and is handed the decision of each once that one has
//! it.
//!
//! A taking hands out the members of a group with their records, every edge
//! that has a member as an end, and the decision of each node a member waits on
//! or watches. A node has news while a taking of it would hand out something
//! other than its last taking did, and a node is taken only with news: one left
//! as it was until something comes to it, and one decided once more for what
//! has come to it since. Nothing tells the classes that a node has news: it has
//! it by what they hold. When no node has any, what was left is taken a last
//! time ([`Taken::is_last`]), and is then decided: nothing more is to come.
//!
//! This is the definition, computed as it is stated: every law is looked for
//! over all the edges, and every group over all the nodes.

use std::collections::btree_map::Entry as MapEntry;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::mem;
use std::thread;

use crate::primitive::id::{Arena, Id, Mint};

/// What two of a kind become where they are found to be of one thing.
///
/// `join` is associative, commutative and idempotent, and reads nothing besides
/// the two. It never fails: where the two disagree, the disagreement is what
/// they become.
pub trait Join {
    fn join(&mut self, other: Self);
}

/// What the edges of a relation ask of the classes: the shapes of them that
/// make nodes one, and the edges that follow from them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Law<R>
where
    R: 'static,
{
    /// An edge makes its two ends one.
    pub edge: bool,
    /// Two edges of one key from one node make their targets one.
    pub key: bool,
    /// The edges of a cycle make every node on it one.
    pub cycle: bool,
    /// The relations the edges are carried along. Where an edge of one of them
    /// goes from a node to another, every edge of this relation from the first
    /// is an edge from the second too, of the same key and to the same node,
    /// with the labels of the two.
    pub along: &'static [R],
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
    /// What a node is decided as. Two decided nodes that become one have the
    /// join of their decisions.
    type Decision: Join + Clone + Eq + fmt::Debug;
    type Relation: Copy + Ord + fmt::Debug + 'static;
    /// What tells the edges of one relation from one node apart.
    type Key: Clone + Ord + fmt::Debug;
    /// What an edge holds: the join of every label it was given with.
    type Label: Join + Clone + Eq + fmt::Debug;

    /// The paths a node waits along: it waits on every node a path leads to
    /// from it. Every way by which something that bears on a node's decision
    /// may reach the node is among them: the classes hand a decision nothing
    /// else.
    const WAITS: &'static [&'static [Step<Self::Relation>]];

    /// The paths a node watches along. It is handed the decision of every node
    /// a path leads to that has one, and waits on none of them: what is decided
    /// of them so far may be enough to decide it.
    const WATCHES: &'static [&'static [Step<Self::Relation>]];

    fn law(relation: Self::Relation) -> Law<Self::Relation>;
}

/// How the classes of `Source` are made anew among the classes of `Self`.
///
/// `record` and `label` keep joins: the image of a join is the join of the
/// images, under one context. `relation` gives a relation of the same law,
/// carried along the images of the same relations, and `key` gives two keys
/// one image only where they are one key.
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

#[derive(Clone, Debug)]
struct Entry<C>
where
    C: Class,
{
    /// What was given the node and has not been taken.
    record: C,
    /// Whether the node is taken and not put back.
    out: bool,
    decision: Option<C::Decision>,
    /// What the last taking of the node handed out, and none of a node never
    /// taken as the node it is. The node has news while a taking of it would
    /// hand out something else.
    handed: Option<Handed<C>>,
}

/// What a taking of a group hands out: each member with its record and with
/// what it was decided as before, every edge that has a member as an end, and
/// what each node a member waits on or watches is decided as, where it is no
/// member and is decided.
#[derive(Clone, PartialEq, Eq, Debug)]
struct Handed<C>
where
    C: Class,
{
    members: BTreeMap<Node<C>, (C, Option<C::Decision>)>,
    edges: BTreeMap<EdgeKey<C>, C::Label>,
    read: BTreeMap<Node<C>, C::Decision>,
}

/// The edges that have each node as an end.
type Incident<C> = BTreeMap<Node<C>, BTreeSet<EdgeKey<C>>>;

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

#[derive(Clone, Debug)]
pub struct Classes<C>
where
    C: Class,
{
    slots: Arena<Node<C>, Slot<C>>,
    /// Every edge, between roots.
    edges: BTreeMap<EdgeKey<C>, C::Label>,
    /// Whether something is taken and not put back.
    taken: bool,
    /// Whether, of what is left as it was, the last in the order of the roots
    /// is taken a last time first, and not the first. A test of what is built
    /// on the classes sets it, to hold that the order does not tell.
    #[cfg(test)]
    left_in_reverse: bool,
}

// Written out, as a derive would ask a class to have a default for an empty
// arena.
impl<C> Default for Classes<C>
where
    C: Class,
{
    fn default() -> Self {
        Self {
            slots: Arena::default(),
            edges: BTreeMap::new(),
            taken: false,
            #[cfg(test)]
            left_in_reverse: false,
        }
    }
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

/// Where the edges of each relation lead from each node.
type Leads<C> = BTreeMap<(<C as Class>::Relation, Node<C>), BTreeSet<Node<C>>>;

/// The edges by the end a step leaves from.
struct Steps<C>
where
    C: Class,
{
    to_target: Leads<C>,
    to_source: Leads<C>,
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
        for (relation, source, _, target) in edges.keys() {
            steps.to_target.entry((*relation, *source)).or_default().insert(*target);
            steps.to_source.entry((*relation, *target)).or_default().insert(*source);
        }
        steps
    }

    /// The nodes `node` waits on: where each path of [`Class::WAITS`] leads
    /// from it, the node itself left out.
    fn waited(&self, node: Node<C>) -> BTreeSet<Node<C>> {
        self.led(node, C::WAITS)
    }

    /// The nodes `node` watches: where each path of [`Class::WATCHES`] leads
    /// from it, the node itself left out.
    fn watched(&self, node: Node<C>) -> BTreeSet<Node<C>> {
        self.led(node, C::WATCHES)
    }

    /// The nodes `node` waits on or watches: those whose decisions it is
    /// handed.
    fn read(&self, node: Node<C>) -> BTreeSet<Node<C>> {
        let mut read = self.waited(node);
        read.extend(self.watched(node));
        read
    }

    /// Where each of `paths` leads from `node`, the node itself left out.
    fn led(&self, node: Node<C>, paths: &[&[Step<C::Relation>]]) -> BTreeSet<Node<C>> {
        let mut led = BTreeSet::new();
        for path in paths {
            let mut at = BTreeSet::from([node]);
            for step in *path {
                let by = match step.toward {
                    Toward::Target => &self.to_target,
                    Toward::Source => &self.to_source,
                };
                at = at.iter().filter_map(|from| by.get(&(step.relation, *from))).flatten().copied().collect();
            }
            led.extend(at);
        }
        led.remove(&node);
        led
    }
}

impl<C> Classes<C>
where
    C: Class,
{
    /// Makes a node, given no record.
    pub fn add(&mut self) -> Node<C> {
        self.whole();
        self.slots.push(Slot::Root(Entry {
            record: C::default(),
            out: false,
            decision: None,
            handed: None,
        }))
    }

    /// Gives `node` the record `record`. A node already decided is taken once
    /// more, with what it was given since.
    pub fn join(&mut self, node: Node<C>, record: C) {
        self.whole();
        let root = self.find(node);
        self.entry_mut(root).record.join(record);
    }

    /// Gives the relation `relation` an edge from `source` to `target`, of the
    /// key `key`, with `label`.
    ///
    /// Making two nodes one is this, of a relation whose law is that an edge
    /// makes its ends one: the label is kept on the node, as what made it one.
    pub fn relate(&mut self, relation: C::Relation, source: Node<C>, key: C::Key, target: Node<C>, label: C::Label) {
        self.whole();
        let edge = (relation, self.find(source), key, self.find(target));
        self.insert(edge, label);
        self.close();
    }

    /// Makes every node of `source` anew, with its record, its edges and their
    /// labels as `C` lifts them under `context`, and returns which node each
    /// was made as. What is made is the facts of `source` given once more under
    /// new ids: the nodes made are one where those of `source` are, and are one
    /// with no node that was here.
    ///
    /// # Panics
    ///
    /// Panics where a node of `source` is taken or decided, as a decision is of
    /// the classes it was made in, and where a relation is lifted to one of
    /// another law.
    pub fn embed<S>(&mut self, source: &Classes<S>, context: &<C as Lift<S>>::Context) -> Embedding<S, C>
    where
        S: Class,
        C: Lift<S>,
    {
        self.whole();
        let mut made = BTreeMap::new();
        for (root, entry) in source.roots() {
            assert!(entry.decision.is_none() && !entry.out, "{root:?} of the classes embedded is taken or decided");
            let node = self.add();
            self.join(node, <C as Lift<S>>::record(&entry.record, context));
            made.insert(root, node);
        }
        for ((relation, from, key, to), label) in &source.edges {
            let lifted = <C as Lift<S>>::relation(*relation);
            let (law, of_lifted) = (S::law(*relation), C::law(lifted));
            let along = |relations: &[C::Relation]| relations.iter().copied().collect::<BTreeSet<C::Relation>>();
            let carried: Vec<C::Relation> = law.along.iter().map(|along| <C as Lift<S>>::relation(*along)).collect();
            assert!(
                (law.edge, law.key, law.cycle) == (of_lifted.edge, of_lifted.key, of_lifted.cycle)
                    && along(&carried) == along(of_lifted.along),
                "{relation:?} is lifted to {lifted:?}, of another law",
            );
            let edge = (lifted, made[from], <C as Lift<S>>::key(key), made[to]);
            self.insert(edge, <C as Lift<S>>::label(label, context));
        }
        // Nothing is made one here where the lift is as `Lift` states it. The
        // classes are closed whatever it is.
        self.close();
        Embedding {
            made: source.slots.iter().map(|(node, _)| made[&source.find(node)]).collect(),
            source: PhantomData,
        }
    }

    /// Takes out what is due: a group of undecided nodes that wait on nothing
    /// undecided outside it, or one decided node, that has news. Where no node
    /// has news, a group of undecided nodes that wait on nothing undecided
    /// outside it is taken a last time. Returns none where no node is undecided
    /// and waits on nothing undecided.
    ///
    /// Where a node is undecided and none is taken, something is taken: the
    /// groups wait on one another in no cycle, so one of them waits on none.
    pub fn take(&mut self) -> Option<Taken<C>> {
        self.whole();
        let (steps, incident) = (Steps::of(&self.edges), self.incident());
        let (group, last) = self.due(&steps, &incident)?;
        self.taken = true;
        let handed = self.handing(&steps, &incident, &group);
        for node in &group {
            let entry = self.entry_mut(*node);
            entry.out = true;
            entry.record = C::default();
            entry.handed = Some(handed.clone());
        }
        let members = handed.members.into_iter().map(|(node, (record, decision))| Member { node, record, decision });
        let edges = handed.edges.into_iter().map(|((relation, source, key, target), label)| Edge {
            relation,
            source,
            key,
            target,
            label,
        });
        Some(Taken {
            members: members.collect(),
            edges: edges.collect(),
            waited: handed.read,
            last,
            put: false,
        })
    }

    /// The edges that have each node as an end.
    fn incident(&self) -> Incident<C> {
        let mut incident: Incident<C> = BTreeMap::new();
        for edge in self.edges.keys() {
            for end in [edge.1, edge.3] {
                incident.entry(end).or_default().insert(edge.clone());
            }
        }
        incident
    }

    /// What a taking of `group` would hand out, as the classes are.
    fn handing(&self, steps: &Steps<C>, incident: &Incident<C>, group: &BTreeSet<Node<C>>) -> Handed<C> {
        let member = |node: &Node<C>| {
            let entry = self.entry(*node);
            (*node, (entry.record.clone(), entry.decision.clone()))
        };
        let edges = group.iter().flat_map(|node| incident.get(node).into_iter().flatten());
        let read = group.iter().flat_map(|node| steps.read(*node)).filter(|on| !group.contains(on));
        Handed {
            members: group.iter().map(member).collect(),
            edges: edges.map(|edge| (edge.clone(), self.edges[edge].clone())).collect(),
            read: read.filter_map(|on| Some((on, self.entry(on).decision.clone()?))).collect(),
        }
    }

    /// Puts back what was taken: each member decided as `decide` gives, or as
    /// it was, with its record, where `decide` gives none. A member decided
    /// before has the join of the two decisions. A member left as it was is
    /// taken again once it has news, and what the others were decided as is
    /// news to it.
    ///
    /// # Panics
    ///
    /// Panics where a member of what was taken last is left as it was: nothing
    /// more is to come that would decide it.
    pub fn put<F>(&mut self, mut taken: Taken<C>, mut decide: F)
    where
        F: FnMut(&Taken<C>, &Member<C>) -> Option<C::Decision>,
    {
        let decisions: Vec<Option<C::Decision>> = taken.members.iter().map(|member| decide(&taken, member)).collect();
        taken.put = true;
        self.taken = false;
        assert!(!taken.last || decisions.iter().all(Option::is_some), "what is taken last is decided");
        let together: Vec<Node<C>> =
            taken.members.iter().zip(&decisions).filter(|(_, decision)| decision.is_some()).map(|(member, _)| member.node).collect();
        for (member, decision) in mem::take(&mut taken.members).into_iter().zip(decisions) {
            let entry = self.entry_mut(member.node);
            entry.out = false;
            match (decision, &mut entry.decision) {
                (Some(decision), Some(decided)) => decided.join(decision),
                (Some(decision), none) => *none = Some(decision),
                (None, _) => entry.record.join(member.record),
            }
        }
        // What a member is decided as here is no news to it, and neither is
        // what the members decided with it are: they are decided together. So
        // each has been handed what a taking of it would hand out now, of
        // which the rest is what this taking handed it.
        let (steps, incident) = (Steps::of(&self.edges), self.incident());
        for node in together {
            let handed = self.handing(&steps, &incident, &BTreeSet::from([node]));
            self.entry_mut(node).handed = Some(handed);
        }
    }

    /// Everything the classes hold, to be looked at. It names a node by a
    /// number, which no operation takes.
    pub fn snapshot(&self) -> Snapshot<C> {
        let mut nodes: BTreeMap<usize, Seen<C>> = self
            .roots()
            .map(|(root, entry)| {
                let seen = Seen {
                    ids: Vec::new(),
                    record: entry.record.clone(),
                    decision: entry.decision.clone(),
                    taken: entry.out,
                };
                (root.index(), seen)
            })
            .collect();
        for (node, _) in self.slots.iter() {
            nodes.get_mut(&self.find(node).index()).expect("a root is a node").ids.push(node.index());
        }
        let edges = self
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

    #[cfg(test)]
    pub(crate) fn take_what_is_left_in_reverse(&mut self) {
        self.left_in_reverse = true;
    }

    /// What is due, the first in the order of the roots: one decided node or
    /// one group of undecided nodes. Also whether it is taken a last time: no
    /// node has news, and it was left as it was.
    fn due(&self, steps: &Steps<C>, incident: &Incident<C>) -> Option<(BTreeSet<Node<C>>, bool)> {
        let decided = |node: Node<C>| self.entry(node).decision.is_some();
        // What an undecided node still waits on. A decided node waits on
        // nothing, so no step leaves one.
        let pending = |from: Node<C>| steps.waited(from).into_iter().filter(|on| !decided(*on));
        // Whether a taking of `group` would hand out something other than the
        // last taking of each member did.
        let has_news = |group: &BTreeSet<Node<C>>| {
            let now = self.handing(steps, incident, group);
            group.iter().any(|member| self.entry(*member).handed.as_ref() != Some(&now))
        };
        let mut left = None;
        for (node, entry) in self.roots() {
            if entry.out {
                continue;
            }
            if entry.decision.is_some() {
                let alone = BTreeSet::from([node]);
                if has_news(&alone) {
                    return Some((alone, false));
                }
                continue;
            }
            let group: BTreeSet<Node<C>> = reach(node, pending)
                .into_iter()
                .filter(|other| reach(*other, pending).contains(&node))
                .chain([node])
                .collect();
            let ready = group.iter().all(|member| {
                !self.entry(*member).out && steps.waited(*member).into_iter().all(|on| group.contains(&on) || decided(on))
            });
            if !ready {
                continue;
            }
            if has_news(&group) {
                return Some((group, false));
            }
            #[cfg(test)]
            if self.left_in_reverse {
                left = Some(group);
                continue;
            }
            left.get_or_insert(group);
        }
        left.map(|group| (group, true))
    }

    /// Holds that nothing is taken and not put back: the classes are given
    /// something, and something is taken of them, only while they are whole.
    fn whole(&self) {
        assert!(!self.taken, "what was taken is put back before the classes are given or asked anything");
    }

    /// Holds the edges and makes the nodes one that the laws ask for, until
    /// they ask for no more.
    fn close(&mut self) {
        loop {
            if let Some((edge, label)) = self.owed() {
                self.insert(edge, label);
            } else if let Some((one, other)) = self.asked() {
                self.unite(one, other);
            } else {
                break;
            }
        }
    }

    /// An edge a law asks for that is not held, or is held with less than the
    /// label it is to have: an edge carried along another.
    fn owed(&self) -> Option<(EdgeKey<C>, C::Label)> {
        for ((relation, source, key, target), label) in &self.edges {
            for along in C::law(*relation).along {
                for ((carrier, from, _, to), carried_by) in &self.edges {
                    if (carrier, from) != (along, source) {
                        continue;
                    }
                    let edge = (*relation, *to, key.clone(), *target);
                    let mut owed = label.clone();
                    owed.join(carried_by.clone());
                    let Some(held) = self.edges.get(&edge) else {
                        return Some((edge, owed));
                    };
                    let mut joined = held.clone();
                    joined.join(owed.clone());
                    if joined != *held {
                        return Some((edge, owed));
                    }
                }
            }
        }
        None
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
            let along = |from: Node<C>| steps.to_target.get(&(*relation, from)).into_iter().flatten().copied();
            if C::law(*relation).cycle && source != target && reach(*target, along).contains(source) {
                return Some((*source, *target));
            }
        }
        None
    }

    /// Makes the nodes at the roots `one` and `other` one. Of the two the
    /// smaller is kept as the root, and the other links to it.
    fn unite(&mut self, one: Node<C>, other: Node<C>) {
        let (kept, gone) = (one.min(other), one.max(other));
        let Slot::Root(left) = mem::replace(self.slots.get_mut(gone), Slot::Link(kept)) else {
            unreachable!("{gone:?} is a root");
        };
        let entry = self.entry_mut(kept);
        entry.record.join(left.record);
        entry.out |= left.out;
        // No taking was of the node the two now are.
        entry.handed = None;
        match (&mut entry.decision, left.decision) {
            (Some(decided), Some(decision)) => decided.join(decision),
            (none @ None, decision) => *none = decision,
            (Some(_), None) => {}
        }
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
}

/// Which node of the classes of `C` each node of the classes of `S` was made
/// as, by one [`Classes::embed`].
pub struct Embedding<S, C> {
    made: Vec<Node<C>>,
    source: PhantomData<fn(S)>,
}

impl<S, C> Embedding<S, C> {
    pub fn of(&self, node: Node<S>) -> Node<C> {
        self.made[node.index()]
    }
}

/// What one [`Classes::take`] took out: the members, every edge that has a
/// member as an end, and the decisions of what the members waited on.
///
/// It is put back ([`Classes::put`]), and never dropped: between the two, the
/// records of the members are out of the classes, and the classes are given
/// nothing.
pub struct Taken<C>
where
    C: Class,
{
    members: Vec<Member<C>>,
    edges: Vec<Edge<C>>,
    waited: BTreeMap<Node<C>, C::Decision>,
    last: bool,
    put: bool,
}

/// One node taken out.
pub struct Member<C>
where
    C: Class,
{
    pub node: Node<C>,
    /// What the node was given since it was last taken, and with it what it
    /// was taken with then, where it was put back as it was.
    pub record: C,
    /// What the node was decided as, where it was taken before: it is then
    /// taken for what it has been given since, which its decision is put
    /// against.
    pub decision: Option<C::Decision>,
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

impl<C> Taken<C>
where
    C: Class,
{
    pub fn members(&self) -> &[Member<C>] {
        &self.members
    }

    /// Every edge with a member as an end, each once.
    pub fn edges(&self) -> &[Edge<C>] {
        &self.edges
    }

    /// What `node` is decided as, where a member waits on it or watches it and
    /// it is no member. Of a node no member waits on or watches, nothing is
    /// told, decided or not.
    pub fn waited(&self, node: Node<C>) -> Option<&C::Decision> {
        self.waited.get(&node)
    }

    /// Whether this is taken a last time: its members were left as they were,
    /// nothing has come to them since, and nothing else is due. Each is then
    /// decided, by what it has.
    pub fn is_last(&self) -> bool {
        self.last
    }
}

impl<C> Drop for Taken<C>
where
    C: Class,
{
    fn drop(&mut self) {
        if !self.put && !thread::panicking() {
            panic!("what was taken is put back decided, and never dropped");
        }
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
    /// What the node was given and has not been taken.
    pub record: C,
    pub decision: Option<C::Decision>,
    /// Whether the node is taken and not put back.
    pub taken: bool,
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

    /// A set of words, as a record, a label and a decision alike: joined by
    /// union, so two decisions that differ are both kept.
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
        /// The source holds the target, as does every node the source enters.
        Holds,
        /// The source is decided by what the target is decided as, where that
        /// is enough, and does not wait for it.
        Watches,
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

        const WATCHES: &'static [&'static [Step<Relation>]] = &[&[step(Relation::Watches, Toward::Target)]];

        fn law(relation: Relation) -> Law<Relation> {
            Law {
                edge: relation == Relation::Same,
                key: matches!(relation, Relation::Part | Relation::Holds),
                cycle: relation == Relation::Enter,
                along: if relation == Relation::Holds { &[Relation::Enter] } else { &[] },
            }
        }
    }

    /// The classes made anew among their own kind, each record given the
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

    fn nodes<const N: usize>(classes: &mut Classes<Words>) -> [Node<Words>; N] {
        std::array::from_fn(|_| classes.add())
    }

    /// Takes what is due and decides every member as `head`. Returns the
    /// members.
    fn decide(classes: &mut Classes<Words>, head: &'static str) -> Option<Vec<Node<Words>>> {
        let taken = classes.take()?;
        let members = taken.members().iter().map(|member| member.node).collect();
        classes.put(taken, |_, _| Some(words([head])));
        Some(members)
    }

    #[derive(Clone, Copy, Debug)]
    enum Fact {
        Join(usize, &'static str),
        Relate(Relation, usize, &'static str, usize, &'static str),
    }

    /// The classes of `count` nodes given `facts` in order.
    fn given(count: usize, facts: &[Fact]) -> Snapshot<Words> {
        let mut classes = Classes::<Words>::default();
        let nodes: Vec<Node<Words>> = (0..count).map(|_| classes.add()).collect();
        for fact in facts {
            match *fact {
                Fact::Join(node, word) => classes.join(nodes[node], words([word])),
                Fact::Relate(relation, source, key, target, label) => {
                    classes.relate(relation, nodes[source], key, nodes[target], words([label]));
                }
            }
        }
        classes.snapshot()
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
        let mut classes = Classes::<Words>::default();
        let [a, b] = nodes(&mut classes);
        classes.relate(Relation::Same, a, "", b, words(["let"]));
        let snapshot = classes.snapshot();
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
        let mut classes = Classes::<Words>::default();
        let [owner, first, second, other] = nodes(&mut classes);
        classes.relate(Relation::Part, owner, "x", first, words(["read"]));
        classes.relate(Relation::Part, owner, "x", second, words(["write"]));
        classes.relate(Relation::Part, owner, "y", other, words(["read"]));
        let snapshot = classes.snapshot();
        assert_eq!(snapshot.node(first.index()).ids, [first.index(), second.index()]);
        assert_eq!(snapshot.node(other.index()).ids, [other.index()]);
        assert_eq!(snapshot.edges[0].label, words(["read", "write"]));
    }

    #[test]
    fn nodes_made_one_have_their_parts_of_one_key_made_one_at_any_depth() {
        let mut classes = Classes::<Words>::default();
        let [a, b, a_x, b_x, a_x_y, b_x_y] = nodes(&mut classes);
        classes.relate(Relation::Part, a, "x", a_x, words([]));
        classes.relate(Relation::Part, b, "x", b_x, words([]));
        classes.relate(Relation::Part, a_x, "y", a_x_y, words([]));
        classes.relate(Relation::Part, b_x, "y", b_x_y, words([]));
        classes.relate(Relation::Same, a, "", b, words(["let"]));
        let snapshot = classes.snapshot();
        assert_eq!(snapshot.node(a_x.index()).ids, [a_x.index(), b_x.index()]);
        assert_eq!(snapshot.node(a_x_y.index()).ids, [a_x_y.index(), b_x_y.index()]);
    }

    #[test]
    fn a_cycle_of_the_law_is_one_node_and_a_path_is_not() {
        let mut classes = Classes::<Words>::default();
        let [a, b, c, d] = nodes(&mut classes);
        classes.relate(Relation::Enter, a, "", b, words([]));
        classes.relate(Relation::Enter, b, "", c, words([]));
        classes.relate(Relation::Enter, c, "", d, words([]));
        assert_eq!(classes.snapshot().nodes.len(), 4);
        classes.relate(Relation::Enter, c, "", a, words([]));
        let snapshot = classes.snapshot();
        assert_eq!(snapshot.node(a.index()).ids, [a.index(), b.index(), c.index()]);
        assert_eq!(snapshot.node(d.index()).ids, [d.index()]);
    }

    #[test]
    fn a_cycle_of_a_relation_of_no_such_law_stays_several_nodes() {
        let mut classes = Classes::<Words>::default();
        let [a, b] = nodes(&mut classes);
        classes.relate(Relation::Part, a, "x", b, words([]));
        classes.relate(Relation::Part, b, "x", a, words([]));
        assert_eq!(classes.snapshot().nodes.len(), 2);
    }

    #[test]
    fn a_node_has_the_join_of_what_every_handle_of_it_was_given() {
        let mut classes = Classes::<Words>::default();
        let [a, b] = nodes(&mut classes);
        classes.join(a, words(["one"]));
        classes.relate(Relation::Same, a, "", b, words([]));
        classes.join(b, words(["two"]));
        assert_eq!(classes.snapshot().node(a.index()).record, words(["one", "two"]));
    }

    #[test]
    fn the_classes_are_the_same_in_whatever_order_and_however_often_the_facts_are_given() {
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
    fn a_node_that_waits_on_nothing_is_due_and_what_waits_on_it_is_due_once_it_is_decided() {
        let mut classes = Classes::<Words>::default();
        let [part, owner] = nodes(&mut classes);
        classes.relate(Relation::Part, owner, "x", part, words([]));
        let taken = classes.take().expect("the owner waits on nothing");
        assert_eq!(taken.members().iter().map(|member| member.node).collect::<Vec<_>>(), [owner]);
        classes.put(taken, |_, _| Some(words(["Vec"])));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![part]));
        assert_eq!(decide(&mut classes, "none"), None);
    }

    #[test]
    fn what_is_taken_has_its_record_its_edges_and_the_decisions_it_waited_on() {
        let mut classes = Classes::<Words>::default();
        let [owner, part, lower] = nodes(&mut classes);
        classes.relate(Relation::Part, owner, "x", part, words(["read"]));
        classes.relate(Relation::Enter, lower, "", part, words(["let"]));
        classes.join(part, words(["literal"]));
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![owner]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![lower]));

        let taken = classes.take().expect("the part waits on two decided nodes");
        let [member] = taken.members() else {
            panic!("the part is a group of its own");
        };
        assert_eq!((member.node, &member.record, &member.decision), (part, &words(["literal"]), &None));
        assert_eq!(taken.waited(owner), Some(&words(["Vec"])));
        assert_eq!(taken.waited(lower), Some(&words(["u8"])));
        let edges: Vec<_> = taken.edges().iter().map(|edge| (edge.relation, edge.source, edge.target)).collect();
        assert_eq!(edges, [(Relation::Part, owner, part), (Relation::Enter, lower, part)]);
        classes.put(taken, |_, _| Some(words(["u8"])));
        assert_eq!(classes.snapshot().node(part.index()).record, Words::default(), "a record taken is in the classes no more");
    }

    #[test]
    fn a_decision_is_told_only_of_what_was_waited_on() {
        let mut classes = Classes::<Words>::default();
        let [owner, part] = nodes(&mut classes);
        classes.relate(Relation::Part, owner, "x", part, words([]));
        let taken = classes.take().expect("the owner waits on nothing");
        assert_eq!(taken.waited(part), None);
        classes.put(taken, |_, _| Some(words(["Vec"])));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![part]));
        // The part is decided now, and the owner, which never waited on it, is
        // still told nothing of it.
        classes.join(owner, words(["late"]));
        let taken = classes.take().expect("the owner was given a record since it was decided");
        assert_eq!(taken.waited(part), None);
        classes.put(taken, |_, _| Some(words(["Vec"])));
    }

    /// Neither relation has a cycle of its own here, so no law makes the two
    /// one: the part waits on what has it, which waits on the part as its lower
    /// bound.
    #[test]
    fn nodes_that_wait_on_one_another_along_two_relations_are_taken_together() {
        let mut classes = Classes::<Words>::default();
        let [owner, part, after] = nodes(&mut classes);
        classes.relate(Relation::Part, owner, "x", part, words([]));
        classes.relate(Relation::Enter, part, "", owner, words([]));
        classes.relate(Relation::Enter, owner, "", after, words([]));
        assert_eq!(classes.snapshot().nodes.len(), 3);
        assert_eq!(decide(&mut classes, "T"), Some(vec![owner, part]));
        assert_eq!(decide(&mut classes, "T"), Some(vec![after]));
    }

    /// `recv(&mut buf)` under a lambda: the rule that gives the element of the
    /// vector its upper bound is applied only once the vector is decided, and
    /// until then no edge lies between the rule and the element.
    #[test]
    fn a_part_waits_on_the_rule_that_guards_what_has_it() {
        let mut classes = Classes::<Words>::default();
        // The element is made before the rule, so the order of the roots would
        // take it first.
        let [vector, element, rule] = nodes(&mut classes);
        classes.relate(Relation::Part, vector, "T", element, words([]));
        classes.relate(Relation::Reads, rule, "", vector, words([]));
        classes.relate(Relation::Guards, rule, "", vector, words([]));
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![vector]));

        let taken = classes.take().expect("the rule reads a decided node");
        assert_eq!(taken.members().iter().map(|member| member.node).collect::<Vec<_>>(), [rule]);
        assert_eq!(taken.waited(vector), Some(&words(["Vec"])));
        classes.put(taken, |_, _| Some(words(["applied"])));
        // What the rule gives, it gives once it is put back: the element is
        // given its upper bound before anything more is taken.
        classes.join(element, words(["at most u8"]));

        let taken = classes.take().expect("the element waits on two decided nodes");
        let [member] = taken.members() else {
            panic!("the element is a group of its own");
        };
        assert_eq!((member.node, &member.record), (element, &words(["at most u8"])));
        classes.put(taken, |_, _| Some(words(["u8"])));
    }

    #[test]
    #[should_panic(expected = "never dropped")]
    fn what_is_taken_and_dropped_panics() {
        let mut classes = Classes::<Words>::default();
        classes.add();
        drop(classes.take());
    }

    #[test]
    fn a_decided_node_given_a_record_is_taken_once_more_with_that_record_alone() {
        let mut classes = Classes::<Words>::default();
        let [a] = nodes(&mut classes);
        classes.join(a, words(["first"]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![a]));
        assert_eq!(decide(&mut classes, "none"), None);
        classes.join(a, words(["late"]));
        let taken = classes.take().expect("the node was given a record since it was decided");
        let [member] = taken.members() else {
            panic!("a decided node is taken alone");
        };
        assert_eq!((&member.record, &member.decision), (&words(["late"]), &Some(words(["u8"]))));
        classes.put(taken, |_, _| Some(words(["u8"])));
        assert_eq!(classes.snapshot().node(a.index()).decision, Some(words(["u8"])));
        assert_eq!(decide(&mut classes, "none"), None);
    }

    #[test]
    fn a_node_made_one_with_a_decided_node_is_taken_as_decided() {
        let mut classes = Classes::<Words>::default();
        let [decided, held] = nodes(&mut classes);
        assert_eq!(decide(&mut classes, "u8"), Some(vec![decided]));
        classes.join(held, words(["literal"]));
        classes.relate(Relation::Same, held, "", decided, words(["let"]));
        let late = classes.take().expect("a decided node waits on nothing");
        let [member] = late.members() else {
            panic!("a decided node is taken alone");
        };
        assert_eq!((member.node, &member.record, &member.decision), (decided, &words(["literal"]), &Some(words(["u8"]))));
        classes.put(late, |_, _| Some(words(["u8"])));
        assert_eq!(decide(&mut classes, "none"), None);
    }

    #[test]
    #[should_panic(expected = "put back before")]
    fn the_classes_are_given_nothing_while_something_is_taken() {
        let mut classes = Classes::<Words>::default();
        let [a] = nodes(&mut classes);
        let taken = classes.take().expect("the node waits on nothing");
        classes.join(a, words(["late"]));
        classes.put(taken, |_, _| Some(words(["u8"])));
    }

    #[test]
    fn an_edge_is_carried_along_the_edges_of_the_relation_its_law_names() {
        let mut classes = Classes::<Words>::default();
        let [lower, middle, upper, held, other] = nodes(&mut classes);
        classes.relate(Relation::Holds, lower, "x", held, words(["write"]));
        classes.relate(Relation::Enter, lower, "", middle, words(["let"]));
        classes.relate(Relation::Enter, middle, "", upper, words(["pass"]));
        let snapshot = classes.snapshot();
        let held_by = |source: Node<Words>| {
            let edge = snapshot.edges.iter().find(|edge| edge.relation == Relation::Holds && edge.source == source.index());
            edge.map(|edge| (edge.key, edge.target, edge.label.clone()))
        };
        assert_eq!(held_by(middle), Some(("x", held.index(), words(["let", "write"]))));
        assert_eq!(held_by(upper), Some(("x", held.index(), words(["let", "pass", "write"]))));

        // What is carried to a node is of one key with what the node holds, and
        // the two are one node by the law of the key.
        classes.relate(Relation::Holds, upper, "x", other, words(["read"]));
        assert_eq!(classes.snapshot().node(held.index()).ids, [held.index(), other.index()]);
        // A relation of no such law is carried nowhere.
        classes.relate(Relation::Part, lower, "y", other, words([]));
        assert!(classes.snapshot().edges.iter().all(|edge| edge.relation != Relation::Part || edge.source == lower.index()));
    }

    #[test]
    fn what_is_carried_is_the_same_in_whatever_order_the_facts_are_given() {
        // 0 and 1 enter 2, so what each holds at `x` is held by 2, and is one.
        let facts = [
            Fact::Relate(Relation::Holds, 0, "x", 3, "a"),
            Fact::Relate(Relation::Holds, 1, "x", 4, "b"),
            Fact::Relate(Relation::Enter, 0, "", 2, "c"),
            Fact::Relate(Relation::Enter, 1, "", 2, "d"),
            Fact::Relate(Relation::Holds, 4, "y", 5, "e"),
            Fact::Relate(Relation::Enter, 3, "", 5, "f"),
        ];
        let expected = given(6, &facts);
        assert_eq!(expected.node(3).ids, [3, 4]);
        for order in orders(&facts) {
            assert_eq!(given(6, &order), expected, "given as {order:?}");
        }
    }

    #[test]
    fn a_decided_node_is_taken_once_more_when_what_it_came_to_wait_on_is_decided() {
        let mut classes = Classes::<Words>::default();
        let [upper, lower] = nodes(&mut classes);
        assert_eq!(decide(&mut classes, "u8"), Some(vec![upper]));
        assert_eq!(decide(&mut classes, "u16"), Some(vec![lower]));
        assert_eq!(decide(&mut classes, "none"), None);
        // Both ends are decided, so each is taken with the edge.
        classes.relate(Relation::Enter, lower, "", upper, words(["let"]));
        let taken = classes.take().expect("the upper end has an edge it was not taken with");
        assert_eq!(taken.members()[0].node, upper);
        assert_eq!(taken.waited(lower), Some(&words(["u16"])));
        classes.put(taken, |_, _| Some(words(["u8"])));
        assert_eq!(decide(&mut classes, "u16"), Some(vec![lower]));
        assert_eq!(decide(&mut classes, "none"), None);

        // One end is undecided: the decided end is taken with the edge, and
        // once more when the other end is decided.
        let [later] = nodes(&mut classes);
        classes.relate(Relation::Enter, later, "", upper, words(["let"]));
        let taken = classes.take().expect("the upper end has an edge it was not taken with");
        assert_eq!((taken.members()[0].node, taken.waited(later)), (upper, None));
        classes.put(taken, |_, _| Some(words(["u8"])));
        assert_eq!(decide(&mut classes, "u32"), Some(vec![later]));
        let taken = classes.take().expect("what the upper end waits on was decided");
        assert_eq!(taken.members()[0].node, upper);
        assert_eq!(taken.waited(later), Some(&words(["u32"])));
        classes.put(taken, |_, _| Some(words(["u8"])));
        assert_eq!(decide(&mut classes, "none"), None);
    }

    #[test]
    fn decided_nodes_made_one_have_the_join_of_their_decisions() {
        let mut classes = Classes::<Words>::default();
        let [a, b] = nodes(&mut classes);
        assert_eq!(decide(&mut classes, "u8"), Some(vec![a]));
        assert_eq!(decide(&mut classes, "u16"), Some(vec![b]));
        classes.relate(Relation::Same, a, "", b, words(["let"]));
        assert_eq!(classes.snapshot().node(a.index()).decision, Some(words(["u16", "u8"])));
    }

    #[test]
    fn every_node_is_decided_by_taking_what_is_due_until_nothing_is() {
        let mut classes = Classes::<Words>::default();
        let [a, b, c, d, e, rule] = nodes(&mut classes);
        classes.relate(Relation::Part, a, "x", b, words([]));
        classes.relate(Relation::Enter, b, "", a, words([]));
        classes.relate(Relation::Enter, a, "", c, words([]));
        classes.relate(Relation::Part, c, "y", d, words([]));
        classes.relate(Relation::Part, d, "z", e, words([]));
        classes.relate(Relation::Reads, rule, "", c, words([]));
        classes.relate(Relation::Guards, rule, "", d, words([]));
        let mut taken_in = Vec::new();
        while let Some(members) = decide(&mut classes, "decided") {
            taken_in.push(members);
        }
        assert_eq!(taken_in, [vec![a, b], vec![c], vec![d], vec![rule], vec![e]]);
        assert!(classes.snapshot().nodes.values().all(|seen| seen.decision.is_some()));
    }

    #[test]
    fn classes_embedded_are_made_anew_as_they_are_and_one_with_nothing_here() {
        let mut source = Classes::<Words>::default();
        let [owner, part, alias] = nodes(&mut source);
        source.relate(Relation::Part, owner, "x", part, words(["read"]));
        source.relate(Relation::Same, part, "", alias, words(["let"]));
        source.join(alias, words(["literal"]));

        let mut classes = Classes::<Words>::default();
        let [here] = nodes(&mut classes);
        let first = classes.embed(&source, &"first use");
        let second = classes.embed(&source, &"second use");
        assert_eq!(first.of(part), first.of(alias));
        assert_ne!(first.of(owner), second.of(owner));

        let snapshot = classes.snapshot();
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
        assert_eq!(source.snapshot().nodes.len(), 2, "the classes embedded are as they were");

        // What is made anew is of these classes as any node is.
        classes.relate(Relation::Same, here, "", first.of(owner), words(["call"]));
        assert_eq!(classes.snapshot().node(here.index()).ids, [here.index(), first.of(owner).index()]);
    }

    #[test]
    #[should_panic(expected = "is taken or decided")]
    fn classes_with_a_decision_are_not_embedded() {
        let mut source = Classes::<Words>::default();
        source.add();
        assert!(decide(&mut source, "u8").is_some());
        Classes::<Words>::default().embed(&source, &"use");
    }

    #[test]
    fn a_member_put_back_undecided_is_as_it_was_and_is_taken_again() {
        let mut classes = Classes::<Words>::default();
        let [first, second] = nodes(&mut classes);
        classes.relate(Relation::Part, first, "x", second, words([]));
        classes.relate(Relation::Enter, second, "", first, words([]));
        classes.join(second, words(["literal"]));

        // The two wait on one another, and only the first is decided now.
        let taken = classes.take().expect("the two wait on nothing else");
        assert_eq!(taken.members().iter().map(|member| member.node).collect::<Vec<_>>(), [first, second]);
        classes.put(taken, |_, member| (member.node == first).then(|| words(["Vec"])));
        let snapshot = classes.snapshot();
        assert_eq!(snapshot.node(second.index()).record, words(["literal"]));
        assert_eq!((snapshot.node(second.index()).decision.clone(), snapshot.node(second.index()).taken), (None, false));

        let taken = classes.take().expect("the second is undecided");
        let [member] = taken.members() else {
            panic!("the first is decided, and the second is taken alone");
        };
        assert_eq!((member.node, &member.record, &member.decision), (second, &words(["literal"]), &None));
        assert_eq!(taken.waited(first), Some(&words(["Vec"])));
        classes.put(taken, |_, _| Some(words(["u8"])));
        // The first waits on the second, and was decided before it: the
        // decision of the second is news to it.
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![first]));
        assert_eq!(decide(&mut classes, "none"), None);
    }

    #[test]
    fn a_node_left_as_it_was_is_taken_again_with_news_and_a_last_time_with_none() {
        let mut classes = Classes::<Words>::default();
        let [watcher, first, second] = nodes(&mut classes);
        classes.relate(Relation::Watches, watcher, "", first, words([]));
        classes.relate(Relation::Watches, watcher, "", second, words([]));

        // It watches and does not wait, so it is taken with nothing decided.
        let taken = classes.take().expect("the watcher waits on nothing");
        assert_eq!(taken.members().iter().map(|member| member.node).collect::<Vec<_>>(), [watcher]);
        assert_eq!((taken.waited(first), taken.is_last()), (None, false));
        classes.put(taken, |_, _| None);

        // The decision of what it watches is news to it.
        assert_eq!(decide(&mut classes, "u8"), Some(vec![first]));
        let taken = classes.take().expect("what the watcher watches was decided");
        assert_eq!(taken.members()[0].node, watcher);
        assert_eq!((taken.waited(first), taken.waited(second), taken.is_last()), (Some(&words(["u8"])), None, false));
        classes.put(taken, |_, _| None);

        // With no news it is not due, and is taken only once nothing else is.
        let taken = classes.take().expect("the second waits on nothing");
        assert_eq!(taken.members()[0].node, second);
        classes.put(taken, |_, _| None);
        let taken = classes.take().expect("two nodes are left as they were");
        assert!(taken.is_last());
        let last = taken.members()[0].node;
        classes.put(taken, |_, _| Some(words(["decided"])));
        assert_eq!(last, watcher);
        // The other was left with nothing new, and the decision of the watcher
        // is nothing it reads.
        let taken = classes.take().expect("the second is left as it was");
        assert_eq!((taken.members()[0].node, taken.is_last()), (second, true));
        classes.put(taken, |_, _| Some(words(["decided"])));
        // The watcher is decided, and is still handed what it watches.
        let taken = classes.take().expect("what the watcher watches was decided");
        assert_eq!((taken.members()[0].node, taken.waited(second)), (watcher, Some(&words(["decided"]))));
        classes.put(taken, |_, _| Some(words(["decided"])));
        assert_eq!(decide(&mut classes, "none"), None);
    }

    #[test]
    #[should_panic(expected = "taken last is decided")]
    fn what_is_taken_last_and_left_as_it_was_panics() {
        let mut classes = Classes::<Words>::default();
        classes.add();
        let taken = classes.take().expect("the node waits on nothing");
        classes.put(taken, |_, _| None);
        let taken = classes.take().expect("the node was left as it was");
        assert!(taken.is_last());
        classes.put(taken, |_, _| None);
    }

    /// A node made one with another by a law, where no edge is given between
    /// the two, has what the other had as news: a node left as it was is taken
    /// again with it, and not a last time, and a decided node is handed what
    /// was recorded of the node it was made one with.
    #[test]
    fn a_node_made_one_with_another_is_taken_with_what_the_other_had() {
        // `decided` is given what its decision is, and none where it is left
        // as it was. Each of the two is held by a node of its own, and is made
        // one with the other once those two are.
        let after = |decided: Option<&'static str>| {
            let mut classes = Classes::<Words>::default();
            let [owner, other, first, second] = nodes(&mut classes);
            classes.relate(Relation::Holds, owner, "k", first, words([]));
            classes.relate(Relation::Holds, other, "k", second, words([]));
            classes.join(second, words(["bool"]));
            for (node, decision) in [(owner, Some("o")), (other, Some("o")), (first, decided), (second, None)] {
                let taken = classes.take().expect("each waits on nothing");
                assert_eq!(taken.members()[0].node, node);
                classes.put(taken, |_, _| decision.map(|word| words([word])));
            }
            classes.relate(Relation::Same, owner, "", other, words([]));
            let mut handed = Vec::new();
            while let Some(taken) = classes.take() {
                let member = &taken.members()[0];
                handed.push((member.node, member.record.clone(), member.decision.clone(), taken.is_last()));
                classes.put(taken, |_, member| Some(member.decision.clone().unwrap_or(words(["late"]))));
            }
            (handed, owner, first)
        };
        let (handed, owner, one) = after(Some("u8"));
        assert_eq!(
            handed,
            [(owner, words([]), Some(words(["o"])), false), (one, words(["bool"]), Some(words(["u8"])), false)],
            "a decided node is handed what was recorded of the node left"
        );
        let (handed, owner, one) = after(None);
        assert_eq!(
            handed,
            [(owner, words([]), Some(words(["o"])), false), (one, words(["bool"]), None, false)],
            "two nodes left are taken as one with news, and not a last time"
        );
    }

    /// A node has news while a taking of it would hand out something other than
    /// its last taking did, whatever made the difference. Nothing but what the
    /// classes hold tells it.
    #[test]
    fn a_node_has_news_by_what_a_taking_of_it_would_hand_out() {
        // A watcher left as it was, with what it watches decided as `u8`.
        let left = || {
            let mut classes = Classes::<Words>::default();
            let [watched, watcher] = nodes(&mut classes);
            classes.relate(Relation::Watches, watcher, "", watched, words([]));
            assert_eq!(decide(&mut classes, "u8"), Some(vec![watched]));
            let taken = classes.take().expect("the watcher waits on nothing");
            assert_eq!((taken.members()[0].node, taken.waited(watched)), (watcher, Some(&words(["u8"]))));
            classes.put(taken, |_, _| None);
            (classes, watched, watcher)
        };
        // The next taking of the watcher: what it is handed of what it watches,
        // its edges, and whether it is taken a last time.
        let next = |classes: &mut Classes<Words>, watched: Node<Words>, watcher: Node<Words>| loop {
            let taken = classes.take().expect("the watcher is left as it was");
            if taken.members()[0].node != watcher {
                classes.put(taken, |_, member| Some(member.record.clone()));
                continue;
            }
            let handed = (taken.waited(watched).cloned(), taken.edges().len(), taken.is_last());
            classes.put(taken, |_, _| Some(words(["decided"])));
            break handed;
        };

        // With nothing more, it is taken a last time with what it was handed.
        let (mut classes, watched, watcher) = left();
        assert_eq!(next(&mut classes, watched, watcher), (Some(words(["u8"])), 1, true));

        // What it was handed is decided as more.
        let (mut classes, watched, watcher) = left();
        classes.join(watched, words(["bool"]));
        assert_eq!(next(&mut classes, watched, watcher), (Some(words(["bool", "u8"])), 1, false));

        // It has an edge it was not taken with, though the other end of it is
        // not decided.
        let (mut classes, watched, watcher) = left();
        let [other] = nodes(&mut classes);
        classes.relate(Relation::Holds, watcher, "k", other, words([]));
        assert_eq!(next(&mut classes, watched, watcher), (Some(words(["u8"])), 2, false));

        // An edge it has is given one more label.
        let (mut classes, watched, watcher) = left();
        classes.relate(Relation::Watches, watcher, "", watched, words(["once more"]));
        assert_eq!(next(&mut classes, watched, watcher), (Some(words(["u8"])), 1, false));

        // The same fact given once more is no news.
        let (mut classes, watched, watcher) = left();
        classes.relate(Relation::Watches, watcher, "", watched, words([]));
        assert_eq!(next(&mut classes, watched, watcher), (Some(words(["u8"])), 1, true));
    }
}

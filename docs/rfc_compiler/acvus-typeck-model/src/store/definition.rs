//! The classes computed as their definition states: every law is looked for
//! over all the edges, every group over all the nodes, and what the decided
//! nodes wait along after every fact a decision gives.
//!
//! [`super::classes`] keeps what this works out anew each time. This is here
//! to hold it to: given the same facts and deciding the same groups, the two
//! hand out the same, hold the same, and stop at the same fact.

use std::collections::btree_map::Entry as MapEntry;
use std::collections::{BTreeMap, BTreeSet};
use std::mem;

use crate::primitive::id::{Arena, Id};

use super::classes::{Class, Edge, Join, Node, Seen, Snapshot, Toward};

/// An edge by what tells it from every other: its relation, its source, its
/// key and its target.
type EdgeKey<C> = (<C as Class>::Relation, Node<C>, <C as Class>::Key, Node<C>);

/// Edges, each with its label.
type Edges<C> = BTreeMap<EdgeKey<C>, <C as Class>::Label>;

/// What a group is handed: its members with their records, the edges they wait
/// along, and the decisions of what those lead to.
pub struct Handed<C>
where
    C: Class,
{
    pub members: BTreeMap<Node<C>, C>,
    pub edges: Vec<Edge<C>>,
    pub waited: BTreeMap<Node<C>, C::Decision>,
}

/// What a handle names: a node, where it is in its one way to a decision, or
/// the handle its node was made one with.
#[derive(Clone, Debug)]
enum Slot<C>
where
    C: Class,
{
    /// In the classes, to be decided, with what it was given.
    Open(C),
    /// Handed out, with its record, by the `Classes::decide_of` that is
    /// deciding it.
    Taken,
    Decided(C::Decision),
    Link(Node<C>),
}

#[derive(Clone, Debug)]
pub struct Classes<C>
where
    C: Class,
{
    slots: Arena<Node<C>, Slot<C>>,
    /// Every edge, between roots.
    edges: Edges<C>,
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

impl<C> Classes<C>
where
    C: Class,
{
    /// Where facts are given the classes from outside: what the text gives,
    /// before anything is decided.
    ///
    /// # Panics
    ///
    /// Panics where a node is decided: from then on the classes are given
    /// facts only by a decision, with it.
    pub fn facts(&mut self) -> Facts<'_, C> {
        assert!(self.roots().all(|root| self.decided(root).is_none()), "a node is decided, and the classes are given facts by no decision");
        Facts {
            classes: self,
            held: BTreeMap::new(),
        }
    }

    /// Decides the group `member` is of, as `Classes::decide` of the classes
    /// decides the group it takes.
    ///
    /// # Panics
    ///
    /// Panics where that group is not due, and where the classes stop.
    pub fn decide_of<F>(&mut self, member: Node<C>, by: F)
    where
        F: FnOnce(&Handed<C>, &mut Facts<'_, C>) -> BTreeMap<Node<C>, C::Decision>,
    {
        let due = self.due(member).expect("the group handed out is due");
        let mut group = Handed {
            members: BTreeMap::new(),
            edges: Vec::new(),
            waited: BTreeMap::new(),
        };
        let mut along = BTreeMap::new();
        for member in &due {
            let (of_member, on) = self.waits(*member);
            along.extend(of_member);
            for on in on.into_iter().filter(|on| !due.contains(on)) {
                let decision = self.decided(on).expect("what a group that is due waits on outside it is decided");
                group.waited.insert(on, decision.clone());
            }
        }
        group.edges = along
            .into_iter()
            .map(|((relation, source, key, target), label)| Edge {
                relation,
                source,
                key,
                target,
                label,
            })
            .collect();
        for member in &due {
            let Slot::Open(record) = mem::replace(self.slots.get_mut(*member), Slot::Taken) else {
                unreachable!("{member:?} is due, and so undecided");
            };
            group.members.insert(*member, record);
        }
        // What each node that is decided, or is a member, waits along: what it
        // was handed, which stays as it is from here on.
        let settled: Vec<Node<C>> = self.roots().filter(|root| !matches!(self.slots.get(*root), Slot::Open(_))).collect();
        let mut facts = Facts {
            held: settled.into_iter().map(|root| (root, self.waits(root).0)).collect(),
            classes: self,
        };
        let mut decisions = by(&group, &mut facts);
        for member in group.members.keys() {
            let Some(decision) = decisions.remove(member) else {
                panic!("{member:?} is taken, and is not decided");
            };
            *self.slots.get_mut(*member) = Slot::Decided(decision);
        }
        assert!(decisions.is_empty(), "{:?} are decided, and were not taken", decisions.keys());
    }

    /// Everything the classes hold, to be looked at. It names a node by a
    /// number, which no operation takes.
    pub fn snapshot(&self) -> Snapshot<C> {
        let mut nodes: BTreeMap<usize, Seen<C>> = BTreeMap::new();
        for root in self.roots() {
            let (record, decision) = match self.slots.get(root) {
                Slot::Open(record) => (record.clone(), None),
                Slot::Decided(decision) => (C::default(), Some(decision.clone())),
                Slot::Taken | Slot::Link(_) => unreachable!("no node is taken between two decisions, and a root is no link"),
            };
            let seen = Seen {
                ids: Vec::new(),
                record,
                decision,
            };
            nodes.insert(root.index(), seen);
        }
        for (node, _) in self.slots.iter() {
            nodes.get_mut(&self.find(node).index()).expect("a root is a node").ids.push(node.index());
        }
        let edges = self
            .edges
            .iter()
            .map(|((relation, source, key, target), label)| Edge {
                relation: *relation,
                source: source.index(),
                key: key.clone(),
                target: target.index(),
                label: label.clone(),
            })
            .collect();
        Snapshot { nodes, edges }
    }

    /// The group `node` is of, where it is due: its members wait on nothing
    /// undecided outside it.
    fn due(&self, node: Node<C>) -> Option<BTreeSet<Node<C>>> {
        let decided = |node: Node<C>| self.decided(node).is_some();
        let pending = |from: Node<C>| self.waits(from).1.into_iter().filter(|on| !decided(*on));
        let node = self.find(node);
        if decided(node) {
            return None;
        }
        let group: BTreeSet<Node<C>> = reach(node, pending)
            .into_iter()
            .filter(|other| reach(*other, pending).contains(&node))
            .chain([node])
            .collect();
        let ready = group.iter().all(|member| self.waits(*member).1.into_iter().all(|on| group.contains(&on) || decided(on)));
        ready.then_some(group)
    }

    /// What `node` waits along: the edges of the paths of [`Class::WAITS`]
    /// from it, each with its label, and the nodes those paths lead to, which
    /// it waits on, itself left out.
    ///
    /// An edge is of a path wherever the path goes along it, whether or not it
    /// goes on from there: an edge that comes to lie further along is one more
    /// of them.
    fn waits(&self, node: Node<C>) -> (Edges<C>, BTreeSet<Node<C>>) {
        let (mut along, mut on) = (BTreeMap::new(), BTreeSet::new());
        for path in C::WAITS {
            let mut at = BTreeSet::from([node]);
            for step in *path {
                let mut next = BTreeSet::new();
                for (edge, label) in self.edges.iter().filter(|(edge, _)| edge.0 == step.relation) {
                    let (from, to) = match step.toward {
                        Toward::Target => (edge.1, edge.3),
                        Toward::Source => (edge.3, edge.1),
                    };
                    if at.contains(&from) {
                        along.insert(edge.clone(), label.clone());
                        next.insert(to);
                    }
                }
                at = next;
            }
            on.extend(at);
        }
        on.remove(&node);
        (along, on)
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
        for (relation, source, _, target) in self.edges.keys() {
            let of_relation = |from: Node<C>| self.edges.keys().filter(move |edge| edge.0 == *relation && edge.1 == from).map(|edge| edge.3);
            if C::law(*relation).cycle && source != target && reach(*target, of_relation).contains(source) {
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
        let (kept, gone) = (one.min(other), one.max(other));
        let left = match mem::replace(self.slots.get_mut(gone), Slot::Link(kept)) {
            Slot::Open(record) => record,
            _ => panic!("{gone:?} is decided, and is made one with {kept:?}"),
        };
        let Slot::Open(held) = self.slots.get_mut(kept) else {
            panic!("{kept:?} is decided, and is made one with {gone:?}");
        };
        held.join(left);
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

    /// Every node, by its root.
    fn roots(&self) -> impl Iterator<Item = Node<C>> {
        self.slots.iter().filter(|(_, slot)| !matches!(slot, Slot::Link(_))).map(|(node, _)| node)
    }

    fn decided(&self, root: Node<C>) -> Option<&C::Decision> {
        match self.slots.get(root) {
            Slot::Decided(decision) => Some(decision),
            _ => None,
        }
    }
}

/// Where facts are given the classes: all of the classes that whoever gives
/// them reaches. It is had from [`Classes::facts`] while no node is decided,
/// and is handed to a decision by `Classes::decide_of`.
pub struct Facts<'a, C>
where
    C: Class,
{
    classes: &'a mut Classes<C>,
    /// The edges each node that is decided, or is a member of the group being
    /// decided, waits along, as they were when the group was taken.
    held: BTreeMap<Node<C>, Edges<C>>,
}

impl<C> Facts<'_, C>
where
    C: Class,
{
    /// Makes a node, given no record.
    pub fn add(&mut self) -> Node<C> {
        self.classes.slots.push(Slot::Open(C::default()))
    }

    /// Gives `node` the record `record`.
    ///
    /// # Panics
    ///
    /// Panics where the node is decided, or is being decided: its decision is
    /// of the record it was taken with.
    pub fn join(&mut self, node: Node<C>, record: C) {
        let root = self.classes.find(node);
        let Slot::Open(held) = self.classes.slots.get_mut(root) else {
            panic!("{root:?} is decided, and is given a record");
        };
        held.join(record);
    }

    /// Gives the relation `relation` an edge from `source` to `target`, of the
    /// key `key`, with `label`.
    ///
    /// Making two nodes one is this, of a relation whose law is that an edge
    /// makes its ends one: the label is kept on the node, as what made it one.
    ///
    /// # Panics
    ///
    /// Panics where the edge, or what the laws make one by it, gives a node
    /// that is decided or is being decided an edge to wait along or a label on
    /// one it waits along, or makes it one with another node.
    pub fn relate(&mut self, relation: C::Relation, source: Node<C>, key: C::Key, target: Node<C>, label: C::Label) {
        let edge = (relation, self.classes.find(source), key, self.classes.find(target));
        self.classes.insert(edge, label);
        self.classes.close();
        self.hold();
    }

    /// Stops where a node that is decided, or is being decided, does not wait
    /// along the edges it waited along when its group was taken, each as it
    /// was then.
    fn hold(&self) {
        for (node, held) in &self.held {
            // The ends of an edge are named by their roots, and an end that is
            // not decided may have been made one with another node since.
            let mut before: Edges<C> = BTreeMap::new();
            for ((relation, source, key, target), label) in held {
                let edge = (*relation, self.classes.find(*source), key.clone(), self.classes.find(*target));
                match before.entry(edge) {
                    MapEntry::Occupied(mut one) => one.get_mut().join(label.clone()),
                    MapEntry::Vacant(free) => {
                        free.insert(label.clone());
                    }
                }
            }
            for (edge, label) in self.classes.waits(*node).0 {
                match before.get(&edge) {
                    None => panic!("{node:?} is decided, and comes to wait along {edge:?}"),
                    Some(held) if *held != label => panic!("{node:?} is decided, and {edge:?}, which it waits along, is given a label"),
                    Some(_) => {}
                }
            }
        }
    }
}

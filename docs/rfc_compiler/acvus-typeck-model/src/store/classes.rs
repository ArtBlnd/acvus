//! The classes: a graph whose nodes are equivalence classes of ids, kept as a
//! [`Class`] declares it.
//!
//! What is given the classes is facts: that a node is, that a record is in a
//! node, that an edge of a relation goes from a node to another, and every fact
//! of other classes, under new ids. The classes are the least state that
//! holds every fact given and is closed under the laws of the relations
//! ([`Law`]). That state is one, as the states closed under the laws are closed
//! under intersection, so it depends on neither the order the facts are given
//! in nor how often each is given.
//!
//! Facts are given the classes through [`Facts`], and in two places only: from
//! outside while no node is decided, and from then on by a decision, as what
//! it gives.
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
//! What the definition states is kept as the facts come, and not worked out
//! anew: a fact is given at the cost of what it changes, and a group is handed
//! out at the cost of what it is handed.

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

/// How the classes of `Source` are made anew among the classes of `Self`.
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

/// What an edge holds: its label, and the nodes that are decided, or are being
/// decided, and wait along it. For those it stays as it is.
type Held<C> = (<C as Class>::Label, BTreeSet<Node<C>>);

/// The edges of one relation that leave a node, by key and target.
type Leaving<C> = BTreeMap<(<C as Class>::Key, Node<C>), Held<C>>;

/// The edges of one relation that come to a node, by key and source.
type Coming<C> = BTreeSet<(<C as Class>::Key, Node<C>)>;

/// What a handle names: a node, or the handle its node was made one with.
#[derive(Clone, Debug)]
enum Slot<C>
where
    C: Class,
{
    Root(Root<C>),
    Link(Node<C>),
}

/// Where a node is in its one way to a decision.
#[derive(Clone, Debug)]
enum State<C>
where
    C: Class,
{
    /// In the classes, to be decided, with what it was given.
    Open(C),
    /// Handed out, with its record, by the [`Classes::decide`] that is
    /// deciding it.
    Taken,
    Decided(C::Decision),
}

/// A node, with every edge that has it as an end.
#[derive(Clone, Debug)]
struct Root<C>
where
    C: Class,
{
    state: State<C>,
    /// The least of its handles, which it is shown by.
    least: Node<C>,
    /// Its handles and its edges, counted. Of two nodes made one, the one of
    /// fewer is moved into the other, so each is moved few times.
    weight: usize,
    /// The edges that leave it, by relation.
    out: BTreeMap<C::Relation, Leaving<C>>,
    /// The edges that come to it, by relation.
    inn: BTreeMap<C::Relation, Coming<C>>,
    /// The nodes it waits on that the search for a group has not followed.
    unfollowed: Vec<Node<C>>,
    /// Its place on the path of that search, where it is on it.
    at: Option<usize>,
}

/// Each structure here holds, as facts come, what the definition works out of
/// all of them: a fact is given at the cost of what it changes, and a group is
/// handed out at the cost of what it is handed. Facts only come, so nothing
/// held is ever taken back.
#[derive(Clone, Debug)]
pub struct Classes<C>
where
    C: Class,
{
    slots: Arena<Node<C>, Slot<C>>,
    /// Pairs of nodes a law makes one, not made one yet.
    asked: Vec<(Node<C>, Node<C>)>,
    /// A node that is decided, or is being decided, with an edge that came to
    /// lie on a path it waits along. Whether it waited along that edge is held
    /// once the laws ask for no more.
    suspects: Vec<(Node<C>, EdgeKey<C>)>,
    /// The search for a group that is due: a path of undecided nodes, each
    /// waiting on the next. It is kept from one decision to the next.
    path: Vec<Node<C>>,
    /// Where each group begins on the path: the nodes from one bound to the
    /// next wait on one another.
    bounds: Vec<usize>,
    /// The places on the path of nodes that have a node they wait on
    /// unfollowed.
    unfinished: BTreeSet<usize>,
    /// The handles below this were looked at as where a path may begin.
    begun: u32,
    /// How many nodes are not decided, and how many are.
    undecided: usize,
    decided: usize,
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
            asked: Vec::new(),
            suspects: Vec::new(),
            path: Vec::new(),
            bounds: Vec::new(),
            unfinished: BTreeSet::new(),
            begun: 0,
            undecided: 0,
            decided: 0,
        }
    }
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
        assert!(self.decided == 0, "a node is decided, and the classes are given facts by no decision");
        Facts { classes: self }
    }

    /// Decides one group: undecided nodes that wait on one another, and on
    /// nothing undecided besides. `by` is handed the group, which is all that
    /// its members wait along, and gives what each member is decided as and,
    /// through the [`Facts`] it is handed, the facts those decisions give. The
    /// decisions and the facts are in the classes together when this returns.
    /// Returns false where every node is decided, and `by` is then not called.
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
        F: FnOnce(&Group<C>, &mut Facts<'_, C>) -> BTreeMap<Node<C>, C::Decision>,
    {
        let Some(due) = self.due() else {
            assert!(self.undecided == 0, "a node is undecided, and no group is due");
            return false;
        };
        let mut group = Group {
            members: BTreeMap::new(),
            edges: Vec::new(),
            waited: BTreeMap::new(),
        };
        let mut along: BTreeMap<EdgeKey<C>, C::Label> = BTreeMap::new();
        for member in &due {
            let (edges, on) = self.waits(*member);
            for (relation, source, key, target) in edges {
                // From here on the edge stays as it is for the member.
                let (label, held) = self.edge_mut(relation, source, &key, target);
                held.insert(*member);
                let label = label.clone();
                along.insert((relation, self.root(source).least, key, self.root(target).least), label);
            }
            for on in on.into_iter().filter(|on| !due.contains(on)) {
                let State::Decided(decision) = &self.root(on).state else {
                    unreachable!("what a group that is due waits on outside it is decided");
                };
                group.waited.insert(self.root(on).least, decision.clone());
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
            let root = self.root_mut(*member);
            let State::Open(record) = mem::replace(&mut root.state, State::Taken) else {
                unreachable!("{member:?} is due, and so undecided");
            };
            group.members.insert(root.least, record);
        }
        let mut decisions = by(&group, &mut Facts { classes: self });
        for member in group.members.keys() {
            let Some(decision) = decisions.remove(member) else {
                panic!("{member:?} is taken, and is not decided");
            };
            let root = self.find(*member);
            self.root_mut(root).state = State::Decided(decision);
            self.undecided -= 1;
            self.decided += 1;
        }
        assert!(decisions.is_empty(), "{:?} are decided, and were not taken", decisions.keys());
        true
    }

    /// Everything the classes hold, to be looked at. It names a node by a
    /// number, which no operation takes.
    pub fn snapshot(&self) -> Snapshot<C> {
        let mut nodes: BTreeMap<usize, Seen<C>> = BTreeMap::new();
        let mut edges = Vec::new();
        for (_, slot) in self.slots.iter() {
            let Slot::Root(root) = slot else {
                continue;
            };
            let (record, decision) = match &root.state {
                State::Open(record) => (record.clone(), None),
                State::Decided(decision) => (C::default(), Some(decision.clone())),
                State::Taken => unreachable!("no node is taken between two decisions"),
            };
            let seen = Seen {
                ids: Vec::new(),
                record,
                decision,
            };
            nodes.insert(root.least.index(), seen);
            for (relation, leaving) in &root.out {
                for ((key, target), (label, _)) in leaving {
                    edges.push(Edge {
                        relation: *relation,
                        source: root.least.index(),
                        key: key.clone(),
                        target: self.root(*target).least.index(),
                        label: label.clone(),
                    });
                }
            }
        }
        for (node, _) in self.slots.iter() {
            let least = self.root(self.find(node)).least;
            nodes.get_mut(&least.index()).expect("a node is shown by its least handle").ids.push(node.index());
        }
        edges.sort_by(|one, other| (one.relation, one.source, &one.key, one.target).cmp(&(other.relation, other.source, &other.key, other.target)));
        Snapshot { nodes, edges }
    }

    /// A group that is due: undecided nodes that wait on one another, and on
    /// nothing undecided besides. It is taken off the path.
    ///
    /// The path goes from a node to one it waits on that is undecided. Where it
    /// comes back to a node on it, the nodes from there on wait on one another,
    /// and are one group from then on. Where the group at its end has every
    /// node it waits on followed, each of those is decided or of the group, so
    /// the group is due. A wait is followed once, so all the groups are found
    /// at the cost of all the waits.
    fn due(&mut self) -> Option<Vec<Node<C>>> {
        loop {
            let Some(bound) = self.bounds.last().copied() else {
                // A path begins at a node that is undecided and was on none.
                let begin = (self.begun..self.slots.len() as u32).map(|index| Node::<C> { index, class: PhantomData }).find(|node| {
                    matches!(self.slots.get(*node), Slot::Root(root) if matches!(root.state, State::Open(_)) && root.at.is_none())
                });
                let begin = begin?;
                self.begun = begin.index;
                self.push(begin);
                continue;
            };
            let Some(place) = self.unfinished.range(bound..).next_back().copied() else {
                let members: BTreeSet<Node<C>> = self.path.drain(bound..).collect::<Vec<_>>().into_iter().map(|node| self.find(node)).collect();
                self.bounds.pop();
                for member in &members {
                    self.root_mut(*member).at = None;
                }
                return Some(members.into_iter().collect());
            };
            let node = self.find(self.path[place]);
            let Some(on) = self.root_mut(node).unfollowed.pop() else {
                self.unfinished.remove(&place);
                continue;
            };
            let on = self.find(on);
            let waited = self.root(on);
            match (&waited.state, waited.at) {
                // What is decided, or is being decided, is waited on no more.
                (State::Taken | State::Decided(_), _) => {}
                // It is on the path: the path came back to it.
                (State::Open(_), Some(back)) => {
                    while self.bounds.last().is_some_and(|bound| *bound > back) {
                        self.bounds.pop();
                    }
                }
                (State::Open(_), None) => self.push(on),
            }
        }
    }

    /// Puts `node` at the end of the path, as a group of its own.
    fn push(&mut self, node: Node<C>) {
        let place = self.path.len();
        self.path.push(node);
        self.bounds.push(place);
        let root = self.root_mut(node);
        root.at = Some(place);
        if !root.unfollowed.is_empty() {
            self.unfinished.insert(place);
        }
    }

    /// The nodes `steps` lead to from `from`, in their order.
    fn forth(&self, steps: &[Step<C::Relation>], from: Node<C>) -> BTreeSet<Node<C>> {
        let mut at = BTreeSet::from([from]);
        for step in steps {
            at = at.iter().flat_map(|node| self.next(*step, *node)).map(|(_, to)| to).collect();
        }
        at
    }

    /// The nodes `steps` lead from to `to`.
    fn back(&self, steps: &[Step<C::Relation>], to: Node<C>) -> BTreeSet<Node<C>> {
        let mut at = BTreeSet::from([to]);
        for step in steps.iter().rev() {
            let against = Step {
                relation: step.relation,
                toward: match step.toward {
                    Toward::Target => Toward::Source,
                    Toward::Source => Toward::Target,
                },
            };
            at = at.iter().flat_map(|node| self.next(against, *node)).map(|(_, to)| to).collect();
        }
        at
    }

    /// The edges `step` goes along from `node`, each with the node it leads to.
    fn next(&self, step: Step<C::Relation>, node: Node<C>) -> Vec<(EdgeKey<C>, Node<C>)> {
        let root = self.root(node);
        match step.toward {
            Toward::Target => {
                let leaving = root.out.get(&step.relation).into_iter().flatten();
                leaving.map(|((key, target), _)| ((step.relation, node, key.clone(), *target), *target)).collect()
            }
            Toward::Source => {
                let coming = root.inn.get(&step.relation).into_iter().flatten();
                coming.map(|(key, source)| ((step.relation, *source, key.clone(), node), *source)).collect()
            }
        }
    }

    /// What `node` waits along: the edges of the paths of [`Class::WAITS`]
    /// from it, and the nodes those paths lead to, which it waits on, itself
    /// left out.
    ///
    /// An edge is of a path wherever the path goes along it, whether or not it
    /// goes on from there.
    fn waits(&self, node: Node<C>) -> (BTreeSet<EdgeKey<C>>, BTreeSet<Node<C>>) {
        let (mut along, mut on) = (BTreeSet::new(), BTreeSet::new());
        for path in C::WAITS {
            let mut at = BTreeSet::from([node]);
            for step in *path {
                let mut next = BTreeSet::new();
                for (edge, to) in at.iter().flat_map(|from| self.next(*step, *from)) {
                    along.insert(edge);
                    next.insert(to);
                }
                at = next;
            }
            on.extend(at);
        }
        on.remove(&node);
        (along, on)
    }

    /// Holds the edge from `source` to `target`, with `label`, as one that
    /// stays as it is for `held`: a new one of them, or the one that is held
    /// already, with the two labels joined.
    ///
    /// # Panics
    ///
    /// Panics where a node waits along one of the two and not the other, and
    /// the label of the one it waits along is not the join.
    fn place(&mut self, relation: C::Relation, source: Node<C>, key: C::Key, target: Node<C>, label: C::Label, held: BTreeSet<Node<C>>) {
        let leaving = self.root_mut(source).out.entry(relation).or_default();
        if let Some((one, of_one)) = leaving.get_mut(&(key.clone(), target)) {
            let mut joined = one.clone();
            joined.join(label.clone());
            let given = of_one.difference(&held).find(|_| joined != *one).or_else(|| held.difference(of_one).find(|_| joined != label)).copied();
            *one = joined;
            of_one.extend(held);
            if let Some(node) = given {
                let (node, edge) = (self.root(node).least, (relation, self.root(source).least, key, self.root(target).least));
                panic!("{node:?} is decided, and {edge:?}, which it waits along, is given a label");
            }
            return;
        }
        leaving.insert((key.clone(), target), (label, held));
        self.root_mut(source).weight += 1;
        let of_target = self.root_mut(target);
        of_target.inn.entry(relation).or_default().insert((key.clone(), source));
        of_target.weight += 1;

        // What the laws ask by it.
        let law = C::law(relation);
        if law.edge && source != target {
            self.asked.push((source, target));
        }
        if law.key {
            let least = (key.clone(), Node::<C> { index: 0, class: PhantomData });
            let most = (key.clone(), Node::<C> { index: u32::MAX, class: PhantomData });
            let mut of_key = self.root(source).out[&relation].range(least..=most).map(|((_, other), _)| *other);
            if let Some(other) = of_key.find(|other| *other != target) {
                self.asked.push((target, other));
            }
        }
        if law.cycle && source != target {
            let between = self.between(relation, target, source);
            self.asked.extend(between.into_iter().map(|node| (source, node)));
        }

        // What comes to wait by it: wherever a path of `WAITS` goes along the
        // edge, each node the steps before lead from comes to wait on each node
        // the steps after lead to.
        for path in C::WAITS {
            for (place, step) in path.iter().enumerate().filter(|(_, step)| step.relation == relation) {
                let (from, to) = match step.toward {
                    Toward::Target => (source, target),
                    Toward::Source => (target, source),
                };
                let waiting = self.back(&path[..place], from);
                if waiting.is_empty() {
                    continue;
                }
                let on = self.forth(&path[place + 1..], to);
                for node in waiting {
                    let root = self.root_mut(node);
                    if !matches!(root.state, State::Open(_)) {
                        self.suspects.push((node, (relation, source, key.clone(), target)));
                        continue;
                    }
                    root.unfollowed.extend(on.iter().filter(|on| **on != node));
                    if let (Some(at), false) = (root.at, root.unfollowed.is_empty()) {
                        self.unfinished.insert(at);
                    }
                }
            }
        }
    }

    /// The nodes on the ways from `from` to `to` along `relation`, the two
    /// among them, or none where no way leads: the nodes a cycle through an
    /// edge from `to` to `from` goes by.
    ///
    /// The two are searched from at once, forth from one and back from the
    /// other, a node of each in turn, until one search has no more: it is then
    /// the lesser of what `from` leads to and what leads to `to` that was
    /// looked at.
    fn between(&self, relation: C::Relation, from: Node<C>, to: Node<C>) -> BTreeSet<Node<C>> {
        let step = |toward: Toward| Step { relation, toward };
        let (mut forth, mut back) = (BTreeSet::from([from]), BTreeSet::from([to]));
        let (mut ahead, mut behind) = (vec![from], vec![to]);
        // A node is taken off each only while both have one: one taken off and
        // not looked at would be lost to its search.
        while let (Some(one), Some(other)) = (ahead.last().copied(), behind.last().copied()) {
            ahead.pop();
            behind.pop();
            for (_, next) in self.next(step(Toward::Target), one) {
                if forth.insert(next) {
                    ahead.push(next);
                }
            }
            for (_, next) in self.next(step(Toward::Source), other) {
                if back.insert(next) {
                    behind.push(next);
                }
            }
        }
        // One search is done. Where it found the other's end, a way leads, and
        // the other search is done too.
        let led = if ahead.is_empty() { forth.contains(&to) } else { back.contains(&from) };
        if !led {
            return BTreeSet::new();
        }
        for (reached, left, toward) in [(&mut forth, &mut ahead, Toward::Target), (&mut back, &mut behind, Toward::Source)] {
            while let Some(one) = left.pop() {
                for (_, next) in self.next(step(toward), one) {
                    if reached.insert(next) {
                        left.push(next);
                    }
                }
            }
        }
        forth.intersection(&back).copied().collect()
    }

    /// Makes nodes one until no law asks for more, and then holds that no node
    /// that is decided, or is being decided, came to wait along an edge.
    fn close(&mut self) {
        while let Some((one, other)) = self.asked.pop() {
            let (one, other) = (self.find(one), self.find(other));
            if one != other {
                self.unite(one, other);
            }
        }
        for (node, (relation, source, key, target)) in mem::take(&mut self.suspects) {
            let (source, target) = (self.find(source), self.find(target));
            if !self.edge_mut(relation, source, &key, target).1.contains(&node) {
                let (node, edge) = (self.root(node).least, (relation, self.root(source).least, key, self.root(target).least));
                panic!("{node:?} is decided, and comes to wait along {edge:?}");
            }
        }
    }

    /// Makes the nodes at the roots `one` and `other` one. The one of less
    /// weight is moved into the other: its record, and each of its edges.
    ///
    /// # Panics
    ///
    /// Panics where either is decided, or is being decided: it would have what
    /// the other has, which its decision is not of.
    fn unite(&mut self, one: Node<C>, other: Node<C>) {
        for (node, with) in [(one, other), (other, one)] {
            if !matches!(self.root(node).state, State::Open(_)) {
                panic!("{:?} is decided, and is made one with {:?}", self.root(node).least, self.root(with).least);
            }
        }
        let (kept, gone) = if self.root(one).weight >= self.root(other).weight { (one, other) } else { (other, one) };
        let Slot::Root(left) = mem::replace(self.slots.get_mut(gone), Slot::Link(kept)) else {
            unreachable!("{gone:?} is a root");
        };
        // Its handles are counted with those of the other. Its edges leave the
        // nodes at their other ends, to be held, and counted, anew.
        let handles = left.weight - left.out.values().map(BTreeMap::len).sum::<usize>() - left.inn.values().map(BTreeSet::len).sum::<usize>();
        let moved = |end: Node<C>| if end == gone { kept } else { end };
        let mut edges = Vec::new();
        for (relation, leaving) in left.out {
            for ((key, target), (label, held)) in leaving {
                if target != gone {
                    let of_target = self.root_mut(target);
                    of_target.inn.get_mut(&relation).expect("an edge is held at both ends").remove(&(key.clone(), gone));
                    of_target.weight -= 1;
                }
                edges.push((relation, kept, key, moved(target), label, held));
            }
        }
        for (relation, coming) in left.inn {
            for (key, source) in coming.into_iter().filter(|(_, source)| *source != gone) {
                let of_source = self.root_mut(source);
                let (label, held) = of_source.out.get_mut(&relation).and_then(|leaving| leaving.remove(&(key.clone(), gone))).expect("an edge is held at both ends");
                of_source.weight -= 1;
                edges.push((relation, source, key, kept, label, held));
            }
        }
        let root = self.root_mut(kept);
        let (State::Open(record), State::Open(of_left)) = (&mut root.state, left.state) else {
            unreachable!("the two are undecided");
        };
        record.join(of_left);
        root.least = root.least.min(left.least);
        root.weight += handles;
        root.unfollowed.extend(left.unfollowed);
        let of_kept = root.at;
        self.undecided -= 1;
        // Where both are on the path, the path came back from the one after to
        // the one before: the nodes from the one to the other wait on one
        // another, and those after them on the path do as they did.
        let at = match (of_kept, left.at) {
            (Some(one), Some(other)) => {
                let (before, after) = (one.min(other), one.max(other));
                self.unfinished.remove(&after);
                self.bounds.retain(|bound| *bound <= before || *bound > after);
                Some(before)
            }
            (one, other) => one.or(other),
        };
        let root = self.root_mut(kept);
        root.at = at;
        if let (Some(at), false) = (at, root.unfollowed.is_empty()) {
            self.unfinished.insert(at);
        }
        for (relation, source, key, target, label, held) in edges {
            self.place(relation, source, key, target, label, held);
        }
    }

    fn find(&self, mut node: Node<C>) -> Node<C> {
        while let Slot::Link(next) = self.slots.get(node) {
            node = *next;
        }
        node
    }

    fn root(&self, root: Node<C>) -> &Root<C> {
        let Slot::Root(of) = self.slots.get(root) else {
            unreachable!("{root:?} is not a root");
        };
        of
    }

    fn root_mut(&mut self, root: Node<C>) -> &mut Root<C> {
        let Slot::Root(of) = self.slots.get_mut(root) else {
            unreachable!("{root:?} is not a root");
        };
        of
    }

    fn edge_mut(&mut self, relation: C::Relation, source: Node<C>, key: &C::Key, target: Node<C>) -> &mut Held<C> {
        let leaving = self.root_mut(source).out.get_mut(&relation);
        leaving.and_then(|leaving| leaving.get_mut(&(key.clone(), target))).expect("the edge is held")
    }
}

/// Where facts are given the classes: all of the classes that whoever gives
/// them reaches. It is had from [`Classes::facts`] while no node is decided,
/// and is handed to a decision by [`Classes::decide`].
pub struct Facts<'a, C>
where
    C: Class,
{
    classes: &'a mut Classes<C>,
}

impl<C> Facts<'_, C>
where
    C: Class,
{
    /// Makes a node, given no record.
    pub fn add(&mut self) -> Node<C> {
        self.classes.undecided += 1;
        let least = Node {
            index: self.classes.slots.len() as u32,
            class: PhantomData,
        };
        self.classes.slots.push(Slot::Root(Root {
            state: State::Open(C::default()),
            least,
            weight: 1,
            out: BTreeMap::new(),
            inn: BTreeMap::new(),
            unfollowed: Vec::new(),
            at: None,
        }))
    }

    /// Gives `node` the record `record`.
    ///
    /// # Panics
    ///
    /// Panics where the node is decided, or is being decided: its decision is
    /// of the record it was taken with.
    pub fn join(&mut self, node: Node<C>, record: C) {
        let root = self.classes.find(node);
        let root = self.classes.root_mut(root);
        let State::Open(held) = &mut root.state else {
            panic!("{:?} is decided, and is given a record", root.least);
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
        let (source, target) = (self.classes.find(source), self.classes.find(target));
        self.classes.place(relation, source, key, target, label, BTreeSet::new());
        self.classes.close();
    }

    /// Makes every node of `source` anew, with its record, its edges and their
    /// labels as `C` lifts them under `context`, and returns which node each
    /// was made as. What is made is the facts of `source` given once more under
    /// new ids: the nodes made are one where those of `source` are, and are one
    /// with no node that was here.
    ///
    /// # Panics
    ///
    /// Panics where a node of `source` is decided, as a decision is of the
    /// classes it was made in, and where a relation is lifted to one of another
    /// law.
    pub fn embed<S>(&mut self, source: &Classes<S>, context: &<C as Lift<S>>::Context) -> Embedding<S, C>
    where
        S: Class,
        C: Lift<S>,
    {
        // Each node of `source` by its least handle, in the order of those.
        let mut roots: BTreeMap<Node<S>, Node<S>> = BTreeMap::new();
        for (node, slot) in source.slots.iter() {
            if let Slot::Root(root) = slot {
                roots.insert(root.least, node);
            }
        }
        let mut made = BTreeMap::new();
        for root in roots.values() {
            let of = source.root(*root);
            let State::Open(record) = &of.state else {
                panic!("{:?} of the classes embedded is decided", of.least);
            };
            let node = self.add();
            self.join(node, <C as Lift<S>>::record(record, context));
            made.insert(*root, node);
        }
        for (root, node) in &made {
            for (relation, leaving) in &source.root(*root).out {
                let lifted = <C as Lift<S>>::relation(*relation);
                assert!(S::law(*relation) == C::law(lifted), "{relation:?} is lifted to {lifted:?}, of another law");
                for ((key, target), (label, _)) in leaving {
                    let (source_made, target_made) = (self.classes.find(*node), self.classes.find(made[target]));
                    let (key, label) = (<C as Lift<S>>::key(key), <C as Lift<S>>::label(label, context));
                    self.classes.place(lifted, source_made, key, target_made, label, BTreeSet::new());
                    // Nothing is made one here where the lift is as `Lift`
                    // states it. The classes are closed whatever it is.
                    self.classes.close();
                }
            }
        }
        Embedding {
            made: source.slots.iter().map(|(node, _)| made[&source.find(node)]).collect(),
            source: PhantomData,
        }
    }
}

/// Which node of the classes of `C` each node of the classes of `S` was made
/// as, by one [`Facts::embed`].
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
    members: BTreeMap<Node<C>, C>,
    edges: Vec<Edge<C>>,
    waited: BTreeMap<Node<C>, C::Decision>,
}

/// An edge, as it is shown: its ends are handles where a group is handed it,
/// and the numbers of handles in a snapshot.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Edge<C, N = Node<C>>
where
    C: Class,
{
    pub relation: C::Relation,
    pub source: N,
    pub key: C::Key,
    pub target: N,
    pub label: C::Label,
}

impl<C> Group<C>
where
    C: Class,
{
    /// Each member, with everything it was given.
    pub fn members(&self) -> &BTreeMap<Node<C>, C> {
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
    pub edges: Vec<Edge<C, usize>>,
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

    fn nodes<const N: usize>(classes: &mut Classes<Words>) -> [Node<Words>; N] {
        let mut facts = classes.facts();
        std::array::from_fn(|_| facts.add())
    }

    /// Every member decided as `head`.
    fn each(group: &Group<Words>, head: &'static str) -> BTreeMap<Node<Words>, Words> {
        group.members().keys().map(|member| (*member, words([head]))).collect()
    }

    /// Decides the group that is due as `head`, giving nothing more. Returns
    /// its members, or none where every node is decided.
    fn decide(classes: &mut Classes<Words>, head: &'static str) -> Option<Vec<Node<Words>>> {
        let mut members = Vec::new();
        let decided = classes.decide(|group, _| {
            members = group.members().keys().copied().collect();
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
        let mut classes = Classes::<Words>::default();
        let mut given = classes.facts();
        let nodes: Vec<Node<Words>> = (0..count).map(|_| given.add()).collect();
        for fact in facts {
            match *fact {
                Fact::Join(node, word) => given.join(nodes[node], words([word])),
                Fact::Relate(relation, source, key, target, label) => {
                    given.relate(relation, nodes[source], key, nodes[target], words([label]));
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
        classes.facts().relate(Relation::Same, a, "", b, words(["let"]));
        let snapshot = classes.snapshot();
        assert_eq!(snapshot.node(a.index()).ids, [a.index(), b.index()]);
        let made_one = Edge {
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
        classes.facts().relate(Relation::Part, owner, "x", first, words(["read"]));
        classes.facts().relate(Relation::Part, owner, "x", second, words(["write"]));
        classes.facts().relate(Relation::Part, owner, "y", other, words(["read"]));
        let snapshot = classes.snapshot();
        assert_eq!(snapshot.node(first.index()).ids, [first.index(), second.index()]);
        assert_eq!(snapshot.node(other.index()).ids, [other.index()]);
        assert_eq!(snapshot.edges[0].label, words(["read", "write"]));
    }

    #[test]
    fn nodes_made_one_have_their_parts_of_one_key_made_one_at_any_depth() {
        let mut classes = Classes::<Words>::default();
        let [a, b, a_x, b_x, a_x_y, b_x_y] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, a, "x", a_x, words([]));
        classes.facts().relate(Relation::Part, b, "x", b_x, words([]));
        classes.facts().relate(Relation::Part, a_x, "y", a_x_y, words([]));
        classes.facts().relate(Relation::Part, b_x, "y", b_x_y, words([]));
        classes.facts().relate(Relation::Same, a, "", b, words(["let"]));
        let snapshot = classes.snapshot();
        assert_eq!(snapshot.node(a_x.index()).ids, [a_x.index(), b_x.index()]);
        assert_eq!(snapshot.node(a_x_y.index()).ids, [a_x_y.index(), b_x_y.index()]);
    }

    #[test]
    fn a_cycle_of_the_law_is_one_node_and_a_path_is_not() {
        let mut classes = Classes::<Words>::default();
        let [a, b, c, d] = nodes(&mut classes);
        classes.facts().relate(Relation::Enter, a, "", b, words([]));
        classes.facts().relate(Relation::Enter, b, "", c, words([]));
        classes.facts().relate(Relation::Enter, c, "", d, words([]));
        assert_eq!(classes.snapshot().nodes.len(), 4);
        classes.facts().relate(Relation::Enter, c, "", a, words([]));
        let snapshot = classes.snapshot();
        assert_eq!(snapshot.node(a.index()).ids, [a.index(), b.index(), c.index()]);
        assert_eq!(snapshot.node(d.index()).ids, [d.index()]);
    }

    #[test]
    fn a_cycle_of_a_relation_of_no_such_law_stays_several_nodes() {
        let mut classes = Classes::<Words>::default();
        let [a, b] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, a, "x", b, words([]));
        classes.facts().relate(Relation::Part, b, "x", a, words([]));
        assert_eq!(classes.snapshot().nodes.len(), 2);
    }

    #[test]
    fn a_node_has_the_join_of_what_every_handle_of_it_was_given() {
        let mut classes = Classes::<Words>::default();
        let [a, b] = nodes(&mut classes);
        classes.facts().join(a, words(["one"]));
        classes.facts().relate(Relation::Same, a, "", b, words([]));
        classes.facts().join(b, words(["two"]));
        assert_eq!(classes.snapshot().node(a.index()).record, words(["one", "two"]));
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
        let mut classes = Classes::<Words>::default();
        // The part is made first, so the order of the roots would have it
        // first.
        let [part, owner] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, owner, "x", part, words([]));
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![owner]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![part]));
        assert_eq!(decide(&mut classes, "none"), None);
    }

    #[test]
    fn a_group_is_handed_its_records_the_edges_it_waits_along_and_the_decisions_they_lead_to() {
        let mut classes = Classes::<Words>::default();
        let [owner, part, lower] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, owner, "x", part, words(["read"]));
        classes.facts().relate(Relation::Enter, lower, "", part, words(["let"]));
        classes.facts().join(part, words(["literal"]));
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![owner]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![lower]));

        let decided = classes.decide(|group, _| {
            assert_eq!(group.members(), &BTreeMap::from([(part, words(["literal"]))]), "the part is a group of its own");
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
        let mut classes = Classes::<Words>::default();
        let [lower, owner, part] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, owner, "x", part, words([]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![lower]));
        // The owner waits on neither: it is told nothing of its part, which is
        // undecided, nor of the node decided before it. And the edge to its
        // part, which it does not wait along, is not handed it.
        assert!(classes.decide(|group, _| {
            assert!(group.members().contains_key(&owner));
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
        let mut classes = Classes::<Words>::default();
        let [owner, part, after] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, owner, "x", part, words([]));
        classes.facts().relate(Relation::Enter, part, "", owner, words([]));
        classes.facts().relate(Relation::Enter, owner, "", after, words([]));
        assert_eq!(classes.snapshot().nodes.len(), 3);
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
        let mut classes = Classes::<Words>::default();
        // The element is made before the rule, so the order of the roots would
        // have it first.
        let [vector, element, rule] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, vector, "T", element, words([]));
        classes.facts().relate(Relation::Reads, rule, "", vector, words([]));
        classes.facts().relate(Relation::Guards, rule, "", vector, words([]));
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![vector]));

        assert!(classes.decide(|group, facts| {
            assert_eq!(group.members().keys().copied().collect::<Vec<_>>(), [rule]);
            assert_eq!(group.waited(vector), Some(&words(["Vec"])));
            // The rule is applied: the element is given its upper bound.
            facts.join(element, words(["at most u8"]));
            each(group, "applied")
        }));
        assert!(classes.decide(|group, _| {
            assert_eq!(group.members(), &BTreeMap::from([(element, words(["at most u8"]))]), "the element is a group of its own");
            each(group, "u8")
        }));
        assert_eq!(decide(&mut classes, "none"), None);
    }

    #[test]
    fn every_node_is_decided_once_a_group_at_a_time_until_none_is_undecided() {
        let mut classes = Classes::<Words>::default();
        let [a, b, c, d, e, rule] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, a, "x", b, words([]));
        classes.facts().relate(Relation::Enter, b, "", a, words([]));
        classes.facts().relate(Relation::Enter, a, "", c, words([]));
        classes.facts().relate(Relation::Part, c, "y", d, words([]));
        classes.facts().relate(Relation::Part, d, "z", e, words([]));
        classes.facts().relate(Relation::Reads, rule, "", c, words([]));
        classes.facts().relate(Relation::Guards, rule, "", d, words([]));
        let mut decided_in = Vec::new();
        while let Some(members) = decide(&mut classes, "decided") {
            decided_in.push(members);
        }
        assert_eq!(decided_in, [vec![a, b], vec![c], vec![d], vec![rule], vec![e]]);
        assert!(classes.snapshot().nodes.values().all(|seen| seen.decision == Some(words(["decided"]))));
    }

    #[test]
    fn what_a_decision_gives_is_in_the_classes_with_the_decision() {
        let mut classes = Classes::<Words>::default();
        let [vector, element, rule] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, vector, "T", element, words([]));
        classes.facts().relate(Relation::Reads, rule, "", vector, words([]));
        classes.facts().relate(Relation::Guards, rule, "", vector, words([]));
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![vector]));
        let mut made = None;
        assert!(classes.decide(|group, facts| {
            // A node made here is a lower bound of the element, which waits on
            // it from here on.
            let lower = facts.add();
            facts.join(lower, words(["literal"]));
            facts.relate(Relation::Enter, lower, "", element, words(["let"]));
            made = Some(lower);
            each(group, "applied")
        }));
        let lower = made.expect("the rule was decided");
        let snapshot = classes.snapshot();
        assert_eq!(snapshot.node(rule.index()).decision, Some(words(["applied"])));
        assert_eq!(snapshot.node(lower.index()).record, words(["literal"]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![lower]));
        assert!(classes.decide(|group, _| {
            assert!(group.members().contains_key(&element));
            assert_eq!(group.waited(lower), Some(&words(["u8"])));
            each(group, "u8")
        }));
    }

    #[test]
    fn what_is_recorded_is_made_anew_as_it_is_and_one_with_nothing_here() {
        let mut source = Classes::<Words>::default();
        let [owner, part, alias] = nodes(&mut source);
        source.facts().relate(Relation::Part, owner, "x", part, words(["read"]));
        source.facts().relate(Relation::Same, part, "", alias, words(["let"]));
        source.facts().join(alias, words(["literal"]));

        let mut classes = Classes::<Words>::default();
        let [here] = nodes(&mut classes);
        let first = classes.facts().embed(&source, &"first use");
        let second = classes.facts().embed(&source, &"second use");
        assert_eq!(first.of(part), first.of(alias));
        assert_ne!(first.of(owner), second.of(owner));

        let snapshot = classes.snapshot();
        assert_eq!(snapshot.nodes.len(), 5);
        assert_eq!(snapshot.node(here.index()).ids, [here.index()]);
        assert_eq!(snapshot.node(first.of(part).index()).record, words(["literal", "first use"]));
        assert_eq!(snapshot.node(second.of(part).index()).record, words(["literal", "second use"]));
        let part_of_first = Edge {
            relation: Relation::Part,
            source: first.of(owner).index(),
            key: "x",
            target: first.of(part).index(),
            label: words(["read"]),
        };
        assert!(snapshot.edges.contains(&part_of_first));
        assert_eq!(snapshot.edges.len(), 4);
        assert_eq!(source.snapshot().nodes.len(), 2, "what was embedded is as it was");

        // What is made anew is of this classes as any node is.
        classes.facts().relate(Relation::Same, here, "", first.of(owner), words(["call"]));
        assert_eq!(classes.snapshot().node(here.index()).ids, [here.index(), first.of(owner).index()]);
    }

    #[test]
    fn a_decision_embeds_what_is_recorded_and_relates_it_to_what_waits_on_it() {
        let mut body = Classes::<Words>::default();
        let [result] = nodes(&mut body);
        body.facts().join(result, words(["literal"]));

        let mut classes = Classes::<Words>::default();
        let [vector, element, call] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, vector, "T", element, words([]));
        classes.facts().relate(Relation::Reads, call, "", vector, words([]));
        classes.facts().relate(Relation::Guards, call, "", vector, words([]));
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![vector]));
        let mut made = None;
        assert!(classes.decide(|group, facts| {
            let instance = facts.embed(&body, &"this call");
            facts.relate(Relation::Enter, instance.of(result), "", element, words(["call"]));
            made = Some(instance.of(result));
            each(group, "called")
        }));
        let result = made.expect("the call was decided");
        assert!(classes.decide(|group, _| {
            assert_eq!(group.members(), &BTreeMap::from([(result, words(["literal", "this call"]))]), "what was embedded waits on nothing");
            each(group, "i32")
        }));
        assert!(classes.decide(|group, _| {
            assert!(group.members().contains_key(&element));
            assert_eq!(group.waited(result), Some(&words(["i32"])));
            each(group, "i32")
        }));
    }

    /// One node, decided, and one made after it by the decision of a second.
    /// `late` is given where that second decision gives its facts, the decided
    /// node and the second.
    fn after_a_decision<F>(late: F)
    where
        F: FnOnce(&mut Facts<'_, Words>, Node<Words>, Node<Words>),
    {
        let mut classes = Classes::<Words>::default();
        let [decided, second] = nodes(&mut classes);
        assert_eq!(decide(&mut classes, "u8"), Some(vec![decided]));
        classes.decide(|group, facts| {
            late(facts, decided, second);
            each(group, "u16")
        });
    }

    #[test]
    #[should_panic(expected = "is taken, and is not decided")]
    fn a_member_given_no_decision_stops_the_classes() {
        let mut classes = Classes::<Words>::default();
        classes.facts().add();
        classes.decide(|_, _| BTreeMap::new());
    }

    #[test]
    #[should_panic(expected = "are decided, and were not taken")]
    fn a_decision_of_a_node_that_was_not_taken_stops_the_classes() {
        let mut classes = Classes::<Words>::default();
        let [first, second] = nodes(&mut classes);
        classes.decide(|group, _| {
            assert!(group.members().contains_key(&first));
            BTreeMap::from([(first, words(["u8"])), (second, words(["u8"]))])
        });
    }

    #[test]
    #[should_panic(expected = "is decided, and is given a record")]
    fn a_record_given_a_decided_node_stops_the_classes() {
        after_a_decision(|facts, decided, _| facts.join(decided, words(["late"])));
    }

    #[test]
    #[should_panic(expected = "is decided, and is given a record")]
    fn a_record_given_a_member_of_the_group_being_decided_stops_the_classes() {
        after_a_decision(|facts, _, second| facts.join(second, words(["late"])));
    }

    #[test]
    #[should_panic(expected = "is decided, and comes to wait along")]
    fn a_decided_node_that_comes_to_wait_along_an_edge_stops_the_classes() {
        after_a_decision(|facts, decided, _| {
            let lower = facts.add();
            facts.relate(Relation::Enter, lower, "", decided, words(["let"]));
        });
    }

    #[test]
    #[should_panic(expected = "is decided, and comes to wait along")]
    fn a_member_that_comes_to_wait_along_an_edge_stops_the_classes() {
        after_a_decision(|facts, _, second| {
            let lower = facts.add();
            facts.relate(Relation::Enter, lower, "", second, words(["let"]));
        });
    }

    #[test]
    #[should_panic(expected = "is decided, and is made one with")]
    fn a_decided_node_made_one_with_another_stops_the_classes() {
        after_a_decision(|facts, decided, _| {
            let other = facts.add();
            facts.relate(Relation::Same, decided, "", other, words(["let"]));
        });
    }

    /// A decided part has the edge from what has it, which it waits along,
    /// given once more with another label, by a third node's decision.
    #[test]
    #[should_panic(expected = "which it waits along, is given a label")]
    fn an_edge_a_decided_node_waits_along_given_a_label_stops_the_classes() {
        let mut classes = Classes::<Words>::default();
        let [owner, part, third] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, owner, "x", part, words(["read"]));
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![owner]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![part]));
        classes.decide(|group, facts| {
            assert!(group.members().contains_key(&third));
            facts.relate(Relation::Part, owner, "x", part, words(["write"]));
            each(group, "u16")
        });
    }

    /// An edge that leads further along a path a decided node waits along is
    /// one it comes to wait along, though it has no end at that node: a rule
    /// that comes to guard what has a decided part.
    #[test]
    #[should_panic(expected = "is decided, and comes to wait along")]
    fn an_edge_further_along_a_path_a_decided_node_waits_along_stops_the_classes() {
        let mut classes = Classes::<Words>::default();
        let [owner, part, third] = nodes(&mut classes);
        classes.facts().relate(Relation::Part, owner, "x", part, words([]));
        assert_eq!(decide(&mut classes, "Vec"), Some(vec![owner]));
        assert_eq!(decide(&mut classes, "u8"), Some(vec![part]));
        classes.decide(|group, facts| {
            let rule = facts.add();
            facts.relate(Relation::Guards, rule, "", owner, words([]));
            assert!(group.members().contains_key(&third));
            each(group, "u16")
        });
    }

    /// An edge a node does not wait along bears on nothing it is decided of,
    /// and it was not handed it: a decided node, and a member, are given a
    /// part.
    #[test]
    fn a_decided_node_is_given_an_edge_it_does_not_wait_along() {
        after_a_decision(|facts, decided, second| {
            let part = facts.add();
            facts.relate(Relation::Part, decided, "x", part, words([]));
            let of_second = facts.add();
            facts.relate(Relation::Part, second, "x", of_second, words([]));
        });
    }

    #[test]
    #[should_panic(expected = "a node is decided, and the classes are given facts by no decision")]
    fn facts_given_from_outside_once_a_node_is_decided_stop_the_classes() {
        let mut classes = Classes::<Words>::default();
        let [_] = nodes(&mut classes);
        assert!(decide(&mut classes, "u8").is_some());
        classes.facts();
    }

    #[test]
    #[should_panic(expected = "of the classes embedded is decided")]
    fn classes_with_a_decision_are_not_embedded() {
        let mut source = Classes::<Words>::default();
        let [_] = nodes(&mut source);
        assert!(decide(&mut source, "u8").is_some());
        Classes::<Words>::default().facts().embed(&source, &"use");
    }

    /// The classes are held to their definition (`super::super::definition`):
    /// given the same facts, and deciding the same groups with the same facts
    /// given by the decisions, the two are the same after every step, hand
    /// each group the same, and stop at the same fact.
    #[test]
    fn the_classes_are_what_their_definition_works_out() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        use super::super::definition;

        /// A fact a decision gives: a node made, a record given the node of a
        /// number, or an edge between the nodes of two numbers.
        #[derive(Clone, Copy)]
        enum Given {
            Node,
            Record(usize, &'static str),
            Edge(Relation, usize, &'static str, usize, &'static str),
        }
        let mut seed: u64 = 0x2545_F491_4F6C_DD1D;
        let mut next = move |below: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % below as u64) as usize
        };
        let relations = [Relation::Same, Relation::Part, Relation::Enter, Relation::Guards, Relation::Reads];
        let (keys, labels) = (["x", "y"], ["a", "b"]);
        let (mut finished, mut stopped, mut groups) = (0, 0, 0);
        for _ in 0..6000 {
            let count = 2 + next(6);
            let (mut kept, mut defined) = (Classes::<Words>::default(), definition::Classes::<Words>::default());
            let mut made: Vec<Node<Words>> = (0..count).map(|_| kept.facts().add()).collect();
            assert_eq!(made, (0..count).map(|_| defined.facts().add()).collect::<Vec<_>>());
            for _ in 0..next(2 * count + 1) {
                // An edge that makes its ends one is rare, so that not every
                // node is one.
                let relation = relations[if next(8) == 0 { 0 } else { 1 + next(4) }];
                let (source, key, target, label) = (made[next(count)], keys[next(2)], made[next(count)], labels[next(2)]);
                kept.facts().relate(relation, source, key, target, words([label]));
                defined.facts().relate(relation, source, key, target, words([label]));
            }
            assert_eq!(kept.snapshot(), defined.snapshot(), "as recorded");
            loop {
                let plan: Vec<Given> = (0..next(3))
                    .map(|_| match next(6) {
                        0 => Given::Node,
                        1 => Given::Record(next(1 << 16), labels[next(2)]),
                        _ => Given::Edge(relations[if next(8) == 0 { 0 } else { 1 + next(4) }], next(1 << 16), keys[next(2)], next(1 << 16), labels[next(2)]),
                    })
                    .collect();
                // What the kept classes hand out, and how many of the facts
                // planned they took.
                let (mut handed, mut taken, mut made_kept) = (None, 0, made.clone());
                let of_kept = catch_unwind(AssertUnwindSafe(|| {
                    kept.decide(|group, facts| {
                        let waited: BTreeMap<Node<Words>, Words> = made_kept.iter().filter_map(|node| Some((*node, group.waited(*node)?.clone()))).collect();
                        handed = Some((group.members().clone(), group.edges().to_vec(), waited));
                        for given in &plan {
                            match *given {
                                Given::Node => made_kept.push(facts.add()),
                                Given::Record(node, word) => facts.join(made_kept[node % made_kept.len()], words([word])),
                                Given::Edge(relation, source, key, target, label) => {
                                    facts.relate(relation, made_kept[source % made_kept.len()], key, made_kept[target % made_kept.len()], words([label]));
                                }
                            }
                            taken += 1;
                        }
                        each(group, "decided")
                    })
                }));
                let Some((members, edges, waited)) = handed else {
                    assert!(matches!(of_kept, Ok(false)), "the kept classes stop where no group is handed out");
                    assert!(defined.snapshot().nodes.values().all(|seen| seen.decision.is_some()), "a node is undecided, and no group is handed out");
                    finished += 1;
                    break;
                };
                groups += 1;
                let member = *members.keys().next().expect("a group has a member");
                let (mut same, mut taken_defined, mut made_defined) = (false, 0, made.clone());
                let of_defined = catch_unwind(AssertUnwindSafe(|| {
                    defined.decide_of(member, |group, facts| {
                        same = (&group.members, &group.edges, &group.waited) == (&members, &edges, &waited);
                        for given in &plan {
                            match *given {
                                Given::Node => made_defined.push(facts.add()),
                                Given::Record(node, word) => facts.join(made_defined[node % made_defined.len()], words([word])),
                                Given::Edge(relation, source, key, target, label) => {
                                    facts.relate(relation, made_defined[source % made_defined.len()], key, made_defined[target % made_defined.len()], words([label]));
                                }
                            }
                            taken_defined += 1;
                        }
                        group.members.keys().map(|member| (*member, words(["decided"]))).collect()
                    });
                }));
                assert!(same, "the group of {member:?} is handed {members:?}, {edges:?} and {waited:?}, and its definition hands it another");
                assert_eq!((of_kept.is_ok(), taken), (of_defined.is_ok(), taken_defined), "the two stop at one fact of {}", plan.len());
                if let Err(stop) = of_kept {
                    let message = stop.downcast_ref::<String>().cloned().unwrap_or_default();
                    assert!(message.contains("is decided, and"), "stopped by something else: {message}");
                    stopped += 1;
                    break;
                }
                assert_eq!(made_kept, made_defined);
                made = made_kept;
                assert_eq!(kept.snapshot(), defined.snapshot(), "after the group of {member:?}");
            }
        }
        assert!(finished > 500 && stopped > 500 && groups > 5000, "{finished} finished, {stopped} stopped, {groups} groups");
    }

    /// A cycle is found where the node its last edge comes to has other edges
    /// out: the search forth from it has more to look at than the search back.
    #[test]
    fn a_cycle_is_one_node_whatever_else_leaves_its_nodes() {
        let mut classes = Classes::<Words>::default();
        let [n0, n1, n2, n3, n4] = nodes(&mut classes);
        for (source, target) in [(n1, n2), (n1, n3), (n1, n4), (n2, n0), (n0, n1)] {
            classes.facts().relate(Relation::Enter, source, "", target, words([]));
        }
        assert_eq!(classes.snapshot().node(n0.index()).ids, [n0.index(), n1.index(), n2.index()]);
    }

    /// The cycles of a relation are held to the definition on graphs of that
    /// relation alone, which have many of them.
    #[test]
    fn the_cycles_of_a_relation_are_what_their_definition_works_out() {
        use super::super::definition;

        let mut seed: u64 = 0x0DDB_1A5E_5BAD_5EED;
        let mut next = move |below: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) % below as u64) as usize
        };
        for _ in 0..20000 {
            let count = 3 + next(8);
            let (mut kept, mut defined) = (Classes::<Words>::default(), definition::Classes::<Words>::default());
            let made: Vec<Node<Words>> = (0..count).map(|_| kept.facts().add()).collect();
            for _ in 0..count {
                defined.facts().add();
            }
            let mut given = Vec::new();
            for _ in 0..next(2 * count + 1) {
                let (source, target) = (made[next(count)], made[next(count)]);
                given.push((source.index(), target.index()));
                kept.facts().relate(Relation::Enter, source, "", target, words([]));
                defined.facts().relate(Relation::Enter, source, "", target, words([]));
                assert_eq!(kept.snapshot(), defined.snapshot(), "after the edges {given:?}");
            }
        }
    }
}

//! Nodes and what is recorded at them (§4).
//!
//! A store has two phases, and they are two types. A [`Text`] records what
//! the text alone records. [`Text::solve`] ends it and gives the [`Store`],
//! which has no operation that records a relation: after the text, relations
//! enter through a choice that is chosen, through the decision of a node,
//! and through an instance (§4), each writing a `Recording`.
//!
//! Two equivalences are kept over the nodes. *Same node* is the class the
//! definition calls a node. A [`Component`] is a connected component of the
//! lower bound relation taken without direction: an element of the quotient
//! by the equivalence that the relation generates (§4). The constructor is a
//! map on that quotient, so it is kept once per component, as the table the
//! written heads of the component are in (`tables`).

mod apply;
mod choose;
mod decide;
mod tables;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::marker::PhantomData;

use crate::order::{Constructor, Head, Type, Vocabulary};
use crate::recording::{Choice, Places, Scheme};

use self::choose::Registered;
use self::tables::Tables;

pub use self::choose::{Awaited, ChoiceId, Outcome};
pub use self::decide::{Bounds, Decision, Dependency, NotSame, Pending, Why};

/// Invariant in `'s`, so that the nodes of two stores are of two types.
type Brand<'s> = PhantomData<fn(&'s ()) -> &'s ()>;

/// A node of the store `'s`. Two handles may name the same node;
/// [`Store::representative`] gives the one handle of a node.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Node<'s> {
    ix: u32,
    brand: Brand<'s>,
}

impl<'s> Node<'s> {
    fn new(ix: u32) -> Self {
        Node {
            ix,
            brand: PhantomData,
        }
    }
}

impl fmt::Debug for Node<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "n{}", self.ix)
    }
}

/// The nodes of a store as the places of a choice: in the text every node
/// may be recorded on in every way.
pub struct InStore<'s>(Brand<'s>);

impl<'s, V> Places<V> for InStore<'s>
where
    V: Vocabulary,
{
    type Read = Node<'s>;
    type Any = Node<'s>;
    type Giving = Node<'s>;
    type Owner = Node<'s>;
    type Raw = Node<'s>;

    fn read(place: Node<'s>) -> Node<'s> {
        place
    }

    fn any(place: Node<'s>) -> Node<'s> {
        place
    }

    fn giving(place: Node<'s>) -> Node<'s> {
        place
    }

    fn owner(place: Node<'s>) -> Node<'s> {
        place
    }
}

/// The nodes that have a constructor together (§4).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Component<'s> {
    root: u32,
    brand: Brand<'s>,
}

impl fmt::Debug for Component<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "c{}", self.root)
    }
}

/// Evidence that `node` has a constructor (§1.3). The constructor is that of
/// a head the text wrote in its component, or of the decided head of the
/// operand of an `as` whose result is in it. The decision of a node of the
/// component is not among these.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HasConstructor<'s, V>
where
    V: Vocabulary,
{
    node: Node<'s>,
    constructor: Constructor<V>,
}

impl<'s, V> HasConstructor<'s, V>
where
    V: Vocabulary,
{
    pub fn node(&self) -> Node<'s> {
        self.node
    }

    pub fn constructor(&self) -> &Constructor<V> {
        &self.constructor
    }
}

/// Evidence that `node` is decided, and the only place its head is read.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Decided<'s, V>
where
    V: Vocabulary,
{
    node: Node<'s>,
    head: Head<V>,
}

impl<'s, V> Decided<'s, V>
where
    V: Vocabulary,
{
    pub fn node(&self) -> Node<'s> {
        self.node
    }

    pub fn head(&self) -> &Head<V> {
        &self.head
    }
}

/// Evidence that `node` is completely decided.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Complete<'s, V>
where
    V: Vocabulary,
{
    node: Node<'s>,
    ty: Type<V>,
}

impl<'s, V> Complete<'s, V>
where
    V: Vocabulary,
{
    pub fn node(&self) -> Node<'s> {
        self.node
    }

    pub fn ty(&self) -> &Type<V> {
        &self.ty
    }
}

/// A state no program that passes reaches, from what the text recorded
/// alone. The cause is everything written, not one of the writes (§11).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Mismatch<'s, V>
where
    V: Vocabulary,
{
    /// The heads of one component have more than one constructor (§4). The
    /// rejection is the decision of the node that has two of them as lower
    /// bounds ([`Why::NoJoin`]); this lists the heads.
    Constructors {
        component: Component<'s>,
        heads: Vec<(Node<'s>, Head<V>, V::Origin)>,
    },
    /// Different heads are at one node. The same node is the same type; the
    /// heads are not joined. `same` holds the relations recorded between
    /// nodes of this one.
    SameNode {
        node: Node<'s>,
        heads: Vec<(Head<V>, V::Origin)>,
        same: Vec<(Node<'s>, Node<'s>, V::Origin)>,
    },
}

enum State<V>
where
    V: Vocabulary,
{
    Undecided,
    Decided(Head<V>),
    /// More than one head is at the node.
    Mismatch,
    /// The decision of the node is a rejection.
    Rejected,
}

/// Where a head that counts for a component's constructor is.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Site {
    Node(u32),
    /// The operand of an `as` whose result is in the component.
    Operand(u32),
}

pub struct Store<'s, V>
where
    V: Vocabulary,
{
    /// Parent links of the *same node* classes. A root is the least index of
    /// its class, so the representative does not depend on the order in
    /// which nodes were recorded to be the same.
    same: Vec<u32>,
    /// Parent links of the components, over the same indices.
    component: Vec<u32>,
    /// By component root: the heads the text or a choice wrote. These are
    /// what the constructor of the component is read from.
    written: BTreeMap<u32, Tables<V, u32>>,
    /// By component root: the heads nodes were decided. They are kept apart
    /// from the written ones: a decision is not read as the constructor of
    /// its component (§4).
    decided: BTreeMap<u32, Tables<V, u32>>,
    /// The classes whose decision is a rejection.
    rejected: BTreeMap<u32, Why>,
    /// (lower, upper), as recorded; classes are resolved when read.
    lowers: BTreeSet<(u32, u32, V::Origin)>,
    /// (argument, parameter).
    parameters: BTreeSet<(u32, u32, V::Origin)>,
    /// (operand, result) of each `as`.
    ases: BTreeSet<(u32, u32, V::Origin)>,
    /// By the class of the owner.
    parts: BTreeMap<(u32, V::Key), u32>,
    /// (owner, key, part), as recorded.
    part_relations: BTreeSet<(u32, V::Key, u32, V::Origin)>,
    domains: BTreeSet<(u32, V::Domain, V::Origin)>,
    /// The *same node* relations as recorded, lesser index first.
    sames: BTreeSet<(u32, u32, V::Origin)>,
    /// The classes decided, and whether their upper bounds were among what
    /// they were decided from.
    closed: BTreeMap<u32, bool>,
    choices: Vec<Registered<'s, V>>,
    /// How many calls have a choice (§6.1).
    units: u32,
    brand: Brand<'s>,
}

/// The first phase of a store: what the text records.
pub struct Text<'s, V>
where
    V: Vocabulary,
{
    store: Store<'s, V>,
}

/// Runs `body` with the text of a new store. `'s` is chosen by this function
/// and not by the caller, so no node of the store appears in the result, and
/// no node of another store is accepted by it.
pub fn with_text<V, R, F>(body: F) -> R
where
    V: Vocabulary,
    F: for<'s> FnOnce(Text<'s, V>) -> R,
{
    body(Text {
        store: Store {
            same: Vec::new(),
            component: Vec::new(),
            written: BTreeMap::new(),
            decided: BTreeMap::new(),
            rejected: BTreeMap::new(),
            lowers: BTreeSet::new(),
            parameters: BTreeSet::new(),
            ases: BTreeSet::new(),
            parts: BTreeMap::new(),
            part_relations: BTreeSet::new(),
            domains: BTreeSet::new(),
            sames: BTreeSet::new(),
            closed: BTreeMap::new(),
            choices: Vec::new(),
            units: 0,
            brand: PhantomData,
        },
    })
}

impl<'s, V> Text<'s, V>
where
    V: Vocabulary,
{
    pub fn fresh(&mut self) -> Node<'s> {
        self.store.fresh()
    }

    /// `lower` is a lower bound of `upper` (§4).
    pub fn lower(&mut self, lower: Node<'s>, upper: Node<'s>, origin: V::Origin) {
        self.store.record_lower(lower.ix, upper.ix, origin);
    }

    /// `parameter` is the upper bound of `argument` that a call gives it
    /// (§1.2). The two do not have a constructor together.
    pub fn parameter(&mut self, argument: Node<'s>, parameter: Node<'s>, origin: V::Origin) {
        self.store
            .record_parameter(argument.ix, parameter.ix, origin);
    }

    /// `result` is `operand as _` (§10).
    pub fn as_(&mut self, operand: Node<'s>, result: Node<'s>, origin: V::Origin) {
        self.store.record_as(operand.ix, result.ix, origin);
    }

    pub fn same(&mut self, one: Node<'s>, other: Node<'s>, origin: V::Origin) {
        self.store.record_same(one.ix, other.ix, origin);
    }

    /// `part` is the part of `owner` at `key`.
    pub fn part(&mut self, owner: Node<'s>, key: V::Key, part: Node<'s>, origin: V::Origin) {
        self.store.record_part(owner.ix, key, part.ix, origin);
    }

    /// The part of `owner` at `key`, made if there is none.
    pub fn part_of(&mut self, owner: Node<'s>, key: V::Key, origin: V::Origin) -> Node<'s> {
        Node::new(self.store.part_of(owner.ix, key, origin))
    }

    /// The text writes `head` at `node`.
    pub fn written(&mut self, node: Node<'s>, head: Head<V>, origin: V::Origin) {
        self.store.record_written(node.ix, head, origin);
    }

    pub fn domain(&mut self, node: Node<'s>, domain: V::Domain, origin: V::Origin) {
        self.store.record_domain(node.ix, domain, origin);
    }

    /// A node that chooses an alternative, the first of its call (§6.1).
    pub fn choice<const A: usize, const G: usize, const O: usize>(
        &mut self,
        choice: Choice<InStore<'s>, V, A, G, O>,
    ) -> ChoiceId<'s> {
        self.store.register(choice.erase(), None)
    }

    /// An instance of `scheme` on the given nodes (§7). The result is the
    /// nodes the scheme exports, of this instance.
    pub fn instantiate<const A: usize, const G: usize, const O: usize, const E: usize>(
        &mut self,
        scheme: &Scheme<V, A, G, O, E>,
        bounded: [Node<'s>; A],
        given: [Node<'s>; G],
        owners: [Node<'s>; O],
        origin: V::Origin,
    ) -> [Node<'s>; E] {
        self.store
            .instantiate(scheme, &bounded, &given, &owners, origin)
    }

    /// Ends the text. From here relations are recorded only by what the
    /// definition lets record them (§4).
    pub fn solve(self) -> Store<'s, V> {
        self.store
    }
}

impl<'s, V> Store<'s, V>
where
    V: Vocabulary,
{
    fn class(&self, mut ix: u32) -> u32 {
        loop {
            let parent = self.same[ix as usize];
            if parent == ix {
                return ix;
            }
            ix = parent;
        }
    }

    fn component_root(&self, mut ix: u32) -> u32 {
        loop {
            let parent = self.component[ix as usize];
            if parent == ix {
                return ix;
            }
            ix = parent;
        }
    }

    fn classes(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.same.len() as u32).filter(|ix| self.class(*ix) == *ix)
    }

    /// Every head at `class`, written or decided, with where it came from.
    fn heads_at(&self, class: u32) -> Vec<(Head<V>, V::Origin)> {
        let component = self.component_root(class);
        [self.written.get(&component), self.decided.get(&component)]
            .into_iter()
            .flatten()
            .flat_map(Tables::put_all)
            .filter(|(at, _, _)| *at == class)
            .map(|(_, head, origin)| (head, origin))
            .collect()
    }

    fn state(&self, class: u32) -> State<V> {
        if self.rejected.contains_key(&class) {
            return State::Rejected;
        }
        let heads: BTreeSet<Head<V>> = self
            .heads_at(class)
            .into_iter()
            .map(|(head, _)| head)
            .collect();
        let mut heads = heads.into_iter();
        match (heads.next(), heads.next()) {
            (None, _) => State::Undecided,
            (Some(head), None) => State::Decided(head),
            (Some(_), Some(_)) => State::Mismatch,
        }
    }

    fn head_of(&self, class: u32) -> Option<Head<V>> {
        match self.state(class) {
            State::Decided(head) => Some(head),
            State::Undecided | State::Mismatch | State::Rejected => None,
        }
    }

    /// Whether `class` has no head yet, so that what waits for it waits.
    fn awaited(&self, class: u32) -> bool {
        matches!(self.state(class), State::Undecided | State::Rejected)
    }

    /// The heads the constructor of `component` is read from (§4): those
    /// written in it, and the decided heads of the operands of every `as`
    /// whose result is in it.
    fn shared(&self, component: u32) -> Tables<V, Site> {
        let mut shared = Tables::default();
        let written = self.written.get(&component).map(Tables::put_all);
        for (site, head, origin) in written.into_iter().flatten() {
            shared.put(Site::Node(site), head, origin);
        }
        for (operand, result, origin) in &self.ases {
            if self.component_root(*result) != component {
                continue;
            }
            let operand = self.class(*operand);
            let Some(head) = self.head_of(operand) else {
                continue;
            };
            shared.put(Site::Operand(operand), head, origin.clone());
        }
        shared
    }

    /// Every head in `component`: those `shared` has, and the decisions.
    fn all(&self, component: u32) -> Tables<V, Site> {
        let mut all = self.shared(component);
        let decided = self.decided.get(&component).map(Tables::put_all);
        for (site, head, origin) in decided.into_iter().flatten() {
            all.put(Site::Node(site), head, origin);
        }
        all
    }

    fn fresh_ix(&mut self) -> u32 {
        let ix = self.same.len() as u32;
        self.same.push(ix);
        self.component.push(ix);
        ix
    }

    fn fresh(&mut self) -> Node<'s> {
        Node::new(self.fresh_ix())
    }

    /// The bounds a node was decided from do not grow (§5.3). A node waits
    /// for everything that may record on it, and only what declared a node
    /// records on it, so no relation reaches a decided node; this holds that
    /// argument to account.
    fn open(&self, class: u32, upper_bounds: bool) {
        let closed = match self.closed.get(&class) {
            Some(uppers_too) => !upper_bounds || *uppers_too,
            None => false,
        };
        assert!(
            !closed,
            "a relation is recorded on n{class}, which was decided from its bounds",
        );
    }

    fn same_component(&mut self, one: u32, other: u32) {
        let (one, other) = (self.component_root(one), self.component_root(other));
        if one == other {
            return;
        }
        let (keep, gone) = (one.min(other), one.max(other));
        self.component[gone as usize] = keep;
        if let Some(tables) = self.written.remove(&gone) {
            self.written.entry(keep).or_default().union(tables);
        }
        if let Some(tables) = self.decided.remove(&gone) {
            self.decided.entry(keep).or_default().union(tables);
        }
    }

    fn record_lower(&mut self, lower: u32, upper: u32, origin: V::Origin) {
        self.open(self.class(upper), false);
        self.open(self.class(lower), true);
        self.lowers.insert((lower, upper, origin));
        self.same_component(lower, upper);
    }

    fn record_parameter(&mut self, argument: u32, parameter: u32, origin: V::Origin) {
        self.open(self.class(argument), true);
        self.parameters.insert((argument, parameter, origin));
    }

    fn record_as(&mut self, operand: u32, result: u32, origin: V::Origin) {
        self.open(self.class(result), false);
        self.ases.insert((operand, result, origin));
    }

    fn record_written(&mut self, node: u32, head: Head<V>, origin: V::Origin) {
        let class = self.class(node);
        self.open(class, false);
        let component = self.component_root(class);
        self.written
            .entry(component)
            .or_default()
            .put(class, head, origin);
    }

    fn record_domain(&mut self, node: u32, domain: V::Domain, origin: V::Origin) {
        self.open(self.class(node), false);
        self.domains.insert((node, domain, origin));
    }

    fn record_same(&mut self, one: u32, other: u32, origin: V::Origin) {
        self.sames.insert((one.min(other), one.max(other), origin));
        self.make_same(one, other);
    }

    /// The two classes become one, and so do their parts at each key. This
    /// follows from relations that are recorded; it is not itself one.
    fn make_same(&mut self, one: u32, other: u32) {
        let mut pending = vec![(one, other)];
        while let Some((one, other)) = pending.pop() {
            let (one, other) = (self.class(one), self.class(other));
            if one == other {
                continue;
            }
            self.open(one, false);
            self.open(other, false);
            let (keep, gone) = (one.min(other), one.max(other));
            self.same_component(keep, gone);
            self.same[gone as usize] = keep;
            let component = self.component_root(keep);
            if let Some(tables) = self.written.get_mut(&component) {
                tables.rekey(gone, keep);
            }
            if let Some(tables) = self.decided.get_mut(&component) {
                tables.rekey(gone, keep);
            }
            let moved: Vec<(V::Key, u32)> = self
                .parts
                .iter()
                .filter(|((owner, _), _)| *owner == gone)
                .map(|((_, key), part)| (key.clone(), *part))
                .collect();
            // The parts of one node at one key are one node.
            for (key, part) in moved {
                self.parts.remove(&(gone, key.clone()));
                match self.parts.get(&(keep, key.clone())) {
                    Some(existing) => pending.push((*existing, part)),
                    None => {
                        self.parts.insert((keep, key), part);
                    }
                }
            }
        }
    }

    fn record_part(&mut self, owner: u32, key: V::Key, part: u32, origin: V::Origin) {
        self.part_relations
            .insert((owner, key.clone(), part, origin));
        let class = self.class(owner);
        match self.parts.get(&(class, key.clone())) {
            Some(existing) => self.make_same(*existing, part),
            None => {
                self.parts.insert((class, key), part);
            }
        }
    }

    fn part_of(&mut self, owner: u32, key: V::Key, origin: V::Origin) -> u32 {
        let class = self.class(owner);
        if let Some(part) = self.parts.get(&(class, key.clone())) {
            return self.class(*part);
        }
        let part = self.fresh_ix();
        self.record_part(owner, key, part, origin);
        part
    }

    pub fn representative(&self, node: Node<'s>) -> Node<'s> {
        Node::new(self.class(node.ix))
    }

    pub fn is_same(&self, one: Node<'s>, other: Node<'s>) -> bool {
        self.class(one.ix) == self.class(other.ix)
    }

    pub fn component(&self, node: Node<'s>) -> Component<'s> {
        Component {
            root: self.component_root(node.ix),
            brand: PhantomData,
        }
    }

    /// The other ends of the edges at `class`: those it is the first end of,
    /// or the second.
    fn across(
        &self,
        edges: &BTreeSet<(u32, u32, V::Origin)>,
        class: u32,
        from_first: bool,
    ) -> Vec<(Node<'s>, V::Origin)> {
        edges
            .iter()
            .map(|(first, second, origin)| (self.class(*first), self.class(*second), origin))
            .map(|(first, second, origin)| {
                if from_first {
                    (first, second, origin)
                } else {
                    (second, first, origin)
                }
            })
            .filter(|(here, there, _)| *here == class && *there != class)
            .map(|(_, there, origin)| (there, origin.clone()))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|(there, origin)| (Node::new(there), origin))
            .collect()
    }

    /// The nodes that are lower bounds of `node` (§4).
    pub fn lowers(&self, node: Node<'s>) -> Vec<(Node<'s>, V::Origin)> {
        self.across(&self.lowers, self.class(node.ix), false)
    }

    /// The nodes `node` is a lower bound of.
    pub fn uppers(&self, node: Node<'s>) -> Vec<(Node<'s>, V::Origin)> {
        self.across(&self.lowers, self.class(node.ix), true)
    }

    /// The parameters that are upper bounds of `node` (§1.2).
    pub fn parameters(&self, node: Node<'s>) -> Vec<(Node<'s>, V::Origin)> {
        self.across(&self.parameters, self.class(node.ix), true)
    }

    /// The nodes `node` is `as _` of (§10). With [`Store::lowers`] these are
    /// the edges into `node` in the graph of §5.6.
    pub fn operands(&self, node: Node<'s>) -> Vec<(Node<'s>, V::Origin)> {
        self.across(&self.ases, self.class(node.ix), false)
    }

    pub fn part(&self, owner: Node<'s>, key: &V::Key) -> Option<Node<'s>> {
        self.parts
            .get(&(self.class(owner.ix), key.clone()))
            .map(|part| Node::new(self.class(*part)))
    }

    /// The parts of `owner`, each relation with where it came from.
    pub fn parts(&self, owner: Node<'s>) -> Vec<(V::Key, Node<'s>, V::Origin)> {
        let class = self.class(owner.ix);
        self.part_relations
            .iter()
            .filter(|(at, _, _, _)| self.class(*at) == class)
            .map(|(_, key, part, origin)| (key.clone(), self.class(*part), origin.clone()))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|(key, part, origin)| (key, Node::new(part), origin))
            .collect()
    }

    /// The nodes `part` is a part of.
    pub fn owners(&self, part: Node<'s>) -> Vec<(Node<'s>, V::Key, V::Origin)> {
        let class = self.class(part.ix);
        self.part_relations
            .iter()
            .filter(|(_, _, at, _)| self.class(*at) == class)
            .map(|(owner, key, _, origin)| (self.class(*owner), key.clone(), origin.clone()))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|(owner, key, origin)| (Node::new(owner), key, origin))
            .collect()
    }

    /// The classes `part` is a part of at any depth.
    fn ancestors(&self, part: u32) -> BTreeSet<u32> {
        let mut found = BTreeSet::new();
        let mut pending = vec![self.class(part)];
        while let Some(part) = pending.pop() {
            let owners = self
                .parts
                .iter()
                .filter(|(_, at)| self.class(**at) == part)
                .map(|((owner, _), _)| *owner);
            for owner in owners {
                if found.insert(owner) {
                    pending.push(owner);
                }
            }
        }
        found
    }

    /// The classes that are parts of `owner` at any depth.
    fn descendants(&self, owner: u32) -> BTreeSet<u32> {
        let mut found = BTreeSet::new();
        let mut pending = vec![self.class(owner)];
        while let Some(owner) = pending.pop() {
            let parts = self
                .parts
                .iter()
                .filter(|((at, _), _)| *at == owner)
                .map(|(_, part)| self.class(*part));
            for part in parts {
                if found.insert(part) {
                    pending.push(part);
                }
            }
        }
        found
    }

    pub fn domains(&self, node: Node<'s>) -> Vec<(V::Domain, V::Origin)> {
        let class = self.class(node.ix);
        self.domains
            .iter()
            .filter(|(at, _, _)| self.class(*at) == class)
            .map(|(_, domain, origin)| (domain.clone(), origin.clone()))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// The *same node* relations recorded between nodes that are `node`,
    /// with the two nodes as they were given.
    pub fn sames(&self, node: Node<'s>) -> Vec<(Node<'s>, Node<'s>, V::Origin)> {
        let class = self.class(node.ix);
        self.sames
            .iter()
            .filter(|(one, _, _)| self.class(*one) == class)
            .map(|(one, other, origin)| (Node::new(*one), Node::new(*other), origin.clone()))
            .collect()
    }

    /// The constructor `node` has together with the nodes of its component
    /// (§1.3). `None` when none is written there, or when the heads there
    /// have more than one.
    pub fn constructor(&self, node: Node<'s>) -> Option<HasConstructor<'s, V>> {
        let class = self.class(node.ix);
        let mut constructors = self
            .shared(self.component_root(class))
            .constructors()
            .into_iter();
        match (constructors.next(), constructors.next()) {
            (Some(constructor), None) => Some(HasConstructor {
                node: Node::new(class),
                constructor,
            }),
            _ => None,
        }
    }

    pub fn decided(&self, node: Node<'s>) -> Option<Decided<'s, V>> {
        let class = self.class(node.ix);
        self.head_of(class).map(|head| Decided {
            node: Node::new(class),
            head,
        })
    }

    /// Why the decision of `node` is a rejection, if it is one.
    pub fn rejected(&self, node: Node<'s>) -> Option<Why> {
        self.rejected.get(&self.class(node.ix)).copied()
    }

    fn type_of(&self, class: u32, above: &mut BTreeSet<u32>) -> Option<Type<V>> {
        let head = self.head_of(class)?;
        // A node that is its own part has no finite type (§5.6).
        if !above.insert(class) {
            return None;
        }
        let mut parts = BTreeMap::new();
        for key in V::keys(&head) {
            let part = self.class(*self.parts.get(&(class, key.clone()))?);
            parts.insert(key, self.type_of(part, above)?);
        }
        above.remove(&class);
        Some(Type { head, parts })
    }

    pub fn complete(&self, node: Node<'s>) -> Option<Complete<'s, V>> {
        let class = self.class(node.ix);
        let ty = self.type_of(class, &mut BTreeSet::new())?;
        Some(Complete {
            node: Node::new(class),
            ty,
        })
    }

    fn components(&self) -> BTreeSet<u32> {
        (0..self.component.len() as u32)
            .map(|ix| self.component_root(ix))
            .collect()
    }

    pub fn mismatches(&self) -> Vec<Mismatch<'s, V>> {
        let constructors = self
            .components()
            .into_iter()
            .map(|component| (component, self.all(component)))
            .filter(|(_, all)| all.constructors().len() > 1)
            .map(|(component, all)| Mismatch::Constructors {
                component: Component {
                    root: component,
                    brand: PhantomData,
                },
                heads: all
                    .put_all()
                    .into_iter()
                    .map(|(site, head, origin)| match site {
                        Site::Node(at) | Site::Operand(at) => (Node::new(at), head, origin),
                    })
                    .collect(),
            });
        let same_node = self
            .classes()
            .filter(|class| matches!(self.state(*class), State::Mismatch))
            .map(|class| Mismatch::SameNode {
                node: Node::new(class),
                heads: self.heads_at(class),
                same: self.sames(Node::new(class)),
            });
        constructors.chain(same_node).collect()
    }
}

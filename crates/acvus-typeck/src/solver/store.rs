//! A graph together with what solving remembers of it.

use std::ops::Index;

use super::graph::{Decision, Graph, Merged};
use super::memo::Memo;
use super::{Class, ClassId, Known, KnownId, Node, NodeId, Parts, Value};

/// A graph, and what solving remembers of it.
///
/// A graph is built with [`Store::quotient`], [`Store::set`] and
/// [`Store::node`], and is then solved. Solving merges classes and takes
/// their quotients, and adds the classes that the types it decides have as
/// parts and the graph did not have. A graph that has been solved can be
/// built further and solved again, and is then asked only about what the
/// addition reaches.
///
/// Every operation here that changes a class tells what solving remembers
/// that the class changed, once, and nothing else does.
///
/// Reading a store records nothing. The type system, while it decides a
/// class, reads through a [`View`](crate::solver::View) instead.
pub struct Store<V>
where
    V: Value,
{
    pub(crate) graph: Graph<V>,
    pub(crate) memo: Memo<V>,
}

impl<V> Default for Store<V>
where
    V: Value,
{
    fn default() -> Self {
        Self {
            graph: Graph::default(),
            memo: Memo::default(),
        }
    }
}

impl<V> Store<V>
where
    V: Value,
{
    /// Adds a class whose type is known.
    pub fn quotient(&mut self, value: V::Decided, parts: Vec<ClassId>) -> ClassId {
        let known = self.graph.add_known(Known { value, parts });
        self.add(Class::Quotient(known))
    }

    /// Adds a class whose type is still to be decided, bounded by nothing
    /// yet, and gives it `value`. Its id can be named, as a part or as a
    /// bound, before its nodes are added.
    pub fn set(&mut self, value: V) -> ClassId {
        let class = self.add(Class::Set {
            set: Vec::new(),
            known: Vec::new(),
            values: vec![value],
        });
        self.memo.changed(&self.graph, class);
        class
    }

    /// Adds `node` to the bounds of `class`.
    ///
    /// # Panics
    /// `class` is quotiented. A known type has no bound to take, and a class
    /// that solving has decided has let go of the bounds it was decided
    /// from.
    pub fn node(&mut self, class: ClassId, node: Node) -> NodeId {
        let (id, root) = self.graph.add_node(class, node);
        self.memo.changed(&self.graph, root);
        id
    }

    /// The id that stands for the class `class` is in. Two ids are of one
    /// class exactly when this is the same for both.
    pub fn find(&self, class: ClassId) -> ClassId {
        self.graph.root(class)
    }

    /// Every class, once each, by the id that stands for it.
    pub fn classes(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.graph.roots()
    }

    /// How many times the type system has been asked about a class of this
    /// graph.
    pub fn asked(&self) -> usize {
        self.memo.asked()
    }

    /// Makes the classes of `a` and `b` one class, and says which became
    /// which, or `None` when they are one already.
    pub(crate) fn merge(&mut self, a: ClassId, b: ClassId) -> Option<Merged> {
        let merged = self.graph.merge(a, b)?;
        self.memo.changed(&self.graph, merged.from);
        self.memo.changed(&self.graph, merged.into);
        Some(merged)
    }

    /// Takes the quotient of `class`: what it holds is replaced by the
    /// known type it is decided to. A part of that type that is a class
    /// above a set of classes is added here if the graph does not have it.
    pub(crate) fn take_quotient(&mut self, class: ClassId, decision: Decision<V>) {
        let known = match decision {
            Decision::New { value, parts } => {
                let (parts, like) = match parts {
                    Parts::Invariant(parts) => (parts, None),
                    Parts::Covariant { below, like } => {
                        let parts = below.iter().map(|below| self.above(below)).collect();
                        (parts, like)
                    }
                };
                match like.filter(|like| self.are_parts_of(&parts, *like)) {
                    Some(like) => like,
                    None => self.graph.add_known(Known { value, parts }),
                }
            }
            Decision::Existing(known) => known,
        };
        let root = self.graph.take_quotient(class, known);
        self.memo.changed(&self.graph, root);
    }

    /// The class above exactly `below`, added now if the graph does not have
    /// it.
    ///
    /// # Panics
    /// `below` is empty.
    fn above(&mut self, below: &[ClassId]) -> ClassId {
        assert!(
            !below.is_empty(),
            "a class is added above at least one class"
        );
        let set = self.graph.set_below(below);
        if let Some(class) = self.graph.above(&set) {
            return class;
        }
        let class = self.graph.add_above(set);
        let mark = self.memo.add();
        debug_assert_eq!(
            class, mark,
            "a class and what is remembered of it share an id"
        );
        self.memo.changed(&self.graph, class);
        class
    }

    /// Whether `parts` are the parts of `known`, class for class.
    fn are_parts_of(&self, parts: &[ClassId], known: KnownId) -> bool {
        let held = &self.graph.known(known).parts;
        parts.len() == held.len()
            && parts
                .iter()
                .zip(held)
                .all(|(part, held)| self.graph.root(*part) == self.graph.root(*held))
    }

    fn add(&mut self, class: Class<V>) -> ClassId {
        let id = self.graph.add(class);
        let mark = self.memo.add();
        debug_assert_eq!(id, mark, "a class and what is remembered of it share an id");
        id
    }
}

impl<V> Index<ClassId> for Store<V>
where
    V: Value,
{
    type Output = Class<V>;

    /// The class `id` is in, whichever of its ids `id` is.
    fn index(&self, id: ClassId) -> &Class<V> {
        self.graph.class(id)
    }
}

impl<V> Index<KnownId> for Store<V>
where
    V: Value,
{
    type Output = Known<V::Decided>;

    fn index(&self, id: KnownId) -> &Known<V::Decided> {
        self.graph.known(id)
    }
}

impl<V> Index<NodeId> for Store<V>
where
    V: Value,
{
    type Output = Node;

    fn index(&self, id: NodeId) -> &Node {
        self.graph.node(id)
    }
}

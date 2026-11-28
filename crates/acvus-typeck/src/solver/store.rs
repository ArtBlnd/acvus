//! A graph together with what solving remembers of it.

use std::ops::Index;

use super::graph::{Decision, Graph, Merged};
use super::memo::Memo;
use super::{Class, ClassId, Known, KnownId, Node, NodeId, Parts, Value};

/// A graph, and what solving remembers of it.
///
/// A graph is built with [`Store::quotient`], [`Store::set`] and
/// [`Store::node`], and is then solved. Solving merges classes and takes
/// their quotients. It adds the classes that the types it decides have as
/// parts and the graph did not have, and puts classes below the parts the
/// graph did have. A graph that has been solved can be built further and
/// solved again, and is then asked only about what the addition reaches.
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

/// What taking the quotient of a class did, and what it left to do.
pub(crate) struct Taken {
    /// Whether the class changed. A class that was decided to the type
    /// already did not.
    pub(crate) changed: bool,
    /// The bounds left to put with [`Store::put_below`]: each a class and
    /// the part of the type that is to be above it.
    pub(crate) bounds: Vec<(ClassId, ClassId)>,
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
    /// `class` has its type. A type that is written out is decided from no
    /// bound, and a class that solving has decided has let go of the bounds
    /// it was decided from.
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

    /// How many classes solving has gone through in search of classes that
    /// are below one another.
    pub fn walked(&self) -> usize {
        self.memo.walked()
    }

    /// Makes the classes of `a` and `b` one class, and says which became
    /// which, or `None` when they are one already.
    pub(crate) fn merge(&mut self, a: ClassId, b: ClassId) -> Option<Merged> {
        let merged = self.graph.merge(a, b)?;
        self.memo.changed(&self.graph, merged.from);
        self.memo.changed(&self.graph, merged.into);
        Some(merged)
    }

    /// Makes one class of each group of classes that are below one another
    /// by way of lower bounds, and says whether there was one. Being below
    /// is an order, so such classes are one type whatever the type system
    /// is. After this no two classes that hold bounds are below one another.
    ///
    /// The groups are looked for below the classes that have changed since
    /// this was last done: a cycle that was not there then needs a bound or
    /// a merge that was not there, and so goes through one of them.
    pub(crate) fn merge_cycles(&mut self) -> bool {
        let changed = self.memo.take_rebounded();
        let found = self.graph.below_one_another(&changed);
        self.memo.walked_more(found.walked);
        let merged = !found.groups.is_empty();
        for group in found.groups {
            for pair in group.windows(2) {
                self.merge(pair[0], pair[1]);
            }
        }
        // The classes these merges changed are on no cycle. Were two of them
        // on one, or one of them and a class below it, they were below one
        // another before, and are one class now.
        self.memo.take_rebounded();
        merged
    }

    /// Takes the quotient of `class`: what it holds is replaced by the
    /// known type it is decided to.
    ///
    /// Parts that are above the classes named for them are the parts of the
    /// known type the class holds, if it holds one: it is decided to that
    /// type, and the classes are left to put below the parts. Otherwise each
    /// part is the class exactly above its classes, which is added here if
    /// the graph does not have it.
    pub(crate) fn take_quotient(&mut self, class: ClassId, decision: Decision<V>) -> Taken {
        let mut bounds = Vec::new();
        let known = match decision {
            Decision::Existing(known) => known,
            Decision::New {
                value,
                parts: Parts::Invariant(parts),
            } => self.graph.add_known(Known { value, parts }),
            Decision::New {
                value,
                parts: Parts::Covariant { below: named, like },
            } => match self.graph.held_known(class) {
                Some(held) => {
                    let parts = &self.graph.known(held).parts;
                    assert_eq!(
                        parts.len(),
                        named.len(),
                        "the type a class holds has the parts of the type it is decided to",
                    );
                    bounds = parts
                        .iter()
                        .zip(&named)
                        .flat_map(|(part, named)| named.iter().map(move |lower| (*lower, *part)))
                        .collect();
                    held
                }
                None => {
                    let parts: Vec<ClassId> = named.iter().map(|below| self.above(below)).collect();
                    match like.filter(|like| self.are_parts_of(&parts, *like)) {
                        Some(like) => like,
                        None => self.graph.add_known(Known { value, parts }),
                    }
                }
            },
        };
        let changed = self.graph.take_quotient(class, known);
        if let Some(root) = changed {
            self.memo.changed(&self.graph, root);
        }
        Taken {
            changed: changed.is_some(),
            bounds,
        }
    }

    /// Puts `lower` below `class`, and says whether that changed the class:
    /// it does not when `lower` is below it already.
    pub(crate) fn put_below(&mut self, lower: ClassId, class: ClassId) -> bool {
        let changed = self.graph.put_below(lower, class);
        if let Some(root) = changed {
            self.memo.changed(&self.graph, root);
        }
        changed.is_some()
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

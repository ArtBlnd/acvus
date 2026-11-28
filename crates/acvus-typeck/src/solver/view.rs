//! A graph as the type system reads it while it decides one class.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use super::graph::Graph;
use super::{Class, ClassId, Known, KnownId, Node, NodeId, Value};

/// A graph, read for one answer.
///
/// Reading a class through a view records the class. The classes recorded
/// are what the answer depends on: the answer is asked for again only after
/// one of them has changed. A view offers no way to read a class without
/// recording it, and no way to list the classes of the graph, since no
/// change to one class says that such a list is out of date.
///
/// What is read out of a view borrows from the graph and not from the view,
/// so any number of classes can be held while more are read.
pub struct View<'a, V>
where
    V: Value,
{
    graph: &'a Graph<V>,
    /// The classes read so far, each by its representative. The graph does
    /// not change while it is viewed, so a representative read early is the
    /// representative still.
    reads: Vec<ClassId>,
}

impl<'a, V> View<'a, V>
where
    V: Value,
{
    pub(crate) fn new(graph: &'a Graph<V>) -> Self {
        Self {
            graph,
            reads: Vec::new(),
        }
    }

    /// The id that stands for the class `class` is in. Two ids are of one
    /// class exactly when this is the same for both.
    pub fn find(&mut self, class: ClassId) -> ClassId {
        let root = self.graph.root(class);
        self.reads.push(root);
        root
    }

    /// The class `id` is in, whichever of its ids `id` is.
    pub fn class(&mut self, id: ClassId) -> &'a Class<V> {
        self.reads.push(self.graph.root(id));
        self.graph.class(id)
    }

    /// A node of a class. A node never changes, and is reached only through
    /// the class that holds it, so reading one records nothing.
    pub fn node(&self, id: NodeId) -> &'a Node {
        self.graph.node(id)
    }

    /// A known type. A known type never changes, and is reached only
    /// through a class that holds it, so reading one records nothing.
    pub fn known(&self, id: KnownId) -> &'a Known<V::Decided> {
        self.graph.known(id)
    }

    /// The holes of `class`, each by its representative: the parts of the
    /// types it holds and of the types of the classes below it, and the
    /// parts of a hole that is a type with nothing below it. They are what
    /// the class, when it is decided, puts classes below and makes one class
    /// with others. A class that holds no bound has none.
    ///
    /// Each hole leads to the class whose type it was found a part of:
    /// `class`, a class below it, or another hole.
    pub(crate) fn holes(&mut self, class: ClassId) -> HashMap<ClassId, ClassId> {
        let (nodes, held): (&[NodeId], &[KnownId]) = match self.class(class) {
            Class::Set { set, known, .. } => (set, known),
            Class::Decided { known, set } => (set, std::slice::from_ref(known)),
            Class::Quotient(_) => return HashMap::new(),
        };
        let whole = self.find(class);
        let mut types: Vec<(ClassId, KnownId)> = held.iter().map(|known| (whole, *known)).collect();
        for node in nodes {
            for lower in &self.node(*node).lower_bound {
                if let Class::Quotient(known) | Class::Decided { known, .. } = self.class(*lower) {
                    types.push((self.find(*lower), *known));
                }
            }
        }
        let mut holes = HashMap::new();
        while let Some((whole, known)) = types.pop() {
            for part in &self.known(known).parts {
                let part = self.find(*part);
                let Entry::Vacant(hole) = holes.entry(part) else {
                    continue;
                };
                hole.insert(whole);
                if let Class::Quotient(inner) = self.class(part) {
                    types.push((part, *inner));
                }
            }
        }
        holes
    }

    /// The classes that were read, each once and by its representative, in
    /// the order of their ids.
    pub(crate) fn into_reads(self) -> Vec<ClassId> {
        let mut reads = self.reads;
        reads.sort();
        reads.dedup();
        reads
    }
}

//! A graph together with what solving keeps beside it.

use std::mem;
use std::ops::Index;

use super::graph::{Decision, Graph, Merged};
use super::memo::Memo;
use super::slots::Witness;
use super::{Class, ClassId, Known, KnownId, Node, NodeId, Parts, Value, View};

/// A graph, and what solving keeps beside it.
///
/// A graph is built with [`Store::quotient`], [`Store::set`] and
/// [`Store::node`], and is then solved. Solving merges classes and takes
/// their quotients. It adds the classes that the types it decides have as
/// parts and the graph did not have, and puts classes below the parts the
/// graph did have. A graph that has been solved can be built further and
/// solved again, and is then asked only about what the addition reaches.
///
/// Two things are kept beside the graph, and both are told of every change
/// to a class by the graph itself, which changes none without a witness:
/// which answers are still valid, and which classes have had their bounds
/// changed since classes below one another were last looked for.
///
/// Reading a store records nothing. The type system, while it decides a
/// class, reads through a [`View`] instead.
pub struct Store<V>
where
    V: Value,
{
    graph: Graph<V>,
    memo: Memo<Decision<V>>,
    /// How many times the type system has been asked.
    asked: usize,
    /// The classes that changed and hold bounds, since
    /// [`Store::merge_cycles`]: in no order, some more than once, some no
    /// longer standing for a class. A cycle of lower bounds that was not
    /// there then goes through one of them.
    rebounded: Vec<ClassId>,
    /// How many classes have been gone through in search of classes that
    /// are below one another.
    walked: usize,
}

/// What is told of each change to the graph of a store.
struct Told<'a, D> {
    memo: &'a mut Memo<D>,
    rebounded: &'a mut Vec<ClassId>,
}

impl<D> Witness for Told<'_, D> {
    fn added(&mut self, class: ClassId) {
        self.memo.added(class);
    }

    fn changed(&mut self, class: ClassId, bounded: bool) {
        self.memo.changed(class, bounded);
        if bounded {
            self.rebounded.push(class);
        }
    }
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
            asked: 0,
            rebounded: Vec::new(),
            walked: 0,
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
        let (graph, mut told) = self.changing();
        graph.add(Class::Quotient(known), &mut told)
    }

    /// Adds a class whose type is still to be decided, bounded by nothing
    /// yet, and gives it `value`. Its id can be named, as a part or as a
    /// bound, before its nodes are added.
    pub fn set(&mut self, value: V) -> ClassId {
        let class = Class::Set {
            set: Vec::new(),
            known: Vec::new(),
            values: vec![value],
        };
        let (graph, mut told) = self.changing();
        graph.add(class, &mut told)
    }

    /// Adds `node` to the bounds of `class`.
    ///
    /// # Panics
    /// `class` has its type. A type that is written out is decided from no
    /// bound, and a class that solving has decided has let go of the bounds
    /// it was decided from.
    pub fn node(&mut self, class: ClassId, node: Node) -> NodeId {
        let (graph, mut told) = self.changing();
        graph.add_node(class, node, &mut told)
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
        self.asked
    }

    /// How many classes solving has gone through in search of classes that
    /// are below one another.
    pub fn walked(&self) -> usize {
        self.walked
    }

    /// How many times a class has lost the answers it had.
    #[cfg(test)]
    pub(crate) fn staled(&self) -> usize {
        self.memo.staled()
    }

    /// The graph, to be read for one answer that nothing is remembered of.
    #[cfg(test)]
    pub(crate) fn view(&self) -> View<'_, V> {
        View::new(&self.graph)
    }

    /// Has `ask` asked about every class that has no valid answer, each
    /// once, in the order of the ids, and records what each answer read.
    /// Returns each class with its answer and the classes the answer read,
    /// each once, in the order of their ids; the class itself is among
    /// them, an answer about a class depending on that class.
    ///
    /// `ask` reads the graph through the view it is given and through
    /// nothing else, and what it returns holds nothing of the view.
    pub(crate) fn ask_stale<F, R>(&mut self, mut ask: F) -> Vec<(ClassId, R, Vec<ClassId>)>
    where
        F: for<'a> FnMut(ClassId, &mut View<'a, V>) -> R,
    {
        let (graph, asked) = (&self.graph, &mut self.asked);
        self.memo.ask_stale(|class| {
            *asked += 1;
            answer(graph, class, &mut ask)
        })
    }

    /// Has `ask` asked about every class that has a valid answer in
    /// inferring and none in choosing, as [`Store::ask_stale`] does, and
    /// returns the answers. `ask` returns with its answer the decision the
    /// answer is, if it is one to keep for [`Store::take_held`].
    pub(crate) fn ask_inferred<F, R>(&mut self, mut ask: F) -> Vec<R>
    where
        F: for<'a> FnMut(ClassId, &mut View<'a, V>) -> (R, Option<Decision<V>>),
    {
        let (graph, asked) = (&self.graph, &mut self.asked);
        self.memo.ask_inferred(|class| {
            *asked += 1;
            let ((answer, decision), reads) = answer(graph, class, &mut ask);
            (answer, reads, decision)
        })
    }

    /// The decisions that were kept, each with its class, whose answers are
    /// still valid.
    pub(crate) fn take_held(&mut self) -> Vec<(ClassId, Decision<V>)> {
        self.memo.take_held()
    }

    /// Makes the classes of `a` and `b` one class, and says which became
    /// which, or `None` when they are one already.
    pub(crate) fn merge(&mut self, a: ClassId, b: ClassId) -> Option<Merged> {
        let (graph, mut told) = self.changing();
        graph.merge(a, b, &mut told)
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
        let changed = mem::take(&mut self.rebounded);
        let found = self.graph.below_one_another(&changed);
        self.walked += found.walked;
        let merged = !found.groups.is_empty();
        for group in found.groups {
            for pair in group.windows(2) {
                self.merge(pair[0], pair[1]);
            }
        }
        // The classes these merges changed are on no cycle. Were two of them
        // on one, or one of them and a class below it, they were below one
        // another before, and are one class now.
        self.rebounded.clear();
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
        let (graph, mut told) = self.changing();
        let changed = graph.take_quotient(class, known, &mut told);
        Taken { changed, bounds }
    }

    /// Puts `lower` below `class`, and says whether that changed the class:
    /// it does not when `lower` is below it already.
    pub(crate) fn put_below(&mut self, lower: ClassId, class: ClassId) -> bool {
        let (graph, mut told) = self.changing();
        graph.put_below(lower, class, &mut told)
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
        let (graph, mut told) = self.changing();
        graph.add_above(set, &mut told)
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

    /// The graph, to be changed, with what is told of each change to it.
    fn changing(&mut self) -> (&mut Graph<V>, Told<'_, Decision<V>>) {
        let told = Told {
            memo: &mut self.memo,
            rebounded: &mut self.rebounded,
        };
        (&mut self.graph, told)
    }

    /// Whether which answers are valid agrees with the graph: a class id
    /// has a state exactly when it stands for a class that holds bounds.
    pub(crate) fn is_coherent(&self) -> bool {
        self.memo
            .is_coherent(self.graph.ids(), |id| self.graph.is_root_with_bounds(id))
    }
}

/// Asks about `class` through a view of `graph`, and returns with the answer
/// the classes it read, each once, in the order of their ids. The class
/// itself is among them.
fn answer<V, F, R>(graph: &Graph<V>, class: ClassId, ask: &mut F) -> (R, Vec<ClassId>)
where
    V: Value,
    F: for<'a> FnMut(ClassId, &mut View<'a, V>) -> R,
{
    let mut view = View::new(graph);
    view.find(class);
    let answer = ask(class, &mut view);
    (answer, view.into_reads())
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

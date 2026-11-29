//! A graph as the type system reads it while it decides one class.

use std::collections::HashSet;

use super::graph::Graph;
use super::{Class, ClassId, Known, KnownId, Value};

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
    reads: HashSet<ClassId>,
}

/// Classes that are to be one type have types that are not one type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotOneType;

impl<'a, V> View<'a, V>
where
    V: Value,
{
    pub(crate) fn new(graph: &'a Graph<V>) -> Self {
        Self {
            graph,
            reads: HashSet::new(),
        }
    }

    /// The id that stands for the class `class` is in. Two ids are of one
    /// class exactly when this is the same for both.
    pub fn find(&mut self, class: ClassId) -> ClassId {
        let root = self.graph.root(class);
        self.reads.insert(root);
        root
    }

    /// The class `id` is in, whichever of its ids `id` is.
    pub fn class(&mut self, id: ClassId) -> &'a Class<V> {
        self.reads.insert(self.graph.root(id));
        self.graph.class(id)
    }

    /// The classes below `class`: each once, by its representative, and
    /// `class` itself not among them. Those of a class that has its type are
    /// the ones it was decided from.
    ///
    /// The graph keeps them as they are asked for here, so nothing is gone
    /// through to answer. Reading them records `class`; a class among them
    /// is recorded when it is read itself.
    pub fn below(&mut self, class: ClassId) -> &'a HashSet<ClassId> {
        self.reads.insert(self.graph.root(class));
        self.graph.below(class)
    }

    /// A known type. A known type never changes, and is reached only
    /// through a class that holds it, so reading one records nothing.
    pub fn known(&self, id: KnownId) -> &'a Known<V::Decided> {
        self.graph.known(id)
    }

    /// What is still to be done for the classes of each of `groups` to be
    /// one type: pairs for the solver to make one type, as
    /// [`Outcome::Transfer`](super::Outcome::Transfer) gives them. There is
    /// none when every group is one type already.
    ///
    /// Of the classes of a group:
    ///
    /// - Those that have their types are one type when their values are the
    ///   same and what they have at each place is one type. The solver makes
    ///   nothing of them, so they are looked into here, all the way in.
    /// - Those still to be decided are to be one class, and that class is to
    ///   hold the type of each class of the group that has its type.
    ///
    /// A group is a set: neither the order of its classes nor a class that
    /// is there twice changes what is still to be done.
    ///
    /// Each group is gone through twice, and nothing is kept of it. Two
    /// known types are looked into once, however many groups bring them
    /// together.
    ///
    /// # Errors
    /// Two classes of a group have their types, and those are not one type.
    pub fn still_to_make_one<'g, I>(
        &mut self,
        groups: I,
    ) -> Result<Vec<(ClassId, ClassId)>, NotOneType>
    where
        I: IntoIterator<Item = &'g [ClassId]>,
    {
        let mut to_do = ToMakeOne::default();
        for group in groups {
            self.make_one(group, &mut to_do)?;
        }
        // What two known types that are to be one type have at a place is to
        // be one type too.
        while let Some(inside) = to_do.inside.pop() {
            self.make_one(&inside, &mut to_do)?;
        }
        Ok(to_do.pairs)
    }

    /// Adds to `to_do` what is still to be done for the classes of `group`
    /// to be one type.
    fn make_one(&mut self, group: &[ClassId], to_do: &mut ToMakeOne) -> Result<(), NotOneType> {
        // The class that those still to be decided are to be, with the known
        // types it holds, and the type that those with a type are to be.
        let one = group.iter().find_map(|class| match self.class(*class) {
            Class::Set { known, .. } => Some((self.find(*class), known)),
            Class::Quotient(_) => None,
        });
        let mut one_type: Option<KnownId> = None;
        for class in group {
            match (self.class(*class), one) {
                (Class::Set { .. }, Some((one, _))) => {
                    let class = self.find(*class);
                    if class != one {
                        to_do.pairs.push((one, class));
                    }
                }
                (Class::Set { .. }, None) => unreachable!("a class of the group is a set"),
                (Class::Quotient(known), one) => {
                    match one_type {
                        Some(first) => self.look_into(first, *known, to_do)?,
                        None => one_type = Some(*known),
                    }
                    if let Some((one, held)) = one
                        && !held.contains(known)
                    {
                        to_do.pairs.push((one, *class));
                    }
                }
            }
        }
        Ok(())
    }

    /// Adds to `to_do` what is to be one type for the known types `a` and
    /// `b` to be one type: for each place, what the two have there. Nothing
    /// is, where they are one known type or have been looked into before.
    ///
    /// # Errors
    /// The two are not of one value, or do not have the same places.
    fn look_into(&self, a: KnownId, b: KnownId, to_do: &mut ToMakeOne) -> Result<(), NotOneType> {
        if a == b || to_do.looked_into.contains(&(b, a)) || !to_do.looked_into.insert((a, b)) {
            return Ok(());
        }
        let (a, b) = (self.known(a), self.known(b));
        if a.value != b.value || a.parts.len() != b.parts.len() {
            return Err(NotOneType);
        }
        let inside = a.parts.iter().zip(&b.parts);
        to_do.inside.extend(inside.map(|(a, b)| [*a, *b]));
        Ok(())
    }

    /// The holes of `class`, each by its representative: the parts of the
    /// types it holds and of the types of the classes below it. Deciding the
    /// class may make each one class with others. A class that has its type
    /// has none.
    ///
    /// It goes once through the parts of each of those types.
    pub(crate) fn holes(&mut self, class: ClassId) -> HashSet<ClassId> {
        let Class::Set { known: held, .. } = self.class(class) else {
            return HashSet::new();
        };
        let mut holes = HashSet::new();
        for known in held {
            self.parts_into(*known, &mut holes);
        }
        for lower in self.below(class) {
            if let Class::Quotient(known) = self.class(*lower) {
                self.parts_into(*known, &mut holes);
            }
        }
        holes
    }

    /// Puts the parts of `known`, each by its representative, into `classes`.
    fn parts_into(&mut self, known: KnownId, classes: &mut HashSet<ClassId>) {
        for part in &self.known(known).parts {
            classes.insert(self.find(*part));
        }
    }

    /// The classes that were read, each by its representative.
    pub(crate) fn into_reads(self) -> HashSet<ClassId> {
        self.reads
    }
}

/// What [`View::still_to_make_one`] has found so far.
#[derive(Default)]
struct ToMakeOne {
    /// The pairs for the solver to make one type.
    pairs: Vec<(ClassId, ClassId)>,
    /// What known types that are to be one type have at a place, two at a
    /// time, still to be gone through.
    inside: Vec<[ClassId; 2]>,
    /// The pairs of known types that have been looked into.
    looked_into: HashSet<(KnownId, KnownId)>,
}

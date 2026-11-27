//! Every class and every node of one graph, by id, and which classes have
//! been merged into one.

use std::cell::{Cell, RefCell};
use std::mem;
use std::ops::Index;

use acvus_utils::{LocalFactory, LocalVec};

use crate::solver::Progress;
use crate::{Class, ClassId, Known, Node, NodeId};

/// Where a class id leads.
enum Slot<D> {
    /// The id is the representative of a class. `size` is how many ids lead
    /// here, this one included.
    Root { class: Class<D>, size: u32 },
    /// The id's class has been merged into another; the id it holds is one
    /// step nearer that class's representative.
    Merged(ClassId),
}

/// Every class and every node of one graph, by id.
///
/// A graph is built with [`Store::quotient`], [`Store::set`] and
/// [`Store::node`], and is then solved. Solving adds no class and no node:
/// it merges classes and takes their quotients. A graph that has been solved
/// can be built further and solved again.
///
/// A class that has been merged with another is reached through either id.
/// The ids of a merged class are followed without being rewritten, and a
/// class is always merged into the larger of the two, so an id is at most a
/// logarithm of the number of classes away from its representative.
///
/// While the domain is asked about a class, the store records which classes
/// it is asked for, through [`Store::find`] and by indexing with a class id.
/// That record is what the answer depends on: the class is asked again only
/// after one of them has changed.
pub struct Store<D> {
    slots: LocalVec<ClassId, Slot<D>>,
    /// Every class id, in the order the classes were added.
    ids: Vec<ClassId>,
    nodes: LocalVec<NodeId, Node>,
    /// The classes read since recording began, each by its representative
    /// at the time.
    reads: RefCell<Vec<ClassId>>,
    recording: Cell<bool>,
    pub(crate) progress: Progress<D>,
}

impl<D> Default for Store<D> {
    fn default() -> Self {
        Self {
            slots: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            ids: Vec::new(),
            nodes: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            reads: RefCell::new(Vec::new()),
            recording: Cell::new(false),
            progress: Progress::default(),
        }
    }
}

impl<D> Store<D> {
    /// Adds a class whose type is known.
    pub fn quotient(&mut self, value: D, parts: Vec<ClassId>) -> ClassId {
        self.add(Class::Quotient(Known { value, parts }))
    }

    /// Adds a class whose type is still to be decided, bounded by nothing
    /// yet. Its id can be named, as a part or as a bound, before its nodes
    /// are added.
    pub fn set(&mut self) -> ClassId {
        let class = self.add(Class::Set {
            set: Vec::new(),
            known: Vec::new(),
        });
        self.progress.touch(class);
        class
    }

    /// Adds `node` to the bounds of `class`.
    ///
    /// # Panics
    /// `class` is quotiented. A known type has no bound to take, and a class
    /// that solving has decided has let go of the bounds it was decided
    /// from.
    pub fn node(&mut self, class: ClassId, node: Node) -> NodeId {
        let root = self.root(class);
        let Slot::Root {
            class: Class::Set { set, .. },
            ..
        } = &mut self.slots[root]
        else {
            panic!("{class:?} is quotiented and takes no node");
        };
        let id = self.nodes.push(node);
        set.push(id);
        self.changed(root);
        self.progress.touch(root);
        id
    }

    /// The id that stands for the class `class` is in. Two ids are of one
    /// class exactly when this is the same for both.
    pub fn find(&self, class: ClassId) -> ClassId {
        let root = self.root(class);
        self.read(root);
        root
    }

    /// Every class, once each, by the id that stands for it.
    ///
    /// This is for reading a graph, not for deciding a class: it is not
    /// recorded, so an answer that depends on it is not asked for again
    /// when the classes change.
    pub fn classes(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.ids
            .iter()
            .copied()
            .filter(|id| matches!(self.slots[*id], Slot::Root { .. }))
    }

    /// How many times the domain has been asked about a class of this
    /// graph.
    pub fn asked(&self) -> usize {
        self.progress.asked
    }

    /// [`Store::find`], unrecorded.
    pub(crate) fn root(&self, mut class: ClassId) -> ClassId {
        while let Slot::Merged(next) = &self.slots[class] {
            class = *next;
        }
        class
    }

    /// The class `id` is in, unrecorded.
    pub(crate) fn class(&self, id: ClassId) -> &Class<D> {
        match &self.slots[self.root(id)] {
            Slot::Root { class, .. } => class,
            Slot::Merged(_) => unreachable!("`root` returns a representative"),
        }
    }

    /// Runs `ask`, and returns with its result the classes it read, each
    /// once and by its representative, in the order of their ids.
    pub(crate) fn recorded<R>(&self, ask: impl FnOnce() -> R) -> (R, Vec<ClassId>) {
        self.reads.borrow_mut().clear();
        self.recording.set(true);
        let result = ask();
        self.recording.set(false);
        let mut reads = mem::take(&mut *self.reads.borrow_mut());
        reads.sort();
        reads.dedup();
        (result, reads)
    }

    /// Makes the classes of `a` and `b` one class, bounded by everything
    /// either was bounded by, and says whether they were two.
    ///
    /// Nothing is compared and nothing can fail. A known type that is merged
    /// is no longer the class's type by itself: it becomes one of the known
    /// types the merged class has to be decided from.
    pub(crate) fn merge(&mut self, a: ClassId, b: ClassId) -> bool {
        let (a, b) = (self.root(a), self.root(b));
        if a == b {
            return false;
        }
        let (into, from) = if self.size(a) >= self.size(b) {
            (a, b)
        } else {
            (b, a)
        };
        let Slot::Root {
            class: moved,
            size: moved_size,
        } = mem::replace(&mut self.slots[from], Slot::Merged(into))
        else {
            unreachable!("`root` returns a representative");
        };
        let Slot::Root { class, size } = &mut self.slots[into] else {
            unreachable!("`root` returns a representative");
        };
        *size += moved_size;
        let kept = mem::replace(
            class,
            Class::Set {
                set: Vec::new(),
                known: Vec::new(),
            },
        );
        let (mut set, mut known) = bounds(kept);
        let (moved_set, moved_known) = bounds(moved);
        set.extend(moved_set);
        known.extend(moved_known);
        *class = Class::Set { set, known };

        self.changed(a);
        self.changed(b);
        self.progress.touch(into);
        true
    }

    /// Takes the quotient of `class`: its bounds are replaced by `known`.
    pub(crate) fn take_quotient(&mut self, class: ClassId, known: Known<D>) {
        let root = self.root(class);
        let Slot::Root { class, .. } = &mut self.slots[root] else {
            unreachable!("`root` returns a representative");
        };
        *class = Class::Quotient(known);
        self.changed(root);
    }

    /// The class that `root` stood for is no longer what it was: every class
    /// whose answer read it has to be asked again.
    fn changed(&mut self, root: ClassId) {
        for reader in self.progress.take_readers(root) {
            let reader = self.root(reader);
            self.progress.touch(reader);
        }
    }

    fn read(&self, root: ClassId) {
        if self.recording.get() {
            self.reads.borrow_mut().push(root);
        }
    }

    fn add(&mut self, class: Class<D>) -> ClassId {
        let id = self.slots.push(Slot::Root { class, size: 1 });
        self.ids.push(id);
        let mark = self.progress.add();
        debug_assert_eq!(id, mark, "a class and its progress share an id");
        id
    }

    fn size(&self, root: ClassId) -> u32 {
        match &self.slots[root] {
            Slot::Root { size, .. } => *size,
            Slot::Merged(_) => unreachable!("`root` returns a representative"),
        }
    }
}

/// What bounds a class, with a known type counted as the one thing that
/// bounds it.
fn bounds<D>(class: Class<D>) -> (Vec<NodeId>, Vec<Known<D>>) {
    match class {
        Class::Quotient(known) => (Vec::new(), vec![known]),
        Class::Set { set, known } => (set, known),
    }
}

impl<D> Index<ClassId> for Store<D> {
    type Output = Class<D>;

    /// The class `id` is in, whichever of its ids `id` is.
    fn index(&self, id: ClassId) -> &Class<D> {
        self.read(self.root(id));
        self.class(id)
    }
}

impl<D> Index<NodeId> for Store<D> {
    type Output = Node;

    fn index(&self, id: NodeId) -> &Node {
        &self.nodes[id]
    }
}

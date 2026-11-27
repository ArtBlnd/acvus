//! The graph: every class and every node, by id, and which classes have been
//! merged into one.

use std::mem;

use acvus_utils::{LocalFactory, LocalVec};

use super::{Class, ClassId, Known, KnownId, Node, NodeId, Value};

/// Where a class id leads.
enum Slot<V>
where
    V: Value,
{
    /// The id is the representative of a class. `size` is how many ids lead
    /// here, this one included.
    Root { class: Class<V>, size: u32 },
    /// The id's class has been merged into another; the id it holds is one
    /// step nearer that class's representative.
    Merged(ClassId),
}

/// Every class, every node and every known type of one graph, by id.
///
/// A class that has been merged with another is reached through either id.
/// The ids of a merged class are followed without being rewritten, and a
/// class is always merged into the larger of the two, so an id is at most a
/// logarithm of the number of classes away from its representative.
///
/// The graph knows nothing of solving. Whoever changes it says so to
/// whatever remembers answers about it.
pub(crate) struct Graph<V>
where
    V: Value,
{
    slots: LocalVec<ClassId, Slot<V>>,
    /// Every class id, in the order the classes were added.
    ids: Vec<ClassId>,
    nodes: LocalVec<NodeId, Node>,
    /// Every known type that a class holds or has held. None is removed: a
    /// known type that no class holds any more may still be named by what
    /// explains a failure.
    knowns: LocalVec<KnownId, Known<V::Decided>>,
}

/// The known type a class is decided to.
pub(crate) enum Decision<V>
where
    V: Value,
{
    /// One the graph does not have yet.
    New(Known<V::Decided>),
    /// One the graph has.
    Existing(KnownId),
}

/// Two classes that have been made one.
pub(crate) struct Merged {
    /// The representative that now stands for both.
    pub(crate) into: ClassId,
    /// The representative that no longer stands for a class.
    pub(crate) from: ClassId,
}

impl<V> Default for Graph<V>
where
    V: Value,
{
    fn default() -> Self {
        Self {
            slots: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            ids: Vec::new(),
            nodes: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            knowns: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
        }
    }
}

impl<V> Graph<V>
where
    V: Value,
{
    pub(crate) fn add(&mut self, class: Class<V>) -> ClassId {
        let id = self.slots.push(Slot::Root { class, size: 1 });
        self.ids.push(id);
        id
    }

    /// Adds `node` to the bounds of `class`, and returns with its id the
    /// representative of the class it now bounds.
    ///
    /// # Panics
    /// `class` is quotiented.
    pub(crate) fn add_node(&mut self, class: ClassId, node: Node) -> (NodeId, ClassId) {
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
        (id, root)
    }

    /// The id that stands for the class `class` is in. Two ids are of one
    /// class exactly when this is the same for both.
    pub(crate) fn root(&self, mut class: ClassId) -> ClassId {
        while let Slot::Merged(next) = &self.slots[class] {
            class = *next;
        }
        class
    }

    /// The class `id` is in, whichever of its ids `id` is.
    pub(crate) fn class(&self, id: ClassId) -> &Class<V> {
        match &self.slots[self.root(id)] {
            Slot::Root { class, .. } => class,
            Slot::Merged(_) => unreachable!("`root` returns a representative"),
        }
    }

    pub(crate) fn node(&self, id: NodeId) -> &Node {
        &self.nodes[id]
    }

    pub(crate) fn add_known(&mut self, known: Known<V::Decided>) -> KnownId {
        self.knowns.push(known)
    }

    pub(crate) fn known(&self, id: KnownId) -> &Known<V::Decided> {
        &self.knowns[id]
    }

    /// Every class, once each, by the id that stands for it.
    pub(crate) fn roots(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.ids
            .iter()
            .copied()
            .filter(|id| matches!(self.slots[*id], Slot::Root { .. }))
    }

    /// Whether `id` is the representative of a class that is still a set.
    pub(crate) fn is_root_of_set(&self, id: ClassId) -> bool {
        matches!(
            self.slots[id],
            Slot::Root {
                class: Class::Set { .. },
                ..
            }
        )
    }

    /// Makes the classes of `a` and `b` one class, bounded by everything
    /// either was bounded by. Answers `None` when they are one already.
    ///
    /// Nothing is compared and nothing can fail. A known type that is merged
    /// is no longer the class's type by itself: it becomes one of the known
    /// types the merged class has to be decided from.
    pub(crate) fn merge(&mut self, a: ClassId, b: ClassId) -> Option<Merged> {
        let (a, b) = (self.root(a), self.root(b));
        if a == b {
            return None;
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
                values: Vec::new(),
            },
        );
        let (mut set, mut known, mut values) = bounds(kept);
        let (moved_set, moved_known, moved_values) = bounds(moved);
        set.extend(moved_set);
        known.extend(moved_known);
        values.extend(moved_values);
        *class = Class::Set { set, known, values };
        Some(Merged { into, from })
    }

    /// Takes the quotient of `class`: what it holds is replaced by the
    /// known type it is decided to. Returns the representative of the class.
    pub(crate) fn take_quotient(&mut self, class: ClassId, decision: Decision<V>) -> ClassId {
        let known = match decision {
            Decision::New(known) => self.add_known(known),
            Decision::Existing(known) => known,
        };
        let root = self.root(class);
        let Slot::Root { class, .. } = &mut self.slots[root] else {
            unreachable!("`root` returns a representative");
        };
        *class = Class::Quotient(known);
        root
    }

    fn size(&self, root: ClassId) -> u32 {
        match &self.slots[root] {
            Slot::Root { size, .. } => *size,
            Slot::Merged(_) => unreachable!("`root` returns a representative"),
        }
    }
}

/// The three lists of a class as a set, with a known type counted as the
/// one thing that is known of it.
fn bounds<V>(class: Class<V>) -> (Vec<NodeId>, Vec<KnownId>, Vec<V>)
where
    V: Value,
{
    match class {
        Class::Quotient(known) => (Vec::new(), vec![known], Vec::new()),
        Class::Set { set, known, values } => (set, known, values),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{Outcome, Stage, View};

    /// A value that says only which class it was given to.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    struct Given(u8);

    impl Value for Given {
        type Decided = char;
        type Context = ();

        fn decide(_: ClassId, _: &mut View<'_, Given>, _: Stage, _: &mut ()) -> Outcome<Given> {
            Outcome::Unknown
        }
    }

    fn set(graph: &mut Graph<Given>, value: Given) -> ClassId {
        graph.add(Class::Set {
            set: Vec::new(),
            known: Vec::new(),
            values: vec![value],
        })
    }

    /// What `class` was given, in order, and the known types merged into it.
    fn given_and_known(graph: &Graph<Given>, class: ClassId) -> (Vec<Given>, Vec<char>) {
        let Class::Set { known, values, .. } = graph.class(class) else {
            panic!("{class:?} is quotiented");
        };
        let mut values = values.clone();
        values.sort();
        let known = known.iter().map(|known| graph.known(*known).value);
        (values, known.collect())
    }

    #[test]
    fn a_merged_class_holds_what_each_of_the_classes_in_it_was_given() {
        let mut graph = Graph::default();
        let [a, b, c] = [1, 2, 3].map(|given| set(&mut graph, Given(given)));

        graph.merge(a, b);
        graph.merge(c, a);

        let all = (vec![Given(1), Given(2), Given(3)], Vec::new());
        assert_eq!(given_and_known(&graph, a), all);
        assert_eq!(given_and_known(&graph, b), all);
        assert_eq!(given_and_known(&graph, c), all);
    }

    #[test]
    fn a_known_type_merged_with_a_set_is_known_of_the_set_and_gives_it_nothing() {
        let mut graph = Graph::default();
        let a = set(&mut graph, Given(1));
        let written = graph.add_known(Known {
            value: 'w',
            parts: Vec::new(),
        });
        let written = graph.add(Class::Quotient(written));

        graph.merge(written, a);

        assert_eq!(
            given_and_known(&graph, written),
            (vec![Given(1)], vec!['w'])
        );
    }

    #[test]
    fn a_quotiented_class_holds_its_type_and_nothing_it_was_given() {
        let mut graph = Graph::default();
        let a = set(&mut graph, Given(1));

        graph.take_quotient(
            a,
            Decision::New(Known {
                value: 'q',
                parts: Vec::new(),
            }),
        );

        let Class::Quotient(known) = graph.class(a) else {
            panic!("the class is quotiented");
        };
        assert_eq!(graph.known(*known).value, 'q');
    }
}

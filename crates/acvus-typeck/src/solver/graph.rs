//! The graph: every class and every node, by id, and which classes have been
//! merged into one.

use std::collections::HashMap;
use std::mem;

use acvus_utils::{LocalFactory, LocalVec};

use super::{Class, ClassId, Known, KnownId, Node, NodeId, Parts, Value};

/// Where a class id leads.
enum Slot<V>
where
    V: Value,
{
    /// The id is the representative of a class. `size` is how many ids lead
    /// here, this one included.
    ///
    /// `above` is there for a class that was added above a set of classes
    /// and has not been merged since: the set, each class once, in the order
    /// of the ids. Such a class is above each class of the set and is
    /// bounded by nothing else, which is all there is to say which class it
    /// is; so it stays here when the quotient of the class is taken and the
    /// node that named the set is let go. Merging the class with another,
    /// or putting a class below it that is not of the set, makes it a class
    /// that is bounded by more, and takes this away.
    Root {
        class: Class<V>,
        size: u32,
        above: Option<Box<[ClassId]>>,
    },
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
/// A class is one the graph was built with, or one that was added above a
/// set of classes: above each of them, and bounded by nothing else. The
/// second kind is which set it is above, so the graph has one for a set and
/// finds it by the set.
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
    /// The class that is exactly above each set of classes: for every
    /// representative that has an `above`, that set leads to it here, and
    /// nothing else is here.
    joins: HashMap<Box<[ClassId]>, ClassId>,
}

/// The known type a class is decided to.
pub(crate) enum Decision<V>
where
    V: Value,
{
    /// One the graph does not have yet.
    New { value: V::Decided, parts: Parts },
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
            joins: HashMap::new(),
        }
    }
}

impl<V> Graph<V>
where
    V: Value,
{
    pub(crate) fn add(&mut self, class: Class<V>) -> ClassId {
        let id = self.slots.push(Slot::Root {
            class,
            size: 1,
            above: None,
        });
        self.ids.push(id);
        id
    }

    /// Adds `node` to the bounds of `class`, and returns with its id the
    /// representative of the class it now bounds.
    ///
    /// # Panics
    /// `class` has its type.
    pub(crate) fn add_node(&mut self, class: ClassId, node: Node) -> (NodeId, ClassId) {
        let root = self.root(class);
        let Slot::Root {
            class: Class::Set { set, .. },
            ..
        } = &mut self.slots[root]
        else {
            panic!("{class:?} has its type and takes no node");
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

    /// Whether `id` is the representative of a class that holds bounds: a
    /// set, or a class that has been given bounds since it was decided.
    pub(crate) fn is_root_with_bounds(&self, id: ClassId) -> bool {
        matches!(
            self.slots[id],
            Slot::Root {
                class: Class::Set { .. } | Class::Decided { .. },
                ..
            }
        )
    }

    /// Makes the classes of `a` and `b` one class, bounded by everything
    /// either was bounded by. Answers `None` when they are one already.
    ///
    /// Nothing is compared and nothing can fail. A known type that is merged
    /// is no longer the class's type by itself: it becomes one of the known
    /// types the merged class has to be decided from, and the bounds the
    /// class was given since it was decided go with it. A class that was
    /// exactly above a set of classes is, once merged, bounded by what the
    /// other class was bounded by too, and is that no more.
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
            above: moved_above,
        } = mem::replace(&mut self.slots[from], Slot::Merged(into))
        else {
            unreachable!("`root` returns a representative");
        };
        let Slot::Root { class, size, above } = &mut self.slots[into] else {
            unreachable!("`root` returns a representative");
        };
        for set in [moved_above, above.take()].into_iter().flatten() {
            self.joins.remove(&set);
        }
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

    /// The set of classes that a class above `below` is above: each class of
    /// `below` by its representative, with one that is exactly above a set
    /// of classes replaced by those classes. Each class is there once, in
    /// the order of the ids.
    pub(crate) fn set_below(&self, below: &[ClassId]) -> Vec<ClassId> {
        let mut set = Vec::new();
        for class in below {
            let root = self.root(*class);
            match self.exactly_above(root) {
                Some(inner) => set.extend(inner.iter().map(|class| self.root(*class))),
                None => set.push(root),
            }
        }
        set.sort();
        set.dedup();
        set
    }

    /// The class that is exactly above `set`, if the graph has one.
    pub(crate) fn above(&self, set: &[ClassId]) -> Option<ClassId> {
        self.joins.get(set).copied()
    }

    /// Adds the class that is exactly above `set`: a class still to be
    /// decided, with one node that names `set` as what is below it, that was
    /// given nothing.
    pub(crate) fn add_above(&mut self, set: Vec<ClassId>) -> ClassId {
        let node = self.nodes.push(Node {
            lower_bound: set.clone(),
            upper_bound: Vec::new(),
        });
        let set: Box<[ClassId]> = set.into();
        let id = self.slots.push(Slot::Root {
            class: Class::Set {
                set: vec![node],
                known: Vec::new(),
                values: Vec::new(),
            },
            size: 1,
            above: Some(set.clone()),
        });
        self.ids.push(id);
        self.joins.insert(set, id);
        id
    }

    /// The set `root` is exactly above, when it is such a class. Being above
    /// such a class is being above the set.
    fn exactly_above(&self, root: ClassId) -> Option<&[ClassId]> {
        match &self.slots[root] {
            Slot::Root { above, .. } => above.as_deref(),
            Slot::Merged(_) => None,
        }
    }

    /// Takes the quotient of `class`: what it holds is replaced by `known`.
    /// Returns the representative of the class, or `None` when the class is
    /// decided to `known` already: it then keeps the bounds it holds.
    pub(crate) fn take_quotient(&mut self, class: ClassId, known: KnownId) -> Option<ClassId> {
        let root = self.root(class);
        let Slot::Root { class, .. } = &mut self.slots[root] else {
            unreachable!("`root` returns a representative");
        };
        if matches!(class, Class::Decided { known: held, .. } if *held == known) {
            return None;
        }
        *class = Class::Quotient(known);
        Some(root)
    }

    /// The known type `class` holds, if it holds one: its type, or the first
    /// of the known types it has been merged with.
    pub(crate) fn held_known(&self, class: ClassId) -> Option<KnownId> {
        match self.class(class) {
            Class::Quotient(known) | Class::Decided { known, .. } => Some(*known),
            Class::Set { known, .. } => known.first().copied(),
        }
    }

    /// Puts `lower` below `class`: the type of `class` is at least that of
    /// `lower`. Returns the representative of the class, or `None` when the
    /// two are one class or `lower` is below `class` already.
    ///
    /// A class that is quotiented keeps its type and holds the bound from
    /// here on.
    pub(crate) fn put_below(&mut self, lower: ClassId, class: ClassId) -> Option<ClassId> {
        let (lower, root) = (self.root(lower), self.root(class));
        if lower == root || self.holds_below(root, lower) {
            return None;
        }
        let node = self.nodes.push(Node {
            lower_bound: vec![lower],
            upper_bound: Vec::new(),
        });
        let Slot::Root { class, above, .. } = &mut self.slots[root] else {
            unreachable!("`root` returns a representative");
        };
        if let Some(set) = above.take() {
            self.joins.remove(&set);
        }
        match class {
            Class::Set { set, .. } | Class::Decided { set, .. } => set.push(node),
            Class::Quotient(known) => {
                *class = Class::Decided {
                    known: *known,
                    set: vec![node],
                };
            }
        }
        Some(root)
    }

    /// Whether the class `root` stands for holds `lower`, a representative,
    /// as a class below it: in a node, or as one of the classes it is
    /// exactly above.
    fn holds_below(&self, root: ClassId, lower: ClassId) -> bool {
        let Slot::Root { class, above, .. } = &self.slots[root] else {
            unreachable!("`root` returns a representative");
        };
        let nodes = match class {
            Class::Set { set, .. } | Class::Decided { set, .. } => set.as_slice(),
            Class::Quotient(_) => &[],
        };
        nodes
            .iter()
            .flat_map(|node| &self.nodes[*node].lower_bound)
            .chain(above.as_deref().unwrap_or_default())
            .any(|below| self.root(*below) == lower)
    }

    /// The cycles of lower bounds among the classes that are below `from`:
    /// each group of two classes or more of which every one is below every
    /// other, by way of the lower bounds of classes that hold bounds. They
    /// are the strongly connected components of those bounds, found with
    /// Tarjan's algorithm.
    ///
    /// A class that is quotiented holds no bound and is in no group, and a
    /// class that is below itself alone is no group.
    pub(crate) fn below_one_another(&self, from: &[ClassId]) -> Cycles {
        let mut search = Search::default();
        for start in from {
            self.search_below(self.root(*start), &mut search);
        }
        Cycles {
            groups: search.groups,
            walked: search.reached.len(),
        }
    }

    /// Goes through every class below `start` that `search` has not reached,
    /// and closes the groups among them.
    fn search_below(&self, start: ClassId, search: &mut Search) {
        if search.reached.contains_key(&start) || !self.is_root_with_bounds(start) {
            return;
        }
        // The classes on the way down from `start`, each with the classes
        // below it that are still to be gone into.
        let mut path = vec![(start, self.bounded_below(start))];
        search.reach(start);
        while let Some((class, below)) = path.last_mut() {
            let class = *class;
            match below.pop() {
                Some(lower) => match search.reached.get(&lower) {
                    None => {
                        search.reach(lower);
                        path.push((lower, self.bounded_below(lower)));
                    }
                    // A class that is still open is above `class` on the
                    // path, or in a group with one that is.
                    Some(reached) if reached.open => {
                        let order = reached.order;
                        search.reaches(class, order);
                    }
                    Some(_) => {}
                },
                None => {
                    path.pop();
                    let Reached { order, least, .. } = search.reached[&class];
                    if let Some((above, _)) = path.last() {
                        search.reaches(*above, least);
                    }
                    if least == order {
                        search.close(class);
                    }
                }
            }
        }
    }

    /// The classes below `root` that hold bounds, by their representatives.
    fn bounded_below(&self, root: ClassId) -> Vec<ClassId> {
        let nodes = match self.class(root) {
            Class::Set { set, .. } | Class::Decided { set, .. } => set.as_slice(),
            Class::Quotient(_) => &[],
        };
        nodes
            .iter()
            .flat_map(|node| &self.nodes[*node].lower_bound)
            .map(|lower| self.root(*lower))
            .filter(|lower| self.is_root_with_bounds(*lower))
            .collect()
    }

    fn size(&self, root: ClassId) -> u32 {
        match &self.slots[root] {
            Slot::Root { size, .. } => *size,
            Slot::Merged(_) => unreachable!("`root` returns a representative"),
        }
    }
}

/// What [`Graph::below_one_another`] found.
pub(crate) struct Cycles {
    /// The groups of classes that are below one another.
    pub(crate) groups: Vec<Vec<ClassId>>,
    /// How many classes were gone through to find them.
    pub(crate) walked: usize,
}

/// A search for the classes that are below one another.
#[derive(Default)]
struct Search {
    reached: HashMap<ClassId, Reached>,
    /// The classes reached that are in no closed group yet, in the order
    /// they were reached.
    open: Vec<ClassId>,
    groups: Vec<Vec<ClassId>>,
}

/// What a search knows of a class it has reached.
#[derive(Clone, Copy)]
struct Reached {
    /// How many classes were reached before it.
    order: usize,
    /// The least `order` of an open class that is known to be below it. If
    /// this is its own once everything below it is gone through, no class
    /// reached before it is below it, and its group is closed.
    least: usize,
    open: bool,
}

impl Search {
    fn reach(&mut self, class: ClassId) {
        let order = self.reached.len();
        self.reached.insert(
            class,
            Reached {
                order,
                least: order,
                open: true,
            },
        );
        self.open.push(class);
    }

    /// `class` is above a class whose `order` or `least` this is.
    fn reaches(&mut self, class: ClassId, order: usize) {
        let reached = self
            .reached
            .get_mut(&class)
            .expect("a class on the path is reached");
        reached.least = reached.least.min(order);
    }

    /// Closes the group of `class`: every class reached since `class` that
    /// is still open.
    fn close(&mut self, class: ClassId) {
        let mut group = Vec::new();
        loop {
            let member = self.open.pop().expect("`class` is open");
            self.reached
                .get_mut(&member)
                .expect("an open class is reached")
                .open = false;
            group.push(member);
            if member == class {
                break;
            }
        }
        if group.len() > 1 {
            self.groups.push(group);
        }
    }
}

/// The three lists of a class as a set, with the type of a class that has
/// one counted as the one known type it has been merged with.
fn bounds<V>(class: Class<V>) -> (Vec<NodeId>, Vec<KnownId>, Vec<V>)
where
    V: Value,
{
    match class {
        Class::Quotient(known) => (Vec::new(), vec![known], Vec::new()),
        Class::Decided { known, set } => (set, vec![known], Vec::new()),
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

        let known = graph.add_known(Known {
            value: 'q',
            parts: Vec::new(),
        });
        graph.take_quotient(a, known);

        let Class::Quotient(known) = graph.class(a) else {
            panic!("the class is quotiented");
        };
        assert_eq!(graph.known(*known).value, 'q');
    }

    /// A class whose type is written out as `value`.
    fn written(graph: &mut Graph<Given>, value: char) -> ClassId {
        let known = graph.add_known(Known {
            value,
            parts: Vec::new(),
        });
        graph.add(Class::Quotient(known))
    }

    /// The classes the nodes of `class` name as below it.
    fn below(graph: &Graph<Given>, class: ClassId) -> Vec<ClassId> {
        let set = match graph.class(class) {
            Class::Set { set, .. } | Class::Decided { set, .. } => set.as_slice(),
            Class::Quotient(_) => &[],
        };
        set.iter()
            .flat_map(|node| graph.node(*node).lower_bound.iter().copied())
            .collect()
    }

    #[test]
    fn a_class_put_below_a_quotiented_class_is_held_beside_the_type_and_is_put_once() {
        let mut graph = Graph::default();
        let [a, b] = [1, 2].map(|given| set(&mut graph, Given(given)));
        let above = written(&mut graph, 'w');

        assert_eq!(graph.put_below(a, above), Some(above));
        assert_eq!(graph.put_below(a, above), None);
        assert_eq!(graph.put_below(b, above), Some(above));

        let Class::Decided { known, .. } = graph.class(above) else {
            panic!("the class has its type and holds bounds");
        };
        assert_eq!(graph.known(*known).value, 'w');
        assert_eq!(below(&graph, above), [a, b]);
        assert!(graph.is_root_with_bounds(above));
    }

    #[test]
    fn a_class_put_below_a_set_is_one_more_of_its_bounds_and_is_put_once() {
        let mut graph = Graph::default();
        let [a, above] = [1, 2].map(|given| set(&mut graph, Given(given)));

        assert_eq!(graph.put_below(a, above), Some(above));
        assert_eq!(graph.put_below(a, above), None);

        assert_eq!(given_and_known(&graph, above), (vec![Given(2)], Vec::new()));
        assert_eq!(below(&graph, above), [a]);
    }

    #[test]
    fn a_class_is_not_put_below_itself() {
        let mut graph = Graph::default();
        let [a, b] = [1, 2].map(|given| set(&mut graph, Given(given)));
        graph.merge(a, b);

        assert_eq!(graph.put_below(a, a), None);
        assert_eq!(graph.put_below(a, b), None);
        assert!(below(&graph, a).is_empty());
    }

    #[test]
    fn a_decided_class_is_left_as_it_is_by_its_own_type_and_is_quotiented_by_another() {
        let mut graph = Graph::default();
        let a = set(&mut graph, Given(1));
        let above = written(&mut graph, 'w');
        graph.put_below(a, above);
        let Class::Decided { known: own, .. } = graph.class(above) else {
            panic!("the class has its type and holds bounds");
        };
        let own = *own;

        assert_eq!(graph.take_quotient(above, own), None);
        assert_eq!(below(&graph, above), [a]);

        let failed = graph.add_known(Known {
            value: 'f',
            parts: Vec::new(),
        });
        assert_eq!(graph.take_quotient(above, failed), Some(above));
        assert!(matches!(graph.class(above), Class::Quotient(known) if *known == failed));
    }

    #[test]
    fn a_decided_class_that_is_merged_brings_its_type_and_its_bounds() {
        let mut graph = Graph::default();
        let [a, other] = [1, 2].map(|given| set(&mut graph, Given(given)));
        let above = written(&mut graph, 'w');
        graph.put_below(a, above);

        graph.merge(above, other);

        assert_eq!(given_and_known(&graph, above), (vec![Given(2)], vec!['w']));
        assert_eq!(below(&graph, above), [a]);
    }

    #[test]
    fn a_class_exactly_above_a_set_holds_the_set_and_is_that_until_another_is_put_below_it() {
        let mut graph = Graph::default();
        let [a, b] = [1, 2].map(|given| set(&mut graph, Given(given)));
        let above = graph.add_above(vec![a]);
        let known = graph.add_known(Known {
            value: 'j',
            parts: Vec::new(),
        });

        assert_eq!(graph.put_below(a, above), None, "while it is a set");
        graph.take_quotient(above, known);
        assert_eq!(graph.put_below(a, above), None, "once it is quotiented");
        assert_eq!(graph.above(&[a]), Some(above));
        assert!(matches!(graph.class(above), Class::Quotient(_)));

        assert_eq!(graph.put_below(b, above), Some(above));
        assert_eq!(graph.above(&[a]), None);
        assert_eq!(below(&graph, above), [b]);
    }

    /// Puts `lower` below `class`, which is a set.
    fn flow(graph: &mut Graph<Given>, lower: ClassId, class: ClassId) {
        let node = Node {
            lower_bound: vec![lower],
            upper_bound: Vec::new(),
        };
        graph.add_node(class, node);
    }

    /// The groups found below `from`, each in the order of the ids, and the
    /// groups in the order of their first ids.
    fn groups(graph: &Graph<Given>, from: &[ClassId]) -> Vec<Vec<ClassId>> {
        let mut groups = graph.below_one_another(from).groups;
        for group in &mut groups {
            group.sort();
        }
        groups.sort();
        groups
    }

    #[test]
    fn classes_in_a_ring_of_lower_bounds_are_a_group_and_classes_in_a_chain_are_not() {
        let mut graph = Graph::default();
        let [a, b, c, d, e, f] = [1, 2, 3, 4, 5, 6].map(|given| set(&mut graph, Given(given)));
        // `a` and `b` are below one another; `c`, `d`, `e` are in a ring,
        // and `a` is below `d`; `f` is above the ring and above `a`, and
        // nothing is above `f`.
        flow(&mut graph, a, b);
        flow(&mut graph, b, a);
        flow(&mut graph, c, d);
        flow(&mut graph, d, e);
        flow(&mut graph, e, c);
        flow(&mut graph, a, d);
        flow(&mut graph, e, f);
        flow(&mut graph, a, f);

        let both = [vec![a, b], vec![c, d, e]];
        assert_eq!(groups(&graph, &[f]), both);
        assert_eq!(
            groups(&graph, &[a, d]),
            both,
            "the group below is closed first"
        );
        assert_eq!(groups(&graph, &[b]), [vec![a, b]]);
        assert_eq!(graph.below_one_another(&[f]).walked, 6);
        assert_eq!(graph.below_one_another(&[a, b, a]).walked, 2);
    }

    #[test]
    fn a_class_below_itself_alone_is_no_group() {
        let mut graph = Graph::default();
        let [a, b] = [1, 2].map(|given| set(&mut graph, Given(given)));
        flow(&mut graph, a, a);
        flow(&mut graph, a, b);

        assert!(groups(&graph, &[a, b]).is_empty());
    }

    #[test]
    fn a_quotiented_class_holds_no_bound_and_is_in_no_group() {
        let mut graph = Graph::default();
        let [a, b] = [1, 2].map(|given| set(&mut graph, Given(given)));
        flow(&mut graph, a, b);
        flow(&mut graph, b, a);
        let known = graph.add_known(Known {
            value: 'q',
            parts: Vec::new(),
        });
        graph.take_quotient(b, known);

        assert!(groups(&graph, &[a, b]).is_empty());
    }

    #[test]
    fn a_decided_class_and_a_class_it_holds_that_is_above_it_are_a_group() {
        let mut graph = Graph::default();
        let a = set(&mut graph, Given(1));
        let above = written(&mut graph, 'w');
        flow(&mut graph, above, a);
        assert!(groups(&graph, &[a]).is_empty());

        graph.put_below(a, above);

        assert_eq!(groups(&graph, &[above]), [vec![a, above]]);
    }
}

//! The graph: every class and every known type, by id, with which classes
//! have been merged into one and which are below which.

use std::collections::{HashMap, HashSet, hash_set};
use std::mem;

use acvus_utils::{LocalFactory, LocalVec};

use super::bounds::Bounds;
use super::joins::{ClassSet, Joins};
use super::slots::{Slot, Slots, Witness};
use super::{Class, ClassId, Known, KnownId, Part, Value};

/// Every class and every known type of one graph, by id.
///
/// It keeps four things, each by itself:
///
/// - **Which id is which class** ([`Slots`]). A class that has been merged
///   with another is reached through either id. The ids of a merged class
///   are followed without being rewritten, and the lighter of two classes is
///   merged into the heavier, so an id is at most a logarithm of how much
///   the graph holds away from its representative.
/// - **Which class is below which** ([`Bounds`]).
/// - **The known types**, which are never changed.
/// - **The classes that are exactly above a set of classes** ([`Joins`]): a
///   class that solving adds is above each class of a set and bounded by
///   nothing else, so the graph has one for a set and finds it by the set.
///
/// The graph knows nothing of solving. Whatever adds a class or changes one
/// is given a [`Witness`] and tells it of every class that is no longer
/// what it was.
pub(crate) struct Graph<V>
where
    V: Value,
{
    slots: Slots<V>,
    bounds: Bounds,
    /// Every known type that a class holds or has held. None is removed: a
    /// known type that no class holds any more may still be named by what
    /// explains a failure.
    knowns: LocalVec<KnownId, Known<V::Decided>>,
    joins: Joins,
}

/// The type a class is decided to: its value, and what each of its parts is.
pub(crate) struct Decision<V>
where
    V: Value,
{
    pub(crate) value: V::Decided,
    pub(crate) parts: Vec<Part>,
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
            slots: Slots::default(),
            bounds: Bounds::default(),
            knowns: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            joins: Joins::default(),
        }
    }
}

impl<V> Graph<V>
where
    V: Value,
{
    // Which id is which class.

    /// The id that stands for the class `class` is in. Two ids are of one
    /// class exactly when this is the same for both.
    ///
    /// It follows the ids `class` was merged through, of which there are at
    /// most a logarithm of how much the graph holds: see [`Graph::merge`].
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

    /// Whether `id` is the representative of a class that holds bounds: a
    /// set.
    pub(crate) fn is_root_with_bounds(&self, id: ClassId) -> bool {
        self.slots[id].holds_bounds()
    }

    /// Every class id, whether it stands for a class or has been merged
    /// into another.
    pub(crate) fn ids(&self) -> &[ClassId] {
        self.slots.ids()
    }

    /// Every class, once each, by the id that stands for it.
    pub(crate) fn roots(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.slots
            .ids()
            .iter()
            .copied()
            .filter(|id| matches!(self.slots[*id], Slot::Root { .. }))
    }

    // The known types.

    pub(crate) fn add_known(&mut self, known: Known<V::Decided>) -> KnownId {
        self.knowns.push(known)
    }

    pub(crate) fn known(&self, id: KnownId) -> &Known<V::Decided> {
        &self.knowns[id]
    }

    /// The known types `class` holds while it is still to be decided. A
    /// class that has its type holds none beside it.
    pub(crate) fn held(&self, class: ClassId) -> &[KnownId] {
        match self.class(class) {
            Class::Quotient(_) => &[],
            Class::Set { known, .. } => known,
        }
    }

    // The classes, and which is below which.

    /// Adds `class`, with nothing below it.
    pub(crate) fn add<W>(&mut self, class: Class<V>, witness: &mut W) -> ClassId
    where
        W: Witness,
    {
        self.slots.add(Slot::Root { class, size: 1 }, witness)
    }

    /// The classes below `class`: each once, by its representative, and
    /// `class` itself not among them. Those of a class that has its type are
    /// the ones it was decided from.
    ///
    /// They are kept as they are asked for, so nothing is gone through to
    /// answer: see [`Bounds`].
    pub(crate) fn below(&self, class: ClassId) -> &HashSet<ClassId> {
        self.bounds.below(self.root(class))
    }

    /// Puts the classes of `lower` below `class`, and tells `witness` once
    /// if that puts any there. A class that is below `class` already, and
    /// `class` itself, are not put there.
    ///
    /// # Panics
    /// A class is put below `class`, which has its type, or which is exactly
    /// above a set of classes and so is bounded by nothing else.
    pub(crate) fn add_below<I, W>(&mut self, class: ClassId, lower: I, witness: &mut W)
    where
        I: IntoIterator<Item = ClassId>,
        W: Witness,
    {
        let root = self.root(class);
        let mut put = false;
        for lower in lower {
            let lower = self.root(lower);
            if lower == root || self.below(root).contains(&lower) {
                continue;
            }
            assert!(
                matches!(self.class(root), Class::Set { .. }),
                "{class:?} has its type and takes no class below it"
            );
            assert!(
                self.joins.below(root).is_none(),
                "{class:?} is exactly above a set of classes and takes no other below it"
            );
            self.bounds.put_below(lower, root);
            put = true;
        }
        if put {
            witness.changed(root, true);
        }
    }

    /// The class that is at a place where `part` is and the classes of
    /// `lower` are below it.
    ///
    /// While `part` is still to be asked about, that is `part`, which is
    /// given the bound. A part that has its type is given none: the class is
    /// then a new one, which holds that type and is above `lower`. A class
    /// is not put below itself, and with nothing to put below, the class is
    /// `part`.
    ///
    /// # Panics
    /// A class is put below `part`, which is exactly above a set of classes.
    pub(crate) fn put_below<W>(
        &mut self,
        lower: Vec<ClassId>,
        part: ClassId,
        witness: &mut W,
    ) -> ClassId
    where
        W: Witness,
    {
        let root = self.root(part);
        match *self.class(root) {
            Class::Set { .. } => {
                self.add_below(root, lower, witness);
                part
            }
            Class::Quotient(held) => {
                if lower.iter().all(|lower| self.root(*lower) == root) {
                    return part;
                }
                let class = Class::Set {
                    known: vec![held],
                    values: Vec::new(),
                };
                let class = self.add(class, witness);
                for lower in lower {
                    let lower = self.root(lower);
                    if lower != root {
                        self.bounds.put_below(lower, class);
                    }
                }
                class
            }
        }
    }

    /// The class that stands for `classes`, which are one type: one of them
    /// that has its type, where one has. Where none has, they are one class.
    ///
    /// Which of several classes that have their types it is says nothing:
    /// they are the same type. It goes through `classes` once.
    ///
    /// # Panics
    /// `classes` is empty.
    pub(crate) fn standing_for(&self, classes: &[ClassId]) -> ClassId {
        let roots = || classes.iter().map(|class| self.root(*class));
        let decided = roots().find(|root| !self.is_root_with_bounds(*root));
        let standing = decided.or_else(|| roots().next());
        standing.expect("a class stands for at least one class")
    }

    // Making classes one, and deciding them.

    /// Makes the classes of `a` and `b` one class, which holds everything
    /// either held and is below and above everything either was. Answers
    /// `None` when they are one already.
    ///
    /// Nothing is compared: whether what the class now holds agrees is for
    /// the type system to say when it is asked. A class that was exactly
    /// above a set of classes is, once merged, bounded by what the other
    /// class was bounded by too, and is that no more.
    ///
    /// What the lighter of the two holds is moved to the heavier: see
    /// [`Graph::weight`].
    ///
    /// # Panics
    /// One of the two has its type. The quotient of a class is taken once,
    /// and a class that was made one with another would have it taken
    /// again.
    pub(crate) fn merge<W>(&mut self, a: ClassId, b: ClassId, witness: &mut W) -> Option<Merged>
    where
        W: Witness,
    {
        let (a, b) = (self.root(a), self.root(b));
        if a == b {
            return None;
        }
        assert!(
            self.is_root_with_bounds(a) && self.is_root_with_bounds(b),
            "a class that has its type is not made one with another"
        );
        let (into, from) = if self.weight(a) >= self.weight(b) {
            (a, b)
        } else {
            (b, a)
        };
        let moved = self
            .slots
            .change(from, witness, |slot| mem::replace(slot, Slot::Merged(into)));
        let Slot::Root {
            class:
                Class::Set {
                    known: moved_known,
                    values: moved_values,
                },
            size: moved_size,
        } = moved
        else {
            unreachable!("the class was just seen to be a set");
        };
        self.slots.change(into, witness, |slot| {
            let Slot::Root {
                class: Class::Set { known, values },
                size,
            } = slot
            else {
                unreachable!("the class was just seen to be a set");
            };
            *size += moved_size;
            known.extend(moved_known);
            values.extend(moved_values);
        });
        self.bounds.merge(from, into);
        self.joins.forget(from);
        self.joins.forget(into);
        Some(Merged { into, from })
    }

    /// How much is moved when `root` is merged into another class: the ids
    /// that lead to it and the bounds it is an end of. The lighter of two
    /// classes is merged into the heavier, so that an id, and an end of a
    /// bound, is moved no more often than the logarithm of how many there
    /// are.
    fn weight(&self, root: ClassId) -> usize {
        match &self.slots[root] {
            Slot::Root { size, .. } => *size as usize + self.bounds.bounds_of(root),
            Slot::Merged(_) => unreachable!("`root` returns a representative"),
        }
    }

    /// `set`, which is still to be decided, comes to hold the known type
    /// `decided` has, and says whether it did not hold it already. `decided`
    /// is not changed. A class that was exactly above a set of classes is
    /// that no more.
    ///
    /// It looks through the known types `set` holds.
    ///
    /// # Panics
    /// `set` has its type, or `decided` has none.
    pub(crate) fn hold<W>(&mut self, set: ClassId, decided: ClassId, witness: &mut W) -> bool
    where
        W: Witness,
    {
        let root = self.root(set);
        let Class::Quotient(held) = *self.class(decided) else {
            panic!("{decided:?} has no type to be held");
        };
        let Class::Set { known, .. } = self.class(root) else {
            panic!("{set:?} has its type and holds no other");
        };
        if known.contains(&held) {
            return false;
        }
        self.slots.change(root, witness, |slot| {
            let Slot::Root {
                class: Class::Set { known, .. },
                ..
            } = slot
            else {
                unreachable!("the class was just seen to be a set");
            };
            known.push(held);
        });
        self.joins.forget(root);
        true
    }

    /// Takes the quotient of `class`: what it holds is replaced by `known`.
    /// No bound is changed: what was below it is below it, and it is below
    /// what it was.
    pub(crate) fn take_quotient<W>(&mut self, class: ClassId, known: KnownId, witness: &mut W)
    where
        W: Witness,
    {
        let root = self.root(class);
        self.slots.change(root, witness, |slot| {
            let Slot::Root { class, .. } = slot else {
                unreachable!("`root` returns a representative");
            };
            *class = Class::Quotient(known);
        });
    }

    // The class that is exactly above a set of classes.

    /// The set of classes that a class above `below` is above: each class of
    /// `below` by its representative, with one that is exactly above a set
    /// of classes replaced by those classes.
    pub(crate) fn set_below(&self, below: &[ClassId]) -> ClassSet {
        let mut set = ClassSet::default();
        for class in below {
            let root = self.root(*class);
            match self.joins.below(root) {
                Some(inner) => {
                    for class in inner.iter() {
                        set.insert(self.root(class));
                    }
                }
                None => set.insert(root),
            }
        }
        set
    }

    /// The class that is exactly above `set`, if the graph has one.
    pub(crate) fn above(&self, set: &ClassSet) -> Option<ClassId> {
        self.joins.above(set)
    }

    /// Adds the class that is exactly above `set`: a class still to be
    /// decided, with `set` below it, that was given nothing.
    pub(crate) fn add_above<W>(&mut self, set: ClassSet, witness: &mut W) -> ClassId
    where
        W: Witness,
    {
        let class = Class::Set {
            known: Vec::new(),
            values: Vec::new(),
        };
        let id = self.add(class, witness);
        for lower in set.iter() {
            self.bounds.put_below(lower, id);
        }
        self.joins.add(set, id);
        id
    }

    // The classes that are below one another.

    /// The cycles of lower bounds among the classes that are below `from`:
    /// each group of two classes or more of which every one is below every
    /// other, by way of the lower bounds of classes still to be decided.
    /// They are the strongly connected components of those bounds, found
    /// with Tarjan's algorithm, which goes through each class it reaches
    /// and each bound of it once.
    ///
    /// A class that has its type is made one with no class: it is in no
    /// group, and no group is looked for by way of it. A class that is below
    /// itself alone is no group.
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
        let mut path: Vec<(ClassId, hash_set::Iter<'_, ClassId>)> =
            vec![(start, self.below(start).iter())];
        search.reach(start);
        while let Some((class, below)) = path.last_mut() {
            let class = *class;
            match below.next().copied() {
                // A class that has its type is made one with no class.
                Some(lower) if !self.is_root_with_bounds(lower) => {}
                Some(lower) => match search.reached.get(&lower) {
                    None => {
                        search.reach(lower);
                        path.push((lower, self.below(lower).iter()));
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

    /// A witness that keeps what it is told of changes, in order.
    #[derive(Default)]
    struct Told(Vec<(ClassId, bool)>);

    impl Witness for Told {
        fn added(&mut self, _: ClassId) {}

        fn changed(&mut self, class: ClassId, bounded: bool) {
            self.0.push((class, bounded));
        }
    }

    fn set(graph: &mut Graph<Given>, value: Given) -> ClassId {
        let class = Class::Set {
            known: Vec::new(),
            values: vec![value],
        };
        graph.add(class, &mut Told::default())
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

        graph.merge(a, b, &mut Told::default());
        graph.merge(c, a, &mut Told::default());

        let all = (vec![Given(1), Given(2), Given(3)], Vec::new());
        assert_eq!(given_and_known(&graph, a), all);
        assert_eq!(given_and_known(&graph, b), all);
        assert_eq!(given_and_known(&graph, c), all);
    }

    /// A class that is written out as `value`: it holds that type and is
    /// still a set.
    fn written(graph: &mut Graph<Given>, value: char) -> ClassId {
        let known = graph.add_known(Known {
            value,
            parts: Vec::new(),
        });
        let class = Class::Set {
            known: vec![known],
            values: Vec::new(),
        };
        graph.add(class, &mut Told::default())
    }

    #[test]
    fn a_class_written_as_a_type_and_merged_with_a_set_brings_its_type_and_is_given_nothing() {
        let mut graph = Graph::default();
        let a = set(&mut graph, Given(1));
        let written = written(&mut graph, 'w');

        graph.merge(written, a, &mut Told::default());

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
        graph.take_quotient(a, known, &mut Told::default());

        let Class::Quotient(known) = graph.class(a) else {
            panic!("the class is quotiented");
        };
        assert_eq!(graph.known(*known).value, 'q');
    }

    #[test]
    fn classes_put_below_a_part_are_below_it_and_a_class_is_not_put_below_itself() {
        let mut graph = Graph::default();
        let [a, b, part, same] = [1, 2, 3, 4].map(|given| set(&mut graph, Given(given)));
        graph.merge(part, same, &mut Told::default());
        let mut told = Told::default();

        assert_eq!(graph.put_below(vec![a, same, b], part, &mut told), part);
        assert_eq!(graph.put_below(vec![part, same], part, &mut told), part);

        assert_eq!(*graph.below(part), HashSet::from([a, b]));
        assert_eq!(told.0, [(graph.root(part), true)]);
    }

    #[test]
    #[should_panic(expected = "is exactly above a set of classes and takes no other below it")]
    fn a_class_exactly_above_a_set_takes_no_other_class_below_it() {
        let mut graph = Graph::default();
        let [a, b] = [1, 2].map(|given| set(&mut graph, Given(given)));
        let set = graph.set_below(&[a]);
        let above = graph.add_above(set, &mut Told::default());

        graph.put_below(vec![b], above, &mut Told::default());
    }

    #[test]
    #[should_panic(expected = "has its type and takes no class below it")]
    fn a_class_that_has_its_type_takes_no_class_below_it() {
        let mut graph = Graph::default();
        let [a, b] = [1, 2].map(|given| set(&mut graph, Given(given)));
        let known = graph.add_known(Known {
            value: 'q',
            parts: Vec::new(),
        });
        graph.take_quotient(a, known, &mut Told::default());

        flow(&mut graph, b, a);
    }

    #[test]
    fn what_is_put_below_a_part_that_has_its_type_is_below_a_class_that_holds_that_type() {
        let mut graph = Graph::default();
        let [part, a] = [1, 2].map(|given| set(&mut graph, Given(given)));
        let known = graph.add_known(Known {
            value: 'q',
            parts: Vec::new(),
        });
        graph.take_quotient(part, known, &mut Told::default());
        let mut told = Told::default();

        assert_eq!(graph.put_below(Vec::new(), part, &mut told), part);
        let met = graph.put_below(vec![a], part, &mut told);

        assert_ne!(met, part);
        assert_eq!(given_and_known(&graph, met), (Vec::new(), vec!['q']));
        assert_eq!(*graph.below(met), HashSet::from([a]));
        assert!(matches!(graph.class(part), Class::Quotient(_)));
        assert_eq!(told.0, [(met, true)]);
    }

    #[test]
    fn a_set_made_to_hold_the_type_of_a_class_holds_it_once_and_that_class_is_not_changed() {
        let mut graph = Graph::default();
        let [a, decided] = [1, 2].map(|given| set(&mut graph, Given(given)));
        let known = graph.add_known(Known {
            value: 'q',
            parts: Vec::new(),
        });
        graph.take_quotient(decided, known, &mut Told::default());
        let mut told = Told::default();

        assert!(graph.hold(a, decided, &mut told));
        assert!(!graph.hold(a, decided, &mut told));

        assert_eq!(given_and_known(&graph, a), (vec![Given(1)], vec!['q']));
        assert!(matches!(graph.class(decided), Class::Quotient(_)));
        assert_ne!(graph.root(a), graph.root(decided));
        assert_eq!(told.0, [(a, true)]);
    }

    #[test]
    #[should_panic(expected = "a class that has its type is not made one with another")]
    fn a_class_that_has_its_type_is_not_made_one_with_another() {
        let mut graph = Graph::default();
        let [a, b] = [1, 2].map(|given| set(&mut graph, Given(given)));
        let known = graph.add_known(Known {
            value: 'q',
            parts: Vec::new(),
        });
        graph.take_quotient(a, known, &mut Told::default());
        assert!(graph.merge(a, a, &mut Told::default()).is_none());

        graph.merge(a, b, &mut Told::default());
    }

    #[test]
    fn a_witness_is_told_of_each_class_that_changes_and_of_no_other() {
        let mut graph = Graph::default();
        let mut told = Told::default();
        let [a, b, c] = [1, 2, 3].map(|given| {
            let class = Class::Set {
                known: Vec::new(),
                values: vec![Given(given)],
            };
            graph.add(class, &mut told)
        });
        let [w, q] = ['w', 'q'].map(|value| {
            graph.add_known(Known {
                value,
                parts: Vec::new(),
            })
        });
        let decided = graph.add(Class::Quotient(w), &mut told);
        assert_eq!(
            mem::take(&mut told.0),
            [(a, true), (b, true), (c, true), (decided, false)]
        );

        graph.add_below(b, vec![a], &mut told);
        assert_eq!(mem::take(&mut told.0), [(b, true)]);

        // A class whose quotient is taken is still to be decided no more.
        graph.take_quotient(b, q, &mut told);
        assert_eq!(mem::take(&mut told.0), [(b, false)]);
        assert_eq!(*graph.below(b), HashSet::from([a]));

        // The id that is merged away stands for no class. Which of the two
        // the witness is told of first says nothing.
        let Merged { into, from } = graph.merge(a, c, &mut told).expect("they are two");
        graph.merge(c, a, &mut told);
        let told = mem::take(&mut told.0);
        assert_eq!(told.len(), 2);
        assert!(told.contains(&(from, false)) && told.contains(&(into, true)));
    }

    /// Puts `lower` below `class`, which is a set.
    fn flow(graph: &mut Graph<Given>, lower: ClassId, class: ClassId) {
        graph.add_below(class, vec![lower], &mut Told::default());
    }

    /// The groups found below `from`, each as the set of its classes.
    fn groups(graph: &Graph<Given>, from: &[ClassId]) -> Vec<HashSet<ClassId>> {
        let found = graph.below_one_another(from).groups;
        found
            .into_iter()
            .map(|group| group.into_iter().collect())
            .collect()
    }

    /// Whether `found` are the groups `groups`, each once, in any order.
    fn are_groups(found: &[HashSet<ClassId>], groups: &[&[ClassId]]) -> bool {
        found.len() == groups.len()
            && groups
                .iter()
                .all(|group| found.contains(&group.iter().copied().collect()))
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

        let both: [&[ClassId]; 2] = [&[a, b], &[c, d, e]];
        assert!(are_groups(&groups(&graph, &[f]), &both));
        assert!(are_groups(&groups(&graph, &[a, d]), &both));
        assert!(are_groups(&groups(&graph, &[b]), &[&[a, b]]));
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
    fn a_quotiented_class_is_in_no_group() {
        let mut graph = Graph::default();
        let [a, b] = [1, 2].map(|given| set(&mut graph, Given(given)));
        flow(&mut graph, a, b);
        flow(&mut graph, b, a);
        let known = graph.add_known(Known {
            value: 'q',
            parts: Vec::new(),
        });
        graph.take_quotient(b, known, &mut Told::default());

        assert!(groups(&graph, &[a, b]).is_empty());
    }
}

//! The graph a solver works on: which ids are one class, which class is
//! below which, and which ids have which ids as parts.
//!
//! Nothing here has a type parameter. The three relations are kept, and
//! every claim made of them here holds, whatever a class is the class of.

mod bounds;
mod classes;
mod cycles;
mod parts;

use std::collections::HashSet;
use std::fmt;

use bounds::Bounds;
use classes::Classes;
use parts::Parts;

/// An id of a graph. It says which, and nothing else: two ids are the same
/// or they are not, and neither comes before the other.
///
/// Every id is of one class, and a class is named by one of its ids.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ClassId(u32);

impl ClassId {
    /// Where what is kept for each id keeps what it has for this one.
    pub(crate) fn index(self) -> usize {
        usize::try_from(self.0).expect("an id is an index")
    }
}

impl fmt::Debug for ClassId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ClassId({})", self.0)
    }
}

/// Two classes that have been made one.
#[derive(Clone, Copy)]
pub(crate) struct Merged {
    /// The name of the one class.
    pub(crate) into: ClassId,
    /// The name that names no class any more.
    pub(crate) from: ClassId,
}

/// The ids of one graph, with three relations over them:
///
/// 1. **Which ids are one class** ([`Classes`]).
/// 2. **Which class is below which** ([`Bounds`]).
/// 3. **Which ids have which ids as parts** ([`Parts`]).
///
/// An id is added, two classes are made one, a class is put below another,
/// and an id is given its parts. Nothing is ever taken away.
///
/// The second is kept by the name of a class, so what is asked of a class
/// there is asked by its name: [`Graph::find`] says it.
#[derive(Default)]
pub(crate) struct Graph {
    classes: Classes,
    bounds: Bounds,
    parts: Parts,
}

impl Graph {
    /// Adds an id, which is a class of its own, named by itself.
    pub(crate) fn add(&mut self) -> ClassId {
        let id = self.classes.add();
        self.bounds.add();
        self.parts.add();
        id
    }

    /// The name of the class `id` is in. Two ids are of one class exactly
    /// when this is the same for both.
    ///
    /// It costs the inverse Ackermann function of the number of ids,
    /// amortized: see [`Classes`].
    pub(crate) fn find(&mut self, id: ClassId) -> ClassId {
        self.classes.find(id)
    }

    /// Every id that was added, each once: for checking what is kept beside
    /// the graph against it.
    pub(crate) fn ids(&self) -> impl Iterator<Item = ClassId> + use<> {
        self.classes.ids()
    }

    /// Makes the classes of `a` and `b` one class, which is below and above
    /// everything either was. Answers `None` when they are one already.
    ///
    /// `before` is called with the two names, before anything is changed,
    /// and what it returns is returned with them.
    ///
    /// The class that is an end of fewer bounds is the one that is merged
    /// away, and the cost is the bounds it is an end of. A bound that is
    /// moved either meets one that was there, and is one with it from then
    /// on, or comes to a class that has more than the one it left. Either
    /// at least half of what a merge moves meets one, which each bound does
    /// once; or what does not is with half again as many as before. So all
    /// the merges of a graph move `O(n log n)` ends of bounds, for the `n`
    /// that were ever put into it.
    pub(crate) fn union<F, T>(&mut self, a: ClassId, b: ClassId, before: F) -> Option<(Merged, T)>
    where
        F: FnOnce(&Self, Merged) -> T,
    {
        let (a, b) = (self.find(a), self.find(b));
        if a == b {
            return None;
        }
        let merged = if self.bounds.degree(a) >= self.bounds.degree(b) {
            Merged { into: a, from: b }
        } else {
            Merged { into: b, from: a }
        };
        let told = before(self, merged);
        let Merged { into, from } = merged;
        self.classes.link(into, from);
        self.bounds.merge(from, into);
        Some((merged, told))
    }

    /// The classes below `class`, a name: each once, by its name, and
    /// `class` not among them.
    pub(crate) fn below(&self, class: ClassId) -> &HashSet<ClassId> {
        self.bounds.below(class)
    }

    /// The classes above `class`, a name: each once, by its name, and
    /// `class` not among them.
    pub(crate) fn above(&self, class: ClassId) -> &HashSet<ClassId> {
        self.bounds.above(class)
    }

    /// Puts `lower` below `class`, both names, and says whether it was not
    /// there already. A class is not put below itself.
    pub(crate) fn put_below(&mut self, lower: ClassId, class: ClassId) -> bool {
        self.bounds.put_below(lower, class)
    }

    /// The groups of classes that wait for one another by way of classes
    /// for which `open` holds, among the classes `from` wait for, which are
    /// names: see [`cycles::waiting_for_one_another`].
    pub(crate) fn waiting_for_one_another<I, F, G, H>(
        &self,
        from: I,
        open: F,
        is_held_up: G,
        is_undecided: H,
    ) -> Vec<Vec<ClassId>>
    where
        I: IntoIterator<Item = ClassId>,
        F: Fn(ClassId) -> bool,
        G: Fn(ClassId) -> bool,
        H: Fn(ClassId) -> bool,
    {
        cycles::waiting_for_one_another(&self.bounds, from, open, is_held_up, is_undecided)
    }

    /// The parts of `id`, in the order of their places. They are ids, and
    /// the class of each is found.
    pub(crate) fn parts(&self, id: ClassId) -> &[ClassId] {
        self.parts.of(id)
    }

    /// Gives `id` its parts.
    ///
    /// # Panics
    /// `id` has parts already.
    pub(crate) fn set_parts(&mut self, id: ClassId, parts: Vec<ClassId>) {
        self.parts.set(id, parts);
    }

    /// The graph, to be read and not changed: finding a class shortens the
    /// way to it for later finds, and changes which ids are one class no
    /// more than reading does.
    pub(crate) fn read(&mut self) -> Reader<'_> {
        Reader {
            classes: &mut self.classes,
            still: Still {
                bounds: &self.bounds,
                parts: &self.parts,
            },
        }
    }
}

/// A graph that is read: see [`Graph::read`].
pub(crate) struct Reader<'g> {
    classes: &'g mut Classes,
    still: Still<'g>,
}

impl<'g> Reader<'g> {
    /// As [`Graph::find`].
    pub(crate) fn find(&mut self, id: ClassId) -> ClassId {
        self.classes.find(id)
    }

    /// What of the graph finding does not touch.
    pub(crate) fn still(&self) -> Still<'g> {
        self.still
    }
}

/// The bounds and the parts of a graph that is read. What it hands out
/// borrows from the graph, so any of it can be held while more is read and
/// classes are found.
#[derive(Clone, Copy)]
pub(crate) struct Still<'g> {
    bounds: &'g Bounds,
    parts: &'g Parts,
}

impl<'g> Still<'g> {
    /// As [`Graph::below`].
    pub(crate) fn below(self, class: ClassId) -> &'g HashSet<ClassId> {
        self.bounds.below(class)
    }

    /// As [`Graph::above`].
    pub(crate) fn above(self, class: ClassId) -> &'g HashSet<ClassId> {
        self.bounds.above(class)
    }

    /// As [`Graph::parts`].
    pub(crate) fn parts(self, id: ClassId) -> &'g [ClassId] {
        self.parts.of(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids<const N: usize>(graph: &mut Graph) -> [ClassId; N] {
        [(); N].map(|()| graph.add())
    }

    /// Makes `a` and `b` one class.
    fn union(graph: &mut Graph, a: ClassId, b: ClassId) -> Option<Merged> {
        let merged = graph.union(a, b, |_, _| ());
        merged.map(|(merged, ())| merged)
    }

    #[test]
    fn a_class_made_of_two_has_the_ids_and_the_bounds_of_both() {
        let mut graph = Graph::default();
        let [a, b, lower, upper] = ids(&mut graph);
        graph.put_below(lower, a);
        graph.put_below(b, upper);

        let Merged { into, from } = union(&mut graph, a, b).expect("they are two classes");

        assert!([(a, b), (b, a)].contains(&(into, from)));
        assert!(union(&mut graph, b, a).is_none());
        assert_eq!(graph.find(a), into);
        assert_eq!(graph.find(b), into);
        assert_eq!(*graph.below(into), HashSet::from([lower]));
        assert_eq!(*graph.above(into), HashSet::from([upper]));
        assert_eq!(*graph.above(lower), HashSet::from([into]));
        assert!(graph.below(from).is_empty() && graph.above(from).is_empty());
    }

    /// The class that has more to move keeps its name, whichever of the two
    /// is named first.
    #[test]
    fn the_class_with_fewer_bounds_is_the_one_that_is_merged_away() {
        for heavier_first in [true, false] {
            let mut graph = Graph::default();
            let [light, heavy, x, y] = ids(&mut graph);
            graph.put_below(x, heavy);
            graph.put_below(y, heavy);
            graph.put_below(x, light);

            let merged = if heavier_first {
                union(&mut graph, heavy, light)
            } else {
                union(&mut graph, light, heavy)
            };

            let Merged { into, from } = merged.expect("they are two classes");
            assert_eq!((into, from), (heavy, light));
            assert_eq!(*graph.below(heavy), HashSet::from([x, y]));
        }
    }

    #[test]
    fn what_is_told_before_a_merge_is_the_graph_as_it_was() {
        let mut graph = Graph::default();
        let [a, b, lower] = ids(&mut graph);
        graph.put_below(lower, a);
        graph.put_below(lower, b);

        let merged = graph.union(a, b, |graph, merged| {
            (
                graph.below(merged.into).len(),
                graph.below(merged.from).len(),
            )
        });

        assert_eq!(merged.map(|(_, told)| told), Some((1, 1)));
    }

    #[test]
    fn what_a_reader_hands_out_is_held_while_more_is_read() {
        let mut graph = Graph::default();
        let [a, b, lower, holder] = ids(&mut graph);
        graph.put_below(lower, a);
        graph.set_parts(holder, vec![b, a]);
        union(&mut graph, a, b);

        let mut reader = graph.read();
        let parts = reader.still().parts(holder);
        let class = reader.find(parts[0]);
        let below = reader.still().below(class);

        assert_eq!(reader.find(parts[1]), class);
        assert_eq!(*below, HashSet::from([lower]));
    }
}

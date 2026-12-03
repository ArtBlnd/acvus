//! The graph a solver works on: which ids are one class, and which class is
//! below which.
//!
//! Nothing here has a type parameter. The two relations are kept, and
//! every claim made of them here holds, whatever a class is the class of.

mod bounds;
mod classes;
mod cycles;

use std::collections::HashSet;
use std::fmt;

use bounds::Bounds;
use classes::Classes;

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

/// The ids of one graph, with two relations over them:
///
/// 1. **Which ids are one class** ([`Classes`]).
/// 2. **Which class is below which** ([`Bounds`]).
///
/// An id is added, two classes are made one, and a class is put below
/// another. Nothing is ever taken away.
///
/// The second is kept by the name of a class, so what is asked of a class
/// there is asked by its name: [`Graph::find`] says it.
#[derive(Default)]
pub(crate) struct Graph {
    classes: Classes,
    bounds: Bounds,
}

impl Graph {
    /// Adds an id, which is a class of its own, named by itself.
    pub(crate) fn add(&mut self) -> ClassId {
        let id = self.classes.add();
        self.bounds.add();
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

    /// The groups of classes that are below one another by way of classes
    /// for which `open` holds, among the classes below `from`, which are
    /// names: see [`cycles::below_one_another`].
    pub(crate) fn below_one_another<I, F>(&self, from: I, open: F) -> Vec<Vec<ClassId>>
    where
        I: IntoIterator<Item = ClassId>,
        F: Fn(ClassId) -> bool,
    {
        cycles::below_one_another(&self.bounds, from, open)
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
}

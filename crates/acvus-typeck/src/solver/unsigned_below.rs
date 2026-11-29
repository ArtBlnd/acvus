//! How many of the classes below each class have no signature.

use super::per_class::PerClass;
use crate::graph::{ClassId, Graph, Merged};

/// For each class, how many of the classes below it have no signature.
///
/// An instance is asked for once every class below its class has a
/// signature. That is this count being nothing: it is not found by going
/// through what is below.
///
/// It says nothing of its own. What it is counted from is in two other
/// places: which class is below which is in the graph, and which class has
/// a signature is with the requests. So whoever changes either says so
/// here, in the same place, for each of the three things that change them:
/// a class is put below another, a class has its first signature made, two
/// classes are made one. Whether a class has a signature is asked of
/// whoever says so, and is not kept here.
#[derive(Default)]
pub(super) struct UnsignedBelow {
    classes: PerClass<usize>,
}

impl UnsignedBelow {
    /// `id`, the id after the last that was added to the graph, is a class
    /// of its own, with nothing below it.
    pub(super) fn add(&mut self, id: ClassId) {
        self.classes.add(id, 0);
    }

    /// Whether `id` names a class.
    pub(super) fn is_class(&self, id: ClassId) -> bool {
        self.classes.is_class(id)
    }

    /// Whether every class below `class`, a name, has a signature.
    pub(super) fn is_none(&self, class: ClassId) -> bool {
        *self.classes.of(class) == 0
    }

    /// A class that has no signature was put below `upper`, a name, and was
    /// not below it before.
    pub(super) fn put_below(&mut self, upper: ClassId) {
        *self.classes.of_mut(upper) += 1;
    }

    /// The first signature of `class`, a name, was made: every class above
    /// it in `graph` has one class fewer below it without one.
    pub(super) fn signed(&mut self, graph: &Graph, class: ClassId) {
        for upper in graph.above(class) {
            *self.classes.of_mut(*upper) -= 1;
        }
    }

    /// `from` is about to be merged into `into` in `graph`, which is still
    /// as it was, and `is_signed` says which classes have a signature, as
    /// it was too. Returns the classes above the two that have, by this, a
    /// signature below them that they had not: each once, by its name.
    ///
    /// The one class has a signature where either had. Of the classes above
    /// the two:
    ///
    /// - Where one of the two had a signature and the other had none, the
    ///   classes above the one that had none have one class fewer below them
    ///   without one, and are the classes returned.
    /// - Where neither had, a class above both counted two classes, and has
    ///   one below it now. None is returned.
    /// - Where both had, no count changes. A class above one of the two and
    ///   not the other has the signatures of the other below it now, and
    ///   those are the classes returned.
    ///
    /// Of the one class itself: a class without a signature that was below
    /// both is below it once, and neither of the two is below it.
    ///
    /// It costs the classes below `from`, and the classes above the two
    /// that are looked at: those above the one without a signature, those
    /// above `from`, or those above either.
    pub(super) fn merge<F>(&mut self, graph: &Graph, merged: Merged, is_signed: F) -> Vec<ClassId>
    where
        F: Fn(ClassId) -> bool,
    {
        let Merged { into, from } = merged;
        let (into_signed, from_signed) = (is_signed(into), is_signed(from));
        let (above_into, above_from) = (graph.above(into), graph.above(from));
        let is_neither = |class: &&ClassId| **class != into && **class != from;

        let mut gained = Vec::new();
        if into_signed && from_signed {
            let above_one = above_into.symmetric_difference(above_from);
            gained.extend(above_one.filter(is_neither));
        } else if into_signed != from_signed {
            let above_unsigned = if into_signed { above_from } else { above_into };
            for upper in above_unsigned.iter().filter(is_neither) {
                *self.classes.of_mut(*upper) -= 1;
                gained.push(*upper);
            }
        } else {
            let above_both = above_from
                .iter()
                .filter(|upper| above_into.contains(*upper));
            for upper in above_both {
                *self.classes.of_mut(*upper) -= 1;
            }
        }

        let (below_into, below_from) = (graph.below(into), graph.below(from));
        let is_counted_by_both =
            |lower: &&ClassId| below_into.contains(*lower) && !is_signed(**lower);
        let mut counted_twice = below_from.iter().filter(is_counted_by_both).count();
        counted_twice += usize::from(below_into.contains(&from) && !from_signed);
        counted_twice += usize::from(below_from.contains(&into) && !into_signed);

        let (kept, moved) = self.classes.merge(merged);
        *kept += moved;
        *kept -= counted_twice;
        gained
    }

    /// Whether the count kept of `class`, a name, is that of the classes
    /// below it in `graph` for which `is_signed` does not hold.
    pub(super) fn is_counted<F>(&self, graph: &Graph, class: ClassId, is_signed: F) -> bool
    where
        F: Fn(ClassId) -> bool,
    {
        let below = graph.below(class).iter();
        *self.classes.of(class) == below.filter(|lower| !is_signed(**lower)).count()
    }

    /// Whether the count kept of each class is that of the classes below it
    /// in `graph` for which `is_signed` does not hold. `names` are the names
    /// of the classes.
    pub(super) fn is_coherent<F>(&self, graph: &Graph, names: &[ClassId], is_signed: F) -> bool
    where
        F: Fn(ClassId) -> bool,
    {
        let mut names = names.iter();
        names.all(|class| self.is_counted(graph, *class, &is_signed))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// A graph of a few classes, each of one id, with the count of each and
    /// the classes that have a signature.
    struct Classes {
        graph: Graph,
        unsigned_below: UnsignedBelow,
        signed: HashSet<ClassId>,
    }

    /// A few classes without a signature, with the bounds `below`: each a
    /// class and the class it is below, by where they are in what is
    /// returned.
    fn classes<const N: usize>(below: &[(usize, usize)]) -> (Classes, [ClassId; N]) {
        let (mut graph, mut unsigned_below) = (Graph::default(), UnsignedBelow::default());
        let ids = [(); N].map(|()| {
            let id = graph.add();
            unsigned_below.add(id);
            id
        });
        let mut classes = Classes {
            graph,
            unsigned_below,
            signed: HashSet::new(),
        };
        for (lower, upper) in below {
            classes.put_below(ids[*lower], ids[*upper]);
        }
        (classes, ids)
    }

    impl Classes {
        fn put_below(&mut self, lower: ClassId, upper: ClassId) {
            assert!(self.graph.put_below(lower, upper));
            if !self.signed.contains(&lower) {
                self.unsigned_below.put_below(upper);
            }
        }

        /// A signature of `class` is made.
        fn sign(&mut self, class: ClassId) {
            if self.signed.insert(class) {
                self.unsigned_below.signed(&self.graph, class);
            }
        }

        /// Makes `a` and `b` one class, and returns its name with the
        /// classes that have a signature below them that they had not.
        fn merge(&mut self, a: ClassId, b: ClassId) -> (ClassId, HashSet<ClassId>) {
            let (unsigned_below, signed) = (&mut self.unsigned_below, &self.signed);
            let merged = self.graph.union(a, b, |graph, merged| {
                unsigned_below.merge(graph, merged, |class| signed.contains(&class))
            });
            let (Merged { into, from }, gained) = merged.expect("two classes");
            if self.signed.remove(&from) {
                self.signed.insert(into);
            }
            let each_once: HashSet<ClassId> = gained.iter().copied().collect();
            assert_eq!(each_once.len(), gained.len());
            (into, each_once)
        }

        fn is_all_below_signed(&self, class: ClassId) -> bool {
            self.unsigned_below.is_none(class)
        }

        fn is_coherent(&self, names: &[ClassId]) -> bool {
            let is_signed = |class| self.signed.contains(&class);
            self.unsigned_below
                .is_coherent(&self.graph, names, is_signed)
        }
    }

    #[test]
    fn a_class_counts_the_classes_below_it_until_each_has_its_first_signature() {
        let (mut classes, [a, b, upper]) = classes(&[(0, 2), (1, 2)]);
        assert!(!classes.is_all_below_signed(upper));

        classes.sign(a);
        assert!(!classes.is_all_below_signed(upper));
        classes.sign(b);

        assert!(classes.is_all_below_signed(upper));
        assert!(classes.is_coherent(&[a, b, upper]));
    }

    #[test]
    fn a_class_put_below_another_is_counted_unless_it_has_a_signature() {
        let (mut classes, [a, b, upper]) = classes(&[]);
        classes.sign(a);

        classes.put_below(a, upper);
        assert!(classes.is_all_below_signed(upper));
        classes.put_below(b, upper);

        assert!(!classes.is_all_below_signed(upper));
        assert!(classes.is_coherent(&[a, b, upper]));
    }

    /// `a` and `b` are below `both`, and `a` is below `only_a`.
    #[test]
    fn two_classes_without_a_signature_made_one_are_counted_once_by_what_is_above_both() {
        let (mut classes, [a, b, both, only_a]) = classes(&[(0, 2), (1, 2), (0, 3)]);

        let (class, gained) = classes.merge(a, b);

        assert!(gained.is_empty());
        assert!(classes.is_coherent(&[class, both, only_a]));
        classes.sign(class);
        assert!(classes.is_all_below_signed(both) && classes.is_all_below_signed(only_a));
    }

    /// The same, where `b` has a signature and `a` has none: every class
    /// above `a` has a signature below it now, whichever of the two keeps
    /// its name.
    #[test]
    fn a_class_made_one_with_a_class_that_has_a_signature_has_one_for_what_is_above_it() {
        for is_signed_named_first in [true, false] {
            let (mut classes, [a, b, both, only_a]) = classes(&[(0, 2), (1, 2), (0, 3)]);
            classes.sign(b);

            let (class, gained) = if is_signed_named_first {
                classes.merge(b, a)
            } else {
                classes.merge(a, b)
            };

            assert_eq!(gained, HashSet::from([both, only_a]));
            assert!(classes.is_all_below_signed(both) && classes.is_all_below_signed(only_a));
            assert!(classes.is_coherent(&[class, both, only_a]));
        }
    }

    /// `a` and `b` are below `both`, `a` is below `only_a`, and `b` is
    /// below `only_b`.
    #[test]
    fn two_classes_with_signatures_made_one_are_new_to_what_is_above_one_of_them() {
        let (mut classes, [a, b, both, only_a, only_b]) =
            classes(&[(0, 2), (1, 2), (0, 3), (1, 4)]);
        classes.sign(a);
        classes.sign(b);

        let (class, gained) = classes.merge(a, b);

        assert_eq!(gained, HashSet::from([only_a, only_b]));
        assert!(classes.is_coherent(&[class, both, only_a, only_b]));
    }

    /// `lower` is below `a` and below `b`, and `a` is below `b`.
    #[test]
    fn the_class_made_of_two_counts_what_was_below_both_once_and_neither_of_the_two() {
        let (mut classes, [lower, a, b]) = classes(&[(0, 1), (0, 2), (1, 2)]);

        let (class, gained) = classes.merge(a, b);

        assert!(gained.is_empty());
        assert!(classes.is_coherent(&[lower, class]));
        classes.sign(lower);
        assert!(classes.is_all_below_signed(class));
    }

    /// `a`, which has a signature, is below `b`, which has none.
    #[test]
    fn a_class_with_a_signature_made_one_with_the_class_above_it_is_not_counted_by_it() {
        let (mut classes, [a, b, upper]) = classes(&[(0, 1), (1, 2)]);
        classes.sign(a);

        let (class, gained) = classes.merge(a, b);

        assert_eq!(gained, HashSet::from([upper]));
        assert!(classes.is_all_below_signed(class) && classes.is_all_below_signed(upper));
        assert!(classes.is_coherent(&[class, upper]));
    }

    #[test]
    fn a_count_that_is_not_that_of_the_classes_below_is_not_coherent() {
        let (mut classes, [a, upper]) = classes(&[(0, 1)]);
        assert!(classes.is_coherent(&[a, upper]));

        // A signature that the count was not told of.
        classes.signed.insert(a);

        assert!(!classes.is_coherent(&[a, upper]));
    }
}

//! Which classes have a signature, and how many classes below each have
//! none.

use std::mem;

use super::per_class::PerClass;
use crate::graph::{ClassId, Graph, Merged};

/// For each class, whether it has a signature that is made, and how many of
/// the classes below it have none.
///
/// An instance is asked for once every class below its class has a
/// signature. That is this count being nothing: it is not found by going
/// through what is below.
///
/// Of every class, whatever is done here: `unsigned_below` is how many of
/// the classes below it in the graph have no signature. What that is counted
/// from is in two places, the bounds of the graph and the signatures here.
/// So each of the three things that change either is said here, to be done
/// to the count too: a class is put below another, a class has its first
/// signature made, two classes are made one.
#[derive(Default)]
pub(super) struct Signed {
    classes: PerClass<Class>,
}

#[derive(Default)]
struct Class {
    is_signed: bool,
    unsigned_below: usize,
}

impl Signed {
    /// `id`, the id after the last that was added to the graph, is a class
    /// of its own, with no signature and nothing below it.
    pub(super) fn add(&mut self, id: ClassId) {
        self.classes.add(id, Class::default());
    }

    /// Whether `id` names a class.
    pub(super) fn is_class(&self, id: ClassId) -> bool {
        self.classes.is_class(id)
    }

    /// Whether `class`, a name, has a signature.
    pub(super) fn is_signed(&self, class: ClassId) -> bool {
        self.classes.of(class).is_signed
    }

    /// Whether every class below `class`, a name, has a signature.
    pub(super) fn is_all_below_signed(&self, class: ClassId) -> bool {
        self.classes.of(class).unsigned_below == 0
    }

    /// `lower` was put below `upper`, both names, and was not below it
    /// before.
    pub(super) fn put_below(&mut self, lower: ClassId, upper: ClassId) {
        if !self.is_signed(lower) {
            self.classes.of_mut(upper).unsigned_below += 1;
        }
    }

    /// A signature of `class`, a name, is made. Where it is its first, every
    /// class above it in `graph` has one class fewer below it without one.
    pub(super) fn sign(&mut self, graph: &Graph, class: ClassId) {
        if mem::replace(&mut self.classes.of_mut(class).is_signed, true) {
            return;
        }
        for upper in graph.above(class) {
            self.classes.of_mut(*upper).unsigned_below -= 1;
        }
    }

    /// `from` is about to be merged into `into` in `graph`, which is still
    /// as it was. Returns the classes above the two that have, by this, a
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
    pub(super) fn merge(&mut self, graph: &Graph, merged: Merged) -> Vec<ClassId> {
        let Merged { into, from } = merged;
        let (into_signed, from_signed) = (self.is_signed(into), self.is_signed(from));
        let (above_into, above_from) = (graph.above(into), graph.above(from));
        let is_neither = |class: &&ClassId| **class != into && **class != from;

        let mut gained = Vec::new();
        if into_signed && from_signed {
            let above_one = above_into.symmetric_difference(above_from);
            gained.extend(above_one.filter(is_neither));
        } else if into_signed != from_signed {
            let above_unsigned = if into_signed { above_from } else { above_into };
            for upper in above_unsigned.iter().filter(is_neither) {
                self.classes.of_mut(*upper).unsigned_below -= 1;
                gained.push(*upper);
            }
        } else {
            let above_both = above_from
                .iter()
                .filter(|upper| above_into.contains(*upper));
            for upper in above_both {
                self.classes.of_mut(*upper).unsigned_below -= 1;
            }
        }

        let (below_into, below_from) = (graph.below(into), graph.below(from));
        let is_counted_by_both =
            |lower: &&ClassId| below_into.contains(*lower) && !self.is_signed(**lower);
        let mut counted_twice = below_from.iter().filter(is_counted_by_both).count();
        counted_twice += usize::from(below_into.contains(&from) && !from_signed);
        counted_twice += usize::from(below_from.contains(&into) && !into_signed);

        let (kept, moved) = self.classes.merge(merged);
        kept.is_signed |= moved.is_signed;
        kept.unsigned_below += moved.unsigned_below;
        kept.unsigned_below -= counted_twice;
        gained
    }

    /// Whether the count kept of `class`, a name, is that of the classes
    /// below it in `graph`.
    pub(super) fn is_counted(&self, graph: &Graph, class: ClassId) -> bool {
        let below = graph.below(class).iter();
        let unsigned = below.filter(|lower| !self.is_signed(**lower)).count();
        self.classes.of(class).unsigned_below == unsigned
    }

    /// Whether the count kept of each class is that of the classes below it
    /// in `graph`, and it is said to have a signature exactly when
    /// `has_signature` says so. `names` are the names of the classes.
    pub(super) fn is_coherent<F>(&self, graph: &Graph, names: &[ClassId], has_signature: F) -> bool
    where
        F: Fn(ClassId) -> bool,
    {
        let is_as_said = |class: ClassId| self.is_signed(class) == has_signature(class);
        let mut names = names.iter();
        names.all(|class| self.is_counted(graph, *class) && is_as_said(*class))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// A graph of a few classes, each of one id, with the bounds `below`:
    /// each a class and the class it is below, by where they are in what is
    /// returned.
    fn classes<const N: usize>(below: &[(usize, usize)]) -> (Graph, Signed, [ClassId; N]) {
        let (mut graph, mut signed) = (Graph::default(), Signed::default());
        let ids = [(); N].map(|()| {
            let id = graph.add();
            signed.add(id);
            id
        });
        for (lower, upper) in below {
            assert!(graph.put_below(ids[*lower], ids[*upper]));
            signed.put_below(ids[*lower], ids[*upper]);
        }
        (graph, signed, ids)
    }

    /// Makes `a` and `b` one class in both, and returns its name with the
    /// classes that have a signature below them that they had not.
    fn merge(
        graph: &mut Graph,
        signed: &mut Signed,
        a: ClassId,
        b: ClassId,
    ) -> (ClassId, HashSet<ClassId>) {
        let merged = graph.union(a, b, |graph, merged| signed.merge(graph, merged));
        let (merged, gained) = merged.expect("two classes");
        let each_once: HashSet<ClassId> = gained.iter().copied().collect();
        assert_eq!(each_once.len(), gained.len());
        (merged.into, each_once)
    }

    #[test]
    fn a_class_counts_the_classes_below_it_until_each_has_its_first_signature() {
        let (graph, mut signed, [a, b, upper]) = classes(&[(0, 2), (1, 2)]);
        assert!(!signed.is_all_below_signed(upper));

        signed.sign(&graph, a);
        signed.sign(&graph, a);
        assert!(!signed.is_all_below_signed(upper));
        signed.sign(&graph, b);

        assert!(signed.is_all_below_signed(upper));
        assert!(signed.is_coherent(&graph, &[a, b, upper], |class| class != upper));
    }

    #[test]
    fn a_class_put_below_another_is_counted_unless_it_has_a_signature() {
        let (mut graph, mut signed, [a, b, upper]) = classes(&[]);
        signed.sign(&graph, a);

        graph.put_below(a, upper);
        signed.put_below(a, upper);
        assert!(signed.is_all_below_signed(upper));
        graph.put_below(b, upper);
        signed.put_below(b, upper);

        assert!(!signed.is_all_below_signed(upper));
        assert!(signed.is_coherent(&graph, &[a, b, upper], |class| class == a));
    }

    /// `a` and `b` are below `both`, and `a` is below `only_a`.
    #[test]
    fn two_classes_without_a_signature_made_one_are_counted_once_by_what_is_above_both() {
        let (mut graph, mut signed, [a, b, both, only_a]) = classes(&[(0, 2), (1, 2), (0, 3)]);

        let (class, gained) = merge(&mut graph, &mut signed, a, b);

        assert!(gained.is_empty());
        assert!(signed.is_coherent(&graph, &[class, both, only_a], |_| false));
        signed.sign(&graph, class);
        assert!(signed.is_all_below_signed(both) && signed.is_all_below_signed(only_a));
    }

    /// The same, where `b` has a signature and `a` has none: every class
    /// above `a` has a signature below it now, whichever of the two keeps
    /// its name.
    #[test]
    fn a_class_made_one_with_a_class_that_has_a_signature_has_one_for_what_is_above_it() {
        for is_signed_named_first in [true, false] {
            let (mut graph, mut signed, [a, b, both, only_a]) = classes(&[(0, 2), (1, 2), (0, 3)]);
            signed.sign(&graph, b);

            let (class, gained) = if is_signed_named_first {
                merge(&mut graph, &mut signed, b, a)
            } else {
                merge(&mut graph, &mut signed, a, b)
            };

            assert_eq!(gained, HashSet::from([both, only_a]));
            assert!(signed.is_signed(class));
            assert!(signed.is_all_below_signed(both) && signed.is_all_below_signed(only_a));
            assert!(signed.is_coherent(&graph, &[class, both, only_a], |named| named == class));
        }
    }

    /// `a` and `b` are below `both`, `a` is below `only_a`, and `b` is
    /// below `only_b`.
    #[test]
    fn two_classes_with_signatures_made_one_are_new_to_what_is_above_one_of_them() {
        let (mut graph, mut signed, [a, b, both, only_a, only_b]) =
            classes(&[(0, 2), (1, 2), (0, 3), (1, 4)]);
        signed.sign(&graph, a);
        signed.sign(&graph, b);

        let (class, gained) = merge(&mut graph, &mut signed, a, b);

        assert_eq!(gained, HashSet::from([only_a, only_b]));
        let names = [class, both, only_a, only_b];
        assert!(signed.is_coherent(&graph, &names, |named| named == class));
    }

    /// `lower` is below `a` and below `b`, and `a` is below `b`.
    #[test]
    fn the_class_made_of_two_counts_what_was_below_both_once_and_neither_of_the_two() {
        let (mut graph, mut signed, [lower, a, b]) = classes(&[(0, 1), (0, 2), (1, 2)]);

        let (class, gained) = merge(&mut graph, &mut signed, a, b);

        assert!(gained.is_empty());
        assert!(signed.is_coherent(&graph, &[lower, class], |_| false));
        signed.sign(&graph, lower);
        assert!(signed.is_all_below_signed(class));
    }

    /// `a`, which has a signature, is below `b`, which has none.
    #[test]
    fn a_class_with_a_signature_made_one_with_the_class_above_it_is_not_counted_by_it() {
        let (mut graph, mut signed, [a, b, upper]) = classes(&[(0, 1), (1, 2)]);
        signed.sign(&graph, a);

        let (class, gained) = merge(&mut graph, &mut signed, a, b);

        assert_eq!(gained, HashSet::from([upper]));
        assert!(signed.is_all_below_signed(class) && signed.is_all_below_signed(upper));
        assert!(signed.is_coherent(&graph, &[class, upper], |named| named == class));
    }
}

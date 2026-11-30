//! The ids of each class that `decide` is still to be given, and the
//! quotient the class has.

use super::per_class::PerClass;
use crate::graph::{ClassId, Merged};

/// Rings of ids: every id leads to the next id of its ring, and the last
/// leads to the first.
///
/// Two rings are joined by exchanging where one id of each leads, which
/// costs the same whatever the sizes of the two. A ring is gone through from
/// any id of it.
#[derive(Default)]
struct Rings {
    next: Vec<ClassId>,
}

impl Rings {
    /// Adds `id`, the id after the last that was added, as a ring of its
    /// own.
    fn add(&mut self, id: ClassId) {
        debug_assert_eq!(id.index(), self.next.len(), "ids are added in turn");
        self.next.push(id);
    }

    /// The ids of the ring `id` is in, each once, `id` first.
    fn of(&self, id: ClassId) -> Ring<'_> {
        Ring {
            rings: self,
            first: id,
            at: Some(id),
        }
    }

    /// Joins the rings of `a` and `b`, which are two rings.
    fn join(&mut self, a: ClassId, b: ClassId) {
        self.next.swap(a.index(), b.index());
    }
}

/// The ids of one ring, each once.
pub(super) struct Ring<'a> {
    rings: &'a Rings,
    first: ClassId,
    at: Option<ClassId>,
}

impl Iterator for Ring<'_> {
    type Item = ClassId;

    fn next(&mut self) -> Option<ClassId> {
        let id = self.at?;
        let next = self.rings.next[id.index()];
        self.at = (next != self.first).then_some(next);
        Some(id)
    }
}

/// For each class, the ids `decide` is still to be given of it, and its
/// quotient.
///
/// The ids are a ring: the quotient of the class, if it has one, and the
/// ids that have come into the class since it was taken. Taking a quotient
/// leaves a ring of that one id, so an id is given to `decide` once.
///
/// Of every class, whatever is done here:
///
/// - `len` is how many ids its ring has, and `values` how many of them are
///   values;
/// - its quotient, if it has one, is an id of its ring, and is a value.
///
/// Two rings are joined where the two pairs of numbers are added, and a
/// ring is replaced where the numbers are set: nothing else writes either.
#[derive(Default)]
pub(super) struct Members {
    rings: Rings,
    classes: PerClass<Class>,
}

struct Class {
    /// An id of the ring.
    items: ClassId,
    len: usize,
    values: usize,
    quotient: Option<ClassId>,
}

impl Members {
    /// `id`, the id after the last that was added to the graph, is a class
    /// of its own, whose one id is a value or is not.
    pub(super) fn add(&mut self, id: ClassId, is_value: bool) {
        self.rings.add(id);
        let (len, values) = (1, usize::from(is_value));
        let class = Class {
            items: id,
            len,
            values,
            quotient: None,
        };
        self.classes.add(id, class);
    }

    /// Whether `id` names a class.
    pub(super) fn is_class(&self, id: ClassId) -> bool {
        self.classes.is_class(id)
    }

    /// The ids `decide` is still to be given of `class`, a name: each once.
    pub(super) fn ids(&self, class: ClassId) -> Ring<'_> {
        self.rings.of(self.classes.of(class).items)
    }

    /// The id that is the quotient of `class`, a name, if it has one. It may
    /// be one of several ids `decide` is still to be given, until the class
    /// is decided again.
    pub(super) fn quotient(&self, class: ClassId) -> Option<ClassId> {
        self.classes.of(class).quotient
    }

    /// How many ids `decide` is still to be given of `class`, a name.
    pub(super) fn len(&self, class: ClassId) -> usize {
        self.classes.of(class).len
    }

    /// Whether one of the ids `decide` is still to be given of `class`, a
    /// name, is a value.
    pub(super) fn has_value(&self, class: ClassId) -> bool {
        self.classes.of(class).values > 0
    }

    /// Whether `decide` has something to say of `class`, a name, that it
    /// has not said: there is a value in it, and it is not its quotient
    /// alone.
    pub(super) fn is_to_be_decided(&self, class: ClassId) -> bool {
        let class = self.classes.of(class);
        class.values > 0 && (class.len > 1 || class.quotient != Some(class.items))
    }

    /// Where `class`, a name, is one value alone that is not its quotient
    /// yet, that value is its quotient from here on. Says whether it is.
    pub(super) fn take_alone(&mut self, class: ClassId) -> bool {
        let class = self.classes.of_mut(class);
        let is_alone = class.len == 1 && class.values == 1;
        if !is_alone || class.quotient == Some(class.items) {
            return false;
        }
        class.quotient = Some(class.items);
        true
    }

    /// `quotient`, the id after the last that was added to the graph and a
    /// value, is the quotient of `class`, a name, and stands for every id
    /// `decide` was still to be given of it.
    pub(super) fn take(&mut self, class: ClassId, quotient: ClassId) {
        self.rings.add(quotient);
        *self.classes.of_mut(class) = Class {
            items: quotient,
            len: 1,
            values: 1,
            quotient: Some(quotient),
        };
    }

    /// `from` is merged into `into`: `decide` is still to be given what it
    /// was of either, and the quotient is the one either had.
    pub(super) fn merge(&mut self, merged: Merged) {
        let (kept, moved) = self.classes.merge(merged);
        self.rings.join(kept.items, moved.items);
        kept.len += moved.len;
        kept.values += moved.values;
        kept.quotient = kept.quotient.or(moved.quotient);
    }

    /// Whether the numbers kept of each class are those of its ring, and its
    /// quotient is a value in it. `is_value` says whether an id is a value.
    pub(super) fn is_coherent<F>(&self, is_value: F) -> bool
    where
        F: Fn(ClassId) -> bool,
    {
        self.classes.all().all(|class| {
            let ring = || self.rings.of(class.items);
            let has_quotient = |quotient| is_value(quotient) && ring().any(|id| id == quotient);
            ring().count() == class.len
                && ring().filter(|id| is_value(*id)).count() == class.values
                && class.quotient.is_none_or(has_quotient)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::graph::Graph;

    /// Members of a few classes, each of one id, which is a value where
    /// `values` says so.
    fn classes<const N: usize>(values: [bool; N]) -> (Graph, Members, [ClassId; N]) {
        let (mut graph, mut members) = (Graph::default(), Members::default());
        let ids = values.map(|is_value| {
            let id = graph.add();
            members.add(id, is_value);
            id
        });
        (graph, members, ids)
    }

    /// Makes `a` and `b` one class in both, and returns its name.
    fn merge(graph: &mut Graph, members: &mut Members, a: ClassId, b: ClassId) -> ClassId {
        let (merged, ()) = graph.union(a, b, |_, _| ()).expect("two classes");
        members.merge(merged);
        merged.into
    }

    #[test]
    fn joined_rings_are_one_ring_of_the_ids_of_both() {
        let mut graph = Graph::default();
        let mut rings = Rings::default();
        let [a, b, c, d, e] = [(); 5].map(|()| {
            let id = graph.add();
            rings.add(id);
            id
        });

        rings.join(a, b);
        rings.join(c, d);
        rings.join(b, d);

        let all = HashSet::from([a, b, c, d]);
        for id in [a, b, c, d] {
            assert_eq!(rings.of(id).next(), Some(id));
            assert_eq!(rings.of(id).collect::<HashSet<_>>(), all);
            assert_eq!(rings.of(id).count(), 4);
        }
        assert_eq!(rings.of(e).collect::<Vec<_>>(), [e]);
    }

    #[test]
    fn a_value_alone_is_taken_for_the_quotient_of_its_class_once() {
        let (_, mut members, [value, hole]) = classes([true, false]);
        let is_value = |id| id == value;
        assert!(members.is_to_be_decided(value));
        assert!(!members.is_to_be_decided(hole) && !members.has_value(hole));

        assert!(members.take_alone(value));
        assert!(!members.take_alone(value) && !members.take_alone(hole));

        assert_eq!(members.quotient(value), Some(value));
        assert_eq!(members.quotient(hole), None);
        assert!(!members.is_to_be_decided(value));
        assert!(members.is_coherent(is_value));
    }

    #[test]
    fn the_class_made_of_two_is_to_be_given_what_was_still_to_be_given_of_both() {
        let (mut graph, mut members, [value, hole, other]) = classes([true, false, false]);
        let is_value = |id| id == value;
        members.take_alone(value);

        let class = merge(&mut graph, &mut members, value, hole);
        let class = merge(&mut graph, &mut members, class, other);

        let given: HashSet<ClassId> = members.ids(class).collect();
        assert_eq!(given, HashSet::from([value, hole, other]));
        assert_eq!(members.ids(class).count(), 3);
        assert_eq!(members.quotient(class), Some(value));
        assert!(members.is_to_be_decided(class), "more has come into it");
        assert!(members.is_coherent(is_value));
        assert_eq!(
            [value, hole, other].map(|id| members.is_class(id)),
            [value, hole, other].map(|id| id == class)
        );
    }

    #[test]
    fn a_quotient_that_is_taken_stands_for_every_id_that_was_to_be_given() {
        let (mut graph, mut members, [a, b]) = classes([true, true]);
        let class = merge(&mut graph, &mut members, a, b);
        let quotient = graph.add();

        members.take(class, quotient);

        assert_eq!(members.ids(class).collect::<Vec<_>>(), [quotient]);
        assert_eq!(members.quotient(class), Some(quotient));
        assert!(!members.is_to_be_decided(class));
        assert!(!members.is_class(quotient));
        assert!(members.is_coherent(|_| true));
    }

    #[test]
    fn numbers_that_are_not_those_of_the_ring_are_not_coherent() {
        let (_, members, [value]) = classes([true]);

        assert!(members.is_coherent(|id| id == value));
        assert!(!members.is_coherent(|_| false));
    }
}

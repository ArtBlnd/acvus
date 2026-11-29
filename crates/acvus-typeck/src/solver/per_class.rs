//! Something of each class, kept at the id that names it.

use crate::graph::{ClassId, Merged};

/// Something of each class, kept at the id that names the class.
///
/// An id names a class from when it is added here until its class is merged
/// into another, which takes what was kept of it. So what is asked of a
/// class here is asked by its name, and asking by any other id panics
/// rather than answer for a class that is no more.
///
/// An id that is never added here names no class. The quotient of a class
/// is such an id: it is of that class from when it is made.
pub(super) struct PerClass<T> {
    of: Vec<Option<T>>,
}

impl<T> Default for PerClass<T> {
    fn default() -> Self {
        Self { of: Vec::new() }
    }
}

impl<T> PerClass<T> {
    /// `id`, which was added to the graph after every id that is here,
    /// names a class of its own, of which `kept` is kept.
    pub(super) fn add(&mut self, id: ClassId, kept: T) {
        debug_assert!(self.of.len() <= id.index(), "ids are added in turn");
        self.of.resize_with(id.index(), || None);
        self.of.push(Some(kept));
    }

    /// Whether `id` names a class.
    pub(super) fn is_class(&self, id: ClassId) -> bool {
        self.of.get(id.index()).is_some_and(Option::is_some)
    }

    /// What is kept of `class`, a name.
    pub(super) fn of(&self, class: ClassId) -> &T {
        let kept = self.of.get(class.index()).and_then(Option::as_ref);
        kept.expect("a class is found by its name")
    }

    /// What is kept of `class`, a name, to be changed.
    pub(super) fn of_mut(&mut self, class: ClassId) -> &mut T {
        let kept = self.of.get_mut(class.index()).and_then(Option::as_mut);
        kept.expect("a class is found by its name")
    }

    /// `from` is merged into `into`, and names no class from here on.
    /// Returns what is kept of `into`, and what was kept of `from`.
    pub(super) fn merge(&mut self, Merged { into, from }: Merged) -> (&mut T, T) {
        let moved = self.of.get_mut(from.index()).and_then(Option::take);
        let moved = moved.expect("a class is found by its name");
        (self.of_mut(into), moved)
    }

    /// What is kept of every class.
    pub(super) fn all(&self) -> impl Iterator<Item = &T> {
        self.of.iter().flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;

    #[test]
    fn an_id_names_a_class_from_when_it_is_added_until_it_is_merged_away() {
        let mut graph = Graph::default();
        let [a, never_added, b] = [(); 3].map(|()| graph.add());
        let mut kept = PerClass::default();
        kept.add(a, 1);
        kept.add(b, 2);
        assert_eq!(
            [a, never_added, b].map(|id| kept.is_class(id)),
            [true, false, true]
        );

        let (into, moved) = kept.merge(Merged { into: b, from: a });
        *into += moved;

        assert_eq!(*kept.of(b), 3);
        assert!(!kept.is_class(a));
        assert_eq!(kept.all().copied().collect::<Vec<_>>(), [3]);
    }

    #[test]
    #[should_panic(expected = "a class is found by its name")]
    fn what_is_kept_of_a_class_is_asked_by_its_name() {
        let mut graph = Graph::default();
        let [a, b] = [(); 2].map(|()| graph.add());
        let mut kept = PerClass::default();
        kept.add(a, 1);
        kept.add(b, 2);
        kept.merge(Merged { into: b, from: a });

        kept.of(a);
    }
}

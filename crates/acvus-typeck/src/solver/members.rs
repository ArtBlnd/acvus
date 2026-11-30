//! Member rings and quotient state for each equivalence class.

use crate::graph::ClassId;

/// Intrusive circular linked lists of `ClassId`s.
///
/// Each `ClassId` points to the next id in its ring, and the last points back
/// to the first. Joining two disjoint rings swaps two `next` links in O(1).
#[derive(Default)]
pub(super) struct Rings {
    next: Vec<ClassId>,
}

impl Rings {
    /// Registers `id` (the next sequentially allocated `ClassId`) as a
    /// singleton ring.
    pub(super) fn add(&mut self, id: ClassId) {
        debug_assert_eq!(id.index(), self.next.len(), "ids must be added in order");
        self.next.push(id);
    }

    /// Iterates every id in the ring containing `head`, starting at `head`.
    pub(super) fn iter(&self, head: ClassId) -> Ring<'_> {
        Ring {
            rings: self,
            first: head,
            current: Some(head),
        }
    }

    /// Joins two disjoint rings in O(1).
    pub(super) fn join(&mut self, a: ClassId, b: ClassId) {
        self.next.swap(a.index(), b.index());
    }
}

/// Iterator over the ids in one circular ring.
pub(super) struct Ring<'a> {
    rings: &'a Rings,
    first: ClassId,
    current: Option<ClassId>,
}

impl Iterator for Ring<'_> {
    type Item = ClassId;

    fn next(&mut self) -> Option<ClassId> {
        let id = self.current?;
        let next = self.rings.next[id.index()];
        self.current = (next != self.first).then_some(next);
        Some(id)
    }
}

/// Pending members and current quotient of one equivalence class.
///
/// The ring holds the class's current quotient (if any) plus every `ClassId`
/// merged into the class since the quotient was committed. Committing a new
/// quotient replaces the ring with that single id, guaranteeing each id is
/// passed to `TypeModel::decide` at most once.
pub(super) struct ClassMembers {
    /// Entry point into the class's member ring in [`Rings`].
    head: ClassId,
    /// Number of ids currently in the ring.
    len: usize,
    /// Whether at least one id in the ring is a `Node::Value`.
    has_value: bool,
    /// The id currently representing the class's quotient, if decided.
    quotient: Option<ClassId>,
}

impl ClassMembers {
    /// Creates the member state for a newly added singleton class.
    pub(super) fn singleton(id: ClassId, is_value: bool) -> Self {
        Self {
            head: id,
            len: 1,
            has_value: is_value,
            quotient: None,
        }
    }

    /// Entry point for iterating this class's ring in [`Rings`].
    pub(super) fn head(&self) -> ClassId {
        self.head
    }

    /// Number of pending members in this class's ring.
    pub(super) fn len(&self) -> usize {
        self.len
    }

    /// Whether at least one member in the ring is a `Node::Value`.
    pub(super) fn has_value(&self) -> bool {
        self.has_value
    }

    /// The class's current quotient id, if it has one.
    pub(super) fn quotient(&self) -> Option<ClassId> {
        self.quotient
    }

    /// Whether `TypeModel::decide` (or singleton commitment) has work to do:
    /// the class has a value and is not already solely its own quotient.
    pub(super) fn needs_decide(&self) -> bool {
        self.has_value && (self.len > 1 || self.quotient != Some(self.head))
    }

    /// Fast path: if the class consists of a single `Node::Value` that is not
    /// yet its quotient, commits it directly without calling `decide`.
    pub(super) fn commit_singleton(&mut self) -> bool {
        if self.len != 1 || !self.has_value || self.quotient == Some(self.head) {
            return false;
        }
        self.quotient = Some(self.head);
        true
    }

    /// Replaces the member ring with the newly created `quotient` id.
    pub(super) fn commit_quotient(&mut self, rings: &mut Rings, quotient: ClassId) {
        rings.add(quotient);
        *self = Self {
            head: quotient,
            len: 1,
            has_value: true,
            quotient: Some(quotient),
        };
    }

    /// Merges `other`'s members into `self` in O(1).
    pub(super) fn merge(&mut self, rings: &mut Rings, other: Self) {
        rings.join(self.head, other.head);
        self.len += other.len;
        self.has_value |= other.has_value;
        self.quotient = self.quotient.or(other.quotient);
    }

    /// Verifies that cached `len`, `has_value`, and `quotient` match the ring.
    pub(super) fn is_coherent<F>(&self, rings: &Rings, is_value: F) -> bool
    where
        F: Fn(ClassId) -> bool,
    {
        let ring = || rings.iter(self.head);
        let quotient_valid = |q| is_value(q) && ring().any(|id| id == q);
        ring().count() == self.len
            && ring().any(&is_value) == self.has_value
            && self.quotient.is_none_or(quotient_valid)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::graph::Graph;

    #[test]
    fn joined_rings_contain_all_ids_of_both() {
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
            assert_eq!(rings.iter(id).next(), Some(id));
            assert_eq!(rings.iter(id).collect::<HashSet<_>>(), all);
            assert_eq!(rings.iter(id).count(), 4);
        }
        assert_eq!(rings.iter(e).collect::<Vec<_>>(), [e]);
    }

    #[test]
    fn singleton_value_commits_once_without_decide() {
        let mut graph = Graph::default();
        let mut rings = Rings::default();
        let [value, hole] = [(); 2].map(|()| {
            let id = graph.add();
            rings.add(id);
            id
        });
        let mut value_members = ClassMembers::singleton(value, true);
        let mut hole_members = ClassMembers::singleton(hole, false);
        let is_value = |id| id == value;

        assert!(value_members.needs_decide());
        assert!(!hole_members.needs_decide() && !hole_members.has_value());

        assert!(value_members.commit_singleton());
        assert!(!value_members.commit_singleton());
        assert!(!hole_members.commit_singleton());

        assert_eq!(value_members.quotient(), Some(value));
        assert_eq!(hole_members.quotient(), None);
        assert!(!value_members.needs_decide());
        assert!(value_members.is_coherent(&rings, is_value));
        assert!(hole_members.is_coherent(&rings, is_value));
    }

    #[test]
    fn merged_members_union_rings_and_commit_quotient_replaces_them() {
        let mut graph = Graph::default();
        let mut rings = Rings::default();
        let [a, b, c] = [(); 3].map(|()| {
            let id = graph.add();
            rings.add(id);
            id
        });
        let mut ma = ClassMembers::singleton(a, true);
        ma.commit_singleton();
        let mb = ClassMembers::singleton(b, false);
        let mc = ClassMembers::singleton(c, false);

        ma.merge(&mut rings, mb);
        ma.merge(&mut rings, mc);

        let ids: HashSet<ClassId> = rings.iter(ma.head()).collect();
        assert_eq!(ids, HashSet::from([a, b, c]));
        assert_eq!(ma.len(), 3);
        assert_eq!(ma.quotient(), Some(a));
        assert!(ma.needs_decide());
        assert!(ma.is_coherent(&rings, |id| id == a));

        let quotient = graph.add();
        ma.commit_quotient(&mut rings, quotient);

        assert_eq!(rings.iter(ma.head()).collect::<Vec<_>>(), [quotient]);
        assert_eq!(ma.len(), 1);
        assert_eq!(ma.quotient(), Some(quotient));
        assert!(!ma.needs_decide());
        assert!(ma.is_coherent(&rings, |id| id == a || id == quotient));
    }
}

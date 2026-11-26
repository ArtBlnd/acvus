//! Disjoint-set quotient structure with path compression and union by weight.

use std::cell::Cell;
use std::mem;

use super::id::{Arena, Id};

/// Associative, commutative payload merge operation for equivalence classes.
pub trait Merge
where
    Self: Sized,
{
    fn merge(&mut self, other: Self);
}

impl Merge for () {
    fn merge(&mut self, (): Self) {}
}

/// Outcome of uniting two distinct equivalence classes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct UniteOutcome<I> {
    pub kept: I,
    pub absorbed: I,
}

enum Slot<I, V> {
    Root {
        payload: V,
        least: I,
        weight: usize,
    },
    Link(Cell<I>),
}

impl<I, V> Clone for Slot<I, V>
where
    I: Copy,
    V: Clone,
{
    fn clone(&self) -> Self {
        match self {
            Self::Root {
                payload,
                least,
                weight,
            } => Self::Root {
                payload: payload.clone(),
                least: *least,
                weight: *weight,
            },
            Self::Link(c) => Self::Link(Cell::new(c.get())),
        }
    }
}

impl<I, V> std::fmt::Debug for Slot<I, V>
where
    I: Copy + std::fmt::Debug,
    V: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Root {
                payload,
                least,
                weight,
            } => f
                .debug_struct("Root")
                .field("payload", payload)
                .field("least", least)
                .field("weight", weight)
                .finish(),
            Self::Link(c) => f.debug_tuple("Link").field(&c.get()).finish(),
        }
    }
}

/// Incremental disjoint-set forest maintaining canonical payloads per root.
pub struct DisjointSet<I, V> {
    slots: Arena<I, Slot<I, V>>,
}

impl<I, V> Clone for DisjointSet<I, V>
where
    I: Copy,
    V: Clone,
{
    fn clone(&self) -> Self {
        Self {
            slots: self.slots.clone(),
        }
    }
}

impl<I, V> std::fmt::Debug for DisjointSet<I, V>
where
    I: Copy + std::fmt::Debug,
    V: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DisjointSet")
            .field("slots", &self.slots)
            .finish()
    }
}

impl<I, V> Default for DisjointSet<I, V> {
    fn default() -> Self {
        Self {
            slots: Arena::default(),
        }
    }
}

impl<I, V> DisjointSet<I, V>
where
    I: Id,
{
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Creates a singleton equivalence class with initial `payload` and weight `1`.
    pub fn push(&mut self, payload: V) -> I {
        let least = Arena::<I, Slot<I, V>>::id_at(self.slots.len());
        self.slots.push(Slot::Root {
            payload,
            least,
            weight: 1,
        })
    }

    /// Finds the current root representative of `id` with path compression.
    pub fn find(&self, id: I) -> I {
        let mut cursor = id;
        while let Slot::Link(parent) = self.slots.get(cursor) {
            cursor = parent.get();
        }
        let root = cursor;
        let mut compress = id;
        while let Slot::Link(parent) = self.slots.get(compress) {
            let next = parent.get();
            parent.set(root);
            compress = next;
        }
        root
    }

    /// Returns whether `a` and `b` belong to the same equivalence class.
    pub fn same(&self, a: I, b: I) -> bool {
        self.find(a) == self.find(b)
    }

    /// Returns the least original handle belonging to `id`'s equivalence class.
    pub fn least(&self, id: I) -> I {
        let root = self.find(id);
        let Slot::Root { least, .. } = self.slots.get(root) else {
            unreachable!("find always returns a root slot");
        };
        *least
    }

    /// Shared access to the payload of `id`'s equivalence class.
    pub fn get(&self, id: I) -> &V {
        let root = self.find(id);
        let Slot::Root { payload, .. } = self.slots.get(root) else {
            unreachable!("find always returns a root slot");
        };
        payload
    }

    /// Exclusive access to the payload of `id`'s equivalence class.
    pub fn get_mut(&mut self, id: I) -> &mut V {
        let root = self.find(id);
        let Slot::Root { payload, .. } = self.slots.get_mut(root) else {
            unreachable!("find always returns a root slot");
        };
        payload
    }

    /// Increments the weight of `id`'s equivalence class to account for
    /// auxiliary incident structures stored externally on the root.
    pub fn add_weight(&mut self, id: I, delta: usize) {
        let root = self.find(id);
        let Slot::Root { weight, .. } = self.slots.get_mut(root) else {
            unreachable!("find always returns a root slot");
        };
        *weight += delta;
    }

    /// Returns all current root representatives in ascending index order.
    pub fn roots(&self) -> Vec<I> {
        self.slots
            .iter()
            .filter_map(|(id, slot)| matches!(slot, Slot::Root { .. }).then_some(id))
            .collect()
    }

    /// Predicts which root [`Self::unite`] will keep without mutating `self`.
    pub fn peek_unite(&self, a: I, b: I) -> Option<UniteOutcome<I>> {
        let root_a = self.find(a);
        let root_b = self.find(b);
        if root_a == root_b {
            return None;
        }
        let (weight_a, least_a) = self.root_meta(root_a);
        let (weight_b, least_b) = self.root_meta(root_b);
        let (kept, absorbed) =
            if (weight_a, ReverseOrd(least_a)) >= (weight_b, ReverseOrd(least_b)) {
                (root_a, root_b)
            } else {
                (root_b, root_a)
            };
        Some(UniteOutcome { kept, absorbed })
    }

    /// Unites the equivalence classes of `a` and `b`, merging their payloads.
    /// Returns `None` if `a` and `b` were already in the same class.
    pub fn unite(&mut self, a: I, b: I) -> Option<UniteOutcome<I>>
    where
        V: Merge,
    {
        let UniteOutcome { kept, absorbed } = self.peek_unite(a, b)?;
        let Slot::Root {
            payload: absorbed_payload,
            least: absorbed_least,
            weight: absorbed_weight,
        } = mem::replace(self.slots.get_mut(absorbed), Slot::Link(Cell::new(kept)))
        else {
            unreachable!("absorbed handle must be a root");
        };
        let Slot::Root {
            payload: kept_payload,
            least: kept_least,
            weight: kept_weight,
        } = self.slots.get_mut(kept)
        else {
            unreachable!("kept handle must be a root");
        };
        kept_payload.merge(absorbed_payload);
        *kept_least = (*kept_least).min(absorbed_least);
        *kept_weight += absorbed_weight;
        Some(UniteOutcome { kept, absorbed })
    }

    fn root_meta(&self, root: I) -> (usize, I) {
        let Slot::Root { least, weight, .. } = self.slots.get(root) else {
            unreachable!("expected root slot");
        };
        (*weight, *least)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ReverseOrd<T>(T);

impl<T> PartialOrd for ReverseOrd<T>
where
    T: Ord,
{
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for ReverseOrd<T>
where
    T: Ord,
{
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        other.0.cmp(&self.0)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::store::id::define_id;

    define_id!(TestId);

    #[derive(Clone, Default, PartialEq, Eq, Debug)]
    struct TagSet(BTreeSet<u32>);

    impl Merge for TagSet {
        fn merge(&mut self, other: Self) {
            for item in other.0 {
                self.0.insert(item);
            }
        }
    }

    #[test]
    fn union_merges_payloads_and_tracks_least_member() {
        let mut ds = DisjointSet::<TestId, TagSet>::new();
        let a = ds.push(TagSet(BTreeSet::from([1])));
        let b = ds.push(TagSet(BTreeSet::from([2])));
        let c = ds.push(TagSet(BTreeSet::from([3])));

        assert!(ds.unite(b, c).is_some());
        assert!(ds.unite(a, c).is_some());
        assert!(ds.unite(a, b).is_none());

        assert!(ds.same(a, b));
        assert!(ds.same(b, c));
        assert_eq!(ds.least(c), a);
        assert_eq!(ds.get(b).0, BTreeSet::from([1, 2, 3]));
    }
}

//! A partition of a growing set, whose blocks only merge.
//!
//! # Terms
//!
//! - An *element* is a key of type `K` that this structure issued.
//! - A *block* is a non-empty set of elements. At every moment every element
//!   is in exactly one block.
//! - The *representative* of a block is one element of that block, chosen by
//!   this structure.
//!
//! # Operations
//!
//! - `fresh` issues a new element and makes a new block that holds it alone.
//! - `representative` gives the representative of the block an element is in.
//! - `unite` replaces the blocks of two elements by the union of the two.
//!
//! No operation removes an element, and no operation splits a block.
//!
//! # What holds
//!
//! 1. Two elements are in the same block exactly when `representative` gives
//!    the same element for both.
//! 2. Two elements that are in the same block are in the same block after
//!    every later operation.
//! 3. The representative of a block changes only when `unite` merges that
//!    block with another. The representative of the union is the
//!    representative one of the two blocks had, and `unite` reports which one
//!    was kept and which one was not.
//! 4. Elements are issued in sequence: the first `fresh` returns the key of
//!    index 0, the next the key of index 1, and so on.
//!
//! # How it is held
//!
//! Every element has a link, which either marks it as the top of its block
//! with the size of the block, or names another element of the same block.
//! Following links from an element ends at the top of its block, and that top
//! is the representative. `representative` shortens the links it follows;
//! this changes no block and no representative. Statements 1 to 3 are checked
//! by a test that applies random operations to this structure and to a list
//! of block labels, and compares the two after each operation.

use acvus_utils::{LocalFactory, LocalIdOps, LocalVec};

#[derive(Clone, Copy)]
enum Link<K> {
    /// The element is the representative of a block of `size` elements.
    Top { size: u32 },
    /// The element is in the block of this other element.
    Under(K),
}

pub struct Partition<K>
where
    K: LocalIdOps,
{
    links: LocalVec<K, Link<K>>,
}

/// What `unite` did to two different blocks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Union<K> {
    /// The representative of the union. It was the representative of one of
    /// the two blocks.
    pub kept: K,
    /// The representative of the other block. It is no longer a
    /// representative.
    pub absorbed: K,
}

impl<K> Default for Partition<K>
where
    K: LocalIdOps,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K> Partition<K>
where
    K: LocalIdOps,
{
    pub fn new() -> Self {
        Self {
            links: LocalFactory::new().build_vec(|| unreachable!("no element was issued")),
        }
    }

    /// How many elements were issued.
    pub fn len(&self) -> usize {
        self.links.len()
    }

    pub fn is_empty(&self) -> bool {
        self.links.len() == 0
    }

    /// Issues a new element in a new block of its own.
    pub fn fresh(&mut self) -> K {
        self.links.push(Link::Top { size: 1 })
    }

    /// The representative of the block `element` is in.
    pub fn representative(&mut self, element: K) -> K {
        let mut at = element;
        loop {
            let Link::Under(above) = self.links[at] else {
                return at;
            };
            if let Link::Under(beyond) = self.links[above] {
                self.links[at] = Link::Under(beyond);
            }
            at = above;
        }
    }

    /// Replaces the blocks of `left` and `right` by their union. `None` when
    /// the two are already in one block, and nothing changes then.
    pub fn unite(&mut self, left: K, right: K) -> Option<Union<K>> {
        let (left, right) = (self.representative(left), self.representative(right));
        if left == right {
            return None;
        }
        let (Link::Top { size: left_size }, Link::Top { size: right_size }) =
            (self.links[left], self.links[right])
        else {
            unreachable!("a representative is the top of its block");
        };
        // The larger block keeps its top, so a chain of links grows only when
        // the block above it at least doubles.
        let (kept, absorbed) = if left_size >= right_size {
            (left, right)
        } else {
            (right, left)
        };
        self.links[absorbed] = Link::Under(kept);
        self.links[kept] = Link::Top {
            size: left_size + right_size,
        };
        Some(Union { kept, absorbed })
    }
}

#[cfg(test)]
mod tests {
    use super::{Partition, Union};
    use crate::sample::Sample;

    acvus_utils::declare_local_id!(Element);

    /// The same partition as a label per element: two elements are in one
    /// block exactly when their labels are equal.
    struct Labels(Vec<usize>);

    impl Labels {
        fn unite(&mut self, left: usize, right: usize) {
            let (from, into) = (self.0[left], self.0[right]);
            for label in &mut self.0 {
                if *label == from {
                    *label = into;
                }
            }
        }
    }

    #[test]
    fn blocks_are_those_of_a_list_of_labels_after_every_operation() {
        for seed in 0..200 {
            let mut sample = Sample::new(seed);
            let mut partition = Partition::<Element>::new();
            let mut elements = Vec::new();
            let mut labels = Labels(Vec::new());
            for _ in 0..60 {
                if elements.is_empty() || sample.one_in(3) {
                    elements.push(partition.fresh());
                    labels.0.push(labels.0.len());
                    assert_eq!(partition.len(), elements.len());
                } else {
                    let (left, right) =
                        (sample.below(elements.len()), sample.below(elements.len()));
                    let before: Vec<Element> = elements
                        .iter()
                        .map(|&element| partition.representative(element))
                        .collect();
                    let united = partition.unite(elements[left], elements[right]);
                    let same_before = labels.0[left] == labels.0[right];
                    assert_eq!(united.is_none(), same_before, "seed {seed}");
                    if let Some(Union { kept, absorbed }) = united {
                        assert!([before[left], before[right]].contains(&kept), "seed {seed}");
                        assert!(
                            [before[left], before[right]].contains(&absorbed),
                            "seed {seed}"
                        );
                        assert_ne!(kept, absorbed, "seed {seed}");
                        for (at, &element) in elements.iter().enumerate() {
                            let after = partition.representative(element);
                            let merged = before[at] == before[left] || before[at] == before[right];
                            let expected = if merged { kept } else { before[at] };
                            assert_eq!(after, expected, "seed {seed}");
                        }
                    }
                    labels.unite(left, right);
                }
                for left in 0..elements.len() {
                    for right in 0..elements.len() {
                        let same = partition.representative(elements[left])
                            == partition.representative(elements[right]);
                        assert_eq!(same, labels.0[left] == labels.0[right], "seed {seed}");
                    }
                }
            }
        }
    }

    #[test]
    fn elements_are_issued_in_sequence() {
        use acvus_utils::LocalIdOps;
        let mut partition = Partition::<Element>::new();
        assert!(partition.is_empty());
        let issued: Vec<usize> = (0..4).map(|_| partition.fresh().to_raw()).collect();
        assert_eq!(issued, [0, 1, 2, 3]);
    }
}

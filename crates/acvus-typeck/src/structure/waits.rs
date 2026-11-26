//! For every node, how many times it waits at each slot, and which nodes
//! wait for nothing up to their threshold.
//!
//! # Terms
//!
//! - A *node* is a key of type `N` that this structure issued. It is *open*
//!   until it is *closed*.
//! - A *slot* is a number. An open node *waits* some number of times at
//!   every slot; that number is its *count* there.
//! - Every open node has a *threshold*, a slot.
//! - A node is *ready* when it is open and its count is zero at every slot
//!   that is not above its threshold.
//!
//! This structure gives no meaning to slots or to waits. It counts.
//!
//! # Operations
//!
//! - `fresh` issues a new open node with every count zero and threshold 0.
//! - `add` adds one to the count of a node at a slot, and `remove` takes one
//!   from it.
//! - `set_threshold` puts the threshold of a node at a slot.
//! - `absorb` adds the counts of one node to those of another, slot by
//!   slot, puts the threshold of that other at a slot it is given, and
//!   closes the first.
//! - `close` closes a node.
//! - `count`, `threshold` and `is_ready` read one node, and `ready` lists
//!   the ready nodes.
//!
//! # What holds
//!
//! 1. The count of an open node at a slot is the number of times `add` was
//!    applied to it there, less the number of times `remove` was, together
//!    with the counts there, when they were absorbed, of the nodes absorbed
//!    into it.
//! 2. `is_ready` answers that a node is ready exactly when it is, by the
//!    definition above; and `ready` yields every ready node exactly once,
//!    in increasing order of key, and no other.
//! 3. A closed node stays closed, and is not ready.
//! 4. Nodes are issued in sequence: the first has the key of index 0, the
//!    next the key of index 1, and so on.
//!
//! # How it is held
//!
//! Every node keeps its counts, its threshold, and the sum of its counts at
//! the slots that are not above the threshold. A node is ready exactly when
//! it is open and that sum is zero, and the ready nodes are kept as a set.
//! Statements 1 and 2 are checked by a test that applies random operations
//! to this structure and to a list of counts per node, computes from the
//! list which nodes are ready by the definition, and compares after each
//! operation.
//!
//! # Panics
//!
//! `add`, `remove`, `set_threshold`, `absorb` or `close` is applied to a
//! closed node; `remove` to a node whose count at the slot is zero;
//! `absorb` to a node and that same node.

use acvus_utils::{LocalFactory, LocalIdOps, LocalVec};
use std::collections::BTreeSet;

struct Node {
    /// By slot; a slot beyond the end has the count zero.
    counts: Vec<u32>,
    threshold: usize,
    /// The sum of the counts at the slots that are not above the threshold.
    below: u32,
    open: bool,
}

pub struct Waits<N>
where
    N: LocalIdOps,
{
    nodes: LocalVec<N, Node>,
    /// The indices of the ready nodes.
    ready: BTreeSet<usize>,
}

impl<N> Default for Waits<N>
where
    N: LocalIdOps,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<N> Waits<N>
where
    N: LocalIdOps,
{
    pub fn new() -> Self {
        Self {
            nodes: LocalFactory::new().build_vec(|| unreachable!("no node was issued")),
            ready: BTreeSet::new(),
        }
    }

    /// Issues a new open node that waits for nothing, with threshold 0.
    pub fn fresh(&mut self) -> N {
        let node = self.nodes.push(Node {
            counts: Vec::new(),
            threshold: 0,
            below: 0,
            open: true,
        });
        self.ready.insert(node.to_raw());
        node
    }

    /// Puts `node` among the ready nodes, or takes it from them, as it is.
    fn settle(&mut self, node: N) {
        let kept = &self.nodes[node];
        if kept.open && kept.below == 0 {
            self.ready.insert(node.to_raw());
        } else {
            self.ready.remove(&node.to_raw());
        }
    }

    fn open(&mut self, node: N) -> &mut Node {
        let kept = &mut self.nodes[node];
        assert!(
            kept.open,
            "a closed node waits for nothing and is not changed"
        );
        kept
    }

    /// Adds one to the count of `node` at `slot`.
    ///
    /// # Panics
    /// `node` is closed.
    pub fn add(&mut self, node: N, slot: usize) {
        let kept = self.open(node);
        if kept.counts.len() <= slot {
            kept.counts.resize(slot + 1, 0);
        }
        kept.counts[slot] += 1;
        if slot <= kept.threshold {
            kept.below += 1;
        }
        self.settle(node);
    }

    /// Takes one from the count of `node` at `slot`.
    ///
    /// # Panics
    /// `node` is closed, or its count at `slot` is zero.
    pub fn remove(&mut self, node: N, slot: usize) {
        let kept = self.open(node);
        let count = kept.counts.get_mut(slot).filter(|count| **count > 0);
        *count.expect("a wait that is over was added before") -= 1;
        if slot <= kept.threshold {
            kept.below -= 1;
        }
        self.settle(node);
    }

    /// Puts the threshold of `node` at `slot`.
    ///
    /// # Panics
    /// `node` is closed.
    pub fn set_threshold(&mut self, node: N, slot: usize) {
        let kept = self.open(node);
        kept.threshold = slot;
        kept.below = kept.counts.iter().take(slot + 1).sum();
        self.settle(node);
    }

    /// Adds the counts of `absorbed` to those of `kept`, puts the threshold
    /// of `kept` at `threshold`, and closes `absorbed`.
    ///
    /// # Panics
    /// Either node is closed, or the two are one node.
    pub fn absorb(&mut self, kept: N, absorbed: N, threshold: usize) {
        assert!(kept != absorbed, "a node is absorbed into another node");
        let moved = std::mem::take(&mut self.open(absorbed).counts);
        self.close(absorbed);
        let into = self.open(kept);
        if into.counts.len() < moved.len() {
            into.counts.resize(moved.len(), 0);
        }
        for (count, moved) in into.counts.iter_mut().zip(moved) {
            *count += moved;
        }
        self.set_threshold(kept, threshold);
    }

    /// Closes `node`.
    ///
    /// # Panics
    /// `node` is closed.
    pub fn close(&mut self, node: N) {
        self.open(node).open = false;
        self.settle(node);
    }

    /// The count of `node` at `slot`; zero for a closed node.
    pub fn count(&self, node: N, slot: usize) -> u32 {
        let kept = &self.nodes[node];
        if !kept.open {
            return 0;
        }
        kept.counts.get(slot).copied().unwrap_or(0)
    }

    /// The threshold of `node`.
    pub fn threshold(&self, node: N) -> usize {
        self.nodes[node].threshold
    }

    /// Whether `node` is ready.
    pub fn is_ready(&self, node: N) -> bool {
        self.ready.contains(&node.to_raw())
    }

    /// The ready nodes, in increasing order of key.
    pub fn ready(&self) -> impl Iterator<Item = N> + '_ {
        self.ready.iter().map(|&index| N::from_raw(index))
    }
}

#[cfg(test)]
mod tests {
    use super::Waits;
    use crate::sample::Sample;
    use acvus_utils::LocalIdOps;

    acvus_utils::declare_local_id!(Key);

    /// A node as the test keeps it.
    struct Kept {
        counts: [u32; 4],
        threshold: usize,
        open: bool,
    }

    #[test]
    fn ready_nodes_are_those_of_the_definition_after_every_operation() {
        for seed in 0..300 {
            let mut sample = Sample::new(seed);
            let mut waits: Waits<Key> = Waits::new();
            let mut kept: Vec<Kept> = Vec::new();
            for _ in 0..120 {
                let choice = sample.below(12);
                let open: Vec<usize> = (0..kept.len()).filter(|&at| kept[at].open).collect();
                if open.is_empty() || choice == 0 {
                    assert_eq!(waits.fresh().to_raw(), kept.len(), "seed {seed}");
                    kept.push(Kept {
                        counts: [0; 4],
                        threshold: 0,
                        open: true,
                    });
                } else if choice <= 4 {
                    let (at, slot) = (open[sample.below(open.len())], sample.below(4));
                    waits.add(Key::from_raw(at), slot);
                    kept[at].counts[slot] += 1;
                } else if choice <= 8 {
                    let (at, slot) = (open[sample.below(open.len())], sample.below(4));
                    if kept[at].counts[slot] == 0 {
                        continue;
                    }
                    waits.remove(Key::from_raw(at), slot);
                    kept[at].counts[slot] -= 1;
                } else if choice == 9 {
                    let (at, slot) = (open[sample.below(open.len())], sample.below(4));
                    waits.set_threshold(Key::from_raw(at), slot);
                    kept[at].threshold = slot;
                } else if choice == 10 {
                    let into = open[sample.below(open.len())];
                    let from = open[sample.below(open.len())];
                    if into == from {
                        continue;
                    }
                    let threshold = sample.below(4);
                    waits.absorb(Key::from_raw(into), Key::from_raw(from), threshold);
                    let moved = kept[from].counts;
                    for (count, moved) in kept[into].counts.iter_mut().zip(moved) {
                        *count += moved;
                    }
                    kept[into].threshold = threshold;
                    kept[from].open = false;
                } else {
                    let at = open[sample.below(open.len())];
                    waits.close(Key::from_raw(at));
                    kept[at].open = false;
                }
                let ready = |node: &Kept| {
                    node.open
                        && node.counts[..=node.threshold]
                            .iter()
                            .all(|&count| count == 0)
                };
                let expected: Vec<usize> = (0..kept.len()).filter(|&at| ready(&kept[at])).collect();
                let listed: Vec<usize> = waits.ready().map(Key::to_raw).collect();
                assert_eq!(listed, expected, "seed {seed}");
                for (at, node) in kept.iter().enumerate() {
                    let key = Key::from_raw(at);
                    assert_eq!(waits.is_ready(key), ready(node), "seed {seed}");
                    for slot in 0..4 {
                        let count = if node.open { node.counts[slot] } else { 0 };
                        assert_eq!(waits.count(key, slot), count, "seed {seed}");
                    }
                    if node.open {
                        assert_eq!(waits.threshold(key), node.threshold, "seed {seed}");
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "a wait that is over was added before")]
    fn a_wait_that_was_not_added_is_not_removed() {
        let mut waits: Waits<Key> = Waits::new();
        let node = waits.fresh();
        waits.remove(node, 0);
    }

    #[test]
    #[should_panic(expected = "a closed node waits for nothing and is not changed")]
    fn a_closed_node_is_not_made_to_wait() {
        let mut waits: Waits<Key> = Waits::new();
        let node = waits.fresh();
        waits.close(node);
        waits.add(node, 0);
    }
}

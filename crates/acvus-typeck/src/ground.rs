//! A store of finite trees in which equal trees have the same key.
//!
//! # Terms
//!
//! - A *tree* has a *head* of type `H` and *parts*. Its parts are a finite
//!   function from *positions*, of type `P`, to trees: every position has at
//!   most one tree.
//! - Two trees are *equal* when their heads are equal, they have parts at the
//!   same positions, and their parts at each of those positions are equal.
//! - A *key* is a value of type `G` that this structure issued for a tree.
//!
//! # Operations
//!
//! - `intern` takes a head and, for each position, the key of the tree that
//!   is the part there, and gives the key of the tree so described.
//! - `head` and `parts` give the head of the tree of a key, and the keys of
//!   its parts.
//!
//! # What holds
//!
//! 1. Two keys are the same key exactly when their trees are equal.
//! 2. `intern` is the only operation that makes a tree, and the parts it is
//!    given are keys issued before. So every tree is finite, no tree is a
//!    part of itself at any depth, and a key stands for a tree every part of
//!    which, at every depth, is known.
//! 3. The tree of a key never changes, and no key is withdrawn.
//! 4. The parts of a tree are listed in increasing order of position.
//! 5. Keys are issued in sequence: the first tree that is not equal to an
//!    earlier one has the key of index 0, the next the key of index 1, and
//!    so on.
//!
//! # How it is held
//!
//! Every tree is kept once, as its head and the keys of its parts, and a map
//! from that description gives its key. By statement 1 for the parts, two
//! descriptions are the same exactly when the trees are equal, so `intern`
//! finds an equal tree by one lookup. Statement 1 is checked by a test that
//! interns random trees and compares keys with the trees written out in
//! full.
//!
//! # Panics
//!
//! `intern` is given two parts with the same position, or a key this
//! structure did not issue.

use acvus_utils::{LocalFactory, LocalIdOps, LocalVec};
use rustc_hash::FxHashMap;
use std::hash::Hash;

/// A tree as its head and the keys of its parts, in increasing order of
/// position.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Described<G, H, P> {
    head: H,
    parts: Box<[(P, G)]>,
}

pub struct Ground<G, H, P>
where
    G: LocalIdOps,
{
    trees: LocalVec<G, Described<G, H, P>>,
    keys: FxHashMap<Described<G, H, P>, G>,
}

impl<G, H, P> Default for Ground<G, H, P>
where
    G: LocalIdOps,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<G, H, P> Ground<G, H, P>
where
    G: LocalIdOps,
{
    pub fn new() -> Self {
        Self {
            trees: LocalFactory::new().build_vec(|| unreachable!("no key was issued")),
            keys: FxHashMap::default(),
        }
    }

    /// How many trees, no two of them equal, have a key.
    pub fn len(&self) -> usize {
        self.trees.len()
    }

    pub fn is_empty(&self) -> bool {
        self.trees.len() == 0
    }

    /// The key of the tree with `head` whose part at each listed position is
    /// the tree of the listed key.
    ///
    /// # Panics
    /// Two pairs of `parts` have the same position, or a key of `parts` was
    /// not issued by this structure.
    pub fn intern(&mut self, head: H, mut parts: Vec<(P, G)>) -> G
    where
        H: Clone + Eq + Hash,
        P: Clone + Ord + Hash,
    {
        parts.sort_by(|(left, _), (right, _)| left.cmp(right));
        assert!(
            parts.windows(2).all(|pair| pair[0].0 < pair[1].0),
            "a tree has at most one part at a position"
        );
        for (_, part) in &parts {
            assert!(
                part.to_raw() < self.trees.len(),
                "a part is a key this structure issued"
            );
        }
        let described = Described {
            head,
            parts: parts.into_boxed_slice(),
        };
        if let Some(&key) = self.keys.get(&described) {
            return key;
        }
        let key = self.trees.push(described.clone());
        self.keys.insert(described, key);
        key
    }

    pub fn head(&self, key: G) -> &H {
        &self.trees[key].head
    }

    /// The keys of the parts, in increasing order of position.
    pub fn parts(&self, key: G) -> &[(P, G)] {
        &self.trees[key].parts
    }
}

#[cfg(test)]
mod tests {
    use super::Ground;
    use crate::sample::Sample;
    use acvus_utils::LocalIdOps;

    acvus_utils::declare_local_id!(Key);

    #[test]
    fn two_keys_are_one_exactly_when_their_trees_written_out_are_the_same() {
        for seed in 0..200 {
            let mut sample = Sample::new(seed);
            let mut ground = Ground::<Key, u8, u8>::new();
            // Every tree interned so far: its key and the tree written out in full.
            let mut interned: Vec<(Key, String)> = Vec::new();
            for _ in 0..60 {
                let head = u8::try_from(sample.below(3)).expect("a number below 3 is a u8");
                let count = if interned.is_empty() {
                    0
                } else {
                    sample.below(3)
                };
                let mut parts: Vec<(u8, usize)> = Vec::new();
                for _ in 0..count {
                    let position = u8::try_from(sample.below(3)).expect("a number below 3 is a u8");
                    if parts.iter().all(|&(taken, _)| taken != position) {
                        parts.push((position, sample.below(interned.len())));
                    }
                }
                let key = ground.intern(
                    head,
                    parts
                        .iter()
                        .map(|&(position, part)| (position, interned[part].0))
                        .collect(),
                );
                parts.sort_unstable();
                let written: Vec<String> = parts
                    .iter()
                    .map(|&(position, part)| format!("{position}:{}", interned[part].1))
                    .collect();
                interned.push((key, format!("{head}({})", written.join(","))));
            }
            for (left_key, left_written) in &interned {
                for (right_key, right_written) in &interned {
                    assert_eq!(
                        left_key == right_key,
                        left_written == right_written,
                        "seed {seed}"
                    );
                }
            }
            let distinct: std::collections::BTreeSet<&String> =
                interned.iter().map(|(_, written)| written).collect();
            assert_eq!(ground.len(), distinct.len(), "seed {seed}");
        }
    }

    #[test]
    fn a_tree_gives_back_its_head_and_the_keys_of_its_parts() {
        let mut ground = Ground::<Key, &str, u8>::new();
        let leaf = ground.intern("leaf", Vec::new());
        let pair = ground.intern("pair", vec![(1, leaf), (0, leaf)]);
        assert_eq!((leaf.to_raw(), pair.to_raw()), (0, 1));
        assert_eq!(*ground.head(pair), "pair");
        assert_eq!(ground.parts(pair), [(0, leaf), (1, leaf)]);
        assert_eq!(ground.intern("pair", vec![(0, leaf), (1, leaf)]), pair);
    }
}

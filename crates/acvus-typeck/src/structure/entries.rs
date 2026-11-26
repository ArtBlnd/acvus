//! A store of entries. The head of an entry never changes, and its parts are
//! attached one position at a time and never change once attached.
//!
//! # Terms
//!
//! - An *entry* is a key of type `T` that this structure issued, together
//!   with the *head*, of type `H`, it was made with, and its *parts*.
//! - The *parts* of an entry are a finite function from *positions*, of type
//!   `P`, to *references*, of type `R`: every position has at most one
//!   reference, and the entry *has a part at* a position exactly when the
//!   function is defined there. An entry is made with no part.
//!
//! This structure gives no meaning to heads, positions or references. It
//! compares positions with one another, and compares nothing else.
//!
//! # Operations
//!
//! - `add` makes a new entry from a head. It has no part.
//! - `attach` gives an entry a part at a position where it has none.
//! - `head`, `part` and `parts` give the head of an entry, its part at one
//!   position, and all its parts.
//!
//! # What holds
//!
//! 1. The head of an entry never changes, and no entry is removed.
//! 2. An entry that has a part at a position has that same part there after
//!    every later operation. The only operation that changes the parts of an
//!    entry is `attach`, and it changes them at one position, where the entry
//!    had no part.
//! 3. `parts` lists the parts of an entry in increasing order of position,
//!    each position once.
//! 4. Entries are issued in sequence: the first has the key of index 0, the
//!    next the key of index 1, and so on.
//!
//! # How it is held
//!
//! The parts of an entry are kept as a list in increasing order of position;
//! `attach` inserts into it, and `part` searches it. There is no operation
//! that gives access to a head or a part for writing. Statements 2 and 3 are
//! checked by a test that applies random operations to this structure and to
//! a map from positions to references per entry, and compares the two after
//! each operation.
//!
//! # Panics
//!
//! `attach` is given a position at which the entry has a part.

use acvus_utils::{LocalFactory, LocalIdOps, LocalVec};

struct Entry<H, P, R> {
    head: H,
    /// In increasing order of position, no position twice.
    parts: Vec<(P, R)>,
}

pub struct Entries<T, H, P, R>
where
    T: LocalIdOps,
{
    entries: LocalVec<T, Entry<H, P, R>>,
}

impl<T, H, P, R> Default for Entries<T, H, P, R>
where
    T: LocalIdOps,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<T, H, P, R> Entries<T, H, P, R>
where
    T: LocalIdOps,
{
    pub fn new() -> Self {
        Self {
            entries: LocalFactory::new().build_vec(|| unreachable!("no entry was issued")),
        }
    }

    /// Makes an entry with `head` and no part.
    pub fn add(&mut self, head: H) -> T {
        self.entries.push(Entry {
            head,
            parts: Vec::new(),
        })
    }

    /// Gives `entry` the part `part` at `position`.
    ///
    /// # Panics
    /// `entry` has a part at `position`.
    pub fn attach(&mut self, entry: T, position: P, part: R)
    where
        P: Ord,
    {
        let parts = &mut self.entries[entry].parts;
        let Err(at) = parts.binary_search_by(|(held, _)| held.cmp(&position)) else {
            panic!("an entry is given a part where it has none");
        };
        parts.insert(at, (position, part));
    }

    pub fn head(&self, entry: T) -> &H {
        &self.entries[entry].head
    }

    /// The part of `entry` at `position`, when it has one.
    pub fn part(&self, entry: T, position: &P) -> Option<&R>
    where
        P: Ord,
    {
        let parts = &self.entries[entry].parts;
        let at = parts
            .binary_search_by(|(held, _)| held.cmp(position))
            .ok()?;
        Some(&parts[at].1)
    }

    /// The parts of `entry`, in increasing order of position.
    pub fn parts(&self, entry: T) -> &[(P, R)] {
        &self.entries[entry].parts
    }
}

#[cfg(test)]
mod tests {
    use super::Entries;
    use crate::sample::Sample;
    use acvus_utils::LocalIdOps;
    use std::collections::BTreeMap;

    acvus_utils::declare_local_id!(Key);

    #[test]
    fn parts_are_those_of_a_map_per_entry_after_every_operation() {
        for seed in 0..200 {
            let mut sample = Sample::new(seed);
            let mut entries = Entries::<Key, usize, usize, usize>::new();
            let mut keys: Vec<Key> = Vec::new();
            // Per entry: the head it was made with and its parts.
            let mut made: Vec<(usize, BTreeMap<usize, usize>)> = Vec::new();
            for step in 0..60 {
                if keys.is_empty() || sample.one_in(4) {
                    let key = entries.add(step);
                    assert_eq!(key.to_raw(), keys.len(), "seed {seed}");
                    keys.push(key);
                    made.push((step, BTreeMap::new()));
                } else {
                    let (entry, position) = (sample.below(keys.len()), sample.below(5));
                    if made[entry].1.contains_key(&position) {
                        continue;
                    }
                    entries.attach(keys[entry], position, step);
                    made[entry].1.insert(position, step);
                }
                for (at, &key) in keys.iter().enumerate() {
                    let (head, parts) = &made[at];
                    assert_eq!(entries.head(key), head, "seed {seed}");
                    let listed: Vec<(usize, usize)> = parts.iter().map(|(&p, &r)| (p, r)).collect();
                    assert_eq!(entries.parts(key), listed, "seed {seed}");
                    for position in 0..5 {
                        assert_eq!(
                            entries.part(key, &position),
                            parts.get(&position),
                            "seed {seed}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "an entry is given a part where it has none")]
    fn a_part_is_not_attached_where_there_is_one() {
        let mut entries = Entries::<Key, (), u8, char>::new();
        let entry = entries.add(());
        entries.attach(entry, 0, 'a');
        entries.attach(entry, 0, 'b');
    }
}

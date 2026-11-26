//! A store of entries, to which entries are only added and in which no entry
//! changes.
//!
//! # Terms
//!
//! - An *entry* is a key of type `T` that this structure issued, together
//!   with the values it was made with: a *head* of type `H`, and its *parts*.
//! - The *parts* of an entry are a finite function from *positions*, of type
//!   `P`, to *references*, of type `R`: every position has at most one
//!   reference, and the entry *has a part at* a position exactly when the
//!   function is defined there.
//!
//! This structure gives no meaning to heads, positions or references. It
//! compares positions with one another, and compares nothing else.
//!
//! # Operations
//!
//! - `add` makes a new entry from a head and a list of pairs of a position
//!   and a reference.
//! - `get` gives the head and the parts of an entry.
//!
//! # What holds
//!
//! 1. The head and the parts of an entry never change, and no entry is
//!    removed. There is no operation that gives access to an entry for
//!    writing.
//! 2. The parts of an entry are listed in increasing order of position, and
//!    no two of them have the same position.
//! 3. Entries are issued in sequence: the first has the key of index 0, the
//!    next the key of index 1, and so on.
//!
//! # Panics
//!
//! `add` is given two pairs with the same position.

use acvus_utils::{LocalFactory, LocalIdOps, LocalVec};

pub struct Entry<H, P, R> {
    head: H,
    parts: Box<[(P, R)]>,
}

impl<H, P, R> Entry<H, P, R> {
    pub fn head(&self) -> &H {
        &self.head
    }

    /// The parts, in increasing order of position.
    pub fn parts(&self) -> &[(P, R)] {
        &self.parts
    }

    /// The reference of the part at `position`, when the entry has one.
    pub fn part(&self, position: &P) -> Option<&R>
    where
        P: Ord,
    {
        let at = self
            .parts
            .binary_search_by(|(held, _)| held.cmp(position))
            .ok()?;
        Some(&self.parts[at].1)
    }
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

    /// Makes an entry with `head` and the parts `parts` lists.
    ///
    /// # Panics
    /// Two pairs of `parts` have the same position.
    pub fn add(&mut self, head: H, mut parts: Vec<(P, R)>) -> T
    where
        P: Ord,
    {
        parts.sort_by(|(left, _), (right, _)| left.cmp(right));
        assert!(
            parts.windows(2).all(|pair| pair[0].0 < pair[1].0),
            "an entry has at most one part at a position"
        );
        self.entries.push(Entry {
            head,
            parts: parts.into_boxed_slice(),
        })
    }

    pub fn get(&self, entry: T) -> &Entry<H, P, R> {
        &self.entries[entry]
    }
}

#[cfg(test)]
mod tests {
    use super::Entries;
    use acvus_utils::LocalIdOps;

    acvus_utils::declare_local_id!(Key);

    #[test]
    fn an_entry_gives_back_what_it_was_made_with_in_order_of_position() {
        let mut entries = Entries::<Key, &str, u8, char>::new();
        let first = entries.add("pair", vec![(1, 'b'), (0, 'a')]);
        let second = entries.add("unit", Vec::new());
        assert_eq!((first.to_raw(), second.to_raw()), (0, 1));
        assert_eq!(*entries.get(first).head(), "pair");
        assert_eq!(entries.get(first).parts(), [(0, 'a'), (1, 'b')]);
        assert_eq!(entries.get(first).part(&1), Some(&'b'));
        assert_eq!(entries.get(first).part(&2), None);
        assert!(entries.get(second).parts().is_empty());
    }

    #[test]
    #[should_panic(expected = "an entry has at most one part at a position")]
    fn two_parts_at_one_position_are_refused() {
        let mut entries = Entries::<Key, (), u8, char>::new();
        entries.add((), vec![(0, 'a'), (0, 'b')]);
    }
}

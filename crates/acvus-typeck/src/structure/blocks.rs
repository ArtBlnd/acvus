//! A partition of a growing set whose blocks only merge, where every block
//! is open, with a payload, until it is closed, once, with a value.
//!
//! # Terms
//!
//! - An *element* is a key of type `K` that this structure issued.
//! - A *block* is a non-empty set of elements. At every moment every element
//!   is in exactly one block.
//! - The *representative* of a block is one element of that block, chosen by
//!   this structure.
//! - At every moment a block is *open* and has a *payload* of type `P`, or
//!   it is *closed* and has a *value* of type `V`.
//!
//! This structure gives no meaning to payloads or values and compares
//! neither. It is a disjoint-set forest every tree of which carries a cell
//! that is assigned once.
//!
//! # Operations
//!
//! - `open` issues a new element in a new open block of its own, and
//!   `closed` one in a new closed block of its own.
//! - `named` gives the representative of the block an element is in.
//! - `get` gives the state of the block an element is in, with its payload
//!   or its value.
//! - `payload_mut` gives the payload of an open block to be changed.
//! - `close` closes an open block with a value and gives back its payload.
//! - `merge` replaces the blocks of two elements, not both closed, by their
//!   union.
//! - `members` lists the elements of the block an element is in.
//!
//! No operation removes an element, splits a block, or opens a closed block.
//!
//! # What holds
//!
//! 1. Two elements are in the same block exactly when `named` gives the
//!    same element for both, and two elements that are in the same block
//!    are in the same block after every later operation.
//! 2. A closed block stays closed and its value never changes. An open
//!    block becomes closed only by `close` on it, or by `merge` with a
//!    closed block, and then has the value of that block.
//! 3. The payload of an open block changes only through `payload_mut` and
//!    by `merge`. It leaves this structure exactly once: given back by the
//!    `close` that closes the block, or by the `merge` that makes the block
//!    one with a closed block; or, where two open blocks are merged, handed
//!    with the other's to the function that makes the payload of their
//!    union.
//! 4. The representative of a block changes only when `merge` merges that
//!    block with another. The representative of the union is the
//!    representative one of the two blocks had, and `merge` reports which
//!    one was kept and which one was not. Where the two blocks are of the
//!    same size, the one of the first element given is kept.
//! 5. `members` yields every element of the block exactly once, and no
//!    other.
//! 6. Elements are issued in sequence: the first has the key of index 0,
//!    the next the key of index 1, and so on.
//!
//! The order in which `members` yields is fixed by the operations applied
//! so far, and is otherwise unspecified.
//!
//! # How it is held
//!
//! Every element has a link, which either names another element of the
//! same block, or marks it as the top of its block and holds the size of
//! the block with its payload or its value. Following links from an element
//! ends at the top of its block, and that top is the representative. The
//! larger of two blocks keeps its top when they merge, so following links
//! from an element of a block of `n` elements takes at most about
//! `log2(n)` steps. Every element also has the element after it in its
//! block; these go round the block, and merging two blocks exchanges what
//! comes after their two tops. Statements 1 to 5 are checked by a test that
//! applies random operations to this structure and to a list of groups of
//! keys, each with its state, and compares the two after each operation.
//!
//! # Panics
//!
//! `close` is applied to a closed block; `merge` is applied to two closed
//! blocks.

use acvus_utils::{LocalFactory, LocalIdOps, LocalVec};

enum Link<K, P, V> {
    /// The element is in the block of this other element.
    Under(K),
    /// The element is the representative of an open block of `size`
    /// elements.
    Open { size: u32, payload: P },
    /// The element is the representative of a closed block of `size`
    /// elements.
    Closed { size: u32, value: V },
    /// What the link held was taken out and the link is about to be written
    /// again.
    Moving,
}

/// The state of a block, with what it has in that state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State<P, V> {
    Open(P),
    Closed(V),
}

/// What `merge` did to two different blocks.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Union<K, P> {
    /// The representative of the union. It was the representative of one of
    /// the two blocks.
    pub kept: K,
    /// The representative of the other block. It is no longer a
    /// representative.
    pub absorbed: K,
    /// The payload of the open block, where the other block was closed.
    pub released: Option<P>,
}

pub struct Blocks<K, P, V>
where
    K: LocalIdOps,
{
    links: LocalVec<K, Link<K, P, V>>,
    /// The element after this one in its block, going round.
    after: LocalVec<K, K>,
}

impl<K, P, V> Default for Blocks<K, P, V>
where
    K: LocalIdOps,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K, P, V> Blocks<K, P, V>
where
    K: LocalIdOps,
{
    pub fn new() -> Self {
        Self {
            links: LocalFactory::new().build_vec(|| unreachable!("no element was issued")),
            after: LocalFactory::new().build_vec(|| unreachable!("no element was issued")),
        }
    }

    /// How many elements were issued.
    pub fn len(&self) -> usize {
        self.links.len()
    }

    pub fn is_empty(&self) -> bool {
        self.links.len() == 0
    }

    fn issue(&mut self, link: Link<K, P, V>) -> K {
        let element = self.links.push(link);
        let round = self.after.push(element);
        assert!(round == element, "an element has one key");
        element
    }

    /// Issues a new element in a new open block of its own, with `payload`.
    pub fn open(&mut self, payload: P) -> K {
        self.issue(Link::Open { size: 1, payload })
    }

    /// Issues a new element in a new block of its own, closed with `value`.
    pub fn closed(&mut self, value: V) -> K {
        self.issue(Link::Closed { size: 1, value })
    }

    /// The representative of the block `element` is in.
    pub fn named(&self, element: K) -> K {
        let mut at = element;
        while let Link::Under(above) = self.links[at] {
            at = above;
        }
        at
    }

    /// The state of the block `element` is in.
    pub fn get(&self, element: K) -> State<&P, &V> {
        match &self.links[self.named(element)] {
            Link::Open { payload, .. } => State::Open(payload),
            Link::Closed { value, .. } => State::Closed(value),
            Link::Under(_) | Link::Moving => {
                unreachable!("a representative is the top of its block")
            }
        }
    }

    /// The payload of the block `element` is in, when that block is open.
    pub fn payload_mut(&mut self, element: K) -> Option<&mut P> {
        let named = self.named(element);
        match &mut self.links[named] {
            Link::Open { payload, .. } => Some(payload),
            Link::Closed { .. } => None,
            Link::Under(_) | Link::Moving => {
                unreachable!("a representative is the top of its block")
            }
        }
    }

    /// Closes the open block `element` is in with `value`, and gives back
    /// the payload it had.
    ///
    /// # Panics
    /// The block is closed.
    pub fn close(&mut self, element: K, value: V) -> P {
        let named = self.named(element);
        match std::mem::replace(&mut self.links[named], Link::Moving) {
            Link::Open { size, payload } => {
                self.links[named] = Link::Closed { size, value };
                payload
            }
            Link::Closed { .. } => panic!("a block is closed at most once"),
            Link::Under(_) | Link::Moving => {
                unreachable!("a representative is the top of its block")
            }
        }
    }

    /// Replaces the blocks of `first` and `second` by their union. `None`
    /// when the two are already in one block, and nothing changes then.
    /// Where both blocks are open, the payload of the union is `combine` of
    /// the payload of the block that is kept and that of the other; where
    /// one is closed, the union is closed with its value and the payload of
    /// the other is given back.
    ///
    /// # Panics
    /// Both blocks are closed.
    pub fn merge<F>(&mut self, first: K, second: K, combine: F) -> Option<Union<K, P>>
    where
        F: FnOnce(P, P) -> P,
    {
        let (first, second) = (self.named(first), self.named(second));
        if first == second {
            return None;
        }
        let of_first = std::mem::replace(&mut self.links[first], Link::Moving);
        let of_second = std::mem::replace(&mut self.links[second], Link::Moving);
        let size = |link: &Link<K, P, V>| match link {
            Link::Open { size, .. } | Link::Closed { size, .. } => *size,
            Link::Under(_) | Link::Moving => {
                unreachable!("a representative is the top of its block")
            }
        };
        let (first_size, second_size) = (size(&of_first), size(&of_second));
        // The larger block keeps its top, so a chain of links grows only when
        // the block above it at least doubles.
        let first_kept = first_size >= second_size;
        let (kept, absorbed) = if first_kept {
            (first, second)
        } else {
            (second, first)
        };
        let (of_kept, of_absorbed) = if first_kept {
            (of_first, of_second)
        } else {
            (of_second, of_first)
        };
        let size = first_size + second_size;
        let (link, released) = match (of_kept, of_absorbed) {
            (Link::Open { payload: kept, .. }, Link::Open { payload: other, .. }) => (
                Link::Open {
                    size,
                    payload: combine(kept, other),
                },
                None,
            ),
            (Link::Closed { value, .. }, Link::Open { payload, .. })
            | (Link::Open { payload, .. }, Link::Closed { value, .. }) => {
                (Link::Closed { size, value }, Some(payload))
            }
            (Link::Closed { .. }, Link::Closed { .. }) => {
                panic!("two closed blocks are not merged")
            }
            _ => unreachable!("a representative is the top of its block"),
        };
        self.links[kept] = link;
        self.links[absorbed] = Link::Under(kept);
        // Exchanging what comes after the two tops makes one round of two.
        let (after_kept, after_absorbed) = (self.after[kept], self.after[absorbed]);
        self.after[kept] = after_absorbed;
        self.after[absorbed] = after_kept;
        Some(Union {
            kept,
            absorbed,
            released,
        })
    }

    /// The elements of the block `element` is in.
    pub fn members(&self, element: K) -> impl Iterator<Item = K> + '_ {
        let mut at = Some(element);
        std::iter::from_fn(move || {
            let now = at?;
            let next = self.after[now];
            at = (next != element).then_some(next);
            Some(now)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Blocks, State};
    use crate::sample::Sample;
    use acvus_utils::LocalIdOps;

    acvus_utils::declare_local_id!(Key);

    /// A block as the test keeps it: its elements, and its payload while it
    /// is open or its value once it is closed.
    struct Group {
        keys: Vec<usize>,
        state: State<Vec<u32>, u32>,
    }

    #[test]
    fn blocks_are_those_of_a_list_of_groups_after_every_operation() {
        for seed in 0..300 {
            let mut sample = Sample::new(seed);
            let mut blocks: Blocks<Key, Vec<u32>, u32> = Blocks::new();
            let mut groups: Vec<Group> = Vec::new();
            let mut count = 0usize;
            let group_of = |groups: &[Group], key: usize| {
                let found = groups.iter().position(|group| group.keys.contains(&key));
                found.expect("every key is in a group")
            };
            for step in 0..80u32 {
                let choice = sample.below(10);
                if count == 0 || choice <= 1 {
                    let key = blocks.open(vec![step]);
                    assert_eq!(key.to_raw(), count, "seed {seed}");
                    groups.push(Group {
                        keys: vec![count],
                        state: State::Open(vec![step]),
                    });
                    count += 1;
                } else if choice == 2 {
                    let key = blocks.closed(step);
                    assert_eq!(key.to_raw(), count, "seed {seed}");
                    groups.push(Group {
                        keys: vec![count],
                        state: State::Closed(step),
                    });
                    count += 1;
                } else if choice == 3 {
                    let key = sample.below(count);
                    let at = group_of(&groups, key);
                    let expected = match &mut groups[at].state {
                        State::Open(payload) => {
                            payload.push(step);
                            true
                        }
                        State::Closed(_) => false,
                    };
                    let payload = blocks.payload_mut(Key::from_raw(key));
                    assert_eq!(payload.is_some(), expected, "seed {seed}");
                    if let Some(payload) = payload {
                        payload.push(step);
                    }
                } else if choice <= 5 {
                    let key = sample.below(count);
                    let at = group_of(&groups, key);
                    let State::Open(expected) = &groups[at].state else {
                        continue;
                    };
                    let expected = expected.clone();
                    assert_eq!(
                        blocks.close(Key::from_raw(key), step),
                        expected,
                        "seed {seed}"
                    );
                    groups[at].state = State::Closed(step);
                } else {
                    let (first, second) = (sample.below(count), sample.below(count));
                    let (into, from) = (group_of(&groups, first), group_of(&groups, second));
                    let both_closed = matches!(
                        (&groups[into].state, &groups[from].state),
                        (State::Closed(_), State::Closed(_))
                    );
                    if into != from && both_closed {
                        continue;
                    }
                    let before = (
                        blocks.named(Key::from_raw(first)),
                        blocks.named(Key::from_raw(second)),
                    );
                    let merged = blocks.merge(
                        Key::from_raw(first),
                        Key::from_raw(second),
                        |mut kept, other| {
                            kept.extend(other);
                            kept
                        },
                    );
                    if into == from {
                        assert!(merged.is_none(), "seed {seed}");
                        continue;
                    }
                    let merged = merged.expect("two blocks were merged");
                    // The representative of the union is one of the two, and
                    // that of the first where the sizes are the same.
                    let (first_size, second_size) =
                        (groups[into].keys.len(), groups[from].keys.len());
                    let first_kept = first_size >= second_size;
                    let expected = if first_kept {
                        (before.0, before.1)
                    } else {
                        (before.1, before.0)
                    };
                    assert_eq!((merged.kept, merged.absorbed), expected, "seed {seed}");
                    let (kept, other) = if first_kept {
                        (into, from)
                    } else {
                        (from, into)
                    };
                    let moved = std::mem::replace(&mut groups[other].state, State::Closed(0));
                    let keys = std::mem::take(&mut groups[other].keys);
                    let state = std::mem::replace(&mut groups[kept].state, State::Closed(0));
                    let (state, released) = match (state, moved) {
                        (State::Open(mut kept), State::Open(other)) => {
                            kept.extend(other);
                            (State::Open(kept), None)
                        }
                        (State::Closed(value), State::Open(payload))
                        | (State::Open(payload), State::Closed(value)) => {
                            (State::Closed(value), Some(payload))
                        }
                        (State::Closed(_), State::Closed(_)) => unreachable!("skipped above"),
                    };
                    assert_eq!(merged.released, released, "seed {seed}");
                    groups[kept].state = state;
                    groups[kept].keys.extend(keys);
                    groups.remove(other);
                }
                for group in &groups {
                    let named = blocks.named(Key::from_raw(group.keys[0]));
                    for &key in &group.keys {
                        let key = Key::from_raw(key);
                        assert_eq!(blocks.named(key), named, "seed {seed}");
                        let state = match blocks.get(key) {
                            State::Open(payload) => State::Open(payload.clone()),
                            State::Closed(value) => State::Closed(*value),
                        };
                        assert_eq!(state, group.state, "seed {seed}");
                        let mut listed: Vec<usize> = blocks.members(key).map(Key::to_raw).collect();
                        listed.sort_unstable();
                        let mut together = group.keys.clone();
                        together.sort_unstable();
                        assert_eq!(listed, together, "seed {seed}");
                    }
                }
                let named: Vec<Key> = groups
                    .iter()
                    .map(|group| blocks.named(Key::from_raw(group.keys[0])))
                    .collect();
                for (at, one) in named.iter().enumerate() {
                    assert!(!named[..at].contains(one), "seed {seed}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "a block is closed at most once")]
    fn a_block_is_not_closed_twice() {
        let mut blocks: Blocks<Key, (), u32> = Blocks::new();
        let key = blocks.open(());
        blocks.close(key, 1);
        blocks.close(key, 2);
    }

    #[test]
    #[should_panic(expected = "two closed blocks are not merged")]
    fn two_closed_blocks_are_not_merged() {
        let mut blocks: Blocks<Key, (), u32> = Blocks::new();
        let (one, other) = (blocks.closed(1), blocks.closed(2));
        blocks.merge(one, other, |(), ()| ());
    }
}

//! Cells that are set once, and those who wait for them.
//!
//! # Terms
//!
//! - A *cell* is a key of type `C` that this structure issued. At every
//!   moment a cell is *empty* or *set*; a set cell has a *value* of type `V`.
//! - A *waiter* is a value of type `W`. A waiter *waits for* a cell from when
//!   it is registered at the cell, while the cell is empty, until the cell is
//!   set.
//! - Two cells can be *joined*. From then on the two are one cell: both keys
//!   name it, and what was registered at either is registered at it.
//!
//! This structure gives no meaning to values or waiters and compares
//! neither.
//!
//! # Operations
//!
//! - `fresh` issues a new empty cell with no waiter.
//! - `named` gives the key under which the state of a cell is kept.
//! - `get` gives the value of a cell when it is set.
//! - `wait` gives the value of a cell when it is set, and otherwise
//!   registers a waiter at it.
//! - `set` sets an empty cell and gives back the waiters that waited for it.
//! - `join` joins two cells of which at most one is set.
//!
//! # What holds
//!
//! 1. A set cell stays set and its value never changes. An empty cell
//!    becomes set only by `set` on it, or by `join` with a set cell, and then
//!    has the value of that cell.
//! 2. Every waiter registered at a cell is given back exactly once: by the
//!    `set` that sets the cell, or by the `join` that joins the cell, still
//!    empty, with a set cell. No waiter is given back by anything else, and
//!    no waiter is registered at a set cell.
//! 3. `wait` on a set cell gives its value and registers nothing; `wait` on
//!    an empty cell gives nothing and registers the waiter.
//! 4. Two keys name one cell exactly when `named` gives the same key for
//!    both, and two keys that name one cell name one cell after every later
//!    operation.
//! 5. Cells are issued in sequence: the first has the key of index 0, the
//!    next the key of index 1, and so on.
//!
//! The order in which waiters are given back is fixed by the operations
//! applied so far, and is otherwise unspecified.
//!
//! # How it is held
//!
//! A key either holds the state of its cell, or names the key it was joined
//! into; following those names from a key ends at the key that holds the
//! state. Statements 1 to 3 are checked by a test that applies random
//! operations to this structure and to a list of groups of keys, each with
//! its value and its waiters, and compares the two after each operation.
//!
//! # Panics
//!
//! `set` is applied to a set cell; `join` is applied to two set cells, or to
//! two keys of one cell.

use acvus_utils::{LocalFactory, LocalIdOps, LocalVec};

enum Slot<C, V, W> {
    Empty {
        waiters: Vec<W>,
    },
    Set(V),
    /// The cell of this key is the cell of that other key.
    JoinedInto(C),
}

pub struct Once<C, V, W>
where
    C: LocalIdOps,
{
    slots: LocalVec<C, Slot<C, V, W>>,
}

impl<C, V, W> Default for Once<C, V, W>
where
    C: LocalIdOps,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<C, V, W> Once<C, V, W>
where
    C: LocalIdOps,
{
    pub fn new() -> Self {
        Self {
            slots: LocalFactory::new().build_vec(|| unreachable!("no cell was issued")),
        }
    }

    /// Issues a new empty cell.
    pub fn fresh(&mut self) -> C {
        self.slots.push(Slot::Empty {
            waiters: Vec::new(),
        })
    }

    /// The key under which the state of the cell `cell` names is kept.
    pub fn named(&self, cell: C) -> C {
        self.holder(cell)
    }

    /// The key that holds the state of the cell `cell` names.
    fn holder(&self, cell: C) -> C {
        let mut at = cell;
        while let Slot::JoinedInto(into) = self.slots[at] {
            at = into;
        }
        at
    }

    /// The value of `cell`, when it is set.
    pub fn get(&self, cell: C) -> Option<&V> {
        match &self.slots[self.holder(cell)] {
            Slot::Set(value) => Some(value),
            Slot::Empty { .. } => None,
            Slot::JoinedInto(_) => unreachable!("a holder holds the state of its cell"),
        }
    }

    /// The value of `cell` when it is set. Otherwise registers `waiter` at
    /// it and gives nothing.
    pub fn wait(&mut self, cell: C, waiter: W) -> Option<&V> {
        let holder = self.holder(cell);
        match &mut self.slots[holder] {
            Slot::Set(value) => Some(value),
            Slot::Empty { waiters } => {
                waiters.push(waiter);
                None
            }
            Slot::JoinedInto(_) => unreachable!("a holder holds the state of its cell"),
        }
    }

    /// Sets `cell` to `value` and gives back the waiters that waited for it.
    ///
    /// # Panics
    /// `cell` is set.
    pub fn set(&mut self, cell: C, value: V) -> Vec<W> {
        let holder = self.holder(cell);
        match std::mem::replace(&mut self.slots[holder], Slot::Set(value)) {
            Slot::Empty { waiters } => waiters,
            Slot::Set(_) => panic!("a cell is set at most once"),
            Slot::JoinedInto(_) => unreachable!("a holder holds the state of its cell"),
        }
    }

    /// Joins the cells of `kept` and `absorbed`. When one of the two is set,
    /// gives back the waiters that waited for the other; when both are
    /// empty, gives back none and the one cell is empty with the waiters of
    /// both.
    ///
    /// # Panics
    /// Both cells are set, or the two keys name one cell.
    pub fn join(&mut self, kept: C, absorbed: C) -> Vec<W> {
        let (kept, absorbed) = (self.holder(kept), self.holder(absorbed));
        assert!(kept != absorbed, "a cell is joined with another cell");
        let moved = std::mem::replace(&mut self.slots[absorbed], Slot::JoinedInto(kept));
        match (&mut self.slots[kept], moved) {
            (Slot::Empty { waiters }, Slot::Empty { waiters: moved }) => {
                waiters.extend(moved);
                Vec::new()
            }
            (Slot::Set(_), Slot::Empty { waiters: released }) => released,
            (slot @ Slot::Empty { .. }, set @ Slot::Set(_)) => {
                let Slot::Empty { waiters: released } = std::mem::replace(slot, set) else {
                    unreachable!("the slot was matched as empty");
                };
                released
            }
            (Slot::Set(_), Slot::Set(_)) => panic!("two set cells are not joined"),
            (Slot::JoinedInto(_), _) | (_, Slot::JoinedInto(_)) => {
                unreachable!("a holder holds the state of its cell")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Once;
    use crate::sample::Sample;

    acvus_utils::declare_local_id!(Cell);

    /// One cell as the list sees it: its value and the waiters at it.
    #[derive(Default)]
    struct Group {
        value: Option<usize>,
        waiters: Vec<usize>,
    }

    fn sorted(mut waiters: Vec<usize>) -> Vec<usize> {
        waiters.sort_unstable();
        waiters
    }

    #[test]
    fn cells_are_those_of_a_list_of_groups_after_every_operation() {
        for seed in 0..300 {
            let mut sample = Sample::new(seed);
            let mut once = Once::<Cell, usize, usize>::new();
            let mut cells: Vec<Cell> = Vec::new();
            // `group_of[key]` is the index in `groups` of the cell the key names.
            let mut group_of: Vec<usize> = Vec::new();
            let mut groups: Vec<Group> = Vec::new();
            for step in 0..80 {
                let choice = sample.below(10);
                if cells.is_empty() || choice == 0 {
                    cells.push(once.fresh());
                    group_of.push(groups.len());
                    groups.push(Group::default());
                } else if choice <= 4 {
                    let key = sample.below(cells.len());
                    let group = &mut groups[group_of[key]];
                    let given = once.wait(cells[key], step).copied();
                    assert_eq!(given, group.value, "seed {seed}");
                    if group.value.is_none() {
                        group.waiters.push(step);
                    }
                } else if choice <= 6 {
                    let key = sample.below(cells.len());
                    let group = &mut groups[group_of[key]];
                    if group.value.is_some() {
                        continue;
                    }
                    let released = once.set(cells[key], step);
                    group.value = Some(step);
                    assert_eq!(
                        sorted(released),
                        sorted(std::mem::take(&mut group.waiters)),
                        "seed {seed}"
                    );
                } else {
                    let (kept, absorbed) = (sample.below(cells.len()), sample.below(cells.len()));
                    let (kept_group, absorbed_group) = (group_of[kept], group_of[absorbed]);
                    let both_set = groups[kept_group].value.is_some()
                        && groups[absorbed_group].value.is_some();
                    if kept_group == absorbed_group || both_set {
                        continue;
                    }
                    let released = once.join(cells[kept], cells[absorbed]);
                    let moved = std::mem::take(&mut groups[absorbed_group]);
                    let into = &mut groups[kept_group];
                    let expected = match (into.value, moved.value) {
                        (None, None) => {
                            into.waiters.extend(moved.waiters);
                            Vec::new()
                        }
                        (Some(_), None) => moved.waiters,
                        (None, Some(value)) => {
                            into.value = Some(value);
                            std::mem::take(&mut into.waiters)
                        }
                        (Some(_), Some(_)) => unreachable!("two set cells are not drawn"),
                    };
                    assert_eq!(sorted(released), sorted(expected), "seed {seed}");
                    for group in &mut group_of {
                        if *group == absorbed_group {
                            *group = kept_group;
                        }
                    }
                }
                for (left, &left_cell) in cells.iter().enumerate() {
                    for (right, &right_cell) in cells.iter().enumerate() {
                        assert_eq!(
                            once.named(left_cell) == once.named(right_cell),
                            group_of[left] == group_of[right],
                            "seed {seed}"
                        );
                    }
                }
                for (key, &cell) in cells.iter().enumerate() {
                    assert_eq!(
                        once.get(cell).copied(),
                        groups[group_of[key]].value,
                        "seed {seed}"
                    );
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "a cell is set at most once")]
    fn a_cell_is_not_set_twice() {
        let mut once = Once::<Cell, u8, ()>::new();
        let cell = once.fresh();
        once.set(cell, 1);
        once.set(cell, 2);
    }

    #[test]
    #[should_panic(expected = "two set cells are not joined")]
    fn two_set_cells_are_not_joined() {
        let mut once = Once::<Cell, u8, ()>::new();
        let (left, right) = (once.fresh(), once.fresh());
        once.set(left, 1);
        once.set(right, 2);
        once.join(left, right);
    }
}

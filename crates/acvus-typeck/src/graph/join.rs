//! Joining: making two open variables one variable.
//!
//! # Terms
//!
//! - A *variable* stands for one type that is not yet known. It is *open*
//!   until it is settled, and has *contents* while it is open.
//! - For every variable there are *records*: the block of variables it is
//!   one with; its state, with its contents; the ends of bonds it holds; the
//!   kinds of what may still be brought to it; and its outcome, once it has
//!   one, with those who wait for it.
//! - Two variables are *one variable* in a record when that record keeps
//!   what it has for both under one key.
//! - The *shared category* of a variable is, once known, either a category
//!   or that there is none.
//!
//! # Operation
//!
//! `join` makes two open variables one variable. It does not decide that
//! they are: the caller does. It asks the domain nothing.
//!
//! # What holds
//!
//! 1. After `join` the two are one variable in every record, and the key
//!    every record keeps them under is the same key. Two variables that are
//!    one variable in one record are one variable in every record.
//! 2. The contents of the one variable are those of the two, in an order
//!    that is not specified. Every end of a bond that either held, everything that
//!    might still be brought to either, everyone who waited for either, and
//!    everything rules that failed would have brought to either, is the one
//!    variable's.
//! 3. Every bond whose two ends have thereby become one variable is placed
//!    again before `join` returns.
//! 4. `join` of two variables that are one variable already changes nothing
//!    and answers nothing.
//!
//! # Panics
//!
//! Either variable is settled. Or the two neither keep their shared
//! categories as one nor have the same known shared category: variables are
//! joined because a bond says they are the same or must be, and such a bond
//! told them to have one category when it was recorded.

use crate::domain::Domain;
use crate::graph::store::{BondId, Store, Var};
use crate::structure::partition::Union;
use crate::structure::states::State;

impl<D> Store<D>
where
    D: Domain,
{
    /// Makes the open variables `left` and `right` one variable, and gives
    /// the key every record now keeps it under. Gives nothing when they
    /// were one variable already.
    ///
    /// # Panics
    /// Either is settled, or their shared categories are neither kept as one
    /// nor known to be the same.
    pub fn join(&mut self, left: Var, right: Var) -> Option<Var> {
        for variable in [left, right] {
            assert!(
                matches!(self.state(variable), State::Open(_)),
                "only open variables are joined"
            );
        }
        let as_one = self.shared.named(left) == self.shared.named(right);
        let same_known = matches!(
            (self.shared.get(left), self.shared.get(right)),
            (Some(of_left), Some(of_right)) if of_left == of_right
        );
        assert!(
            as_one || same_known,
            "variables that are joined were told to have one category"
        );

        let Union { kept, absorbed } = self.blocks.unite(left, right)?;
        // The bonds an end of which the absorbed variable holds are the only
        // ones whose two ends can have become one variable.
        let held: Vec<BondId> = self
            .bonds
            .outgoing(absorbed)
            .chain(self.bonds.incoming(absorbed))
            .collect();
        self.states
            .absorb(kept, absorbed, |mut of_kept, of_absorbed| {
                of_kept.extend(of_absorbed);
                of_kept
            });
        self.bonds.transfer(absorbed, kept);
        self.pending.absorb(kept, absorbed);
        self.failed[kept] = self.failed[kept].with(self.failed[absorbed]);
        let released = self.outcomes.join(kept, absorbed);
        debug_assert!(
            released.is_empty(),
            "neither of two open variables has an outcome"
        );
        for bond in held {
            self.place(bond);
        }
        self.touched.push(kept);
        Some(kept)
    }
}

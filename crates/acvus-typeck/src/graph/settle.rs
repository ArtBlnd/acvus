//! Settling a variable: making an open variable a whole, or refusing it.
//!
//! # Terms
//!
//! - A *variable* stands for one type that is not yet known. It is *open*
//!   until it is *settled*, and it is settled at most once: it *becomes a
//!   whole*, or it is *refused*.
//! - A *whole* is one type as far as it is known without its parts.
//! - The *shared category* of a variable is, once known, either a category
//!   or that there is none. The domain gives a category for every whole.
//! - A *bond* is recorded between two variables, its ends, and *waits for*
//!   each end that is open.
//!
//! # Operations
//!
//! - `become_whole` makes an open variable a whole it is given.
//! - `refuse` refuses an open variable.
//!
//! Neither decides anything: which variable, and what it becomes, is the
//! caller's. `refuse` asks the domain nothing.
//!
//! # What holds
//!
//! 1. After either operation the variable is settled, in its state and in
//!    the record of outcomes alike, with one and the same outcome; and for
//!    `become_whole` that outcome is an entry, with no part yet, whose whole
//!    is the one given.
//! 2. Both give back the contents the variable had while it was open.
//! 3. Every bond that waited for the variable is placed again, and every
//!    bond that thereby has two wholes for ends is handed down, before the
//!    operation returns. Every other waiter that waited for the variable is
//!    put, once, among those woken.
//! 4. Neither operation changes a shared category.
//!
//! # Panics
//!
//! The variable is settled already; or `become_whole` is given a whole whose
//! category is not the shared category of the variable, when that is known
//! to be a category.

use crate::domain::Domain;
use crate::graph::store::{Outcome, Shared, Store, Var, Waiter};

impl<D> Store<D>
where
    D: Domain,
{
    /// Makes the open variable `variable` the whole `whole`, and gives back
    /// its contents.
    ///
    /// # Panics
    /// `variable` is settled, or its shared category is known to be a
    /// category other than that of `whole`.
    pub fn become_whole(&mut self, domain: &D, variable: Var, whole: D::Whole) -> Vec<D::Content> {
        if let Some(Shared::Has(shared)) = self.shared.get(variable) {
            assert!(
                *shared == domain.category(&whole),
                "a variable becomes a whole of its shared category"
            );
        }
        let variable = self.blocks.representative(variable);
        assert!(
            self.outcome(variable).is_none(),
            "a variable is settled at most once"
        );
        let entry = self.parts.record(whole);
        let contents = self.settle(variable, Outcome::Whole(entry));
        self.hand_down_all(domain);
        contents
    }

    /// Refuses the open variable `variable`, and gives back its contents.
    ///
    /// # Panics
    /// `variable` is settled.
    pub fn refuse(&mut self, variable: Var) -> Vec<D::Content> {
        let variable = self.blocks.representative(variable);
        let contents = self.settle(variable, Outcome::Refused);
        debug_assert!(
            self.to_hand_down.is_empty(),
            "a bond an end of which was refused is not handed down"
        );
        contents
    }

    /// Settles `variable` and places again the bonds that waited for it. It
    /// hands nothing down.
    fn settle(&mut self, variable: Var, outcome: Outcome) -> Vec<D::Content> {
        let contents = self.states.settle(variable, outcome);
        for waiter in self.outcomes.set(variable, outcome) {
            match waiter {
                Waiter::Bond(bond) => self.place(bond),
                Waiter::Rule(_) => self.woken.push(waiter),
            }
        }
        contents
    }
}

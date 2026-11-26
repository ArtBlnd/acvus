//! Settling a vertex: making an open vertex a value, or refusing it.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *open*
//!   until it is *settled*, and it is settled at most once: it *takes a
//!   value*, or it is *refused*.
//! - A *value* is what a vertex takes, apart from its parts.
//! - The *shared constructor* of a vertex is, once known, either a constructor
//!   or that there is none. The domain gives a constructor for every value.
//! - A *bond* is recorded between two vertices, its ends, and *waits for*
//!   each end that is open.
//!
//! # Operations
//!
//! - `give_value` makes an open vertex a value it is given.
//! - `refuse` refuses an open vertex.
//!
//! Neither decides anything: which vertex, and what it becomes, is the
//! caller's. `refuse` asks the domain nothing.
//!
//! # What holds
//!
//! 1. After either operation the vertex is settled, in its state and in
//!    the record of outcomes alike, with one and the same outcome; and for
//!    `give_value` that outcome is an entry, with no part yet, whose value
//!    is the one given.
//! 2. Both give back the contents the vertex had while it was open.
//! 3. Every bond that waited for the vertex is placed again, and every
//!    bond that thereby has two values for ends is handed down, before the
//!    operation returns. Every other waiter that waited for the vertex is
//!    put, once, among those woken.
//! 4. Neither operation changes a shared constructor.
//!
//! # Panics
//!
//! The vertex is settled already; or `give_value` is given a value whose
//! constructor is not the shared constructor of the vertex, when that is known
//! to be a constructor.

use crate::domain::Domain;
use crate::graph::store::{Outcome, Shared, Store, Vertex, Waiter};

impl<D> Store<D>
where
    D: Domain,
{
    /// Makes the open vertex `vertex` the value `value`, and gives back
    /// its contents.
    ///
    /// # Panics
    /// `vertex` is settled, or its shared constructor is known to be a
    /// constructor other than that of `value`.
    pub fn give_value(&mut self, domain: &D, vertex: Vertex, value: D::Value) -> Vec<D::Content> {
        if let Some(Shared::Has(shared)) = self.shared.get(vertex) {
            assert!(
                *shared == domain.constructor(&value),
                "a vertex takes a value of its shared constructor"
            );
        }
        let vertex = self.blocks.representative(vertex);
        assert!(
            self.outcome(vertex).is_none(),
            "a vertex is settled at most once"
        );
        let entry = self.parts.record(value);
        let contents = self.settle(vertex, Outcome::Value(entry));
        self.hand_down_all(domain);
        contents
    }

    /// Refuses the open vertex `vertex`, and gives back its contents.
    ///
    /// # Panics
    /// `vertex` is settled.
    pub fn refuse(&mut self, vertex: Vertex) -> Vec<D::Content> {
        let vertex = self.blocks.representative(vertex);
        let contents = self.settle(vertex, Outcome::Refused);
        debug_assert!(
            self.to_hand_down.is_empty(),
            "a bond an end of which was refused is not handed down"
        );
        contents
    }

    /// Settles `vertex` and places again the bonds that waited for it. It
    /// hands nothing down.
    fn settle(&mut self, vertex: Vertex, outcome: Outcome) -> Vec<D::Content> {
        let contents = self.states.settle(vertex, outcome);
        for waiter in self.outcomes.set(vertex, outcome) {
            match waiter {
                Waiter::Bond(bond) => self.place(bond),
                Waiter::Rule(_) => self.woken.push(waiter),
            }
        }
        contents
    }
}

//! The decision of a vertex: recording that an undecided vertex takes a
//! value, or that it is refused.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided* until it is
//!   *decided*, and it is decided at most once: its *decision* is that it
//!   *takes a value*, or that it is *refused*.
//! - A *value* is what a vertex takes, apart from its parts.
//! - The *shared constructor* of a vertex is, once known, either a constructor
//!   or that there is none. The domain gives a constructor for every value.
//! - A *relation* is recorded between two vertices, its ends, and *waits for*
//!   each end that is undecided.
//!
//! # Operations
//!
//! - `record_value` records that an undecided vertex takes a value it is
//!   given.
//! - `record_refused` records that an undecided vertex is refused.
//!
//! Neither decides anything: which vertex, and what its decision is, is the
//! caller's. `record_refused` asks the domain nothing.
//!
//! # What holds
//!
//! 1. After either operation the vertex is decided, in its state and in
//!    the record of decisions alike, with one and the same decision; and for
//!    `record_value` that decision is an entry, with no part yet, whose value
//!    is the one given.
//! 2. Both give back the contents the vertex had while it was undecided.
//! 3. Every relation that waited for the vertex is placed again, and every
//!    relation that thereby has two values for ends is handed down, before the
//!    operation returns. Every other waiter that waited for the vertex is
//!    put, once, among those woken.
//! 4. Neither operation changes a shared constructor.
//!
//! # Panics
//!
//! The vertex is decided already; or `record_value` is given a value whose
//! constructor is not the shared constructor of the vertex, when that is known
//! to be a constructor.

use crate::domain::Domain;
use crate::graph::store::{Decision, Shared, Store, Vertex, Waiter};

impl<D> Store<D>
where
    D: Domain,
{
    /// Makes the undecided vertex `vertex` the value `value`, and gives back
    /// its contents.
    ///
    /// # Panics
    /// `vertex` is decided, or its shared constructor is known to be a
    /// constructor other than that of `value`.
    pub fn record_value(&mut self, domain: &D, vertex: Vertex, value: D::Value) -> Vec<D::Content> {
        if let Some(Shared::Has(shared)) = self.shared.get(vertex) {
            assert!(
                *shared == domain.constructor(&value),
                "a vertex takes a value of its shared constructor"
            );
        }
        let vertex = self.blocks.representative(vertex);
        assert!(
            self.decision(vertex).is_none(),
            "a vertex is decided at most once"
        );
        let entry = self.parts.record(value);
        let contents = self.record_decision(vertex, Decision::Value(entry));
        self.hand_down_all(domain);
        contents
    }

    /// Refuses the undecided vertex `vertex`, and gives back its contents.
    ///
    /// # Panics
    /// `vertex` is decided.
    pub fn record_refused(&mut self, vertex: Vertex) -> Vec<D::Content> {
        let vertex = self.blocks.representative(vertex);
        let contents = self.record_decision(vertex, Decision::Refused);
        debug_assert!(
            self.to_hand_down.is_empty(),
            "a relation an end of which was refused is not handed down"
        );
        contents
    }

    /// Decides `vertex` and places again the relations that waited for it. It
    /// hands nothing down.
    fn record_decision(&mut self, vertex: Vertex, decision: Decision) -> Vec<D::Content> {
        let contents = self.states.settle(vertex, decision);
        for waiter in self.decisions.set(vertex, decision) {
            match waiter {
                Waiter::Relation(relation) => self.place_relation(relation),
                Waiter::Rule(_) => self.woken.push(waiter),
            }
        }
        contents
    }
}

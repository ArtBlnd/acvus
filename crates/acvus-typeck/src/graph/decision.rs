//! The decision of a vertex: recording that an undecided vertex takes a
//! value.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided* until it is
//!   *decided*, and it is decided at most once: it *takes a value*, and
//!   that value is its *decision*.
//! - A *value* is what a vertex takes, apart from its parts.
//! - A *relation* is recorded between two vertices, its ends, and *waits
//!   for* each end that is undecided.
//!
//! # Operation
//!
//! `record_value` records that an undecided vertex takes a value it is
//! given. It does not decide anything: which vertex, and which value, is
//! the caller's. It does not look at the value: whatever it is, it is the
//! decision of the vertex.
//!
//! # What holds
//!
//! 1. After `record_value` the vertex is decided: its decision is an entry,
//!    with no part yet, whose value is the one given. That is recorded in
//!    one place, the one that held its contents and those who waited for
//!    it while it was undecided.
//! 2. It gives back the contents the vertex had while it was undecided.
//! 3. Every relation that waited for the vertex is placed again, and every
//!    relation that thereby has two values for ends is handed down, before
//!    the operation returns. Every other waiter that waited for the vertex
//!    is put, once, among those woken.
//! 4. It changes no shared constructor, and asks for none: the value a
//!    vertex takes is not compared with the shared constructor it was told
//!    to have.
//!
//! # Panics
//!
//! The vertex is decided already.

use crate::domain::Domain;
use crate::graph::store::{Store, Undecided, Vertex, Waiter};

impl<D> Store<D>
where
    D: Domain,
{
    /// Records that the undecided vertex `vertex` takes `value`, and gives
    /// back its contents.
    ///
    /// # Panics
    /// `vertex` is decided.
    pub fn record_value(&mut self, domain: &D, vertex: Vertex, value: D::Value) -> Vec<D::Content> {
        assert!(
            self.decision(vertex).is_none(),
            "a vertex is decided at most once"
        );
        let entry = self.parts.record(value);
        let Undecided { contents, waiting } = self.vertices.close(vertex, entry);
        for waiter in waiting {
            match waiter {
                Waiter::Relation(relation) => self.place_relation(relation),
                Waiter::Rule(_) => self.woken.push(waiter),
            }
        }
        self.hand_down_all(domain);
        contents
    }
}

//! Merging: making two undecided vertices one vertex.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided*
//!   until it is decided, and has *contents* while it is undecided.
//! - For every vertex there are *records*: the block of vertices it is
//!   one with; its state, with its contents; the ends of relations it holds; the
//!   kinds of what may still be brought to it; and its decision, once it has
//!   one, with those who wait for it.
//! - Two vertices are *one vertex* in a record when that record keeps
//!   what it has for both under one key.
//! - The *shared constructor* of a vertex is, once known, either a constructor
//!   or that there is none.
//!
//! # Operation
//!
//! `merge_vertices` makes two undecided vertices one vertex. It does not decide that
//! they are: the caller does. It asks the domain nothing.
//!
//! # What holds
//!
//! 1. After `merge_vertices` the two are one vertex in every record, and the key
//!    every record keeps them under is the same key. Two vertices that are
//!    one vertex in one record are one vertex in every record.
//! 2. The contents of the one vertex are those of the two, in an order
//!    that is not specified. Every end of a relation that either held, everything that
//!    might still be brought to either, and everyone who waited for either,
//!    is the one vertex's.
//! 3. Every relation whose two ends have thereby become one vertex is placed
//!    again before `merge_vertices` returns.
//! 4. `merge_vertices` of two vertices that are one vertex already changes nothing
//!    and answers nothing.
//!
//! # Panics
//!
//! Either vertex is decided.
//!
//! # What is not kept
//!
//! `merge_vertices` leaves shared constructors as they are. Where the two
//! had two different known ones, which of them the one vertex is then said
//! to have is not said here.

use crate::domain::Domain;
use crate::graph::store::{RelationId, Store, Vertex};
use crate::structure::partition::Union;
use crate::structure::states::State;

impl<D> Store<D>
where
    D: Domain,
{
    /// Makes the undecided vertices `left` and `right` one vertex, and gives
    /// the key every record now keeps it under. Gives nothing when they
    /// were one vertex already.
    ///
    /// # Panics
    /// Either is decided, or their shared constructors are neither kept as one
    /// nor known to be the same.
    pub fn merge_vertices(&mut self, left: Vertex, right: Vertex) -> Option<Vertex> {
        for vertex in [left, right] {
            assert!(
                matches!(self.state(vertex), State::Open(_)),
                "only undecided vertices are merged"
            );
        }
        let Union { kept, absorbed } = self.blocks.unite(left, right)?;
        // The relations an end of which the absorbed vertex holds are the only
        // ones whose two ends can have become one vertex.
        let held: Vec<RelationId> = self
            .relations
            .outgoing(absorbed)
            .chain(self.relations.incoming(absorbed))
            .collect();
        self.states
            .absorb(kept, absorbed, |mut of_kept, of_absorbed| {
                of_kept.extend(of_absorbed);
                of_kept
            });
        self.relations.transfer(absorbed, kept);
        self.pending.absorb(kept, absorbed);
        let released = self.decisions.join(kept, absorbed);
        debug_assert!(
            released.is_empty(),
            "neither of two undecided vertices has a decision"
        );
        for relation in held {
            self.place_relation(relation);
        }
        self.touched.push(kept);
        Some(kept)
    }
}

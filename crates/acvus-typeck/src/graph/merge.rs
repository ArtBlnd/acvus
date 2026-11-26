//! Merging: making two undecided vertices one vertex.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided* until it is
//!   decided, and has *contents* while it is undecided.
//! - The undecided vertices are kept in *blocks*: the vertices of a block
//!   are *one vertex*, and one of them stands for the block.
//! - A *relation* is recorded between two vertices, and a vertex *holds* an
//!   end of it. For every vertex there is a kind set of what may still be
//!   brought to it.
//!
//! # Operation
//!
//! `merge_vertices` makes two undecided vertices one vertex. It does not
//! decide that they are: the caller does. It asks the domain nothing, and
//! it cannot fail.
//!
//! # What holds
//!
//! 1. After `merge_vertices` the two are in one block. Which of them stands
//!    for it is said in one place, the blocks; the relations and the kinds
//!    that may still be brought are told of it, and keep what they have for
//!    the two under that one vertex.
//! 2. The contents of the one vertex are those of the two, in an order
//!    that is not specified. Every end of a relation that either held,
//!    everything that might still be brought to either, and everyone who
//!    waited for either, is the one vertex's.
//! 3. Every relation whose two ends have thereby become one vertex is placed
//!    again before `merge_vertices` returns.
//! 4. `merge_vertices` of two vertices that are one vertex already changes
//!    nothing and answers nothing.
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
use crate::structure::blocks::Union;

impl<D> Store<D>
where
    D: Domain,
{
    /// Makes the undecided vertices `left` and `right` one vertex, and gives
    /// the key every record now keeps it under. Gives nothing when they
    /// were one vertex already.
    ///
    /// # Panics
    /// Either is decided.
    pub fn merge_vertices(&mut self, left: Vertex, right: Vertex) -> Option<Vertex> {
        for vertex in [left, right] {
            assert!(
                self.decision(vertex).is_none(),
                "only undecided vertices are merged"
            );
        }
        let merged = self.vertices.merge(left, right, |mut kept, other| {
            kept.contents.extend(other.contents);
            kept.waiting.extend(other.waiting);
            kept
        });
        let Union { kept, absorbed, .. } = merged?;
        // The relations an end of which the absorbed vertex holds are the only
        // ones whose two ends can have become one vertex.
        let held: Vec<RelationId> = self
            .relations
            .outgoing(absorbed)
            .chain(self.relations.incoming(absorbed))
            .collect();
        self.relations.transfer(absorbed, kept);
        self.pending.absorb(kept, absorbed);
        for relation in held {
            self.place_relation(relation);
        }
        self.stirred.push(kept);
        Some(kept)
    }
}

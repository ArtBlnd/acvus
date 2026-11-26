//! The records kept for every vertex, and the making of a vertex.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is a key of
//!   the type `Vertex`.
//! - An *entry* is a value as it was recorded, under a key of the type
//!   `EntryId`.
//! - The *decision* of a vertex is the entry of the value it has taken. A
//!   vertex that has a decision is *decided*; a vertex that has none is
//!   *undecided*, and has *contents*: what the domain gave for the vertices
//!   that have become one with it.
//! - A *relation* between two vertices is *labelled*, going from one to the
//!   other and carrying a label, or says that the two are the same. A
//!   relation is recorded under a key of the type `RelationId`. Its *life*
//!   says how far it has come: it is *recorded*; or a hold was placed for
//!   it; or it was handed down; or it is *trivial*, its two ends having
//!   become one vertex of which it asks nothing.
//! - The *shared constructor* of a vertex is, once it is known, a constructor,
//!   or that there is none.
//! - This module keeps four *records* of the vertices. The first holds
//!   them in blocks of those that are one vertex, each block with its
//!   contents and those who wait for its decision while it is undecided,
//!   and with its decision once it has one. The second holds them in blocks
//!   of those whose shared constructors are kept as one, each with those who
//!   wait for it while it is unknown, and with it once it is known. The
//!   third holds the relations each vertex is an end of, and the fourth the
//!   kinds of what may still be brought to each.
//!
//! # Operations
//!
//! - `new` makes the records, with no vertex in them.
//! - `add_vertex` makes an undecided vertex with one content.
//! - `add_decided_vertex` makes a vertex that is decided from the start, with a
//!   decision and a shared constructor it is given.
//! - `take_woken` gives, and forgets, those who waited for a decision or a
//!   shared constructor that has become known since it was last called.
//! - `take_sames` gives, and forgets, the relations of being the same recorded
//!   between two undecided vertices since it was last called.
//! - `take_stirred` gives, and forgets, the vertices that were *stirred*
//!   since it was last called: those of which something changed that can
//!   make what an undecided vertex reads have all arrived.
//! - The remaining operations read one record of a vertex.
//!
//! # What holds
//!
//! 1. Every record has every vertex under the same key. Which vertex
//!    stands for those that are one vertex is said by the first record
//!    alone; the third and the fourth are told of it and follow.
//! 2. A vertex made by `add_vertex` is undecided with the one content it
//!    was made with, is alone in its block, is an end of no relation, has
//!    nothing that may still be brought to it, has no shared constructor
//!    known, and has no decision.
//! 3. A vertex made by `add_decided_vertex` is decided with the decision it
//!    was made with, and its shared constructor is known and is the one it
//!    was made with. It is alone in its block, is an end of no relation,
//!    and has nothing that may still be brought to it.
//! 4. That a vertex is decided, and what its decision is, is recorded in
//!    one place.
//! 5. A vertex is stirred when it is made; when a kind stops being pending
//!    at it; when the vertex at the other end of a relation it is an end of
//!    takes a value; and when it is made one with another vertex. In no
//!    other case does what an undecided vertex reads, at the level it is at
//!    or a lower one, come to have all arrived where it had not.
//!
//! # Panics
//!
//! `new` panics when the natures the domain declares for its kinds fail
//! what is checked of them. Making a vertex panics when a record issues,
//! for it, a key other than the one the other records issue.

use crate::declared;
use crate::domain::{Domain, Relation};
use crate::graph::firing::Firing;
use crate::graph::part::Parts;
use crate::graph::rule::Rules;
use crate::structure::blocks::{Blocks, State};
use crate::structure::pending::{Kinds, Pending};
use crate::structure::relations::Relations;
use acvus_utils::{LocalFactory, LocalVec};

acvus_utils::declare_local_id!(pub Vertex);
acvus_utils::declare_local_id!(pub EntryId);
acvus_utils::declare_local_id!(pub RelationId);
acvus_utils::declare_local_id!(pub HoldId);
acvus_utils::declare_local_id!(pub RuleId);

/// The shared constructor of a vertex, once it is known.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Shared<C> {
    /// It is this constructor.
    Has(C),
    /// There is none.
    Absent,
}

/// What an undecided vertex has: the contents the domain gave for the
/// vertices that have become one with it, and those who wait for its
/// decision.
pub struct Undecided<C> {
    pub(super) contents: Vec<C>,
    pub(super) waiting: Vec<Waiter>,
}

/// How far a relation has come.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Life {
    Recorded,
    /// A hold was placed for it on the one end of it that has taken a value.
    Holding(HoldId),
    HandedDown,
    /// Its two ends have become one vertex, of which it asks nothing.
    Trivial,
}

/// One who waits for a vertex to have a decision or a shared constructor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Waiter {
    Relation(RelationId),
    Rule(RuleId),
}

pub struct Store<D>
where
    D: Domain,
{
    /// The vertices, in blocks of those that are one vertex. A block is
    /// open while its vertex is undecided, and is closed with the entry of
    /// the value the vertex takes.
    pub(super) vertices: Blocks<Vertex, Undecided<D::Content>, EntryId>,
    pub(super) relations: Relations<Vertex, RelationId, Relation<D::Label>>,
    pub(super) lives: LocalVec<RelationId, Life>,
    pub(super) pending: Pending<Vertex, HoldId>,
    /// The vertices again, in blocks of those whose shared constructors are
    /// kept as one. A block is open, with those who wait for its shared
    /// constructor, while that is unknown, and is closed with it.
    pub(super) classes: Blocks<Vertex, Vec<Waiter>, Shared<D::Constructor>>,
    pub(super) parts: Parts<D>,
    pub(super) rules: Rules<D>,
    /// The firing that is under way, if one is.
    pub(super) firing: Option<Firing>,
    /// Those who waited for something that has since become known, in the
    /// order they were given back, until they are taken.
    pub(super) woken: Vec<Waiter>,
    /// The relations of being the same that were recorded between two undecided
    /// vertices, until they are taken.
    pub(super) sames: Vec<RelationId>,
    /// The vertices that were stirred since they were last taken. A vertex
    /// may be there more than once, and under a key it is no longer kept
    /// under.
    pub(super) stirred: Vec<Vertex>,
    /// The relations whose two ends have taken values and that are yet to be
    /// handed down, each with the hold that was placed for it.
    pub(super) to_hand_down: Vec<(RelationId, Option<HoldId>)>,
}

impl<D> Default for Store<D>
where
    D: Domain,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<D> Store<D>
where
    D: Domain,
{
    /// # Panics
    /// The natures `D` declares for its kinds fail what is checked of them.
    pub fn new() -> Self {
        declared::check::<D>();
        Self {
            vertices: Blocks::new(),
            relations: Relations::new(),
            lives: LocalFactory::new().build_vec(|| unreachable!("no relation was recorded")),
            pending: Pending::new(),
            classes: Blocks::new(),
            parts: Parts::new(),
            rules: Rules::new(),
            firing: None,
            woken: Vec::new(),
            sames: Vec::new(),
            stirred: Vec::new(),
            to_hand_down: Vec::new(),
        }
    }

    /// Issues, in the records of relations and of what is pending, the key
    /// that was issued for a new vertex and for its class.
    fn issue(&mut self, vertex: Vertex, class: Vertex) {
        let issued = [class, self.relations.fresh(), self.pending.fresh()];
        assert!(
            issued.iter().all(|&key| key == vertex),
            "every record has a vertex under the same key"
        );
    }

    /// Makes an undecided vertex with the one content `content`.
    pub fn add_vertex(&mut self, content: D::Content) -> Vertex {
        let vertex = self.vertices.open(Undecided {
            contents: vec![content],
            waiting: Vec::new(),
        });
        let class = self.classes.open(Vec::new());
        self.issue(vertex, class);
        self.stirred.push(vertex);
        vertex
    }

    /// Makes a vertex that has taken the value recorded as `entry` and whose
    /// shared constructor is known to be `shared`.
    pub(super) fn add_decided_vertex(
        &mut self,
        entry: EntryId,
        shared: Shared<D::Constructor>,
    ) -> Vertex {
        let vertex = self.vertices.closed(entry);
        let class = self.classes.closed(shared);
        self.issue(vertex, class);
        vertex
    }

    /// The contents of `vertex`, while it is undecided.
    pub fn contents(&self, vertex: Vertex) -> Option<&[D::Content]> {
        match self.vertices.get(vertex) {
            State::Open(undecided) => Some(undecided.contents.as_slice()),
            State::Closed(_) => None,
        }
    }

    /// The decision of `vertex`, once it has one: the entry of the value it
    /// has taken.
    pub fn decision(&self, vertex: Vertex) -> Option<EntryId> {
        match self.vertices.get(vertex) {
            State::Open(_) => None,
            State::Closed(&entry) => Some(entry),
        }
    }

    /// The decision of `vertex` when it has one. Otherwise registers
    /// `waiter` to wait for it and gives nothing.
    pub(super) fn wait_for_decision(&mut self, vertex: Vertex, waiter: Waiter) -> Option<EntryId> {
        match self.vertices.payload_mut(vertex) {
            Some(undecided) => {
                undecided.waiting.push(waiter);
                None
            }
            None => self.decision(vertex),
        }
    }

    /// The shared constructor of `vertex`, once it is known.
    pub fn shared_constructor(&self, vertex: Vertex) -> Option<&Shared<D::Constructor>> {
        match self.classes.get(vertex) {
            State::Open(_) => None,
            State::Closed(shared) => Some(shared),
        }
    }

    /// The kinds of what may still be brought to `vertex`.
    pub fn pending(&self, vertex: Vertex) -> Kinds {
        self.pending.of(vertex)
    }

    /// Takes those who waited for something that has become known since
    /// they were last taken.
    pub fn take_woken(&mut self) -> Vec<Waiter> {
        std::mem::take(&mut self.woken)
    }

    /// The key every record keeps `vertex` under. It is the vertex that
    /// stands for its block.
    pub fn named(&self, vertex: Vertex) -> Vertex {
        self.vertices.named(vertex)
    }

    /// Takes the relations of being the same that were recorded between two
    /// undecided vertices since they were last taken.
    pub fn take_sames(&mut self) -> Vec<RelationId> {
        std::mem::take(&mut self.sames)
    }

    /// Takes the vertices that were stirred since they were last taken.
    pub fn take_stirred(&mut self) -> Vec<Vertex> {
        std::mem::take(&mut self.stirred)
    }

    /// How many vertices were made. Their keys have the indices below it.
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    /// How many relations were recorded. Their keys have the indices below it.
    pub fn relation_count(&self) -> usize {
        self.lives.len()
    }

    /// The relations an end of which `vertex` holds, each with which end: every
    /// relation recorded at it or at a vertex that has become one with it.
    pub fn relations_of(
        &self,
        vertex: Vertex,
    ) -> impl Iterator<Item = (RelationId, crate::domain::End)> + '_ {
        let vertex = self.named(vertex);
        let outgoing = self.relations.outgoing(vertex);
        let incoming = self.relations.incoming(vertex);
        outgoing
            .map(|relation| (relation, crate::domain::End::Source))
            .chain(incoming.map(|relation| (relation, crate::domain::End::Target)))
    }

    /// The two vertices `relation` was recorded between: for a labelled relation, its
    /// source and then its target.
    pub fn ends(&self, relation: RelationId) -> (Vertex, Vertex) {
        let kept = self.relations.get(relation);
        (kept.source, kept.target)
    }

    /// What `relation` is: labelled, or the two being the same.
    pub fn relation(&self, relation: RelationId) -> Relation<D::Label> {
        self.relations.get(relation).payload
    }

    /// How far `relation` has come.
    pub fn life(&self, relation: RelationId) -> Life {
        self.lives[relation]
    }
}

#[cfg(test)]
mod tests {
    use super::Store;
    use crate::graph::toy::Toy;
    use crate::structure::pending::Kinds;
    use acvus_utils::LocalIdOps;

    #[test]
    fn an_undecided_vertex_has_its_content_and_nothing_else() {
        let mut store = Store::<Toy>::new();
        let vertex = store.add_vertex(7);
        assert_eq!(vertex.to_raw(), 0);
        assert_eq!(store.contents(vertex), Some(&[7][..]));
        assert_eq!(store.decision(vertex), None);
        assert_eq!(store.shared_constructor(vertex), None);
        assert_eq!(store.pending(vertex), Kinds::NONE);
        assert_eq!(store.named(vertex), vertex);
    }
}

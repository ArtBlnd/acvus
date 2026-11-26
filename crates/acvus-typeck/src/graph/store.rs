//! The records kept for every vertex, and the making of a vertex.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is a key of
//!   the type `Vertex`.
//! - An *entry* is a value as it was recorded, under a key of the type
//!   `EntryId`.
//! - The *decision* of a vertex is either the entry of the value it has taken, or that
//!   it was refused. A vertex that has a decision is *decided*; a vertex
//!   that has none is *undecided*, and has *contents*: what the domain gave
//!   for the vertices that have become one with it.
//! - A *relation* between two vertices is *labelled*, going from one to the
//!   other and carrying a label, or says that the two are the same. A
//!   relation is recorded under a
//!   key of the type `RelationId`, with the *origin* it was recorded with. Its
//!   *life* says how far it has come: it is *recorded*; or a hold was placed
//!   for it; or it was handed down; or it was dropped.
//! - The *shared constructor* of a vertex is, once it is known, a constructor,
//!   or that there is none, or that there is none because what could have
//!   given it one failed.
//! - A *refusal* is the *cause* for which something is not accepted, with
//!   the origins of what was recorded that led to it. A cause is what the
//!   domain answered, or one of three things found without asking it: two
//!   constructors where there must be one; a vertex that would be a part of
//!   itself; vertices and rules none of which can go on before another of
//!   them does.
//! - For every vertex this module keeps seven *records*: the block of
//!   vertices it is one with; its state; the relations it is an end of; the
//!   kinds of what may still be brought to it; its shared constructor, once
//!   known; its decision, once it has one, together with those who wait for
//!   it; and the kinds of what rules that failed would have brought to it.
//!
//! # Operations
//!
//! - `new` makes the records, with no vertex in them.
//! - `add_vertex` makes an undecided vertex with one content.
//! - `add_decided_vertex` makes a vertex that is decided from the start, with a
//!   decision and a shared constructor it is given.
//! - `take_woken` gives, and forgets, those who waited for a decision or a
//!   shared constructor that has become known since it was last called.
//! - `take_refusals` gives, and forgets, the refusals met while recording
//!   since it was last called; `meet_refusal` adds one to them.
//! - `take_sames` gives, and forgets, the relations of being the same recorded
//!   between two undecided vertices since it was last called.
//! - `take_touched` gives, and forgets, vertices about which something
//!   changed since it was last called. It is a hint: it may leave out a
//!   vertex about which something changed.
//! - The remaining operations read one record of a vertex.
//!
//! # What holds
//!
//! 1. Every record has every vertex under the same key.
//! 2. A vertex made by `add_vertex` is undecided with the one content it was made with,
//!    is alone in its block, is an end of no relation, has nothing that may
//!    still be brought to it, has no shared constructor known, and has no
//!    decision.
//! 3. A vertex made by `add_decided_vertex` is decided with the decision it was made
//!    with, and its shared constructor is known and is the one it was made
//!    with. It is alone in its block, is an end of no relation, and has nothing
//!    that may still be brought to it.
//!
//! # Panics
//!
//! `new` panics when the natures the domain declares for its kinds fail
//! what is checked of them. Making a vertex panics when a record issues,
//! for it, a key other than the one the other records issue.

use crate::declared;
use crate::domain::{Domain, Relation, Values};
use crate::graph::firing::Firing;
use crate::graph::part::Parts;
use crate::graph::rule::Rules;
use crate::graph::share::Sharers;
use crate::structure::once::Once;
use crate::structure::partition::Partition;
use crate::structure::pending::{Kinds, Pending};
use crate::structure::relations::Relations;
use crate::structure::states::{State, States};
use acvus_utils::{LocalFactory, LocalVec};

acvus_utils::declare_local_id!(pub Vertex);
acvus_utils::declare_local_id!(pub EntryId);
acvus_utils::declare_local_id!(pub RelationId);
acvus_utils::declare_local_id!(pub HoldId);
acvus_utils::declare_local_id!(pub RuleId);

/// What a decided vertex is decided as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Decision {
    Value(EntryId),
    Refused,
}

/// The shared constructor of a vertex, once it is known.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Shared<C> {
    /// It is this constructor.
    Has(C),
    /// There is none, and nothing could have given it one.
    Absent,
    /// There is none, and something that could have given it one failed.
    Failed,
}

/// What a relation was recorded with. It never changes.
pub struct Recorded<D>
where
    D: Domain,
{
    pub relation: Relation<D::Label>,
    pub origin: D::Origin,
}

/// How far a relation has come.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Life {
    Recorded,
    /// A hold was placed for it on the one end of it that is a value.
    Holding(HoldId),
    HandedDown,
    Dropped,
}

/// Why something is not accepted.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Cause<R, C> {
    /// The domain refused it, with this.
    Domain(R),
    /// The two ends of a relation that shares a constructor have these two
    /// constructors.
    Clash(C, C),
    /// A vertex would be a part of itself.
    Endless,
    /// None of some vertices and rules can go on before another of them
    /// does.
    Deadlock,
}

/// A cause, in the types of the domain `D`.
pub type CauseOf<D> = Cause<<D as Values>::Refusal, <D as Values>::Constructor>;

/// A refusal: its cause, with the origins of what was recorded that led to
/// it.
pub struct Refused<D>
where
    D: Domain,
{
    pub origins: Vec<D::Origin>,
    pub cause: CauseOf<D>,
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
    pub(super) blocks: Partition<Vertex>,
    pub(super) states: States<Vertex, Vec<D::Content>, Decision>,
    pub(super) relations: Relations<Vertex, RelationId, Recorded<D>>,
    pub(super) lives: LocalVec<RelationId, Life>,
    pub(super) pending: Pending<Vertex, HoldId>,
    pub(super) shared: Once<Vertex, Shared<D::Constructor>, Waiter>,
    pub(super) sharers: Sharers,
    pub(super) decisions: Once<Vertex, Decision, Waiter>,
    pub(super) parts: Parts<D>,
    pub(super) rules: Rules<D>,
    /// For every vertex, the kinds of what rules that failed would have
    /// brought to it.
    pub(super) failed: LocalVec<Vertex, Kinds>,
    /// The firing that is under way, if one is.
    pub(super) firing: Option<Firing>,
    /// The refusals met while recording, in the order they were met, until
    /// they are taken.
    pub(super) refusals: Vec<Refused<D>>,
    /// Those who waited for something that has since become known, in the
    /// order they were given back, until they are taken.
    pub(super) woken: Vec<Waiter>,
    /// The relations of being the same that were recorded between two undecided
    /// vertices, until they are taken.
    pub(super) sames: Vec<RelationId>,
    /// Vertices about which something changed since they were last taken.
    /// A hint: a vertex about which something changed may be missing.
    pub(super) touched: Vec<Vertex>,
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
            blocks: Partition::new(),
            states: States::new(),
            relations: Relations::new(),
            lives: LocalFactory::new().build_vec(|| unreachable!("no relation was recorded")),
            pending: Pending::new(),
            shared: Once::new(),
            sharers: Sharers::new(),
            decisions: Once::new(),
            parts: Parts::new(),
            rules: Rules::new(),
            failed: LocalFactory::new().build_vec(|| unreachable!("no vertex was made")),
            firing: None,
            refusals: Vec::new(),
            woken: Vec::new(),
            sames: Vec::new(),
            touched: Vec::new(),
            to_hand_down: Vec::new(),
        }
    }

    /// Issues, in every record but the state, the key the state issued for a
    /// new vertex.
    fn issue(&mut self, vertex: Vertex) {
        let issued = [
            self.blocks.fresh(),
            self.relations.fresh(),
            self.pending.fresh(),
            self.shared.fresh(),
            self.sharers.fresh(),
            self.decisions.fresh(),
            self.failed.push(Kinds::NONE),
        ];
        assert!(
            issued.iter().all(|&key| key == vertex),
            "every record has a vertex under the same key"
        );
    }

    /// Makes an undecided vertex with the one content `content`.
    pub fn add_vertex(&mut self, content: D::Content) -> Vertex {
        let vertex = self.states.open(vec![content]);
        self.issue(vertex);
        vertex
    }

    /// Makes a vertex that is decided with `decision` and whose shared
    /// constructor is known to be `shared`.
    pub(super) fn add_decided_vertex(
        &mut self,
        decision: Decision,
        shared: Shared<D::Constructor>,
    ) -> Vertex {
        let vertex = self.states.settled(decision);
        self.issue(vertex);
        // A vertex just made has no waiter, so setting gives back none.
        self.shared.set(vertex, shared);
        self.decisions.set(vertex, decision);
        vertex
    }

    /// The state of `vertex`: its contents while it is undecided, its decision
    /// once it is decided.
    pub fn state(&self, vertex: Vertex) -> State<&[D::Content], Decision> {
        match self.states.get(vertex) {
            State::Open(contents) => State::Open(contents.as_slice()),
            State::Settled(&decision) => State::Settled(decision),
        }
    }

    /// The decision of `vertex`, once it has one.
    pub fn decision(&self, vertex: Vertex) -> Option<Decision> {
        self.decisions.get(vertex).copied()
    }

    /// The shared constructor of `vertex`, once it is known.
    pub fn shared_constructor(&self, vertex: Vertex) -> Option<&Shared<D::Constructor>> {
        self.shared.get(vertex)
    }

    /// The kinds of what may still be brought to `vertex`.
    pub fn pending(&self, vertex: Vertex) -> Kinds {
        self.pending.of(vertex)
    }

    /// The vertex that stands, in every record, for the block `vertex`
    /// is in.
    pub fn block(&mut self, vertex: Vertex) -> Vertex {
        self.blocks.representative(vertex)
    }

    /// Takes those who waited for something that has become known since
    /// they were last taken.
    pub fn take_woken(&mut self) -> Vec<Waiter> {
        std::mem::take(&mut self.woken)
    }

    /// Takes the refusals met since they were last taken.
    pub fn take_refusals(&mut self) -> Vec<Refused<D>> {
        std::mem::take(&mut self.refusals)
    }

    /// Adds a refusal to those to be taken.
    pub fn meet_refusal(&mut self, origins: Vec<D::Origin>, cause: CauseOf<D>) {
        self.refusals.push(Refused { origins, cause });
    }

    /// The key every record keeps `vertex` under. It is the vertex that
    /// stands for its block.
    pub fn named(&self, vertex: Vertex) -> Vertex {
        self.states.named(vertex)
    }

    /// Takes the relations of being the same that were recorded between two
    /// undecided vertices since they were last taken.
    pub fn take_sames(&mut self) -> Vec<RelationId> {
        std::mem::take(&mut self.sames)
    }

    /// Takes the vertices about which something changed since they were
    /// last taken. Some may be missing.
    pub fn take_touched(&mut self) -> Vec<Vertex> {
        std::mem::take(&mut self.touched)
    }

    /// How many vertices were made. Their keys have the indices below it.
    pub fn vertex_count(&self) -> usize {
        self.blocks.len()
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

    /// What `relation` was recorded with.
    pub fn relation(&self, relation: RelationId) -> &Recorded<D> {
        &self.relations.get(relation).payload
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
    use crate::structure::states::State;
    use acvus_utils::LocalIdOps;

    #[test]
    fn an_undecided_vertex_has_its_content_and_nothing_else() {
        let mut store = Store::<Toy>::new();
        let vertex = store.add_vertex(7);
        assert_eq!(vertex.to_raw(), 0);
        assert_eq!(store.state(vertex), State::Open(&[7][..]));
        assert_eq!(store.decision(vertex), None);
        assert_eq!(store.shared_constructor(vertex), None);
        assert_eq!(store.pending(vertex), Kinds::NONE);
        assert_eq!(store.block(vertex), vertex);
    }
}

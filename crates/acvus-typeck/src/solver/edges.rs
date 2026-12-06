//! Storage for one-way phase-connecting edges: `gather` and `settle`.
//!
//! Each `gather` edge fires at most once, when the last of its source
//! variables receives its quotient (rule S6): it counts those that have not,
//! so that a variable being decided costs each edge it is a source of one
//! step, and no edge looks at all its sources again. Taking its `Mapping` on
//! firing guarantees single evaluation and lets the solver pass
//! `&mut Solver` as `Draw<M>` without borrow conflicts.
//!
//! A `settle` edge is asked each time a variable it waits on is decided,
//! until it is ready: its `Demand` is taken once it is.

use crate::graph::ClassId;
use crate::model::{Polarity, TypeModel};

/// Index of a `gather` edge in [`Edges`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct GatherId(usize);

/// Index of a `settle` edge in [`Edges`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct SettleId(usize);

/// A `settle(demand, of, onto)` edge.
pub(super) struct SettleEdge<M>
where
    M: TypeModel,
{
    demand: Option<M::Demand>,
    of: ClassId,
    onto: ClassId,
    /// What the variable it is settled at is to `onto`.
    polarity: Polarity,
    /// The classes at whose deciding it is asked again: `of` at first, then
    /// what of `of` and its parts was not decided when it was pending.
    waits_on: Vec<ClassId>,
}

impl<M> SettleEdge<M>
where
    M: TypeModel,
{
    pub(super) fn of(&self) -> ClassId {
        self.of
    }

    /// What the variable it is settled at is to what it is onto.
    pub(super) fn polarity(&self) -> Polarity {
        self.polarity
    }

    pub(super) fn onto(&self) -> ClassId {
        self.onto
    }

    pub(super) fn waits_on(&self) -> &[ClassId] {
        &self.waits_on
    }

    pub(super) fn wait_on(&mut self, class: ClassId) {
        self.waits_on.push(class);
    }

    pub(super) fn set_waits_on(&mut self, classes: Vec<ClassId>) {
        self.waits_on = classes;
    }

    pub(super) fn take_waits_on(&mut self) -> Vec<ClassId> {
        std::mem::take(&mut self.waits_on)
    }

    pub(super) fn is_pending(&self) -> bool {
        self.demand.is_some()
    }

    pub(super) fn take_demand(&mut self) -> Option<M::Demand> {
        self.demand.take()
    }

    pub(super) fn put_demand(&mut self, demand: M::Demand) {
        self.demand = Some(demand);
    }
}

/// A `gather(mapping, from, onto)` edge.
pub(super) struct GatherEdge<M>
where
    M: TypeModel,
{
    mapping: Option<M::Mapping>,
    from: Vec<ClassId>,
    onto: Vec<ClassId>,
    /// How many of `from`, each as often as it is given, are not decided.
    waiting: usize,
}

impl<M> GatherEdge<M>
where
    M: TypeModel,
{
    pub(super) fn from(&self) -> &[ClassId] {
        &self.from
    }

    pub(super) fn onto(&self) -> &[ClassId] {
        &self.onto
    }

    pub(super) fn waiting(&self) -> usize {
        self.waiting
    }

    /// One of `from` is decided: whether none is left that is not.
    #[must_use]
    pub(super) fn one_decided(&mut self) -> bool {
        debug_assert!(self.waiting > 0);
        self.waiting -= 1;
        self.waiting == 0
    }

    pub(super) fn is_pending(&self) -> bool {
        self.mapping.is_some()
    }

    pub(super) fn take_mapping(&mut self) -> Option<M::Mapping> {
        self.mapping.take()
    }
}

/// Arena of `gather` and `settle` edges.
pub(super) struct Edges<M>
where
    M: TypeModel,
{
    gathers: Vec<GatherEdge<M>>,
    settles: Vec<SettleEdge<M>>,
}

impl<M> Default for Edges<M>
where
    M: TypeModel,
{
    fn default() -> Self {
        Self {
            gathers: Vec::new(),
            settles: Vec::new(),
        }
    }
}

impl<M> Edges<M>
where
    M: TypeModel,
{
    /// `waiting` is how many of `from` are not decided as it is drawn.
    pub(super) fn add_gather(
        &mut self,
        mapping: M::Mapping,
        from: Vec<ClassId>,
        onto: Vec<ClassId>,
        waiting: usize,
    ) -> GatherId {
        let id = GatherId(self.gathers.len());
        self.gathers.push(GatherEdge {
            mapping: Some(mapping),
            from,
            onto,
            waiting,
        });
        id
    }

    pub(super) fn add_settle(
        &mut self,
        demand: M::Demand,
        of: ClassId,
        onto: ClassId,
        polarity: Polarity,
    ) -> SettleId {
        let id = SettleId(self.settles.len());
        self.settles.push(SettleEdge {
            demand: Some(demand),
            of,
            onto,
            polarity,
            waits_on: Vec::new(),
        });
        id
    }

    pub(super) fn settle_mut(&mut self, id: SettleId) -> &mut SettleEdge<M> {
        &mut self.settles[id.0]
    }

    pub(super) fn settles(&self) -> impl Iterator<Item = (SettleId, &SettleEdge<M>)> {
        self.settles
            .iter()
            .enumerate()
            .map(|(index, edge)| (SettleId(index), edge))
    }

    pub(super) fn gather_mut(&mut self, id: GatherId) -> &mut GatherEdge<M> {
        &mut self.gathers[id.0]
    }

    pub(super) fn gathers(&self) -> impl Iterator<Item = (GatherId, &GatherEdge<M>)> {
        self.gathers
            .iter()
            .enumerate()
            .map(|(index, edge)| (GatherId(index), edge))
    }
}

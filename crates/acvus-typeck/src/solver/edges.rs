//! Storage for one-way phase-connecting edges: `apply` and `settle`.
//!
//! Each `apply` edge fires at most once, when its source variable receives
//! its quotient (rule S6). Taking its `Mapping` on firing guarantees single
//! evaluation and lets the solver pass `&mut Solver` as `Draw<M>` without
//! borrow conflicts.
//!
//! A `settle` edge is asked each time a variable it waits on is decided,
//! until it is ready: its `Demand` is taken once it is.

use crate::graph::ClassId;
use crate::model::TypeModel;

/// Index of an `apply` edge in [`Edges`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ApplyId(usize);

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

/// An `apply(mapping, lower, upper)` edge.
pub(super) struct ApplyEdge<M>
where
    M: TypeModel,
{
    mapping: Option<M::Mapping>,
    lower: ClassId,
    upper: ClassId,
}

impl<M> ApplyEdge<M>
where
    M: TypeModel,
{
    pub(super) fn lower(&self) -> ClassId {
        self.lower
    }

    pub(super) fn upper(&self) -> ClassId {
        self.upper
    }

    pub(super) fn is_pending(&self) -> bool {
        self.mapping.is_some()
    }

    pub(super) fn take_mapping(&mut self) -> Option<M::Mapping> {
        self.mapping.take()
    }
}

/// Arena of `apply` and `settle` edges.
pub(super) struct Edges<M>
where
    M: TypeModel,
{
    applies: Vec<ApplyEdge<M>>,
    settles: Vec<SettleEdge<M>>,
}

impl<M> Default for Edges<M>
where
    M: TypeModel,
{
    fn default() -> Self {
        Self {
            applies: Vec::new(),
            settles: Vec::new(),
        }
    }
}

impl<M> Edges<M>
where
    M: TypeModel,
{
    pub(super) fn add_apply(
        &mut self,
        mapping: M::Mapping,
        lower: ClassId,
        upper: ClassId,
    ) -> ApplyId {
        let id = ApplyId(self.applies.len());
        self.applies.push(ApplyEdge {
            mapping: Some(mapping),
            lower,
            upper,
        });
        id
    }

    pub(super) fn add_settle(&mut self, demand: M::Demand, of: ClassId, onto: ClassId) -> SettleId {
        let id = SettleId(self.settles.len());
        self.settles.push(SettleEdge {
            demand: Some(demand),
            of,
            onto,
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

    pub(super) fn apply_mut(&mut self, id: ApplyId) -> &mut ApplyEdge<M> {
        &mut self.applies[id.0]
    }

    pub(super) fn applies(&self) -> impl Iterator<Item = (ApplyId, &ApplyEdge<M>)> {
        self.applies
            .iter()
            .enumerate()
            .map(|(index, edge)| (ApplyId(index), edge))
    }
}

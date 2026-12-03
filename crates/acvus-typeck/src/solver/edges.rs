//! Storage for one-way phase-connecting edges: `apply` and `expect`.
//!
//! Each `apply` or `expect` edge fires at most once, when its source variable
//! receives its quotient (rule S6). Taking its `Mapping` or `Demand` on firing
//! guarantees single evaluation and lets the solver pass `&mut Solver` as
//! `Draw<M>` without borrow conflicts.

use crate::graph::ClassId;
use crate::model::TypeModel;

/// Index of an `apply` edge in [`Edges`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ApplyId(usize);

/// Index of an `expect` edge in [`Edges`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct ExpectId(usize);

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

/// An `expect(demand, lower, upper)` edge.
pub(super) struct ExpectEdge<M>
where
    M: TypeModel,
{
    demand: Option<M::Demand>,
    lower: ClassId,
    upper: ClassId,
}

impl<M> ExpectEdge<M>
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
        self.demand.is_some()
    }

    pub(super) fn take_demand(&mut self) -> Option<M::Demand> {
        self.demand.take()
    }
}

/// Arena of `apply` and `expect` edges.
pub(super) struct Edges<M>
where
    M: TypeModel,
{
    applies: Vec<ApplyEdge<M>>,
    expects: Vec<ExpectEdge<M>>,
}

impl<M> Default for Edges<M>
where
    M: TypeModel,
{
    fn default() -> Self {
        Self {
            applies: Vec::new(),
            expects: Vec::new(),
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

    pub(super) fn add_expect(
        &mut self,
        demand: M::Demand,
        lower: ClassId,
        upper: ClassId,
    ) -> ExpectId {
        let id = ExpectId(self.expects.len());
        self.expects.push(ExpectEdge {
            demand: Some(demand),
            lower,
            upper,
        });
        id
    }

    pub(super) fn apply_mut(&mut self, id: ApplyId) -> &mut ApplyEdge<M> {
        &mut self.applies[id.0]
    }

    pub(super) fn expect_mut(&mut self, id: ExpectId) -> &mut ExpectEdge<M> {
        &mut self.expects[id.0]
    }

    pub(super) fn applies(&self) -> impl Iterator<Item = (ApplyId, &ApplyEdge<M>)> {
        self.applies
            .iter()
            .enumerate()
            .map(|(index, edge)| (ApplyId(index), edge))
    }

    pub(super) fn expects(&self) -> impl Iterator<Item = (ExpectId, &ExpectEdge<M>)> {
        self.expects
            .iter()
            .enumerate()
            .map(|(index, edge)| (ExpectId(index), edge))
    }
}

//! Scheduling buffers for [`super::Solver`].
//!
//! Each buffer uses lazy deduplication where authoritative flags live on
//! [`super::class::ClassState`] and [`super::edges::Edges`].

use std::collections::VecDeque;
use std::mem;

use super::edges::{ApplyId, ExpectId};
use crate::graph::ClassId;

/// Pure worklist buffers for [`super::Solver`].
#[derive(Default)]
pub(super) struct Worklist {
    /// `bound(lower, upper)` pairs where `upper` was already decided and
    /// `TypeModel::within` has not yet been evaluated onto `lower`'s `above`.
    pending_within: Vec<(ClassId, ClassId)>,
    /// `apply` edges whose source is decided and that await evaluation (S6).
    ready_applies: VecDeque<ApplyId>,
    /// `expect` edges whose source is decided and that await evaluation (S6).
    ready_expects: VecDeque<ExpectId>,
    /// Classes whose lower bounds changed since the last S1 SCC check.
    cycle_roots: Vec<ClassId>,
    /// Components every class of which waits for nothing from outside it.
    ready_components: VecDeque<ClassId>,
}

impl Worklist {
    pub(super) fn push_within(&mut self, lower: ClassId, upper: ClassId) {
        self.pending_within.push((lower, upper));
    }

    pub(super) fn take_within(&mut self) -> Vec<(ClassId, ClassId)> {
        mem::take(&mut self.pending_within)
    }

    pub(super) fn push_apply(&mut self, id: ApplyId) {
        self.ready_applies.push_back(id);
    }

    pub(super) fn pop_apply(&mut self) -> Option<ApplyId> {
        self.ready_applies.pop_front()
    }

    pub(super) fn push_expect(&mut self, id: ExpectId) {
        self.ready_expects.push_back(id);
    }

    pub(super) fn pop_expect(&mut self) -> Option<ExpectId> {
        self.ready_expects.pop_front()
    }

    pub(super) fn push_cycle_root(&mut self, class: ClassId) {
        self.cycle_roots.push(class);
    }

    pub(super) fn take_cycle_roots(&mut self) -> Vec<ClassId> {
        mem::take(&mut self.cycle_roots)
    }

    pub(super) fn push_component(&mut self, component: ClassId) {
        self.ready_components.push_back(component);
    }

    pub(super) fn pop_component(&mut self) -> Option<ClassId> {
        self.ready_components.pop_front()
    }

    pub(super) fn has_pending_within(&self) -> bool {
        !self.pending_within.is_empty()
    }

    pub(super) fn has_ready_applies(&self) -> bool {
        !self.ready_applies.is_empty()
    }

    pub(super) fn has_ready_expects(&self) -> bool {
        !self.ready_expects.is_empty()
    }

    pub(super) fn has_cycle_roots(&self) -> bool {
        !self.cycle_roots.is_empty()
    }
}

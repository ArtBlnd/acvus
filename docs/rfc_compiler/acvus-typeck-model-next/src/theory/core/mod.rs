//! Dimension 2 (`S1`–`S9`): Pure constraint graph, dual quotients, 3-stage head
//! decision, incremental occurs check, structural propagation, and strongly
//! connected component resolution.
//!
//! This module depends exclusively on [`crate::store`] and [`crate::primitive`]
//! (Dimension 1 + `R1`), remaining strictly independent of boundary conversions,
//! candidate resolution, closures, schemes, and declarations.

pub mod decide;
pub mod graph;
pub mod propagate;
pub mod scc;
pub mod tree;
mod unify;

use std::collections::BTreeSet;

use crate::primitive::OriginId;
use crate::primitive::ty::Head;

pub use self::graph::{
    CompleteState, ConstraintGraph, ConstructorState, CoreRuleEntry, CoreRuleId, CoreRuleKind,
    DecisionStage, ExtRuleId, GuardSpec, LowerClassData, LowerClassId, TaskId, TaskKind,
    TraceEvent, VertexData, VertexDecision, VertexId, eff,
};

/// Outcome of handling a parameter upper-bound head pair `(head_l, head_u)` at
/// a call boundary (`B1`, `P1-2`) before `S8` child propagation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParamUpperAction {
    /// Pair was completely handled (coerced via polymorphic builtin signature,
    /// instantiated via `P1-2`, or refused); stop `S8` child propagation.
    Handled,
    /// Heads are assignable directly; proceed with `S8` child propagation.
    PropagateChildren,
}

/// Hooks supplied by Dimensions 3 and 4 to the Dimension 2 fixpoint engine.
pub trait CoreDelegate {
    /// Evaluates head assignability / builtin coercion / scheme instantiation on
    /// a parameter upper-bound edge `(lower, upper)` (`B1`, `P1-2`).
    fn on_param_upper_heads(
        &mut self,
        graph: &mut ConstraintGraph,
        cid: CoreRuleId,
        lower_info: (VertexId, &Head, DecisionStage),
        upper_info: (VertexId, &Head),
        origin: OriginId,
    ) -> ParamUpperAction;

    /// Executes an external rule (`B2`, `B5`–`B8`, `P1`, `P3`, `P10`) once its
    /// read dependencies are settled. Returns `true` when the rule is completed,
    /// or `false` if it wired additional dependencies and requeued `task`.
    fn execute_ext_rule(
        &mut self,
        graph: &mut ConstraintGraph,
        rule: ExtRuleId,
        task: TaskId,
    ) -> bool;

    /// Attempts `S9-2` finite alternative elimination on `rule` inside a cyclic
    /// strongly connected component `scc_set`, using only properties settled
    /// outside `scc_set`.
    fn try_partial_eval_ext_rule(
        &mut self,
        graph: &mut ConstraintGraph,
        rule: ExtRuleId,
        task: TaskId,
        scc_set: &BTreeSet<TaskId>,
    ) -> bool;

    /// Returns whether `rule` has already completed.
    fn is_ext_rule_done(&self, rule: ExtRuleId) -> bool;

    /// Marks `rule` completed/absorbed when its strongly connected component fails (`S4`).
    fn mark_ext_rule_done(&mut self, rule: ExtRuleId);

    /// Returns whether `rule`'s primary input vertex has already failed (`S4`).
    fn ext_rule_has_failed_input(&self, graph: &ConstraintGraph, rule: ExtRuleId) -> bool;

    /// Returns the syntactic provenance site of `rule` for `S9-3` deadlock attribution (`R1`).
    fn ext_rule_origin(&self, rule: ExtRuleId) -> OriginId;

    /// Returns the call-expression result vertex of `rule` if `rule` is a call rule (`S4`, `§8`).
    fn ext_rule_result_vertex(&self, _rule: ExtRuleId) -> Option<VertexId> {
        None
    }

    /// Propagates boundary context when `S8` creates a child parameter upper bound.
    fn on_child_param_upper(&mut self, _parent_cid: CoreRuleId, _child_cid: CoreRuleId) {}

    /// Synchronizes higher-dimension quotient observers (such as `P4` capture
    /// guards) after lower-bound classes unite.
    fn on_quotients_updated(&mut self, graph: &mut ConstraintGraph);
}

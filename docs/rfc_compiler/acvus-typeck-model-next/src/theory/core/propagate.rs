//! Structural propagation across child positions (`S8`, `S2-2`) and recursive
//! one-way `as _` separation (`B4`, `S3`).

use std::collections::BTreeSet;

use crate::primitive::OriginId;
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::ty::{Head, PartKey, Variance};
use crate::theory::core::{CoreDelegate, ParamUpperAction};
use crate::theory::core::graph::{ConstraintGraph, CoreRuleId, VertexDecision, VertexId};

impl ConstraintGraph {
    pub(crate) fn run_structural_prop<D>(
        &mut self,
        cid: CoreRuleId,
        lower_raw: VertexId,
        upper_raw: VertexId,
        is_param_upper: bool,
        origin: OriginId,
        delegate: &mut D,
    ) where
        D: CoreDelegate,
    {
        let lower = self.find_vertex(lower_raw);
        let upper = self.find_vertex(upper_raw);
        if lower == upper {
            return;
        }
        let (
            VertexDecision::Decided {
                head: head_l,
                stage: stage_l,
            },
            VertexDecision::Decided { head: head_u, .. },
        ) = (
            self.vertices.get(lower).decision.clone(),
            self.vertices.get(upper).decision.clone(),
        )
        else {
            return;
        };

        if is_param_upper {
            let action = delegate.on_param_upper_heads(
                self,
                cid,
                (lower, &head_l, stage_l),
                (upper, &head_u),
                origin,
            );
            if action == ParamUpperAction::Handled {
                return;
            }
        } else {
            if !head_l.le(&head_u) {
                let mut causes = BTreeSet::from([
                    origin,
                    self.vertices.get(lower).primary_origin,
                    self.vertices.get(upper).primary_origin,
                ]);
                for origins in self.vertices.get(upper).written_heads.values() {
                    causes.extend(origins.iter().copied());
                }
                self.emit_refusal(Refusal {
                    kind: RefusalKind::HeadConflict,
                    site: self.vertices.get(upper).primary_origin,
                    causes,
                    detail: format!(
                        "general lower-bound head `{head_l}` is not `<=` `{head_u}` (S2-2, S6)"
                    ),
                });
                return;
            }
            if head_l == Head::Never {
                return;
            }
        }

        // Every child vertex is a `TypeVertex` (`§1.2`), so covariant child
        // connection uses pure monomorphic `mono_target_connect`.
        let parts_l: BTreeSet<PartKey> = head_l.parts().into_iter().collect();
        for key in head_u.parts() {
            if !parts_l.contains(&key) {
                continue;
            }
            let child_l = self.ensure_child(lower_raw, key.clone(), origin);
            let child_u = self.ensure_child(upper_raw, key.clone(), origin);
            match head_u.variance(&key) {
                Variance::Covariant => {
                    if let Some(child_cid) = self.mono_target_connect(child_l, child_u, origin)
                        && is_param_upper
                    {
                        delegate.on_child_param_upper(cid, child_cid);
                    }
                }
                Variance::Invariant => {
                    self.unite_vertices(child_l, child_u, origin);
                }
            }
        }
    }

    pub(crate) fn run_as_underscore_prop(
        &mut self,
        operand_raw: VertexId,
        target_raw: VertexId,
        origin: OriginId,
    ) {
        let operand = self.find_vertex(operand_raw);
        let target = self.find_vertex(target_raw);
        let VertexDecision::Decided { ref head, .. } = self.vertices.get(operand).decision.clone()
        else {
            return;
        };
        if let Some(ctor) = head.constructor() {
            let tgt_lc = self.find_lower_class(target);
            self.add_constructor_source(tgt_lc, ctor, origin);
        }
        for key in head.parts() {
            let child_in = self.ensure_child(operand_raw, key.clone(), origin);
            let child_out = self.ensure_child(target_raw, key, origin);
            self.record_as_underscore(child_in, child_out, origin);
        }
    }
}

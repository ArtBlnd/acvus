//! Dimension 3 builtin coercions and head-level assignability (`B1`, `B8-2`).

use std::collections::BTreeSet;

use crate::primitive::OriginId;
use crate::primitive::domain::VertexKind;
use crate::primitive::ty::{Constructor, Head, Mutability, PartKey};
use crate::theory::core::{
    ConstraintGraph, ConstructorState, DecisionStage, TaskId, VertexDecision, VertexId,
};
use crate::theory::solve::Solver;

/// Ordered conversion grade for candidate comparison and grade selection
/// (`Incompatible < Conversion < Coercion < Exact`, `B7-3`, `B8`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ConversionGrade {
    Incompatible,
    Conversion,
    Coercion,
    Exact,
}

/// Builtin polymorphic coercion signatures (`B1-1`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BuiltinCoercion {
    /// `(&mut T) -> &T`.
    RefMutToShared,
    /// `(!) -> T`.
    NeverToAny,
    /// `(&[T; len]) -> &[T]` or `(&mut [T; len]) -> &mut [T]`.
    ArrayRefToSliceRef { len: usize, mutability: Mutability },
}

/// Classification of `(head_l, stage_l)` against parameter upper bound `head_u` (`B1`, `S6`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HeadAssignability {
    Exact,
    Builtin(BuiltinCoercion),
    IndexCoercion,
    SchemeToFn(usize),
    Incompatible,
}

/// Classifies head assignability of `lower` (`head_l`, `stage_l`) into parameter
/// upper bound `upper` (`head_u`) (`B1`, `S6`).
pub fn classify_head_assignability(
    graph: &ConstraintGraph,
    lower: VertexId,
    head_l: &Head,
    stage_l: DecisionStage,
    upper: VertexId,
    head_u: &Head,
) -> HeadAssignability {
    // `!` has no child positions; at a call boundary it is `(!) -> T`, and even on
    // a Stage-2 `!` against `!` it is `Exact`.
    if *head_l == Head::Never && *head_u == Head::Never {
        return HeadAssignability::Exact;
    }

    if stage_l != DecisionStage::Stage2Upper
        && let Some(coercion) =
            detect_same_mut_array_slice_coercion(graph, lower, head_l, upper, head_u)
    {
        return HeadAssignability::Builtin(coercion);
    }

    if head_l == head_u {
        return HeadAssignability::Exact;
    }

    // Stage-2 decided vertices permit neither coercion nor conversion (`S6`).
    if stage_l == DecisionStage::Stage2Upper {
        return HeadAssignability::Incompatible;
    }

    match (head_l, head_u) {
        (Head::Never, _) => HeadAssignability::Builtin(BuiltinCoercion::NeverToAny),
        (Head::Ref(Mutability::Exclusive), Head::Ref(Mutability::Shared)) => {
            HeadAssignability::Builtin(BuiltinCoercion::RefMutToShared)
        }
        (Head::Enum(na, va), Head::Enum(nb, vb)) if na == nb && va.is_subset(vb) => {
            HeadAssignability::IndexCoercion
        }
        (Head::VariantError(va), Head::VariantError(vb)) if va.is_subset(vb) => {
            HeadAssignability::IndexCoercion
        }
        (Head::Scheme(ca), Head::Scheme(cb)) if ca.is_subset(cb) => {
            HeadAssignability::IndexCoercion
        }
        (Head::Object(fa), Head::Object(fb)) if fb.is_subset(fa) => {
            HeadAssignability::IndexCoercion
        }
        (Head::Scheme(_), Head::Fn(arity)) => HeadAssignability::SchemeToFn(*arity),
        _ => HeadAssignability::Incompatible,
    }
}

fn detect_same_mut_array_slice_coercion(
    graph: &ConstraintGraph,
    lower: VertexId,
    head_l: &Head,
    upper_raw: VertexId,
    head_u: &Head,
) -> Option<BuiltinCoercion> {
    let (Head::Ref(ml), Head::Ref(mu)) = (head_l, head_u) else {
        return None;
    };
    if ml != mu {
        return None;
    }
    if let Some(len) = graph.settled_slice_len(lower, upper_raw) {
        return Some(BuiltinCoercion::ArrayRefToSliceRef {
            len,
            mutability: *mu,
        });
    }
    let lower = graph.find_vertex(lower);
    let upper = graph.find_vertex(upper_raw);
    let target_u_raw = graph
        .own_child(upper_raw, &PartKey::Target)
        .or_else(|| graph.vertices.get(upper).children.get(&PartKey::Target).copied())?;
    let target_u = graph.find_vertex(target_u_raw);
    let u_is_slice = graph.own_head(target_u_raw) == Some(&Head::Slice)
        || matches!(
            graph.vertices.get(target_u).decision,
            VertexDecision::Decided {
                head: Head::Slice,
                ..
            }
        );
    if !u_is_slice {
        return None;
    }

    let &target_l_raw = graph.vertices.get(lower).children.get(&PartKey::Target)?;
    let target_l = graph.find_vertex(target_l_raw);
    let len = match graph.constructor_of(target_l) {
        ConstructorState::Some(Constructor::Array(n)) => Some(n),
        _ => match graph.vertices.get(target_l).decision {
            VertexDecision::Decided {
                head: Head::Array(n),
                stage,
            } if stage != DecisionStage::Stage2Upper => Some(n),
            _ => None,
        },
    }?;
    Some(BuiltinCoercion::ArrayRefToSliceRef {
        len,
        mutability: *mu,
    })
}

/// Instantiates and connects a `B1-1` builtin polymorphic coercion signature
/// between `lower` and `upper`.
pub fn apply_builtin_coercion(
    solver: &mut Solver<'_>,
    lower_raw: VertexId,
    upper_raw: VertexId,
    coercion: BuiltinCoercion,
    origin: OriginId,
) {
    let lower = solver.graph.find_vertex(lower_raw);
    let scope = solver.graph.vertices.get(lower).scope;

    match coercion {
        BuiltinCoercion::NeverToAny => {}
        BuiltinCoercion::RefMutToShared => {
            let t_v = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);

            let sig_param = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
            solver
                .graph
                .link_parent_child(sig_param, PartKey::Target, t_v, origin);
            solver
                .graph
                .write_head(sig_param, Head::Ref(Mutability::Exclusive), origin);

            let sig_ret = solver.graph.new_vertex(scope, VertexKind::TypeVertex, origin);
            solver
                .graph
                .link_parent_child(sig_ret, PartKey::Target, t_v, origin);
            solver
                .graph
                .write_head(sig_ret, Head::Ref(Mutability::Shared), origin);

            solver.record_param_upper(lower_raw, sig_param, origin);
            solver.record_param_upper(sig_ret, upper_raw, origin);
        }
        BuiltinCoercion::ArrayRefToSliceRef { len, mutability } => {
            let (sig_param, sig_ret) =
                build_slice_coercion_signature(solver.graph, len, mutability, scope, origin);
            solver.record_param_upper(lower_raw, sig_param, origin);
            solver.record_param_upper(sig_ret, upper_raw, origin);
        }
    }
}

/// Materializes an instance `(param, ret)` of `(&[T; len]) -> &[T]` or its `&mut` form (`B1-1`).
pub fn build_slice_coercion_signature(
    graph: &mut ConstraintGraph,
    len: usize,
    mutability: Mutability,
    scope: crate::primitive::ScopeId,
    origin: OriginId,
) -> (VertexId, VertexId) {
    let t_v = graph.new_vertex(scope, VertexKind::TypeVertex, origin);

    let arr_v = graph.new_vertex(scope, VertexKind::TypeVertex, origin);
    graph.link_parent_child(arr_v, PartKey::Elem, t_v, origin);
    graph.write_head(arr_v, Head::Array(len), origin);

    let sig_param = graph.new_vertex(scope, VertexKind::TypeVertex, origin);
    graph.link_parent_child(sig_param, PartKey::Target, arr_v, origin);
    graph.write_head(sig_param, Head::Ref(mutability), origin);

    let slice_v = graph.new_vertex(scope, VertexKind::TypeVertex, origin);
    graph.link_parent_child(slice_v, PartKey::Elem, t_v, origin);
    graph.write_head(slice_v, Head::Slice, origin);

    let sig_ret = graph.new_vertex(scope, VertexKind::TypeVertex, origin);
    graph.link_parent_child(sig_ret, PartKey::Target, slice_v, origin);
    graph.write_head(sig_ret, Head::Ref(mutability), origin);

    (sig_param, sig_ret)
}

/// Evaluates `B8-2` constructor-level direct/coercion feasibility on `(arg_raw, param_raw)`:
/// - `Some(true)`: settled constructors admit exact match or `B1` coercion (populating `slices`).
/// - `Some(false)`: settled constructors refute direct match and `B1` coercion.
/// - `None`: a required constructor is unsettled (or `*absorbed` was set on conflict/failure).
#[allow(clippy::too_many_arguments)]
pub fn direct_constructors_hold(
    graph: &mut ConstraintGraph,
    arg_raw: VertexId,
    param_raw: VertexId,
    below_ref: bool,
    in_scc: Option<&BTreeSet<TaskId>>,
    absorbed: &mut bool,
    slices: &mut Vec<(VertexId, VertexId, usize)>,
    above: &mut Vec<VertexId>,
) -> Option<bool> {
    let arg = graph.find_vertex(arg_raw);
    let Some(head_p) = graph
        .own_head(param_raw)
        .filter(|_| !above.contains(&param_raw))
        .cloned()
    else {
        return Some(true);
    };
    if graph.own_clash(param_raw) {
        *absorbed = true;
        return None;
    }

    let ctor_a = match graph.ctor_for_rule(arg, in_scc) {
        ConstructorState::Undecided => return None,
        ConstructorState::Conflict | ConstructorState::Failed => {
            *absorbed = true;
            return None;
        }
        ConstructorState::None => return Some(true),
        ConstructorState::Some(c) => c,
    };

    let Some(ctor_p) = head_p.constructor() else {
        return Some(false);
    };
    if ctor_a == Constructor::Scheme && matches!(ctor_p, Constructor::Fn(_)) {
        return Some(true);
    }
    let coerces =
        below_ref && matches!((&ctor_a, &ctor_p), (Constructor::Array(_), Constructor::Slice));
    if ctor_a != ctor_p && !coerces {
        return Some(false);
    }

    let mut all_settled = true;
    let mut refuted = false;
    let orig = graph.vertices.get(arg).primary_origin;
    for key in head_p.parts() {
        let Some(pk_raw) = graph
            .own_child(param_raw, &key)
            .filter(|&pk| graph.own_head(pk).is_some())
        else {
            continue;
        };
        let ak = graph.ensure_child(arg_raw, key, orig);
        if ctor_a == Constructor::Ref
            && graph.own_head(pk_raw) == Some(&Head::Slice)
            && let ConstructorState::Some(Constructor::Array(n)) = graph.ctor_for_rule(ak, in_scc)
        {
            slices.push((arg, graph.find_vertex(param_raw), n));
        }
        above.push(param_raw);
        let sub = direct_constructors_hold(
            graph,
            ak,
            pk_raw,
            ctor_a == Constructor::Ref,
            in_scc,
            absorbed,
            slices,
            above,
        );
        above.pop();
        match sub {
            Some(false) => refuted = true,
            None => all_settled = false,
            Some(true) => {}
        }
    }
    if *absorbed {
        None
    } else if refuted {
        Some(false)
    } else if !all_settled {
        None
    } else {
        Some(true)
    }
}

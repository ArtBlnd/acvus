//! Independent solution invariant checker, `G3` order-independence verifier,
//! and `.case` assertion evaluator.

use std::collections::{BTreeMap, BTreeSet};

use crate::case::ast::{Assertion, CaseFile};
use crate::case::lower::{CaseOutcome, run_case};
use crate::case::parse::parse_case;
use crate::primitive::Name;
use crate::primitive::refusal::RefusalKind;
use crate::primitive::ty::Type;
use crate::theory::core::{CompleteState, DecisionStage, VertexDecision};

/// Result of checking a `.case` file against all assertions, independent
/// post-solve invariants, and `G3` order-independence runs.
#[derive(Clone, Debug)]
pub struct CheckReport {
    pub outcome: CaseOutcome,
    pub errors: Vec<String>,
}

impl CheckReport {
    pub fn is_ok(&self) -> bool {
        self.errors.is_empty()
    }
}

/// Parses, solves, verifies post-solve invariants, checks all assertions, and
/// verifies `G3` order independence on `src`.
pub fn check_case_str(src: &str) -> Result<CheckReport, String> {
    let file = parse_case(src)?;
    let outcome = run_case(&file, 0);
    let mut errors = Vec::new();

    // 1. Independent post-solve invariant verification when accepted!
    if outcome.is_accepted() {
        verify_accepted_graph_invariants(&outcome, &mut errors);
    }

    // 2. Check explicit and default assertions.
    check_assertions(&file, &outcome, &mut errors);

    // 3. G3 order-independence verification across sampled statement orderings.
    for seed in 1..=(file.check_orders as u64) {
        let alt = run_case(&file, seed);
        verify_order_equivalence(&outcome, &alt, seed, &mut errors);
    }

    Ok(CheckReport { outcome, errors })
}

fn verify_accepted_graph_invariants(outcome: &CaseOutcome, errors: &mut Vec<String>) {
    let g = &outcome.graph;
    if g.scheduler.open_count() != 0 {
        errors.push(format!(
            "invariant violation: {} scheduler tasks left open at fixpoint",
            g.scheduler.open_count()
        ));
    }

    for root in g.vertices.roots() {
        let vdata = g.vertices.get(root);
        let VertexDecision::Decided { ref head, stage } = vdata.decision else {
            errors.push(format!("invariant violation: vertex {root:?} not decided"));
            continue;
        };
        if vdata.complete != CompleteState::Complete {
            errors.push(format!("invariant violation: vertex {root:?} not Complete"));
        }

        // T5 / T6 / P1: Domain and vertex classification check.
        if !vdata.domain.admits_head(head, &g.scopes) {
            errors.push(format!(
                "invariant violation (T5/P1): vertex {root:?} head `{head}` violates its domain"
            ));
        }

        // S6 written head uniqueness.
        for wh in vdata.written_heads.keys() {
            if wh != head {
                errors.push(format!(
                    "invariant violation (S6): vertex {root:?} written head `{wh}` != decided `{head}`"
                ));
            }
        }

        // S2-2: General lower-bound head order `a <= b`.
        for &(lv_raw, _) in &vdata.general_lowers {
            let lv = g.find_vertex(lv_raw);
            if lv != root
                && let VertexDecision::Decided { head: ref lh, .. } = g.vertices.get(lv).decision
                && !lh.le(head)
            {
                errors.push(format!(
                    "invariant violation (S2-2): general lower `{lh}` is not `<=` `{head}`"
                ));
            }
        }

        // B4: `as _` head order `i <= o`.
        for &(iv_raw, _) in &vdata.as_underscore_lowers {
            let iv = g.find_vertex(iv_raw);
            if iv != root
                && let VertexDecision::Decided { head: ref ih, .. } = g.vertices.get(iv).decision
                && !ih.le(head)
            {
                errors.push(format!(
                    "invariant violation (B4): `as _` operand `{ih}` is not `<=` `{head}`"
                ));
            }
        }

        // S6 Stage-2 exactness on upper bounds.
        if stage == DecisionStage::Stage2Upper {
            for &(uv_raw, _) in vdata.general_uppers.iter().chain(&vdata.param_uppers) {
                let uv = g.find_vertex(uv_raw);
                if uv != root
                    && let VertexDecision::Decided { head: ref uh, .. } =
                        g.vertices.get(uv).decision
                    && head != uh
                {
                    errors.push(format!(
                        "invariant violation (S6 Stage 2): `{head}` != upper bound `{uh}`"
                    ));
                }
            }
        }
    }
}

fn check_assertions(file: &CaseFile, outcome: &CaseOutcome, errors: &mut Vec<String>) {
    let mentions_acceptance_or_refusal = file.assertions.iter().any(|a| {
        matches!(
            a,
            Assertion::Accepted(_) | Assertion::RefusedAny(_) | Assertion::Refused { .. }
        )
    });

    if !mentions_acceptance_or_refusal && !outcome.is_accepted() {
        errors.push(format!(
            "expected program to be accepted (default), got refusals: {:?}",
            outcome.all_refusals
        ));
    }

    for assertion in &file.assertions {
        match assertion {
            Assertion::Accepted(sp) => {
                if !outcome.is_accepted() {
                    errors.push(format!(
                        "{}:{}: `assert accepted` failed; refusals: {:?}",
                        sp.line, sp.col, outcome.all_refusals
                    ));
                }
            }
            Assertion::RefusedAny(sp) => {
                if outcome.is_accepted() {
                    errors.push(format!(
                        "{}:{}: `assert refused` failed; program was accepted",
                        sp.line, sp.col
                    ));
                }
            }
            Assertion::Refused {
                kinds,
                allow_others,
                site_label,
                cause_labels,
                span,
            } => {
                let actual_kinds: BTreeSet<RefusalKind> =
                    outcome.all_refusals.iter().map(|r| r.kind).collect();
                for &req_kind in kinds {
                    if !actual_kinds.contains(&req_kind) {
                        errors.push(format!(
                            "{}:{}: expected refusal `{req_kind}`, got {:?}",
                            span.line, span.col, outcome.all_refusals
                        ));
                    }
                }
                if !*allow_others && !kinds.is_empty() {
                    let expected_set: BTreeSet<RefusalKind> = kinds.iter().copied().collect();
                    if actual_kinds != expected_set {
                        errors.push(format!(
                            "{}:{}: refusal kinds {actual_kinds:?} != expected {expected_set:?}",
                            span.line, span.col
                        ));
                    }
                }
                if let Some(slbl) = site_label {
                    let site_origins = outcome.origins.by_label.get(slbl).cloned().unwrap_or_default();
                    let matching_refusal = outcome.all_refusals.iter().find(|r| {
                        (kinds.is_empty() || kinds.contains(&r.kind))
                            && site_origins.contains(&r.site)
                    });
                    if matching_refusal.is_none() {
                        errors.push(format!(
                            "{}:{}: no matching refusal occurred at site `'{slbl}`; refusals: {:?}",
                            span.line, span.col, outcome.all_refusals
                        ));
                    } else if let (Some(r), Some(clbls)) = (matching_refusal, cause_labels) {
                        for clbl in clbls {
                            let c_origins =
                                outcome.origins.by_label.get(clbl).cloned().unwrap_or_default();
                            if c_origins.is_disjoint(&r.causes) {
                                errors.push(format!(
                                    "{}:{}: refusal at `'{slbl}` did not attribute cause `'{clbl}` (causes={:?})",
                                    span.line, span.col, r.causes
                                ));
                            }
                        }
                    }
                } else if let Some(clbls) = cause_labels {
                    for clbl in clbls {
                        let c_origins =
                            outcome.origins.by_label.get(clbl).cloned().unwrap_or_default();
                        let attributed = outcome
                            .all_refusals
                            .iter()
                            .any(|r| !c_origins.is_disjoint(&r.causes));
                        if !attributed {
                            errors.push(format!(
                                "{}:{}: no refusal attributed cause `'{clbl}`",
                                span.line, span.col
                            ));
                        }
                    }
                }
            }
            Assertion::TypeOf {
                target,
                expected,
                span,
            } => {
                let Some(actual) = outcome.lookup_target_type(target) else {
                    errors.push(format!(
                        "{}:{}: target `{target}` has no solved type",
                        span.line, span.col
                    ));
                    continue;
                };
                if &actual != expected {
                    errors.push(format!(
                        "{}:{}: `typeof({target})` is `{actual}`, expected `{expected}`",
                        span.line, span.col
                    ));
                }
            }
            Assertion::IsScheme { target, span } => {
                if !outcome.lookup_target_is_scheme(target) {
                    let got = outcome
                        .lookup_target_type(target)
                        .map_or_else(|| "<undecided>".to_owned(), |t| t.to_string());
                    errors.push(format!(
                        "{}:{}: expected `{target}` to be a polymorphic function scheme, got `{got}`",
                        span.line, span.col
                    ));
                }
            }
            Assertion::FnSig {
                assoc_type,
                name,
                type_params,
                brand_params,
                params,
                result,
                span,
            } => {
                let key = (assoc_type.clone(), name.clone());
                let Some(cand) = outcome.solved_fn_sigs.get(&key) else {
                    errors.push(format!(
                        "{}:{}: function `{name}` has no solved signature",
                        span.line, span.col
                    ));
                    continue;
                };
                let cand_bps: Vec<Name> = cand.brand_params.iter().cloned().collect();
                if !fn_sigs_alpha_eq(
                    (&cand.type_params, &cand_bps),
                    &cand.params,
                    &cand.result,
                    (type_params, brand_params),
                    params,
                    result,
                ) {
                    errors.push(format!(
                        "{}:{}: `fn_sig({name})` is `<{}; {}>({}) -> {}`, expected `<{}; {}>({}) -> {}`",
                        span.line,
                        span.col,
                        cand.type_params
                            .iter()
                            .map(Name::as_str)
                            .collect::<Vec<_>>()
                            .join(", "),
                        cand_bps
                            .iter()
                            .map(Name::as_str)
                            .collect::<Vec<_>>()
                            .join(", "),
                        cand.params
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", "),
                        cand.result,
                        type_params
                            .iter()
                            .map(Name::as_str)
                            .collect::<Vec<_>>()
                            .join(", "),
                        brand_params
                            .iter()
                            .map(Name::as_str)
                            .collect::<Vec<_>>()
                            .join(", "),
                        params
                            .iter()
                            .map(ToString::to_string)
                            .collect::<Vec<_>>()
                            .join(", "),
                        result
                    ));
                }
            }
        }
    }
}

/// Checks alpha-equivalence of two polymorphic function signatures (`P7-3`).
fn fn_sigs_alpha_eq(
    (tps_a, bps_a): (&[Name], &[Name]),
    params_a: &[Type],
    ret_a: &Type,
    (tps_b, bps_b): (&[Name], &[Name]),
    params_b: &[Type],
    ret_b: &Type,
) -> bool {
    if tps_a.len() != tps_b.len()
        || bps_a.len() != bps_b.len()
        || params_a.len() != params_b.len()
    {
        return false;
    }
    let set_a: BTreeSet<Name> = tps_a.iter().chain(bps_a.iter()).cloned().collect();
    let set_b: BTreeSet<Name> = tps_b.iter().chain(bps_b.iter()).cloned().collect();
    let mut fwd: BTreeMap<Name, Name> = BTreeMap::new();
    let mut bwd: BTreeMap<Name, Name> = BTreeMap::new();

    for (pa, pb) in params_a.iter().zip(params_b) {
        if !types_alpha_eq(pa, pb, &set_a, &set_b, &mut fwd, &mut bwd) {
            return false;
        }
    }
    types_alpha_eq(ret_a, ret_b, &set_a, &set_b, &mut fwd, &mut bwd)
}

fn types_alpha_eq(
    a: &Type,
    b: &Type,
    set_a: &BTreeSet<Name>,
    set_b: &BTreeSet<Name>,
    fwd: &mut BTreeMap<Name, Name>,
    bwd: &mut BTreeMap<Name, Name>,
) -> bool {
    if let (Type::Param(na), Type::Param(nb)) = (a, b)
        && set_a.contains(na)
        && set_b.contains(nb)
    {
        if let Some(prev_b) = fwd.get(na) {
            return prev_b == nb;
        }
        if bwd.contains_key(nb) {
            return false;
        }
        fwd.insert(na.clone(), nb.clone());
        bwd.insert(nb.clone(), na.clone());
        return true;
    }
    let (Some(ha), Some(hb)) = (a.head(), b.head()) else {
        return a == b;
    };
    if ha != hb {
        return false;
    }
    for key in ha.parts() {
        let (Some(ca), Some(cb)) = (a.child(&key), b.child(&key)) else {
            return false;
        };
        if !types_alpha_eq(ca, cb, set_a, set_b, fwd, bwd) {
            return false;
        }
    }
    true
}

fn verify_order_equivalence(
    base: &CaseOutcome,
    alt: &CaseOutcome,
    seed: u64,
    errors: &mut Vec<String>,
) {
    if base.is_accepted() != alt.is_accepted() {
        errors.push(format!(
            "G3 order-independence violation (seed {seed}): accepted={} vs {}",
            base.is_accepted(),
            alt.is_accepted()
        ));
        return;
    }
    if base.is_accepted() {
        for name in base.top_bindings.keys() {
            let tb = base.lookup_target_type(name.as_str());
            let ta = alt.lookup_target_type(name.as_str());
            if !types_eq_modulo_fresh_ids(&tb, &ta) {
                errors.push(format!(
                    "G3 order-independence violation (seed {seed}) on `{name}`: `{tb:?}` vs `{ta:?}`"
                ));
            }
        }
    } else {
        let kinds_b: BTreeSet<RefusalKind> = base.all_refusals.iter().map(|r| r.kind).collect();
        let kinds_a: BTreeSet<RefusalKind> = alt.all_refusals.iter().map(|r| r.kind).collect();
        if kinds_b != kinds_a {
            errors.push(format!(
                "G3 order-independence violation (seed {seed}): refusal kinds {kinds_b:?} vs {kinds_a:?}"
            ));
        }
    }
}

fn types_eq_modulo_fresh_ids(a: &Option<Type>, b: &Option<Type>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(Type::Scheme(ca)), Some(Type::Scheme(cb))) => ca.len() == cb.len(),
        (Some(ta), Some(tb)) => {
            let mut brand_map = BTreeMap::new();
            type_iso(ta, tb, &mut brand_map)
        }
        _ => false,
    }
}

fn type_iso(
    a: &Type,
    b: &Type,
    brand_map: &mut BTreeMap<crate::primitive::BrandId, crate::primitive::BrandId>,
) -> bool {
    match (a, b) {
        (Type::Brand(ba), Type::Brand(bb)) => *brand_map.entry(*ba).or_insert(*bb) == *bb,
        (Type::Scheme(ca), Type::Scheme(cb)) => ca.len() == cb.len(),
        _ => {
            let (Some(ha), Some(hb)) = (a.head(), b.head()) else {
                return a == b;
            };
            if ha != hb {
                return false;
            }
            ha.parts().into_iter().all(|k| {
                match (a.child(&k), b.child(&k)) {
                    (Some(ca), Some(cb)) => type_iso(ca, cb, brand_map),
                    (None, None) => true,
                    _ => false,
                }
            })
        }
    }
}

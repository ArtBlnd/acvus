//! Comprehensive tests for [`Solver`] covering rules S1–S8, Arguments A–D,
//! phase ordering, semilattice folding, `within`, incremental solving, and
//! cycle detection.

use std::cell::RefCell;
use std::collections::HashSet;

use super::*;
use crate::model::{Draw, Joined, Step, TypeModel};

// -- Test model: rich enough to exercise every TypeModel callback ------------

#[derive(Debug, Clone, PartialEq, Eq)]
enum Ty {
    I32,
    U8,
    Str,
    Ref(ClassId),
    RefMut(ClassId),
    Tuple(ClassId, ClassId),
    Top,
    Conflict,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Dom {
    Any,
    Int,
    Exact(Box<Ty>),
    Conflict,
}

#[derive(Debug, Clone, Copy)]
enum Map {
    Identity,
    ToU8,
    WrapRef,
}

#[derive(Debug, Clone, Copy)]
enum Dem {
    Exact,
    IntIfI32,
    SpawnFreshPair,
}

#[derive(Default)]
struct Trace {
    events: RefCell<Vec<String>>,
    /// If true, `decide` on `(None, None)` immediately returns `Decide(Ty::Top)`
    /// instead of `Next`, testing that the solver never skips `decide` on an
    /// empty `Joined`.
    decide_empty_immediately: bool,
}

impl Trace {
    fn record(&self, event: impl Into<String>) {
        self.events.borrow_mut().push(event.into());
    }
}

struct Proto;

impl SemiLatticeJoin<Proto> for Ty {
    fn join<D>(self, other: &Self, draw: &mut D, context: &Trace) -> Self
    where
        D: Draw<Proto>,
    {
        context.record("join");
        if self == *other {
            return self;
        }
        match (self, other) {
            (Ty::Conflict, _) | (_, Ty::Conflict) => Ty::Conflict,
            (Ty::Top, _) | (_, Ty::Top) => Ty::Top,
            // §11: `&y ⊔ &z` draws fresh `v` with `bound(y, v)` and `bound(z, v)`.
            (Ty::Ref(y), Ty::Ref(z))
            | (Ty::Ref(y), Ty::RefMut(z))
            | (Ty::RefMut(y), Ty::Ref(z)) => Ty::Ref(draw.join_of([y, *z])),
            // §11: `&mut y ⊔ &mut z` draws `bound(y, z)` and `bound(z, y)`.
            (Ty::RefMut(y), Ty::RefMut(z)) => {
                draw.bound(y, *z);
                draw.bound(*z, y);
                Ty::RefMut(y)
            }
            (Ty::Tuple(a1, b1), Ty::Tuple(a2, b2)) => {
                Ty::Tuple(draw.join_of([a1, *a2]), draw.join_of([b1, *b2]))
            }
            _ => Ty::Conflict,
        }
    }
}

impl SemiLatticeMeet<Proto> for Dom {
    fn meet<D>(self, other: &Self, _draw: &mut D, context: &Trace) -> Self
    where
        D: Draw<Proto>,
    {
        context.record("meet");
        if self == *other {
            return self;
        }
        match (&self, other) {
            (Dom::Conflict, _) | (_, Dom::Conflict) => Dom::Conflict,
            (Dom::Any, d) => d.clone(),
            (d, Dom::Any) => d.clone(),
            (Dom::Int, Dom::Exact(t)) | (Dom::Exact(t), Dom::Int) => match t.as_ref() {
                Ty::I32 | Ty::U8 => Dom::Exact(t.clone()),
                _ => Dom::Conflict,
            },
            (Dom::Exact(_), Dom::Exact(_)) => Dom::Conflict,
            (Dom::Int, Dom::Int) => Dom::Int,
        }
    }
}

impl TypeModel for Proto {
    type Quotient = Ty;
    type Domain = Dom;
    type Mapping = Map;
    type Demand = Dem;
    type Context = Trace;

    fn apply<D>(mapping: &Map, lower: &Ty, draw: &mut D, context: &Trace) -> Ty
    where
        D: Draw<Self>,
    {
        context.record(format!("apply:{mapping:?}"));
        match mapping {
            Map::Identity => lower.clone(),
            Map::ToU8 => Ty::U8,
            Map::WrapRef => {
                let p = draw.variable();
                draw.below(p, lower.clone());
                Ty::Ref(p)
            }
        }
    }

    fn expect<D>(demand: &Dem, upper: &Ty, draw: &mut D, context: &Trace) -> Dom
    where
        D: Draw<Self>,
    {
        context.record(format!("expect:{demand:?}"));
        match demand {
            Dem::Exact => Dom::Exact(Box::new(upper.clone())),
            Dem::IntIfI32 => match upper {
                Ty::I32 => Dom::Int,
                _ => Dom::Exact(Box::new(upper.clone())),
            },
            Dem::SpawnFreshPair => {
                let a = draw.variable();
                let b = draw.variable();
                draw.above(a, Dom::Exact(Box::new(upper.clone())));
                draw.above(b, Dom::Int);
                Dom::Exact(Box::new(Ty::Tuple(a, b)))
            }
        }
    }

    fn within(upper: &Ty, context: &Trace) -> Dom {
        context.record("within");
        match upper {
            Ty::Top => Dom::Any,
            _ => Dom::Exact(Box::new(upper.clone())),
        }
    }

    fn decide<D>(joined: &Joined<Self>, _draw: &mut D, context: &Trace) -> Step<Ty>
    where
        D: Draw<Self>,
    {
        context.record("decide");
        match (&joined.below, &joined.above) {
            (Some(q), None) => Step::Decide(q.clone()),
            (Some(q), Some(Dom::Any)) => Step::Decide(q.clone()),
            (Some(q), Some(Dom::Int)) => match q {
                Ty::I32 | Ty::U8 => Step::Decide(q.clone()),
                _ => Step::Decide(Ty::Conflict),
            },
            (Some(q), Some(Dom::Exact(expected))) => {
                if q == expected.as_ref() {
                    Step::Decide(q.clone())
                } else {
                    Step::Decide(Ty::Conflict)
                }
            }
            (Some(_), Some(Dom::Conflict)) => Step::Decide(Ty::Conflict),
            (None, Some(Dom::Exact(expected))) => Step::Decide((**expected).clone()),
            (None, Some(Dom::Conflict)) => Step::Decide(Ty::Conflict),
            (None, Some(Dom::Int | Dom::Any)) => Step::Next,
            (None, None) if context.decide_empty_immediately => Step::Decide(Ty::Top),
            (None, None) => Step::Next,
        }
    }

    fn fallback<D>(joined: &Joined<Self>, _draw: &mut D, context: &Trace) -> Ty
    where
        D: Draw<Self>,
    {
        context.record("fallback");
        match (&joined.below, &joined.above) {
            (Some(q), _) => q.clone(),
            (None, Some(Dom::Int)) => Ty::I32,
            (None, Some(Dom::Exact(t))) => (**t).clone(),
            (None, Some(Dom::Conflict)) => Ty::Conflict,
            (None, Some(Dom::Any) | None) => Ty::Top,
        }
    }

    fn parts(quotient: &Ty) -> impl Iterator<Item = ClassId> {
        let mut out = Vec::new();
        match *quotient {
            Ty::Ref(p) | Ty::RefMut(p) => out.push(p),
            Ty::Tuple(a, b) => {
                out.push(a);
                out.push(b);
            }
            Ty::I32 | Ty::U8 | Ty::Str | Ty::Top | Ty::Conflict => {}
        }
        out.into_iter()
    }
}

// -- S1: bound SCC merging ---------------------------------------------------

#[test]
fn s1_mutual_bounds_collapse_into_one_class_and_combine_constraints() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let a = solver.variable();
    let b = solver.variable();
    solver.below(a, Ty::U8);
    solver.above(b, Dom::Int);
    solver.bound(a, b);
    solver.bound(b, a);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.find(a), solver.find(b));
    assert_eq!(solver.quotient(a), Some(&Ty::U8));
}

#[test]
fn s1_three_cycle_with_external_lower_and_upper_bounds() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [x, a, b, c, d] = [(); 5].map(|()| solver.variable());
    solver.below(x, Ty::I32);
    solver.bound(x, a);
    solver.bound(a, b);
    solver.bound(b, c);
    solver.bound(c, a);
    solver.bound(c, d);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.find(a), solver.find(b));
    assert_eq!(solver.find(b), solver.find(c));
    assert_ne!(solver.find(x), solver.find(a));
    assert_ne!(solver.find(a), solver.find(d));
    for v in [x, a, b, c, d] {
        assert_eq!(solver.quotient(v), Some(&Ty::I32));
    }
}

// -- S3, S4, S5: group ascending, merging, confluence, fallback --------------

#[test]
fn s3_s4_unconstrained_chain_ascends_to_deciding_upper_and_merges() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b, c] = [(); 3].map(|()| solver.variable());
    solver.bound(a, b);
    solver.bound(b, c);
    solver.below(c, Ty::Str);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.find(a), solver.find(b));
    assert_eq!(solver.find(b), solver.find(c));
    assert_eq!(solver.quotient(a), Some(&Ty::Str));
}

#[test]
fn s5_unconstrained_chain_reaches_top_and_uses_fallback() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b, c] = [(); 3].map(|()| solver.variable());
    solver.above(a, Dom::Int);
    solver.bound(a, b);
    solver.bound(b, c);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.find(a), solver.find(b));
    assert_eq!(solver.find(b), solver.find(c));
    // Default integer fallback is I32.
    assert_eq!(solver.quotient(a), Some(&Ty::I32));
    assert!(trace.events.borrow().iter().any(|e| e == "fallback"));
}

#[test]
fn s3_s4_diamond_with_one_decided_and_one_hole_branch_is_confluent() {
    for hole_first in [true, false] {
        let mut solver = Solver::<Proto>::default();
        let trace = Trace::default();
        let (hole, concrete, upper) = if hole_first {
            let h = solver.variable();
            let c = solver.variable();
            let u = solver.variable();
            (h, c, u)
        } else {
            let c = solver.variable();
            let h = solver.variable();
            let u = solver.variable();
            (h, c, u)
        };
        solver.below(concrete, Ty::U8);
        solver.above(hole, Dom::Int);
        solver.bound(hole, upper);
        solver.bound(concrete, upper);

        assert_eq!(solver.solve(&trace), Ok(()));
        // `concrete` decides alone; `hole` ascends into `upper` and merges with it.
        assert_eq!(solver.find(hole), solver.find(upper));
        assert_ne!(solver.find(concrete), solver.find(upper));
        assert_eq!(solver.quotient(concrete), Some(&Ty::U8));
        assert_eq!(solver.quotient(hole), Some(&Ty::U8));
        assert_eq!(solver.quotient(upper), Some(&Ty::U8));
    }
}

#[test]
fn s3_s4_two_hole_branches_merge_at_shared_upper() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [x, y, u] = [(); 3].map(|()| solver.variable());
    solver.above(x, Dom::Int);
    solver.below(u, Ty::U8);
    solver.bound(x, u);
    solver.bound(y, u);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.find(x), solver.find(u));
    assert_eq!(solver.find(y), solver.find(u));
    assert_eq!(solver.quotient(x), Some(&Ty::U8));
}

#[test]
fn s4_branching_upward_pulls_all_undecided_upper_neighbors_into_group() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [x, u1, u2] = [(); 3].map(|()| solver.variable());
    solver.bound(x, u1);
    solver.bound(x, u2);
    solver.below(u1, Ty::I32);
    solver.above(u2, Dom::Int);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.find(x), solver.find(u1));
    assert_eq!(solver.find(x), solver.find(u2));
    assert_eq!(solver.quotient(x), Some(&Ty::I32));
}

/// Adversarial 6-vertex DAG where two independent groups expand into each
/// other's lower bounds (`G1 = {p1, x1, y1}` waits on `x2 ∈ G2` and
/// `G2 = {p2, x2, y2}` waits on `x1 ∈ G1`). Collapsing via S1 resolves the
/// mutual dependency with no false deadlock.
#[test]
fn s1_s4_interlocked_expanding_groups_in_dag_resolve_without_deadlock() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [p1, p2, x1, x2, y1, y2] = [(); 6].map(|()| solver.variable());
    solver.bound(p1, x1);
    solver.bound(p1, y1);
    solver.bound(p2, x2);
    solver.bound(p2, y2);
    solver.bound(x1, y2);
    solver.bound(x2, y1);
    solver.above(p1, Dom::Int);

    assert_eq!(solver.solve(&trace), Ok(()));
    let rep = solver.find(p1);
    for v in [p1, p2, x1, x2, y1, y2] {
        assert_eq!(solver.find(v), rep);
        assert_eq!(solver.quotient(v), Some(&Ty::I32));
    }
}

#[test]
fn decide_is_invoked_even_for_empty_joined() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace {
        decide_empty_immediately: true,
        ..Trace::default()
    };
    let [a, b] = [(); 2].map(|()| solver.variable());
    solver.bound(a, b);

    assert_eq!(solver.solve(&trace), Ok(()));
    // Because `decide` decided immediately on `(None, None)`, `a` did not
    // merge with `b` and `fallback` was never called.
    assert_ne!(solver.find(a), solver.find(b));
    assert_eq!(solver.quotient(a), Some(&Ty::Top));
    assert_eq!(solver.quotient(b), Some(&Ty::Top));
    assert!(!trace.events.borrow().iter().any(|e| e == "fallback"));
}

// -- S2 & S7: parts and phase ordering (§11 examples) ------------------------

/// §11: `&y ⊔ &z` draws a fresh variable `w` with `bound(y, w)` and
/// `bound(z, w)`. Neither `y` nor `z` may be decided before `{v1, v2, u}`
/// finishes.
#[test]
fn s2_s7_shared_ref_join_draws_next_phase_bounds_before_parts_solve() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [y, z, v1, v2, u] = [(); 5].map(|()| solver.variable());
    // `y` is a hole (would hit fallback `Top` if solved prematurely!),
    // `z` is `I32`.
    solver.below(z, Ty::I32);
    solver.below(v1, Ty::Ref(y));
    solver.below(v2, Ty::Ref(z));
    solver.bound(v1, u);
    solver.bound(v2, u);

    assert_eq!(solver.solve(&trace), Ok(()));
    let Some(Ty::Ref(w)) = solver.quotient(u).cloned() else {
        panic!("expected u to decide as Ref(w)");
    };
    assert_eq!(solver.quotient(z), Some(&Ty::I32));
    assert_eq!(solver.quotient(w), Some(&Ty::I32));
    // `y` ascended into `w` and merged with it instead of prematurely falling back to Top.
    assert_eq!(solver.find(y), solver.find(w));
    assert_eq!(solver.quotient(y), Some(&Ty::I32));
}

/// §11: `&mut y ⊔ &mut z` draws `bound(y, z)` and `bound(z, y)`. `y` (a hole)
/// waits until `{v1, v2, u}` finishes, then S1 collapses `{y, z}` into one
/// class with `I32`.
#[test]
fn s2_s7_mut_ref_join_draws_mutual_bounds_on_parts_for_next_phase() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [y, z, v1, v2, u] = [(); 5].map(|()| solver.variable());
    solver.below(z, Ty::I32);
    solver.below(v1, Ty::RefMut(y));
    solver.below(v2, Ty::RefMut(z));
    solver.bound(v1, u);
    solver.bound(v2, u);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.find(y), solver.find(z));
    assert_eq!(solver.quotient(y), Some(&Ty::I32));
    assert_eq!(solver.quotient(z), Some(&Ty::I32));
}

/// S2: `p` is a part of `v`, and `w` is a sibling in `v`'s `bound`-connected
/// component (`bound(x, v)`, `bound(x, w)`). Even though `w` is neither above
/// nor below `v`, `w` belongs to the same phase as `v`, so `p` must wait until
/// `w` is also decided.
#[test]
fn s2_part_waits_for_entire_bound_connected_component() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [p, x, v, w, trigger] = [(); 5].map(|()| solver.variable());
    solver.below(x, Ty::Ref(p));
    solver.bound(x, v);
    solver.bound(x, w);
    // Delay `w` via an `apply` from `trigger`, which runs in phase 0.
    // `Map::ToU8` is just an arbitrary apply; wait: to make `w` wait on a cycle
    // and verify `p` stays undecided, put `w` on an `apply` self-cycle!
    solver.apply(Map::Identity, trigger, trigger);
    solver.apply(Map::Identity, trigger, w);

    let err = solver
        .solve(&trace)
        .expect_err("trigger cycle blocks w and p");
    let stuck: HashSet<ClassId> = err.into_iter().collect();
    // `x` and `v` are decided, `trigger` and `w` are stuck, and `p` MUST also
    // still be undecided because `w` in `x`/`v`'s bound-component is undecided!
    assert!(solver.quotient(x).is_some());
    assert!(solver.quotient(v).is_some());
    assert!(stuck.contains(&solver.find(trigger)));
    assert!(stuck.contains(&solver.find(w)));
    assert!(stuck.contains(&solver.find(p)));
}

#[test]
fn s2_part_owned_by_two_components_waits_for_both_and_handles_merge() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [p, v1, v2, u1, u2] = [(); 5].map(|()| solver.variable());
    solver.below(v1, Ty::Ref(p));
    solver.below(v2, Ty::Ref(p));
    solver.bound(v1, u1);
    solver.bound(v2, u2);
    // Merge the two components into one; deduplicates `p`'s wait count.
    solver.bound(u1, u2);
    solver.below(p, Ty::U8);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.quotient(p), Some(&Ty::U8));
    assert!(matches!(solver.quotient(u2), Some(Ty::Ref(_))));
}

#[test]
fn s2_s7_multi_phase_nested_parts_solve_outer_to_inner() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [inner1, inner2, mid1, mid2, outer1, outer2, join_outer] =
        [(); 7].map(|()| solver.variable());
    // `outer1 = &mut (&mut inner1)` (hole), `outer2 = &mut (&mut inner2)` (`I32`).
    solver.below(inner2, Ty::I32);
    solver.below(mid1, Ty::RefMut(inner1));
    solver.below(mid2, Ty::RefMut(inner2));
    solver.below(outer1, Ty::RefMut(mid1));
    solver.below(outer2, Ty::RefMut(mid2));
    solver.bound(outer1, join_outer);
    solver.bound(outer2, join_outer);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.find(mid1), solver.find(mid2));
    assert_eq!(solver.find(inner1), solver.find(inner2));
    assert_eq!(solver.quotient(inner1), Some(&Ty::I32));
}

// -- S6 (`apply`, `expect`) and §5.7 (`within`) ------------------------------

#[test]
fn s6_apply_and_expect_combine_in_decide_and_keep_distinct_classes() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [src, mid, dst] = [(); 3].map(|()| solver.variable());
    solver.below(src, Ty::U8);
    solver.below(dst, Ty::I32);
    solver.apply(Map::Identity, src, mid);
    solver.expect(Dem::IntIfI32, mid, dst);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_ne!(solver.find(src), solver.find(mid));
    assert_ne!(solver.find(mid), solver.find(dst));
    assert_eq!(solver.quotient(src), Some(&Ty::U8));
    // `mid` received `below = U8` from apply and `above = Int` from expect -> U8.
    assert_eq!(solver.quotient(mid), Some(&Ty::U8));
    assert_eq!(solver.quotient(dst), Some(&Ty::I32));
}

#[test]
fn s6_apply_and_expect_can_draw_new_variables_for_later_phases() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [src, wrapped, demanded, upper] = [(); 4].map(|()| solver.variable());
    solver.below(src, Ty::Str);
    solver.apply(Map::WrapRef, src, wrapped);

    solver.below(upper, Ty::U8);
    solver.expect(Dem::SpawnFreshPair, demanded, upper);

    assert_eq!(solver.solve(&trace), Ok(()));
    let Some(Ty::Ref(inner)) = solver.quotient(wrapped).cloned() else {
        panic!("expected wrapped to be Ref(inner)");
    };
    assert_eq!(solver.quotient(inner), Some(&Ty::Str));

    let Some(Ty::Tuple(a, b)) = solver.quotient(demanded).cloned() else {
        panic!("expected demanded to be Tuple(a, b)");
    };
    assert_eq!(solver.quotient(a), Some(&Ty::U8));
    assert_eq!(solver.quotient(b), Some(&Ty::I32));
}

#[test]
fn within_propagates_downward_from_decided_upper_without_merging() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let upper = solver.variable();
    solver.below(upper, Ty::U8);
    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.quotient(upper), Some(&Ty::U8));

    // Incremental second phase: draw `bound(lower, upper)` into already-decided `upper`.
    let lower = solver.variable();
    solver.above(lower, Dom::Int);
    solver.bound(lower, upper);
    assert_eq!(solver.solve(&trace), Ok(()));

    assert_ne!(solver.find(lower), solver.find(upper));
    assert_eq!(solver.quotient(upper), Some(&Ty::U8));
    assert_eq!(solver.quotient(lower), Some(&Ty::U8));
    assert!(trace.events.borrow().iter().any(|e| e == "within"));
}

#[test]
fn incremental_solve_evaluates_edges_from_already_decided_variables() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let a = solver.variable();
    solver.below(a, Ty::I32);
    assert_eq!(solver.solve(&trace), Ok(()));

    let [b, c, d] = [(); 3].map(|()| solver.variable());
    solver.bound(a, b);
    solver.apply(Map::ToU8, a, c);
    solver.expect(Dem::Exact, d, a);
    assert_eq!(solver.solve(&trace), Ok(()));

    assert_eq!(solver.quotient(b), Some(&Ty::I32));
    assert_eq!(solver.quotient(c), Some(&Ty::U8));
    assert_eq!(solver.quotient(d), Some(&Ty::I32));
}

// -- S8 / Argument A.6: cycle detection --------------------------------------

#[test]
fn s8_detects_apply_and_expect_self_loops() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b, ok] = [(); 3].map(|()| solver.variable());
    solver.apply(Map::Identity, a, a);
    solver.expect(Dem::Exact, b, b);
    solver.below(ok, Ty::Str);

    let stuck: HashSet<ClassId> = solver
        .solve(&trace)
        .expect_err("cycles must be reported")
        .into_iter()
        .collect();
    assert_eq!(stuck, HashSet::from([a, b]));
    assert_eq!(solver.quotient(ok), Some(&Ty::Str));
}

#[test]
fn s8_detects_mutual_apply_expect_cycle() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b] = [(); 2].map(|()| solver.variable());
    // `b` waits for `a` via apply, and `a` waits for `b` via expect.
    solver.apply(Map::Identity, a, b);
    solver.expect(Dem::Exact, a, b);

    let stuck: HashSet<ClassId> = solver
        .solve(&trace)
        .expect_err("apply+expect cycle must be reported")
        .into_iter()
        .collect();
    assert_eq!(stuck, HashSet::from([a, b]));
}

#[test]
fn s8_bound_plus_apply_cycles_when_lower_expands_but_solves_when_lower_decides() {
    // Case 1: `a` is a hole -> expands into `b`, forming `{a, b}` waiting on `apply(a, b)`.
    {
        let mut solver = Solver::<Proto>::default();
        let trace = Trace::default();
        let [a, b] = [(); 2].map(|()| solver.variable());
        solver.bound(a, b);
        solver.apply(Map::Identity, a, b);

        let err = solver
            .solve(&trace)
            .expect_err("expanding into own apply target cycles");
        assert_eq!(err, vec![solver.find(a)]);
        assert_eq!(solver.find(a), solver.find(b));
    }

    // Case 2: `a` has `I32` -> decides alone, then `apply(a, b)` fires cleanly.
    {
        let mut solver = Solver::<Proto>::default();
        let trace = Trace::default();
        let [a, b] = [(); 2].map(|()| solver.variable());
        solver.below(a, Ty::I32);
        solver.bound(a, b);
        solver.apply(Map::Identity, a, b);

        assert_eq!(solver.solve(&trace), Ok(()));
        assert_eq!(solver.quotient(a), Some(&Ty::I32));
        assert_eq!(solver.quotient(b), Some(&Ty::I32));
    }
}

#[test]
fn s8_detects_direct_and_indirect_part_cycles() {
    // Direct recursive part: `v` has `below(v, Ref(v))`.
    {
        let mut solver = Solver::<Proto>::default();
        let trace = Trace::default();
        let v = solver.variable();
        solver.below(v, Ty::Ref(v));

        let err = solver.solve(&trace).expect_err("self-part must cycle");
        assert_eq!(err, vec![v]);
    }

    // Indirect part cycle: `v` has `Ref(p)`, `bound(v, u)`, and `apply(p, u)`.
    {
        let mut solver = Solver::<Proto>::default();
        let trace = Trace::default();
        let [v, u, p] = [(); 3].map(|()| solver.variable());
        solver.below(v, Ty::Ref(p));
        solver.bound(v, u);
        solver.apply(Map::Identity, p, u);

        let stuck: HashSet<ClassId> = solver
            .solve(&trace)
            .expect_err("part->apply->bound cycle must be reported")
            .into_iter()
            .collect();
        assert!(solver.quotient(v).is_some());
        assert_eq!(stuck, HashSet::from([u, p]));
    }
}

#[test]
fn semilattice_folding_joins_and_meets_each_constraint_once() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let x = solver.variable();
    solver.below(x, Ty::I32);
    solver.below(x, Ty::I32);
    solver.below(x, Ty::I32);
    solver.above(x, Dom::Any);
    solver.above(x, Dom::Int);
    solver.above(x, Dom::Exact(Box::new(Ty::I32)));

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.quotient(x), Some(&Ty::I32));
    let events = trace.events.borrow();
    assert_eq!(events.iter().filter(|e| *e == "join").count(), 2);
    assert_eq!(events.iter().filter(|e| *e == "meet").count(), 2);
}

#[test]
fn s4_next_expands_only_to_undecided_upper_neighbors_leaving_decided_upper_intact() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let decided_upper = solver.variable();
    solver.below(decided_upper, Ty::Top);
    assert_eq!(solver.solve(&trace), Ok(()));

    let [x, undecided_upper] = [(); 2].map(|()| solver.variable());
    // `within(Top)` yields `Dom::Any`, so `x` answers `Step::Next` and expands
    // only into `undecided_upper` (never pulling already-decided `decided_upper`).
    solver.bound(x, decided_upper);
    solver.bound(x, undecided_upper);
    solver.below(undecided_upper, Ty::U8);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.find(x), solver.find(undecided_upper));
    assert_ne!(solver.find(x), solver.find(decided_upper));
    assert_eq!(solver.quotient(decided_upper), Some(&Ty::Top));
    assert_eq!(solver.quotient(x), Some(&Ty::U8));
    assert_eq!(solver.quotient(undecided_upper), Some(&Ty::U8));
    assert!(trace.events.borrow().iter().any(|e| e == "within"));
}

#[test]
fn s2_part_created_during_join_waits_for_rest_of_bound_component() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [y, z, v1, v2, u, top, blocker] = [(); 7].map(|()| solver.variable());
    solver.below(z, Ty::I32);
    solver.below(v1, Ty::Ref(y));
    solver.below(v2, Ty::Ref(z));
    solver.bound(v1, u);
    solver.bound(v2, u);
    solver.bound(u, top);
    // Block `top` via an `apply` cycle on `blocker`.
    solver.apply(Map::Identity, blocker, blocker);
    solver.apply(Map::Identity, blocker, top);

    let stuck: HashSet<ClassId> = solver
        .solve(&trace)
        .expect_err("blocker cycle must block top and all parts of u's component")
        .into_iter()
        .collect();
    // `u` decided as `Ref(w)` (created inside `join`), while `top` stayed stuck.
    let Some(Ty::Ref(w)) = solver.quotient(u).cloned() else {
        panic!("u must have decided as Ref(w)");
    };
    // Because `top` in `u`'s bound-component is still undecided, `y`, `z`, and
    // the freshly created part `w` MUST ALL still be undecided!
    assert!(stuck.contains(&solver.find(top)));
    assert!(stuck.contains(&solver.find(y)));
    assert!(stuck.contains(&solver.find(z)));
    assert!(stuck.contains(&solver.find(w)));
}

#[test]
fn join_of_one_id_is_that_id_and_of_several_is_a_variable_above_them() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b] = [(); 2].map(|()| solver.variable());
    solver.below(a, Ty::I32);
    solver.below(b, Ty::I32);

    // One id, however often it is given: nothing is drawn.
    assert_eq!(solver.join_of([a]), a);
    assert_eq!(solver.join_of([a, a, a]), a);

    // Several: a fresh variable that each is bound below.
    let above = solver.join_of([a, b, a]);
    assert_ne!(above, a);
    assert_ne!(above, b);

    solver.solve(&trace).expect("every variable is decided");
    assert_eq!(solver.quotient(above), Some(&Ty::I32));
    assert_ne!(solver.find(above), solver.find(a));
    assert_ne!(solver.find(above), solver.find(b));
}

#[test]
#[should_panic(expected = "a variable is the join of at least one variable")]
fn join_of_nothing_is_no_variable() {
    let mut solver = Solver::<Proto>::default();
    let _ = solver.join_of([]);
}

// -- Nothing is drawn onto a decided variable ----------------------------------

/// Two variables, each decided as `i32`.
fn two_decided() -> (Solver<Proto>, ClassId, ClassId) {
    let mut solver = Solver::<Proto>::default();
    let [a, b] = [(); 2].map(|()| solver.variable());
    solver.below(a, Ty::I32);
    solver.below(b, Ty::I32);
    solver
        .solve(&Trace::default())
        .expect("every variable is decided");
    (solver, a, b)
}

#[test]
#[should_panic(expected = "a quotient is placed below")]
fn below_on_a_decided_variable_panics() {
    let (mut solver, a, _) = two_decided();
    solver.below(a, Ty::I32);
}

#[test]
#[should_panic(expected = "a domain is placed above")]
fn above_on_a_decided_variable_panics() {
    let (mut solver, a, _) = two_decided();
    solver.above(a, Dom::Any);
}

#[test]
#[should_panic(expected = "which are both decided")]
fn bound_between_two_decided_variables_panics() {
    let (mut solver, a, b) = two_decided();
    solver.bound(a, b);
}

#[test]
#[should_panic(expected = "an apply is drawn to")]
fn apply_to_a_decided_variable_panics() {
    let (mut solver, a, b) = two_decided();
    solver.apply(Map::Identity, a, b);
}

#[test]
#[should_panic(expected = "an expect is drawn to")]
fn expect_to_a_decided_variable_panics() {
    let (mut solver, a, b) = two_decided();
    solver.expect(Dem::Exact, a, b);
}

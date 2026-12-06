//! Tests for [`Solver`] covering rules S1–S9, the deciding of a
//! `bound`-connected component by layers, phase ordering, semilattice
//! folding, incremental solving, and cycle detection.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};

use super::*;
use crate::model::{Draw, Settled, Step, TypeModel};

// -- Test model: rich enough to exercise every TypeModel callback ------------

/// Variables at a place of a type, as a set: the order they are in is not
/// part of it.
#[derive(Debug, Clone)]
struct Ids(Vec<ClassId>);

impl Ids {
    fn one(id: ClassId) -> Self {
        Self(vec![id])
    }

    fn union(&self, other: &Self) -> Self {
        let mut ids = self.0.clone();
        for id in &other.0 {
            if !ids.contains(id) {
                ids.push(*id);
            }
        }
        Self(ids)
    }
}

impl PartialEq for Ids {
    fn eq(&self, other: &Self) -> bool {
        self.0.iter().all(|id| other.0.contains(id)) && other.0.iter().all(|id| self.0.contains(id))
    }
}

impl Eq for Ids {}

/// A type. A place of it holds the variables joined there.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Ty {
    I32,
    U8,
    Str,
    Ref(Ids),
    RefMut(Ids),
    Top,
    Conflict,
}

impl Ty {
    fn reference(id: ClassId) -> Self {
        Ty::Ref(Ids::one(id))
    }

    fn reference_mut(id: ClassId) -> Self {
        Ty::RefMut(Ids::one(id))
    }

    /// The variable at the one place of a decided reference.
    fn pointee(&self) -> Option<ClassId> {
        match self {
            Ty::Ref(Ids(ids)) | Ty::RefMut(Ids(ids)) if ids.len() == 1 => Some(ids[0]),
            _ => None,
        }
    }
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
    /// The join of every variable it is from.
    Join,
    /// The variable it is from is bound to what it is onto, on this side.
    Bound(Side),
}

/// What a variable read is to what an edge is onto.
#[derive(Debug, Clone, Copy)]
enum Side {
    /// Below it.
    Lower,
    /// Above it.
    Upper,
    /// Both: one type with it.
    Unify,
}

/// The one demand of a `settle`: what is below the references of a variable,
/// bound to what the edge is onto on the side it says.
#[derive(Debug, Clone, Copy)]
enum Dem {
    BelowReferences(Side),
}

#[derive(Default)]
struct Trace {
    events: RefCell<Vec<String>>,
    /// If true, a variable with nothing below it and nothing exact above it is
    /// decided as `Top` at once, instead of waiting for more of its component.
    decide_empty_immediately: bool,
    /// If true, `decide` always skips.
    always_skip: bool,
    /// If true, `decide` decides nothing.
    decide_nothing: bool,
    /// If true, a partition decided in a cut step is not committed.
    never_commit: bool,
    /// A variable whose visibility each step of deciding records.
    watch: Cell<Option<ClassId>>,
    /// If true, `settle` is always pending.
    settle_always_pending: bool,
    /// A variable `settle` says it is ready at, whatever it is asked of.
    settle_at: Cell<Option<ClassId>>,
}

impl Trace {
    fn record(&self, event: impl Into<String>) {
        self.events.borrow_mut().push(event.into());
    }

    fn events_starting(&self, prefix: &str) -> Vec<String> {
        self.events
            .borrow()
            .iter()
            .filter(|event| event.starts_with(prefix))
            .cloned()
            .collect()
    }
}

struct Proto;

/// The join of two types, which draws nothing.
fn join_ty(this: Ty, other: &Ty) -> Ty {
    if this == *other {
        return this;
    }
    match (this, other) {
        (Ty::Conflict, _) | (_, Ty::Conflict) => Ty::Conflict,
        (Ty::Top, _) | (_, Ty::Top) => Ty::Top,
        (Ty::Ref(y), Ty::Ref(z) | Ty::RefMut(z)) | (Ty::RefMut(y), Ty::Ref(z)) => {
            Ty::Ref(y.union(z))
        }
        (Ty::RefMut(y), Ty::RefMut(z)) => Ty::RefMut(y.union(z)),
        _ => Ty::Conflict,
    }
}

/// What a variable with `below` under it is, where `above` is over it.
fn check(below: Ty, above: Option<&Dom>) -> Ty {
    match above {
        None | Some(Dom::Any) => below,
        Some(Dom::Int) => match below {
            Ty::I32 | Ty::U8 => below,
            _ => Ty::Conflict,
        },
        Some(Dom::Exact(expected)) if below == **expected => below,
        Some(Dom::Exact(_) | Dom::Conflict) => Ty::Conflict,
    }
}

/// What a variable with nothing below it is, by what is above it alone, or
/// nothing where that does not say.
fn from_above(above: Option<&Dom>, trace: &Trace) -> Option<Ty> {
    match above {
        Some(Dom::Exact(expected)) => Some((**expected).clone()),
        Some(Dom::Conflict) => Some(Ty::Conflict),
        _ if trace.decide_empty_immediately => Some(Ty::Top),
        _ => None,
    }
}

/// What a variable with nothing below it and nothing above it that says is,
/// once nothing more is to be seen.
fn default(above: Option<&Dom>) -> Ty {
    match above {
        Some(Dom::Int) => Ty::I32,
        _ => Ty::Top,
    }
}

impl SemiLatticeJoin<Proto> for Ty {
    fn join(self, other: &Self, context: &Trace) -> Self {
        context.record("join");
        join_ty(self, other)
    }
}

impl SemiLatticeMeet<Proto> for Dom {
    fn meet(self, other: &Self, context: &Trace) -> Self {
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

    /// What `mapping` makes of the first variable is below the first it is
    /// onto; `Map::Join` makes the join of all of them.
    fn gather<D>(
        mapping: &Map,
        from: &[(ClassId, &Ty)],
        onto: &[ClassId],
        draw: &mut D,
        context: &Trace,
    ) where
        D: Draw<Self>,
    {
        context.record(format!("gather:{mapping:?}:{}", from.len()));
        let (read, lower) = from[0];
        if let Map::Bound(side) = mapping {
            match side {
                Side::Lower => draw.bound(read, onto[0]),
                Side::Upper => draw.bound(onto[0], read),
                Side::Unify => draw.unify(read, onto[0]),
            }
            return;
        }
        let made = match mapping {
            Map::Identity => lower.clone(),
            Map::ToU8 => Ty::U8,
            Map::WrapRef => {
                let p = draw.variable();
                draw.below(p, lower.clone());
                Ty::reference(p)
            }
            Map::Join => from[1..]
                .iter()
                .fold(lower.clone(), |joined, (_, other)| join_ty(joined, other)),
            Map::Bound(_) => unreachable!("a bound is drawn above"),
        };
        draw.below(onto[0], made);
    }

    /// Settled at what is below the references of `of`, bound on the side
    /// the demand says: pending on a reference's pointee while that is not
    /// decided.
    fn settle(
        demand: &Dem,
        from: &[ClassId],
        decided: &Decided<'_, Self>,
        context: &Trace,
    ) -> Settled<Self> {
        let of = from[0];
        context.record("settle");
        let unread = from
            .iter()
            .filter(|source| decided.quotient(**source).is_none());
        context.record(format!("settle-unread:{}", unread.count()));
        if context.settle_always_pending {
            return Settled::Pending;
        }
        let Dem::BelowReferences(side) = *demand;
        let ready = |at: ClassId| Settled::Ready {
            mapping: Map::Bound(side),
            from: vec![at],
        };
        if let Some(at) = context.settle_at.get() {
            return ready(at);
        }
        let mut at = of;
        loop {
            let Some(ty) = decided.quotient(at) else {
                return Settled::Pending;
            };
            match ty.pointee() {
                Some(pointee) => at = pointee,
                None => return ready(at),
            }
        }
    }

    /// Each variable observed is what is below it, with what is decided for
    /// the observed ones below it; one that nothing below says anything of
    /// is of the partition of each observed one it is below, and is what is
    /// joined below the partition. Where one is still nothing, it skips, and
    /// at the last layer it is the default of what is above it.
    fn decide<'c, D>(prefix: &Prefix<'c, Self>, draw: &mut D, context: &Trace) -> Step<'c, Self>
    where
        D: Draw<Self>,
    {
        let pending: Vec<Observed<'c>> = prefix.undecided().collect();
        context.record(format!("decide:{}:{}", pending.len(), prefix.is_last()));
        if let Some(watched) = context.watch.get() {
            context.record(format!(
                "watch:{}:{}",
                prefix.find(watched).is_some(),
                prefix.quotient(watched).is_some()
            ));
        }
        if context.always_skip {
            return Step::Skip;
        }
        if context.decide_nothing {
            return Step::Decide(Vec::new());
        }

        // Upward: what is below each, lower ones first.
        let mut decided: HashMap<Observed<'c>, Ty> = HashMap::new();
        for &variable in &pending {
            let joined = prefix.joined(variable);
            let mut below = joined.below.clone();
            for lower in prefix.lowers(variable) {
                if let Some(of_lower) = decided.get(&lower) {
                    below = Some(match below {
                        None => of_lower.clone(),
                        Some(below) => join_ty(below, of_lower),
                    });
                }
            }
            let above = joined.above.as_ref();
            let quotient = match below {
                Some(below) => Some(check(below, above)),
                None => from_above(above, context),
            };
            if let Some(quotient) = quotient {
                decided.insert(variable, quotient);
            }
        }
        // Tied from below: a variable that nothing below says anything of is
        // of the partition of each observed variable it is below, which finds
        // it among what is below it; and is what is joined below the
        // partition.
        let at: HashMap<Observed<'c>, usize> = pending
            .iter()
            .enumerate()
            .map(|(index, variable)| (*variable, index))
            .collect();
        let mut partition: Vec<usize> = (0..pending.len()).collect();
        fn root(partition: &mut [usize], mut index: usize) -> usize {
            while partition[index] != index {
                index = partition[index];
            }
            index
        }
        for (index, variable) in pending.iter().enumerate() {
            for lower in prefix.lowers(*variable) {
                if !decided.contains_key(&lower) {
                    let (a, b) = (
                        root(&mut partition, at[&lower]),
                        root(&mut partition, index),
                    );
                    partition[a] = b;
                }
            }
        }
        let mut joined_below: HashMap<usize, Ty> = HashMap::new();
        for (index, variable) in pending.iter().enumerate() {
            let Some(value) = decided.get(variable) else {
                continue;
            };
            let of = root(&mut partition, index);
            let joined = match joined_below.remove(&of) {
                None => value.clone(),
                Some(joined) => join_ty(joined, value),
            };
            joined_below.insert(of, joined);
        }
        for (index, variable) in pending.iter().enumerate() {
            if decided.contains_key(variable) {
                continue;
            }
            let of = root(&mut partition, index);
            if let Some(value) = joined_below.get(&of) {
                let quotient = check(value.clone(), prefix.joined(*variable).above.as_ref());
                decided.insert(*variable, quotient);
            }
        }
        if decided.len() < pending.len() {
            if !prefix.is_last() {
                return Step::Skip;
            }
            // Nothing more is to be seen: a default, lower ones first.
            for &variable in &pending {
                if decided.contains_key(&variable) {
                    continue;
                }
                let mut below: Option<Ty> = None;
                for lower in prefix.lowers(variable) {
                    if let Some(of_lower) = decided.get(&lower) {
                        below = Some(match below {
                            None => of_lower.clone(),
                            Some(below) => join_ty(below, of_lower),
                        });
                    }
                }
                let above = prefix.joined(variable).above.as_ref();
                let quotient = match below {
                    Some(below) => check(below, above),
                    None => default(above),
                };
                decided.insert(variable, quotient);
            }
        }
        // One variable at the place of a reference: a hole above those
        // joined there, and below them too where the reference is mutable.
        let decided = pending
            .into_iter()
            .map(|variable| {
                let quotient = decided.remove(&variable).expect("every one is decided");
                let quotient = match quotient {
                    Ty::Ref(Ids(ids)) if ids.len() > 1 => Ty::reference(draw.join_of(ids)),
                    Ty::RefMut(Ids(ids)) if ids.len() > 1 => {
                        Ty::reference_mut(draw.bound_between(ids.clone(), ids))
                    }
                    other => other,
                };
                (variable, quotient)
            })
            .collect();
        // A step of some classes of a component only commits its partition.
        if prefix.is_cut() && !context.never_commit {
            Step::Commit(decided)
        } else {
            Step::Decide(decided)
        }
    }

    fn parts(quotient: &Ty) -> impl Iterator<Item = ClassId> {
        let parts: Vec<ClassId> = match quotient {
            Ty::Ref(Ids(ids)) | Ty::RefMut(Ids(ids)) => ids.clone(),
            Ty::I32 | Ty::U8 | Ty::Str | Ty::Top | Ty::Conflict => Vec::new(),
        };
        parts.into_iter()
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

// -- S3: a component decided by layers, its classes kept apart --------------

/// `a ≤ b ≤ c`, with `Str` below `c` alone: the model sees `a`, then `a` and
/// `b`, and skips, as neither says what it is; at `c`, the last layer, it
/// decides all three. Nothing is merged.
#[test]
fn s3_skip_observes_one_layer_more_and_a_chain_is_decided_by_its_top_unmerged() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b, c] = [(); 3].map(|()| solver.variable());
    solver.bound(a, b);
    solver.bound(b, c);
    solver.below(c, Ty::Str);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(
        trace.events_starting("decide"),
        ["decide:1:false", "decide:2:false", "decide:3:true"]
    );
    assert_ne!(solver.find(a), solver.find(b));
    assert_ne!(solver.find(b), solver.find(c));
    for v in [a, b, c] {
        assert_eq!(solver.quotient(v), Some(&Ty::Str));
    }
}

/// `a ≤ b ≤ c`, with `U8` below `a`: each layer is decided as it is
/// observed, and the next is observed with what was decided below it.
#[test]
fn s3_a_partition_cut_early_is_given_to_the_next_layer() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b, c] = [(); 3].map(|()| solver.variable());
    solver.below(a, Ty::U8);
    solver.bound(a, b);
    solver.bound(b, c);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(
        trace.events_starting("decide"),
        ["decide:1:false", "decide:1:false", "decide:1:true"]
    );
    for v in [a, b, c] {
        assert_eq!(solver.quotient(v), Some(&Ty::U8));
    }
}

/// A class of the component not observed yet is not found, and has no
/// quotient, though something is placed below it.
#[test]
fn s3_a_class_not_observed_yet_is_not_seen() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b, c] = [(); 3].map(|()| solver.variable());
    solver.bound(a, b);
    solver.bound(b, c);
    solver.below(c, Ty::Str);
    trace.watch.set(Some(c));

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(
        trace.events_starting("watch"),
        ["watch:false:false", "watch:false:false", "watch:true:false"]
    );
}

#[test]
fn s3_nothing_to_say_at_the_last_layer_is_the_default_of_what_is_above() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b, c] = [(); 3].map(|()| solver.variable());
    solver.above(a, Dom::Int);
    solver.bound(a, b);
    solver.bound(b, c);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_ne!(solver.find(a), solver.find(b));
    for v in [a, b, c] {
        assert_eq!(solver.quotient(v), Some(&Ty::I32));
    }
}

/// The order classes are made in, and so the order within a layer, does not
/// change what they are decided as.
#[test]
fn s3_diamond_with_one_decided_and_one_hole_branch_is_confluent() {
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
        assert_ne!(solver.find(hole), solver.find(upper));
        assert_ne!(solver.find(concrete), solver.find(upper));
        assert_eq!(solver.quotient(concrete), Some(&Ty::U8));
        assert_eq!(solver.quotient(hole), Some(&Ty::U8));
        assert_eq!(solver.quotient(upper), Some(&Ty::U8));
    }
}

#[test]
fn s3_two_hole_branches_take_what_their_shared_upper_is() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [x, y, u] = [(); 3].map(|()| solver.variable());
    solver.above(x, Dom::Int);
    solver.below(u, Ty::U8);
    solver.bound(x, u);
    solver.bound(y, u);

    assert_eq!(solver.solve(&trace), Ok(()));
    for v in [x, y, u] {
        assert_eq!(solver.quotient(v), Some(&Ty::U8));
    }
    assert_ne!(solver.find(x), solver.find(u));
    assert_ne!(solver.find(y), solver.find(u));
}

#[test]
fn s3_a_hole_below_two_uppers_takes_the_one_that_says() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [x, u1, u2] = [(); 3].map(|()| solver.variable());
    solver.bound(x, u1);
    solver.bound(x, u2);
    solver.below(u1, Ty::I32);
    solver.above(u2, Dom::Int);

    assert_eq!(solver.solve(&trace), Ok(()));
    for v in [x, u1, u2] {
        assert_eq!(solver.quotient(v), Some(&Ty::I32));
    }
}

/// Two branches that cross in one component: each class is what is below it,
/// and the class nothing bounds is `Top`. Nothing waits for anything.
#[test]
fn s3_interlocked_branches_in_one_component_decide_each_by_what_is_below() {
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
    for v in [p1, x1] {
        assert_eq!(solver.quotient(v), Some(&Ty::I32));
    }
    for v in [p2, x2, y1, y2] {
        assert_eq!(solver.quotient(v), Some(&Ty::Top));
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
    // `a` is decided at its own layer, before `b` is observed.
    assert_eq!(
        trace.events_starting("decide"),
        ["decide:1:false", "decide:1:true"]
    );
    assert_ne!(solver.find(a), solver.find(b));
    assert_eq!(solver.quotient(a), Some(&Ty::Top));
    assert_eq!(solver.quotient(b), Some(&Ty::Top));
}

#[test]
#[should_panic(expected = "a component is skipped at its last layer")]
fn s3_skipping_at_the_last_layer_panics() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace {
        always_skip: true,
        ..Trace::default()
    };
    let [a, b] = [(); 2].map(|()| solver.variable());
    solver.bound(a, b);
    let _ = solver.solve(&trace);
}

#[test]
#[should_panic(expected = "a class observed and undecided is not decided")]
fn s3_deciding_fewer_than_every_class_observed_panics() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace {
        decide_nothing: true,
        ..Trace::default()
    };
    let _ = solver.variable();
    let _ = solver.solve(&trace);
}

// -- S2 & S7: parts and phase ordering (§11 examples) ------------------------

/// `&y ⊔ &z` is connected as `&w` with `y, z ≤ w` once `u` is decided.
/// Neither `y` nor `z` is decided before `{v1, v2, u}` is.
#[test]
fn s2_s7_shared_ref_join_draws_next_phase_bounds_before_parts_solve() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [y, z, v1, v2, u] = [(); 5].map(|()| solver.variable());
    // `y` is a hole (would be `Top` if solved alone), `z` is `I32`.
    solver.below(z, Ty::I32);
    solver.below(v1, Ty::reference(y));
    solver.below(v2, Ty::reference(z));
    solver.bound(v1, u);
    solver.bound(v2, u);

    assert_eq!(solver.solve(&trace), Ok(()));
    let Some(w) = solver.quotient(u).and_then(Ty::pointee) else {
        panic!("expected u to decide as a reference to one variable");
    };
    assert_ne!(solver.find(w), solver.find(y));
    assert_eq!(solver.quotient(z), Some(&Ty::I32));
    assert_eq!(solver.quotient(w), Some(&Ty::I32));
    // `y` takes what `w` above it is, instead of `Top`.
    assert_eq!(solver.quotient(y), Some(&Ty::I32));
}

/// `&mut y ⊔ &mut z` is connected with a variable below and above both, so
/// `{y, z}` collapse into one class with `I32` (S1).
#[test]
fn s2_s7_mut_ref_join_draws_mutual_bounds_on_parts_for_next_phase() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [y, z, v1, v2, u] = [(); 5].map(|()| solver.variable());
    solver.below(z, Ty::I32);
    solver.below(v1, Ty::reference_mut(y));
    solver.below(v2, Ty::reference_mut(z));
    solver.bound(v1, u);
    solver.bound(v2, u);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.find(y), solver.find(z));
    assert_eq!(solver.quotient(y), Some(&Ty::I32));
    assert_eq!(solver.quotient(z), Some(&Ty::I32));
}

/// S9, S10: `p` is a part of `x`, whose component `{x, v, w}` waits for
/// `w`'s incoming `gather`, which never comes. `x` and `v` wait for nothing
/// and are said, so they are decided, and what is left is `w` alone. The
/// model commits what it decides so, and `p`, a part of what `x` is, is
/// scheduled: it waits no more for `w`, which has what `x` is.
#[test]
fn s9_s10_what_is_below_what_waits_is_decided_and_its_parts_wait_no_more() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [p, x, v, w, trigger] = [(); 5].map(|()| solver.variable());
    solver.below(x, Ty::reference(p));
    solver.bound(x, v);
    solver.bound(x, w);
    solver.gather(Map::Identity, [trigger], [trigger]);
    solver.gather(Map::Identity, [trigger], [w]);

    let stuck: HashSet<ClassId> = solver
        .solve(&trace)
        .expect_err("the trigger waits for itself, and w for it")
        .into_iter()
        .collect();
    assert_eq!(stuck, HashSet::from([w, trigger]));
    assert!(matches!(solver.quotient(x), Some(Ty::Ref(_))));
    assert!(matches!(solver.quotient(v), Some(Ty::Ref(_))));
    assert!(solver.quotient(p).is_some());
}

#[test]
fn s2_part_owned_by_two_components_waits_for_both_and_handles_merge() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [p, v1, v2, u1, u2] = [(); 5].map(|()| solver.variable());
    solver.below(v1, Ty::reference(p));
    solver.below(v2, Ty::reference(p));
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
    solver.below(mid1, Ty::reference_mut(inner1));
    solver.below(mid2, Ty::reference_mut(inner2));
    solver.below(outer1, Ty::reference_mut(mid1));
    solver.below(outer2, Ty::reference_mut(mid2));
    solver.bound(outer1, join_outer);
    solver.bound(outer2, join_outer);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.find(mid1), solver.find(mid2));
    assert_eq!(solver.find(inner1), solver.find(inner2));
    assert_eq!(solver.quotient(inner1), Some(&Ty::I32));
}

/// S9, S10: `top` waits for a `gather` that never comes, and `{v1, v2, u}`
/// below it are decided and committed. Their parts are scheduled once
/// nothing else can be decided: so after `u` is decided and has connected
/// them, `y, z ≤ w`. They are decided together, and `y` takes what `w` above
/// it is.
#[test]
fn s9_s10_parts_connected_below_what_waits_are_decided_together() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [y, z, v1, v2, u, top, blocker] = [(); 7].map(|()| solver.variable());
    solver.below(z, Ty::I32);
    solver.below(v1, Ty::reference(y));
    solver.below(v2, Ty::reference(z));
    solver.bound(v1, u);
    solver.bound(v2, u);
    solver.bound(u, top);
    solver.gather(Map::Identity, [blocker], [blocker]);
    solver.gather(Map::Identity, [blocker], [top]);

    let stuck: HashSet<ClassId> = solver
        .solve(&trace)
        .expect_err("the blocker waits for itself, and top for it")
        .into_iter()
        .collect();
    assert_eq!(stuck, HashSet::from([top, blocker]));
    assert_eq!(solver.quotient(z), Some(&Ty::I32));
    assert_eq!(solver.quotient(y), Some(&Ty::I32));
}

/// S10: a partition that is decided in such a step and not committed has
/// its parts wait as any do: `p` waits for `w`, which has what `x` is, and
/// `w` waits for ever.
#[test]
fn s10_the_parts_of_what_is_not_committed_wait_for_what_has_it() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace {
        never_commit: true,
        ..Trace::default()
    };
    let [p, x, v, w, trigger] = [(); 5].map(|()| solver.variable());
    solver.below(x, Ty::reference(p));
    solver.bound(x, v);
    solver.bound(x, w);
    solver.gather(Map::Identity, [trigger], [trigger]);
    solver.gather(Map::Identity, [trigger], [w]);

    let stuck: HashSet<ClassId> = solver
        .solve(&trace)
        .expect_err("the trigger waits for itself, w for it, and p for w")
        .into_iter()
        .collect();
    assert_eq!(stuck, HashSet::from([p, w, trigger]));
    assert!(matches!(solver.quotient(x), Some(Ty::Ref(_))));
}

/// S9: `c` has `&p`, and `p` is of `c`'s component by way of `a` alone: `a ≤
/// c`, `a ≤ u`, `p ≤ u`. So `p` waits for the component it is of. `a` is said
/// and waits for nothing: it is decided, and what is left is `{c}` and
/// `{u, p}`, connected no more. `c` is decided, then `p`, then `u`.
#[test]
fn s9_a_component_is_split_by_a_decided_class_that_connected_it() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, c, u, p] = [(); 4].map(|()| solver.variable());
    solver.below(a, Ty::U8);
    solver.below(c, Ty::reference(p));
    solver.below(p, Ty::I32);
    solver.bound(a, c);
    solver.bound(a, u);
    solver.bound(p, u);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.quotient(a), Some(&Ty::U8));
    assert_eq!(solver.quotient(p), Some(&Ty::I32));
}

// -- S6 (`gather`) --------------------------------------------------------------

#[test]
fn s6_gather_of_one_puts_what_it_makes_below_and_keeps_distinct_classes() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [src, mid] = [(); 2].map(|()| solver.variable());
    solver.below(src, Ty::U8);
    solver.gather(Map::Identity, [src], [mid]);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_ne!(solver.find(src), solver.find(mid));
    assert_eq!(solver.quotient(src), Some(&Ty::U8));
    assert_eq!(solver.quotient(mid), Some(&Ty::U8));
}

#[test]
fn s6_gather_can_draw_new_variables_for_later_phases() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [src, wrapped] = [(); 2].map(|()| solver.variable());
    solver.below(src, Ty::Str);
    solver.gather(Map::WrapRef, [src], [wrapped]);

    assert_eq!(solver.solve(&trace), Ok(()));
    let Some(inner) = solver.quotient(wrapped).and_then(Ty::pointee) else {
        panic!("expected wrapped to be a reference to one variable");
    };
    assert_eq!(solver.quotient(inner), Some(&Ty::Str));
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
    solver.gather(Map::ToU8, [a], [c]);
    solver.settle(Dem::BelowReferences(Side::Lower), [a], d);
    assert_eq!(solver.solve(&trace), Ok(()));

    assert_eq!(solver.quotient(b), Some(&Ty::I32));
    assert_eq!(solver.quotient(c), Some(&Ty::U8));
    assert_eq!(solver.quotient(d), Some(&Ty::I32));
}

// -- S8 / Argument A.6: cycle detection --------------------------------------

#[test]
fn s8_detects_gather_and_settle_self_loops() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b, ok] = [(); 3].map(|()| solver.variable());
    solver.gather(Map::Identity, [a], [a]);
    solver.settle(Dem::BelowReferences(Side::Lower), [b], b);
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
fn s8_detects_mutual_gather_settle_cycle() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b] = [(); 2].map(|()| solver.variable());
    // `b` waits for `a` via gather, and `a` waits for `b` via settle.
    solver.gather(Map::Identity, [a], [b]);
    solver.settle(Dem::BelowReferences(Side::Lower), [b], a);

    let stuck: HashSet<ClassId> = solver
        .solve(&trace)
        .expect_err("gather+settle cycle must be reported")
        .into_iter()
        .collect();
    assert_eq!(stuck, HashSet::from([a, b]));
}

/// `a ≤ b` and `gather(a, b)`: `b` waits for the `gather`, which waits for `a`
/// to be decided, which is with `b`, in one step of their component.
#[test]
fn s8_a_gather_between_classes_of_one_component_waits_for_ever() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b] = [(); 2].map(|()| solver.variable());
    solver.bound(a, b);
    solver.gather(Map::Identity, [a], [b]);

    let stuck: HashSet<ClassId> = solver
        .solve(&trace)
        .expect_err("a gather within one component cycles")
        .into_iter()
        .collect();
    assert_eq!(stuck, HashSet::from([a, b]));
}

#[test]
fn s8_detects_direct_and_indirect_part_cycles() {
    // Direct recursive part: `v` has `below(v, &v)`.
    {
        let mut solver = Solver::<Proto>::default();
        let trace = Trace::default();
        let v = solver.variable();
        solver.below(v, Ty::reference(v));

        let err = solver.solve(&trace).expect_err("self-part must cycle");
        assert_eq!(err, vec![v]);
    }

    // Indirect recursive part: `v` has `&p`, and `bound(v, p)`: `p` is of
    // the component of `v`, which has it as a part by no class below it.
    {
        let mut solver = Solver::<Proto>::default();
        let trace = Trace::default();
        let [v, p] = [(); 2].map(|()| solver.variable());
        solver.below(v, Ty::reference(p));
        solver.bound(v, p);

        let stuck: HashSet<ClassId> = solver
            .solve(&trace)
            .expect_err("a part above its owner must cycle")
            .into_iter()
            .collect();
        assert_eq!(stuck, HashSet::from([v, p]));
    }
}

/// S9, S10: `v` has `&p`, `bound(v, u)`, and `gather(p, u)`: `u` waits for
/// `p`, which waits for the component of `v` and `u`. `v` waits for nothing:
/// it is decided and committed, and `p`, a part of what it is, is scheduled.
/// Nothing of these is a part of itself.
#[test]
fn s9_s10_a_part_that_what_is_above_its_owner_waits_for_is_decided() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [v, u, p] = [(); 3].map(|()| solver.variable());
    solver.below(v, Ty::reference(p));
    solver.below(p, Ty::U8);
    solver.bound(v, u);
    solver.gather(Map::Identity, [p], [u]);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert!(matches!(solver.quotient(v), Some(Ty::Ref(_))));
    assert_eq!(solver.quotient(p), Some(&Ty::U8));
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
#[should_panic(expected = "which is decided")]
fn bound_between_two_decided_variables_panics() {
    let (mut solver, a, b) = two_decided();
    solver.bound(a, b);
}

#[test]
#[should_panic(expected = "a gather is drawn onto")]
fn gather_onto_a_decided_variable_panics() {
    let (mut solver, a, b) = two_decided();
    solver.gather(Map::Identity, [a], [b]);
}

#[test]
#[should_panic(expected = "a settle is drawn onto")]
fn settle_onto_a_decided_variable_panics() {
    let (mut solver, a, b) = two_decided();
    solver.settle(Dem::BelowReferences(Side::Lower), [a], b);
}

// -- `settle` ------------------------------------------------------------------------

/// `&&u8`: the variable `settle` is onto waits until what is below both
/// references is decided, and is above it.
#[test]
fn settle_waits_for_what_is_below_the_references_and_binds_it_below_the_target() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [byte, inner, outer, target] = [(); 4].map(|()| solver.variable());
    solver.below(byte, Ty::U8);
    solver.below(inner, Ty::reference(byte));
    solver.below(outer, Ty::reference(inner));
    solver.settle(Dem::BelowReferences(Side::Lower), [outer], target);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.quotient(target), Some(&Ty::U8));
    assert_ne!(solver.find(target), solver.find(byte));
    // Asked once for each layer it could read no further than.
    let asked = trace
        .events
        .borrow()
        .iter()
        .filter(|event| *event == "settle")
        .count();
    assert_eq!(asked, 3);
}

/// Drawn as an upper bound, what is found is above the target: the target
/// is decided against it, and what is found is as it was.
#[test]
fn settle_upper_binds_what_is_found_above_the_target() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [byte, outer, target] = [(); 3].map(|()| solver.variable());
    solver.below(byte, Ty::U8);
    solver.below(outer, Ty::reference(byte));
    solver.settle(Dem::BelowReferences(Side::Upper), [outer], target);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.quotient(byte), Some(&Ty::U8));
    assert!(solver.quotient(target).is_some());
    assert_ne!(solver.find(target), solver.find(byte));
}

/// Drawn both ways, the target is what is found: what is found is below it,
/// and it is decided against what is found above it.
#[test]
fn settle_unify_makes_the_target_what_is_found() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [byte, outer, target] = [(); 3].map(|()| solver.variable());
    solver.below(byte, Ty::U8);
    solver.below(outer, Ty::reference(byte));
    solver.settle(Dem::BelowReferences(Side::Unify), [outer], target);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.quotient(target), Some(&Ty::U8));
    assert_eq!(solver.quotient(byte), Some(&Ty::U8));
}

/// What is not a reference is settled at itself, at once.
#[test]
fn settle_of_what_is_no_reference_is_ready_at_once() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [byte, target] = [(); 2].map(|()| solver.variable());
    solver.below(byte, Ty::U8);
    solver.settle(Dem::BelowReferences(Side::Lower), [byte], target);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.quotient(target), Some(&Ty::U8));
}

/// Once the variable and every part of it are decided, there is nothing more
/// to wait for: a model that is still pending is stopped.
#[test]
#[should_panic(expected = "is pending, and all of it is decided")]
fn settle_pending_on_what_is_all_decided_panics() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace {
        settle_always_pending: true,
        ..Trace::default()
    };
    let [byte, target] = [(); 2].map(|()| solver.variable());
    solver.below(byte, Ty::U8);
    solver.settle(Dem::BelowReferences(Side::Lower), [byte], target);
    let _ = solver.solve(&trace);
}

/// A model may be ready at the variable it is asked of or at a part of it,
/// and at nothing else.
#[test]
#[should_panic(expected = "which is neither it nor a part of it")]
fn settle_ready_at_what_is_no_part_of_the_variable_panics() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [byte, other, target] = [(); 3].map(|()| solver.variable());
    solver.below(byte, Ty::U8);
    solver.below(other, Ty::Str);
    trace.settle_at.set(Some(other));
    solver.settle(Dem::BelowReferences(Side::Lower), [byte], target);
    let _ = solver.solve(&trace);
}

/// A settle from several variables is first asked once each is decided, as
/// a gather is: `later` is decided by a gather from `byte`, after it, and
/// the settle is asked once, with no variable it is from undecided.
#[test]
fn settle_from_several_is_asked_once_each_is_decided() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [byte, later, target] = [(); 3].map(|()| solver.variable());
    solver.below(byte, Ty::U8);
    solver.gather(Map::WrapRef, [byte], [later]);
    solver.settle(Dem::BelowReferences(Side::Lower), [byte, later], target);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.quotient(target), Some(&Ty::U8));
    assert_eq!(trace.events_starting("settle-unread"), ["settle-unread:0"]);
}

// -- `gather` of several ----------------------------------------------------------------

/// A `gather` of several variables is evaluated once, when the last of them
/// is decided, and the model is given what each is at once, in the order
/// they were given.
#[test]
fn gather_of_several_is_evaluated_once_with_what_each_is() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, b, held, target] = [(); 4].map(|()| solver.variable());
    solver.below(a, Ty::U8);
    // `b` is decided after `held`, which is decided after `a`.
    solver.below(held, Ty::Str);
    solver.gather(Map::ToU8, [held], [b]);
    solver.gather(Map::Join, [a, b], [target]);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.quotient(target), Some(&Ty::U8));
    assert_eq!(trace.events_starting("gather:Join"), ["gather:Join:2"]);
}

/// Every variable a `gather` is onto waits for it, whichever it draws onto.
#[test]
fn every_variable_a_gather_is_onto_waits_for_it() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [source, first, second] = [(); 3].map(|()| solver.variable());
    // `source` is never decided: it waits for itself.
    solver.gather(Map::Identity, [source], [source]);
    solver.gather(Map::Identity, [source], [first, second]);

    let stuck: HashSet<ClassId> = solver
        .solve(&trace)
        .expect_err("what the gather is onto waits")
        .into_iter()
        .collect();
    assert_eq!(stuck, HashSet::from([source, first, second]));
}

/// A variable given twice to a `gather` is two of what it is from.
#[test]
fn a_variable_given_twice_to_a_gather_is_read_twice() {
    let mut solver = Solver::<Proto>::default();
    let trace = Trace::default();
    let [a, target] = [(); 2].map(|()| solver.variable());
    solver.below(a, Ty::U8);
    solver.gather(Map::Join, [a, a], [target]);

    assert_eq!(solver.solve(&trace), Ok(()));
    assert_eq!(solver.quotient(target), Some(&Ty::U8));
    assert_eq!(trace.events_starting("gather:Join"), ["gather:Join:2"]);
}

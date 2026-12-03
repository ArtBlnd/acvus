//! `Lift` over a small type system: the laws it carries over, cases drawn
//! by hand, and random graphs drawn in shuffled orders.

use std::collections::BTreeSet;

use super::*;
use crate::graph::Graph;
use crate::solver::Solver;
use crate::system::{Range, Rule, Rules, Shape, Stepped};

/// Scalars, references, records and pairs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum C {
    U8,
    U16,
    Str,
    Ref,
    Record,
    /// Both places invariant, as a function's are.
    Pair,
    /// A function of this many parameters: its places are invariant.
    Fn(usize),
    /// What a call did, with the variables it bounds as its places: what
    /// holds them until it has bound them.
    Call,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum I {
    Unit,
    Ref { is_mut: bool },
    Fields(BTreeSet<&'static str>),
    Steps(BTreeSet<&'static str>),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum P {
    Referent,
    Field(&'static str),
    First,
    Second,
    Param(usize),
    Result,
    Arg(usize),
}

impl Constructor for C {
    type Index = I;
    type Place = P;

    fn join(&self, a: &I, b: &I) -> I {
        match (a, b) {
            (I::Ref { is_mut: a }, I::Ref { is_mut: b }) => I::Ref { is_mut: *a && *b },
            (I::Fields(a), I::Fields(b)) => I::Fields(a | b),
            (I::Steps(a), I::Steps(b)) => I::Steps(a | b),
            _ => a.clone(),
        }
    }

    fn meet(&self, a: &I, b: &I) -> I {
        match (a, b) {
            (I::Ref { is_mut: a }, I::Ref { is_mut: b }) => I::Ref { is_mut: *a || *b },
            (I::Fields(a), I::Fields(b)) => I::Fields(a & b),
            (I::Steps(a), I::Steps(b)) => I::Steps(a & b),
            _ => a.clone(),
        }
    }

    fn variance(&self, index: &I, _: &P) -> Variance {
        match (self, index) {
            (C::Ref, I::Ref { is_mut: true }) | (C::Pair | C::Fn(_), _) => Variance::Invariant,
            _ => Variance::Covariant,
        }
    }

    fn stacked(&self, _: &I) -> Option<P> {
        (*self == C::Ref).then_some(P::Referent)
    }
}

/// Integer literals: `Int` may be either width and is `U16` by default,
/// `Byte` may be `U8` alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum R {
    Int,
    Byte,
}

impl Range for R {
    type Constructor = C;

    fn meet(&self, other: &R) -> Option<R> {
        Some(if *self == R::Int { *other } else { R::Byte })
    }

    fn contains(&self, constructor: &C) -> bool {
        match self {
            R::Int => matches!(constructor, C::U8 | C::U16),
            R::Byte => *constructor == C::U8,
        }
    }

    fn default(&self) -> Option<(C, I)> {
        match self {
            R::Int => Some((C::U16, I::Unit)),
            R::Byte => Some((C::U8, I::Unit)),
        }
    }
}

/// The one rule: a call of a function of this many parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Op {
    Call { arity: usize },
}

/// What a call is given: its arguments and its result.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Operand {
    Arg(usize),
    Result,
}

impl Rule for Op {
    type Constructor = C;
    type Operand = Operand;

    fn step<Rs>(
        &self,
        layer: Shape<'_, C>,
        operands: &BTreeMap<Operand, ClassId>,
        rules: &mut Rs,
    ) -> Stepped<C>
    where
        Rs: Rules<Self>,
    {
        let Op::Call { arity } = self;
        if *layer.constructor != C::Fn(*arity) {
            return Stepped::Error;
        }
        // The parameters and the result are of the function's phase: the
        // call takes what they are across it.
        for at in 0..*arity {
            rules.expect(operands[&Operand::Arg(at)], layer.places[&P::Param(at)]);
        }
        rules.apply(layer.places[&P::Result], operands[&Operand::Result]);
        Stepped::Is {
            constructor: C::Call,
            index: I::Steps(BTreeSet::from(["called"])),
            places: BTreeMap::new(),
        }
    }
}

pub(super) struct Small;

impl TypeSystem for Small {
    type Constructor = C;
    type Range = R;
    type Rule = Op;
}

type Model = Lift<Small>;

// -- Drawing -------------------------------------------------------------------

fn value(solver: &mut Solver<Model>, layer: Layer<Small>) -> ClassId {
    let id = solver.variable();
    solver.below(id, Quotient::of_layer(layer));
    id
}

/// A variable whose type is written: at least and at most `layer`.
fn written(solver: &mut Solver<Model>, layer: Layer<Small>) -> ClassId {
    let id = solver.variable();
    solver.below(id, Quotient::of_layer(layer.clone()));
    solver.above(id, Domain::Within(layer));
    id
}

/// A literal: a variable with nothing below it, within `range`.
fn literal(solver: &mut Solver<Model>, range: R) -> ClassId {
    let id = solver.variable();
    solver.above(id, Domain::Range(range));
    id
}

/// An expression whose type is `!`: at least and at most `!`, as any written
/// type.
fn never(solver: &mut Solver<Model>) -> ClassId {
    let id = solver.variable();
    solver.below(id, Quotient::never());
    solver.above(id, Domain::Bottom);
    id
}

pub(super) fn scalar(c: C) -> Layer<Small> {
    Layer::new(c, I::Unit, [])
}

pub(super) fn reference(is_mut: bool, referent: ClassId) -> Layer<Small> {
    Layer::new(C::Ref, I::Ref { is_mut }, [(P::Referent, referent)])
}

pub(super) fn record(fields: &[(&'static str, ClassId)]) -> Layer<Small> {
    let names = fields.iter().map(|(name, _)| *name).collect();
    let places = fields.iter().map(|(name, id)| (P::Field(name), *id));
    Layer::new(C::Record, I::Fields(names), places)
}

pub(super) fn pair(first: ClassId, second: ClassId) -> Layer<Small> {
    Layer::new(C::Pair, I::Unit, [(P::First, first), (P::Second, second)])
}

fn function(params: &[ClassId], result: ClassId) -> Layer<Small> {
    let places = params
        .iter()
        .enumerate()
        .map(|(at, param)| (P::Param(at), *param))
        .chain([(P::Result, result)]);
    Layer::new(C::Fn(params.len()), I::Unit, places)
}

/// `function(args…)`, drawn as a program draws a call: a variable `c` for
/// the call, which the call rule is put to, and below it what the call is to
/// bound, as its parts, so that they wait for the call. Returns the result
/// and `c`.
fn call(solver: &mut Solver<Model>, function: ClassId, args: &[ClassId]) -> (ClassId, ClassId) {
    let result = solver.variable();
    let c = solver.variable();
    hold(solver, c, args, result);
    solver.apply(call_of(args, result), function, c);
    (result, c)
}

/// The call rule given `args` and `result`.
fn call_of(args: &[ClassId], result: ClassId) -> Mapping<Small> {
    let operands = args
        .iter()
        .enumerate()
        .map(|(at, arg)| (Operand::Arg(at), *arg))
        .chain([(Operand::Result, result)])
        .collect();
    Mapping::Rule {
        rule: Op::Call { arity: args.len() },
        operands,
    }
}

fn hold(solver: &mut Solver<Model>, c: ClassId, args: &[ClassId], result: ClassId) {
    let places = args
        .iter()
        .enumerate()
        .map(|(at, arg)| (P::Arg(at), *arg))
        .chain([(P::Result, result)]);
    let held = Layer::new(C::Call, I::Steps(BTreeSet::new()), places);
    solver.below(c, Quotient::of_layer(held));
}

/// The type of `id`, read through its parts.
fn show(solver: &mut Solver<Model>, id: ClassId, depth: usize) -> String {
    if depth == 0 {
        return "…".to_string();
    }
    let Some(quotient) = solver.quotient(id).cloned() else {
        return "_".to_string();
    };
    if quotient == Quotient::Error {
        return "Error".to_string();
    }
    if quotient.is_never() {
        return "!".to_string();
    }
    // Functions of generics do not come up in the small system's tests but
    // as layers: a function of no generic is a layer.
    let Some(layer) = quotient.as_layer().cloned() else {
        unreachable!("the small type system draws no generic")
    };
    show_layer(solver, &layer, depth)
}

/// A layer, its parts shown `depth - 1` deep.
fn show_layer(solver: &mut Solver<Model>, layer: &Layer<Small>, depth: usize) -> String {
    let mut parts = Vec::new();
    for (place, vars) in &layer.places {
        let shown = match layer.at(place) {
            Some(part) => show(solver, part, depth - 1),
            None => format!("{vars:?}"),
        };
        parts.push((place.clone(), shown));
    }
    match (layer.constructor, &layer.index) {
        (C::U8, _) => "u8".to_string(),
        (C::U16, _) => "u16".to_string(),
        (C::Str, _) => "str".to_string(),
        (C::Ref, I::Ref { is_mut }) => {
            let kind = if *is_mut { "&mut " } else { "&" };
            format!("{kind}{}", parts[0].1)
        }
        (C::Pair, _) => format!("({}, {})", parts[0].1, parts[1].1),
        (C::Fn(count), _) => {
            let params: Vec<&str> = parts[..count]
                .iter()
                .map(|(_, shown)| shown.as_str())
                .collect();
            format!("fn({}) -> {}", params.join(", "), parts[count].1)
        }
        (C::Call, I::Steps(steps)) => format!("call{steps:?}"),
        (C::Call, _) => unreachable!("a call is indexed by its steps"),
        (C::Record, _) => {
            let fields: Vec<String> = parts
                .iter()
                .map(|(place, shown)| match place {
                    P::Field(name) => format!("{name}: {shown}"),
                    _ => unreachable!("a record has fields"),
                })
                .collect();
            format!("{{{}}}", fields.join(", "))
        }
        (C::Ref, _) => unreachable!("a reference is indexed by its mutability"),
    }
}

fn solved(solver: &mut Solver<Model>) {
    solver.solve(&()).expect("every variable is decided");
}

// -- Laws ------------------------------------------------------------------------

#[test]
fn each_constructor_of_the_small_system_is_a_lattice() {
    let fields = [
        BTreeSet::new(),
        BTreeSet::from(["a"]),
        BTreeSet::from(["b"]),
        BTreeSet::from(["a", "b"]),
    ];
    let samples: [(C, Vec<I>); 3] = [
        (
            C::Ref,
            vec![I::Ref { is_mut: true }, I::Ref { is_mut: false }],
        ),
        (C::Record, fields.into_iter().map(I::Fields).collect()),
        (C::U8, vec![I::Unit]),
    ];
    for (c, indices) in &samples {
        for a in indices {
            assert_eq!(c.join(a, a), *a);
            assert_eq!(c.meet(a, a), *a);
            for b in indices {
                assert_eq!(c.join(a, b), c.join(b, a));
                assert_eq!(c.meet(a, b), c.meet(b, a));
                assert_eq!(c.join(a, &c.meet(a, b)), *a);
                assert_eq!(c.meet(a, &c.join(a, b)), *a);
                for d in indices {
                    assert_eq!(c.join(&c.join(a, b), d), c.join(a, &c.join(b, d)));
                    assert_eq!(c.meet(&c.meet(a, b), d), c.meet(a, &c.meet(b, d)));
                }
            }
        }
    }
}

#[test]
fn the_ranges_of_the_small_system_hold_their_laws() {
    let ranges = [R::Int, R::Byte];
    let constructors = [
        C::U8,
        C::U16,
        C::Str,
        C::Ref,
        C::Record,
        C::Pair,
        C::Fn(1),
        C::Call,
    ];
    for a in &ranges {
        assert_eq!(a.meet(a), Some(*a));
        let (constructor, _) = a.default().expect("every range has a default");
        assert!(a.contains(&constructor));
        for b in &ranges {
            assert_eq!(a.meet(b), b.meet(a));
            for c in &constructors {
                let both = a.contains(c) && b.contains(c);
                assert_eq!(a.meet(b).is_some_and(|met| met.contains(c)), both);
            }
            for d in &ranges {
                let left = a.meet(b).and_then(|ab| ab.meet(d));
                let right = b.meet(d).and_then(|bd| a.meet(&bd));
                assert_eq!(left, right);
            }
        }
    }
}

#[test]
fn the_join_and_the_meet_of_lift_are_semilattices() {
    let mut graph = Graph::default();
    let [x, y, z] = [(); 3].map(|()| graph.add());
    let layers = [
        scalar(C::U8),
        scalar(C::U16),
        reference(true, x),
        reference(false, y),
        Layer {
            places: BTreeMap::from([(P::Referent, [x, y].into_iter().collect())]),
            ..reference(false, x)
        },
        record(&[("a", x)]),
        record(&[("a", y), ("b", z)]),
        pair(x, y),
    ];
    let quotients: Vec<Quotient<Small>> = [Quotient::never(), Quotient::Error]
        .into_iter()
        .chain(layers.iter().cloned().map(Quotient::of_layer))
        .collect();
    let domains: Vec<Domain<Small>> = [
        Domain::Any,
        Domain::Bottom,
        Domain::Empty,
        Domain::Range(R::Int),
        Domain::Range(R::Byte),
        Domain::at_level(1),
        Domain::at_level(2),
        Domain::AtLevel(Box::new(Domain::Range(R::Int)), 1),
        Domain::AtLevel(Box::new(Domain::Within(scalar(C::U8))), 2),
    ]
    .into_iter()
    .chain(layers.iter().cloned().map(Domain::Within))
    .collect();

    let join = |a: &Quotient<Small>, b: &Quotient<Small>| a.clone().join(b);
    for a in &quotients {
        assert_eq!(join(a, a), *a);
        for b in &quotients {
            assert_eq!(join(a, b), join(b, a));
            for c in &quotients {
                let left = join(&join(a, b), c);
                let right = join(a, &join(b, c));
                assert_eq!(left, right);
            }
        }
    }

    let meet = |a: &Domain<Small>, b: &Domain<Small>| a.clone().meet(b, &());
    for a in &domains {
        assert_eq!(meet(a, a), *a);
        for b in &domains {
            assert_eq!(meet(a, b), meet(b, a));
            for c in &domains {
                let left = meet(&meet(a, b), c);
                let right = meet(a, &meet(b, c));
                assert_eq!(left, right);
            }
        }
    }
}

// -- `bound_between` ---------------------------------------------------------------

#[test]
fn bound_between_one_variable_is_that_variable_and_between_two_is_a_new_one() {
    let mut solver = Solver::<Model>::default();
    let [a, b] = [(); 2].map(|()| solver.variable());
    assert_eq!(solver.bound_between([a], []), a);
    assert_eq!(solver.bound_between([], [a]), a);
    assert_eq!(solver.bound_between([a, a], [a]), a);
    let between = solver.bound_between([a], [b]);
    assert_ne!(between, a);
    assert_ne!(between, b);
}

#[test]
fn what_is_between_two_decided_variables_is_drawn_without_panicking_and_checks_them() {
    let mut solver = Solver::<Model>::default();
    let low = value(&mut solver, scalar(C::U8));
    let same = written(&mut solver, scalar(C::U8));
    let other = written(&mut solver, scalar(C::U16));
    solved(&mut solver);

    // Drawn after both ends are decided: nothing is drawn onto them.
    let fits = solver.bound_between([low], [same]);
    let misfits = solver.bound_between([low], [other]);
    solved(&mut solver);

    assert_eq!(show(&mut solver, fits, 4), "u8");
    assert_eq!(show(&mut solver, misfits, 4), "Error");
    assert_eq!(show(&mut solver, other, 4), "u16");
}

// -- Cases (`MODEL_DEFINITION.md` §9) ----------------------------------------------

#[test]
fn c1_a_literal_below_with_a_type_is_that_type() {
    let mut solver = Solver::<Model>::default();
    let one = literal(&mut solver, R::Int);
    let typed = value(&mut solver, scalar(C::U8));
    let either = solver.variable();
    solver.bound(one, either);
    solver.bound(typed, either);
    solved(&mut solver);
    assert_eq!(show(&mut solver, either, 4), "u8");
    assert_eq!(solver.find(one), solver.find(either));
    assert_eq!(show(&mut solver, typed, 4), "u8");
}

#[test]
fn c2_a_literal_alone_is_its_default() {
    let mut solver = Solver::<Model>::default();
    let one = literal(&mut solver, R::Int);
    let x = solver.variable();
    solver.bound(one, x);
    solved(&mut solver);
    assert_eq!(show(&mut solver, x, 4), "u16");
    assert_eq!(show(&mut solver, one, 4), "u16");
}

#[test]
fn c3_a_literal_below_a_written_type_is_that_type_or_the_error() {
    for (written_as, expected) in [(C::U8, "u8"), (C::Str, "Error")] {
        let mut solver = Solver::<Model>::default();
        let one = literal(&mut solver, R::Int);
        let y = written(&mut solver, scalar(written_as));
        solver.bound(one, y);
        solved(&mut solver);
        assert_eq!(show(&mut solver, y, 4), expected);
        assert_eq!(show(&mut solver, one, 4), expected);
    }
}

#[test]
fn a_literal_that_fits_one_width_only_is_that_width() {
    let mut solver = Solver::<Model>::default();
    let small = literal(&mut solver, R::Byte);
    let wide = value(&mut solver, scalar(C::U16));
    let either = solver.variable();
    solver.bound(small, either);
    solver.bound(wide, either);
    solved(&mut solver);
    assert_eq!(show(&mut solver, either, 4), "Error");

    let mut solver = Solver::<Model>::default();
    let small = literal(&mut solver, R::Byte);
    let any = literal(&mut solver, R::Int);
    let either = solver.variable();
    solver.bound(small, either);
    solver.bound(any, either);
    solved(&mut solver);
    assert_eq!(show(&mut solver, either, 4), "u8");
}

#[test]
fn c5_never_below_with_a_literal_is_the_default() {
    let mut solver = Solver::<Model>::default();
    let diverges = never(&mut solver);
    let one = literal(&mut solver, R::Int);
    let either = solver.variable();
    solver.bound(diverges, either);
    solver.bound(one, either);
    solved(&mut solver);
    assert_eq!(show(&mut solver, either, 4), "u16");
    assert_eq!(show(&mut solver, diverges, 4), "!");
    assert_ne!(solver.find(diverges), solver.find(either));
}

/// ```text
/// let x = panic!();
/// x = 0u8;
/// ```
///
/// `x` may be `u8`: `!` is below it. What `panic!()` is stays `!`.
#[test]
fn a_variable_given_never_and_a_byte_is_a_byte_and_never_stays_never() {
    let mut solver = Solver::<Model>::default();
    let diverges = never(&mut solver);
    let x = solver.variable();
    solver.bound(diverges, x);
    let zero = value(&mut solver, scalar(C::U8));
    solver.bound(zero, x);
    solved(&mut solver);
    assert_eq!(show(&mut solver, x, 4), "u8");
    assert_eq!(show(&mut solver, diverges, 4), "!");
    assert_ne!(solver.find(diverges), solver.find(x));
}

/// ```text
/// let x;
/// let y = &mut x;
/// let z = if c { y } else { &x };
/// ```
///
/// Drawn as the program is: each expression a variable, a `let` a bound from
/// its value to the variable it names, a use of a variable the variable, and
/// each branch of the `if` below the `if`.
#[test]
fn a_mutable_and_a_shared_reference_to_one_variable_meet_at_a_shared_one() {
    let mut solver = Solver::<Model>::default();
    // let x;
    let x = solver.variable();
    // let y = &mut x;
    let borrow_mut = value(&mut solver, reference(true, x));
    let y = solver.variable();
    solver.bound(borrow_mut, y);
    // let z = if c { y } else { &x };
    let borrow = value(&mut solver, reference(false, x));
    let branches = solver.variable();
    solver.bound(y, branches);
    solver.bound(borrow, branches);
    let z = solver.variable();
    solver.bound(branches, z);
    solved(&mut solver);

    assert_eq!(show(&mut solver, x, 4), "!");
    assert_eq!(show(&mut solver, y, 4), "&mut !");
    assert_eq!(show(&mut solver, z, 4), "&!");
    // Every one of them refers to `x` itself: no variable was drawn between.
    for reference in [y, z] {
        let Some(layer) = solver
            .quotient(reference)
            .and_then(Quotient::as_layer)
            .cloned()
        else {
            panic!("a reference");
        };
        let referent = layer.at(&P::Referent).expect("one referent");
        assert_eq!(solver.find(referent), solver.find(x));
    }
}

#[test]
fn a_literal_as_a_referent_is_decided_with_the_place_it_is_put_in() {
    let mut solver = Solver::<Model>::default();
    let one = literal(&mut solver, R::Int);
    let target = value(&mut solver, scalar(C::U8));
    let to_one = value(&mut solver, reference(false, one));
    let place = written(&mut solver, reference(false, target));
    solver.bound(to_one, place);
    solved(&mut solver);
    assert_eq!(show(&mut solver, to_one, 4), "&u8");
    assert_eq!(show(&mut solver, one, 4), "u8");
}

#[test]
fn c4_two_constructors_are_the_error_where_they_meet_only() {
    let mut solver = Solver::<Model>::default();
    let small = value(&mut solver, scalar(C::U8));
    let text = value(&mut solver, scalar(C::Str));
    let either = solver.variable();
    solver.bound(small, either);
    solver.bound(text, either);
    solved(&mut solver);
    assert_eq!(show(&mut solver, either, 4), "Error");
    assert_eq!(show(&mut solver, small, 4), "u8");
    assert_eq!(show(&mut solver, text, 4), "str");
}

#[test]
fn c6_shared_references_join_their_referents_below_a_new_variable() {
    for (second, expected) in [(C::U8, "&u8"), (C::Str, "&Error")] {
        let mut solver = Solver::<Model>::default();
        let y = value(&mut solver, scalar(C::U8));
        let z = value(&mut solver, scalar(second));
        let to_y = value(&mut solver, reference(false, y));
        let to_z = value(&mut solver, reference(false, z));
        let either = solver.variable();
        solver.bound(to_y, either);
        solver.bound(to_z, either);
        solved(&mut solver);
        assert_eq!(show(&mut solver, either, 4), expected);
        assert_ne!(solver.find(y), solver.find(z));
        assert_eq!(show(&mut solver, z, 4), show(&mut solver, z, 4));
    }
}

#[test]
fn c7_mutable_references_make_their_referents_one() {
    let mut solver = Solver::<Model>::default();
    let [y, z] = [(); 2].map(|()| solver.variable());
    let small = value(&mut solver, scalar(C::U8));
    solver.bound(small, y);
    let to_y = value(&mut solver, reference(true, y));
    let to_z = value(&mut solver, reference(true, z));
    let either = solver.variable();
    solver.bound(to_y, either);
    solver.bound(to_z, either);
    solved(&mut solver);
    assert_eq!(show(&mut solver, either, 4), "&mut u8");
    assert_eq!(solver.find(y), solver.find(z));
}

#[test]
fn c8_two_mutable_and_one_shared_reference_do_not_make_the_mutable_referents_one_in_any_order() {
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    for order in orders {
        let mut solver = Solver::<Model>::default();
        let referents = [(); 3].map(|()| value(&mut solver, scalar(C::U8)));
        let [p, q, r] = referents;
        let references = [
            value(&mut solver, reference(true, p)),
            value(&mut solver, reference(true, q)),
            value(&mut solver, reference(false, r)),
        ];
        let either = solver.variable();
        for at in order {
            solver.bound(references[at], either);
        }
        solved(&mut solver);
        assert_eq!(show(&mut solver, either, 4), "&u8", "order {order:?}");
        assert_ne!(solver.find(p), solver.find(q), "order {order:?}");
    }
}

#[test]
fn c9_a_shared_reference_below_a_written_mutable_one_is_the_error() {
    let mut solver = Solver::<Model>::default();
    let target = value(&mut solver, scalar(C::U8));
    let place = written(&mut solver, reference(true, target));
    let x = value(&mut solver, scalar(C::U8));
    let shared = value(&mut solver, reference(false, x));
    solver.bound(shared, place);
    solved(&mut solver);
    assert_eq!(show(&mut solver, place, 4), "Error");
    assert_eq!(show(&mut solver, shared, 4), "&u8");
}

#[test]
fn c10_records_join_field_by_field() {
    for (second, expected) in [(C::U8, "{a: u8, b: str}"), (C::Str, "{a: Error, b: str}")] {
        let mut solver = Solver::<Model>::default();
        let x1 = value(&mut solver, scalar(C::U8));
        let x2 = value(&mut solver, scalar(second));
        let y = value(&mut solver, scalar(C::Str));
        let wide = value(&mut solver, record(&[("a", x1), ("b", y)]));
        let narrow = value(&mut solver, record(&[("a", x2)]));
        let either = solver.variable();
        solver.bound(wide, either);
        solver.bound(narrow, either);
        solved(&mut solver);
        assert_eq!(show(&mut solver, either, 4), expected);
        assert_ne!(solver.find(x1), solver.find(x2));
    }
}

#[test]
fn c11_a_variable_below_two_decided_constructors_and_above_nothing_is_the_error() {
    let mut solver = Solver::<Model>::default();
    let small = written(&mut solver, scalar(C::U8));
    let wide = written(&mut solver, scalar(C::U16));
    // The two are of a phase before: decided when `a` is drawn below them.
    solved(&mut solver);
    let a = solver.variable();
    solver.bound(a, small);
    solver.bound(a, wide);
    solved(&mut solver);
    assert_eq!(show(&mut solver, a, 4), "Error");
    assert_eq!(show(&mut solver, small, 4), "u8");
    assert_eq!(show(&mut solver, wide, 4), "u16");
}

#[test]
fn c11_a_variable_below_two_undecided_constructors_makes_them_one_group_with_the_error() {
    let mut solver = Solver::<Model>::default();
    let small = written(&mut solver, scalar(C::U8));
    let wide = written(&mut solver, scalar(C::U16));
    let a = solver.variable();
    solver.bound(a, small);
    solver.bound(a, wide);
    solved(&mut solver);
    // `a` has nothing below it, so it is asked first and answers `Next`: the
    // solver makes it one group with every undecided class above it (S4).
    assert_eq!(solver.find(a), solver.find(small));
    assert_eq!(solver.find(a), solver.find(wide));
    assert_eq!(show(&mut solver, a, 4), "Error");
}

/// `let a; g(a); h(a);` as a program is drawn, in one phase: a call does not
/// bound `a` below the declared parameter, but below a variable of the call,
/// which is told what the parameter is by `expect`.
#[test]
fn c11_drawn_in_one_phase_errs_at_the_calls_and_leaves_the_declarations() {
    let mut solver = Solver::<Model>::default();
    let g_parameter = written(&mut solver, scalar(C::U8));
    let h_parameter = written(&mut solver, scalar(C::U16));
    let a = solver.variable();
    let [at_g, at_h] = [(); 2].map(|()| solver.variable());
    solver.expect(Demand::Identity, at_g, g_parameter);
    solver.expect(Demand::Identity, at_h, h_parameter);
    solver.bound(a, at_g);
    solver.bound(a, at_h);
    solved(&mut solver);
    assert_eq!(solver.find(a), solver.find(at_g));
    assert_eq!(solver.find(a), solver.find(at_h));
    assert_eq!(show(&mut solver, a, 4), "Error");
    assert_eq!(show(&mut solver, g_parameter, 4), "u8");
    assert_eq!(show(&mut solver, h_parameter, 4), "u16");
}

#[test]
fn a_variable_with_nothing_below_takes_its_layer_from_above() {
    let mut solver = Solver::<Model>::default();
    let y = value(&mut solver, scalar(C::U8));
    let place = written(&mut solver, reference(false, y));
    let x = solver.variable();
    solver.bound(x, place);
    solved(&mut solver);
    assert_eq!(show(&mut solver, x, 4), "&u8");
    let Some(layer) = solver.quotient(x).and_then(Quotient::as_layer).cloned() else {
        panic!("x is a reference");
    };
    // One place above: the referent is that place itself.
    assert_eq!(
        layer.at(&P::Referent).map(|part| solver.find(part)),
        Some(solver.find(y))
    );
}

#[test]
fn a_variable_below_two_shared_references_has_a_referent_below_both() {
    let mut solver = Solver::<Model>::default();
    let y1 = value(&mut solver, scalar(C::U8));
    let y2 = value(&mut solver, scalar(C::U8));
    let first = written(&mut solver, reference(false, y1));
    let second = written(&mut solver, reference(false, y2));
    solved(&mut solver);
    let x = solver.variable();
    solver.bound(x, first);
    solver.bound(x, second);
    solved(&mut solver);
    assert_eq!(show(&mut solver, x, 4), "&u8");
    assert_ne!(solver.find(y1), solver.find(y2));
}

#[test]
fn invariant_places_of_pairs_are_one() {
    let mut solver = Solver::<Model>::default();
    let first = value(&mut solver, scalar(C::U8));
    let [x2, y1, y2] = [(); 3].map(|()| solver.variable());
    let text = value(&mut solver, scalar(C::Str));
    solver.bound(text, y1);
    let one = value(&mut solver, pair(first, y1));
    let other = value(&mut solver, pair(x2, y2));
    let either = solver.variable();
    solver.bound(one, either);
    solver.bound(other, either);
    solved(&mut solver);
    assert_eq!(show(&mut solver, either, 4), "(u8, str)");
    assert_eq!(solver.find(y1), solver.find(y2));
    assert_eq!(show(&mut solver, x2, 4), "u8");
}

// -- Calls ---------------------------------------------------------------------

/// `let r = id(1);` with `id: Fn(u16) -> u16`, drawn in every order.
/// With `held`, the call is drawn with its holding; without, it is not.
/// Returns what `1` and `r` are, for each order.
fn id_of_a_literal(held: bool) -> Vec<(String, String)> {
    #[derive(Clone, Copy)]
    enum Step {
        WriteParameter,
        Function,
        Literal,
        Hold,
        Call,
    }
    let steps = [
        Step::WriteParameter,
        Step::Function,
        Step::Literal,
        Step::Hold,
        Step::Call,
    ];
    let mut orders: Vec<Vec<usize>> = vec![Vec::new()];
    for _ in 0..steps.len() {
        let mut longer = Vec::new();
        for order in &orders {
            for at in (0..steps.len()).filter(|at| !order.contains(at)) {
                let mut next = order.clone();
                next.push(at);
                longer.push(next);
            }
        }
        orders = longer;
    }
    let mut outcomes = Vec::new();
    for (number, order) in orders.iter().enumerate() {
        let mut solver = Solver::<Model>::default();
        // Variables in one of five rotations: parameter, function, literal,
        // result, call.
        let mut ids = [(); 5].map(|()| solver.variable());
        ids.rotate_left(number % 5);
        let [parameter, id, one, r, c] = ids;
        for &at in order {
            match steps[at] {
                Step::WriteParameter => {
                    solver.below(parameter, Quotient::of_layer(scalar(C::U16)));
                    solver.above(parameter, Domain::Within(scalar(C::U16)));
                }
                Step::Function => {
                    solver.below(id, Quotient::of_layer(function(&[parameter], parameter)))
                }
                Step::Literal => solver.above(one, Domain::Range(R::Int)),
                Step::Hold if held => hold(&mut solver, c, &[one], r),
                Step::Hold => {}
                Step::Call => {
                    solver.apply(call_of(&[one], r), id, c);
                }
            }
        }
        solved(&mut solver);
        outcomes.push((show(&mut solver, one, 4), show(&mut solver, r, 4)));
    }
    outcomes
}

#[test]
fn a_held_call_gives_a_literal_the_parameter_type_in_every_order() {
    let outcomes = id_of_a_literal(true);
    assert_eq!(outcomes.len(), 120);
    for outcome in outcomes {
        assert_eq!(outcome, ("u16".to_string(), "u16".to_string()));
    }
}

#[test]
fn a_call_that_holds_nothing_draws_onto_a_decided_variable_in_some_order() {
    // Why the call holds what it takes: without it, the result may be
    // decided before the call has drawn what it is, and drawing onto it is
    // a bug the solver stops at.
    let panicked = std::panic::catch_unwind(|| id_of_a_literal(false));
    let message = panicked.expect_err("some order draws onto a decided variable");
    let message = message
        .downcast_ref::<String>()
        .expect("a formatted panic message");
    assert!(message.contains("which is decided"), "{message}");
}

#[test]
fn a_decided_function_does_not_learn_its_parameter_from_a_call() {
    // `let r: u16 = id(1);` with `id: Fn(t) -> t` and nothing said of `t`:
    // the function is decided as it is, `t` is `!`, and the call takes that.
    let mut solver = Solver::<Model>::default();
    let t = solver.variable();
    let id = value(&mut solver, function(&[t], t));
    let one = literal(&mut solver, R::Int);
    let (result, c) = call(&mut solver, id, &[one]);
    let r = written(&mut solver, scalar(C::U16));
    solver.bound(result, r);
    solved(&mut solver);
    assert_eq!(show(&mut solver, t, 4), "!");
    assert_eq!(show(&mut solver, one, 4), "Error");
    assert_eq!(show(&mut solver, result, 4), "u16");
    assert_eq!(show(&mut solver, c, 4), "call{\"called\"}");
}

#[test]
fn a_call_with_too_few_arguments_or_of_a_non_function_is_the_error() {
    let mut solver = Solver::<Model>::default();
    let [x, y, z] = [(); 3].map(|()| value(&mut solver, scalar(C::U8)));
    let two = value(&mut solver, function(&[x, y], z));
    let one = literal(&mut solver, R::Int);
    let (_, too_few) = call(&mut solver, two, &[one]);
    let byte = value(&mut solver, scalar(C::U8));
    let (_, not_a_function) = call(&mut solver, byte, &[one]);
    solved(&mut solver);
    assert_eq!(show(&mut solver, too_few, 4), "Error");
    assert_eq!(show(&mut solver, not_a_function, 4), "Error");
}

#[test]
fn two_calls_of_one_function_are_decided_apart() {
    let mut solver = Solver::<Model>::default();
    let parameter = written(&mut solver, scalar(C::U16));
    let id = value(&mut solver, function(&[parameter], parameter));
    let byte = literal(&mut solver, R::Byte);
    let any = literal(&mut solver, R::Int);
    let (first, _) = call(&mut solver, id, &[byte]);
    let (second, _) = call(&mut solver, id, &[any]);
    solved(&mut solver);
    assert_eq!(show(&mut solver, byte, 4), "Error");
    assert_eq!(show(&mut solver, any, 4), "u16");
    assert_eq!(show(&mut solver, parameter, 4), "u16");
    assert_eq!(show(&mut solver, second, 4), "u16");
    assert_eq!(show(&mut solver, first, 4), "u16");
}

/// A record whose field is a function is taken across a phase, and what
/// the field returns is in the line of what the record is taken to. Were
/// the field itself a part of what the record is taken to, it would wait for
/// that line, which waits for the call's result, which the call holds until
/// the field is decided.
#[test]
fn what_is_taken_across_a_phase_has_its_own_parts() {
    let mut solver = Solver::<Model>::default();
    let result = written(&mut solver, scalar(C::U8));
    let field = value(&mut solver, function(&[], result));
    let source = value(&mut solver, record(&[("a", field)]));
    let taken = solver.variable();
    solver.apply(Mapping::Identity, source, taken);
    let used = solver.variable();
    solver.bound(taken, used);
    let (called, _) = call(&mut solver, field, &[]);
    solver.bound(called, used);
    solved(&mut solver);
    assert_eq!(show(&mut solver, taken, 4), "{a: fn() -> u8}");
    assert_eq!(show(&mut solver, called, 4), "u8");
    let Some(layer) = solver.quotient(taken).and_then(Quotient::as_layer).cloned() else {
        panic!("a record");
    };
    let copy = layer.at(&P::Field("a")).expect("one field");
    assert_ne!(solver.find(copy), solver.find(field));
}

#[test]
fn identity_apply_and_expect_carry_a_type_across_a_phase() {
    let mut solver = Solver::<Model>::default();
    let source = value(&mut solver, scalar(C::U8));
    let carried = solver.variable();
    solver.apply(Mapping::Identity, source, carried);
    let decided = written(&mut solver, scalar(C::U16));
    let expected = solver.variable();
    solver.expect(Demand::Identity, expected, decided);
    solved(&mut solver);
    assert_eq!(show(&mut solver, carried, 4), "u8");
    assert_ne!(solver.find(carried), solver.find(source));
    assert_eq!(show(&mut solver, expected, 4), "u16");
}

// -- Random graphs ---------------------------------------------------------------

struct Random(u64);

impl Random {
    fn below(&mut self, bound: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        usize::try_from(self.0 % bound as u64).expect("below a usize")
    }

    fn shuffle<T>(&mut self, items: &mut [T]) {
        for at in (1..items.len()).rev() {
            items.swap(at, self.below(at + 1));
        }
    }
}

/// A graph as it is to be drawn, with variables by number.
#[derive(Clone, Debug)]
enum Stmt {
    Value(usize, Drawn),
    Written(usize, Drawn),
    Literal(usize, R),
    Bound(usize, usize),
    /// `function(arg)` for `result`, drawn with [`call`]'s holding.
    Call {
        function: usize,
        arg: usize,
        result: usize,
    },
}

#[derive(Clone, Debug)]
enum Drawn {
    Scalar(C),
    Ref(bool, usize),
    Record(Vec<(&'static str, usize)>),
    Pair(usize, usize),
    Fn(usize, usize),
}

impl Drawn {
    fn layer(&self, ids: &[ClassId]) -> Layer<Small> {
        match self {
            Drawn::Scalar(c) => scalar(*c),
            Drawn::Ref(is_mut, referent) => reference(*is_mut, ids[*referent]),
            Drawn::Record(fields) => {
                let fields: Vec<(&'static str, ClassId)> =
                    fields.iter().map(|(name, at)| (*name, ids[*at])).collect();
                record(&fields)
            }
            Drawn::Pair(first, second) => pair(ids[*first], ids[*second]),
            Drawn::Fn(param, result) => function(&[ids[*param]], ids[*result]),
        }
    }
}

/// Variables in layers: a value's parts are in the layer below it, and
/// bounds are within a layer, so no part is below itself.
fn random_graph(random: &mut Random) -> (usize, Vec<Stmt>) {
    let layers: Vec<Vec<usize>> = {
        let mut count = 0;
        (0..3)
            .map(|_| {
                let size = 2 + random.below(4);
                let layer = (count..count + size).collect();
                count += size;
                layer
            })
            .collect()
    };
    let typed: usize = layers.iter().map(Vec::len).sum();
    let uses: Vec<usize> = (typed..typed + 3).collect();
    let count = typed + uses.len();
    let mut stmts = Vec::new();
    for &at in &uses {
        if random.below(2) == 0 {
            stmts.push(Stmt::Literal(at, [R::Int, R::Byte][random.below(2)]));
        }
    }
    for _ in 0..random.below(3) {
        let (lower, upper) = (uses[random.below(3)], uses[random.below(3)]);
        if lower != upper {
            stmts.push(Stmt::Bound(lower, upper));
        }
    }
    for depth in 0..layers.len() {
        let below = layers.get(depth + 1);
        for &at in &layers[depth] {
            match random.below(5) {
                0 => continue,
                1 => {
                    stmts.push(Stmt::Literal(at, [R::Int, R::Byte][random.below(2)]));
                    continue;
                }
                _ => {}
            }
            let pick = |random: &mut Random, layer: &Vec<usize>| layer[random.below(layer.len())];
            let shape = match (random.below(5), below) {
                (1, Some(below)) => Drawn::Ref(random.below(2) == 0, pick(random, below)),
                (2, Some(below)) => {
                    let mut fields = vec![("a", pick(random, below))];
                    if random.below(2) == 0 {
                        fields.push(("b", pick(random, below)));
                    }
                    Drawn::Record(fields)
                }
                (3, Some(below)) => Drawn::Pair(pick(random, below), pick(random, below)),
                (4, Some(below)) => Drawn::Fn(pick(random, below), pick(random, below)),
                _ => Drawn::Scalar([C::U8, C::U16, C::Str][random.below(3)]),
            };
            if random.below(5) == 0 {
                stmts.push(Stmt::Written(at, shape));
            } else {
                stmts.push(Stmt::Value(at, shape));
            }
        }
        // The argument and the result of a call are variables of uses,
        // which no type has as a part: an argument that is a part of the
        // parameter it is put below would be a type that has itself.
        for _ in 0..random.below(3) {
            let layer = &layers[depth];
            stmts.push(Stmt::Call {
                function: layer[random.below(layer.len())],
                arg: uses[random.below(uses.len())],
                result: uses[random.below(uses.len())],
            });
        }
        for _ in 0..random.below(6) {
            let layer = &layers[depth];
            let (lower, upper) = (
                layer[random.below(layer.len())],
                layer[random.below(layer.len())],
            );
            if lower != upper {
                stmts.push(Stmt::Bound(lower, upper));
            }
        }
    }
    (count, stmts)
}

/// Each variable's type, and which variables are one class.
fn outcome(count: usize, stmts: &[Stmt], creation: &[usize]) -> (Vec<String>, Vec<Vec<bool>>) {
    let mut solver = Solver::<Model>::default();
    let mut ids = vec![None; count];
    for &at in creation {
        ids[at] = Some(solver.variable());
    }
    let ids: Vec<ClassId> = ids.into_iter().map(|id| id.expect("created")).collect();
    for stmt in stmts {
        match stmt {
            Stmt::Value(at, shape) => solver.below(ids[*at], Quotient::of_layer(shape.layer(&ids))),
            Stmt::Written(at, shape) => {
                let layer = shape.layer(&ids);
                solver.below(ids[*at], Quotient::of_layer(layer.clone()));
                solver.above(ids[*at], Domain::Within(layer));
            }
            Stmt::Literal(at, range) => solver.above(ids[*at], Domain::Range(*range)),
            Stmt::Bound(lower, upper) => solver.bound(ids[*lower], ids[*upper]),
            Stmt::Call {
                function,
                arg,
                result,
            } => {
                let c = solver.variable();
                hold(&mut solver, c, &[ids[*arg]], ids[*result]);
                solver.apply(call_of(&[ids[*arg]], ids[*result]), ids[*function], c);
            }
        }
    }
    solved(&mut solver);
    let types = ids.iter().map(|id| show(&mut solver, *id, 5)).collect();
    let classes: Vec<ClassId> = ids.iter().map(|id| solver.find(*id)).collect();
    let same = classes
        .iter()
        .map(|a| classes.iter().map(|b| a == b).collect())
        .collect();
    (types, same)
}

#[test]
fn random_graphs_decide_every_variable_and_do_not_depend_on_the_order_drawn() {
    let mut random = Random(0x2545_F491_4F6C_DD1D);
    let mut differing = Vec::new();
    for graph in 0..2000 {
        let (count, stmts) = random_graph(&mut random);
        let creation: Vec<usize> = (0..count).collect();
        let first = outcome(count, &stmts, &creation);
        for _ in 0..4 {
            let (mut shuffled, mut created) = (stmts.clone(), creation.clone());
            random.shuffle(&mut shuffled);
            random.shuffle(&mut created);
            if outcome(count, &shuffled, &created) != first {
                differing.push((graph, stmts.clone()));
                break;
            }
        }
    }
    assert!(
        differing.is_empty(),
        "{} graphs depend on the order drawn; the first: {:?}",
        differing.len(),
        differing.first()
    );
}

// -- Choosing a where clause, apart from the graph -------------------------------

/// Variables to speak of, apart from a graph.
fn names_of<const N: usize>() -> [ClassId; N] {
    let mut graph = Graph::default();
    [(); N].map(|()| graph.add())
}

fn within(var: ClassId, layer: Layer<Small>) -> Atom<Small> {
    Atom::Within(var, Domain::Within(layer))
}

fn index_of(outcome: Outcome<Small>) -> Option<usize> {
    match outcome {
        Outcome::Chosen(chosen) => Some(chosen.index),
        _ => None,
    }
}

#[test]
fn the_first_alternative_that_holds_is_chosen() {
    let [x] = names_of();
    let mut choice = Choice::new(
        vec![
            vec![within(x, scalar(C::U16))],
            vec![within(x, scalar(C::U8))],
            vec![Atom::Within(x, Domain::Any)],
        ],
        Vec::new(),
    );
    assert!(matches!(choice.advance(), Outcome::Read(var) if var == x));
    assert_eq!(
        index_of(choice.took(x, Quotient::of_layer(scalar(C::U8)))),
        Some(1)
    );
}

#[test]
fn an_alternative_is_read_one_layer_at_a_time_below_its_head() {
    // `&u16` and `&u8` part only below their head.
    let [x, p, r16, r8] = names_of();
    let mut choice = Choice::new(
        vec![
            vec![within(x, reference(false, r16))],
            vec![within(x, reference(false, r8))],
        ],
        Vec::new(),
    );
    assert!(matches!(choice.advance(), Outcome::Read(var) if var == x));
    // The heads are one: what each refers to is read next.
    let read = choice.took(x, Quotient::of_layer(reference(false, p)));
    assert!(matches!(read, Outcome::Read(var) if var == p));
    assert!(
        matches!(choice.took(p, Quotient::of_layer(scalar(C::U8))), Outcome::Read(var) if var == r16)
    );
    // `u8` is not below `u16`: the first breaks, and the second is read on.
    assert!(
        matches!(choice.took(r16, Quotient::of_layer(scalar(C::U16))), Outcome::Read(var) if var == r8)
    );
    assert_eq!(
        index_of(choice.took(r8, Quotient::of_layer(scalar(C::U8)))),
        Some(1)
    );
}

#[test]
fn an_earlier_alternative_not_yet_said_holds_back_every_later_one() {
    let [x] = names_of();
    let mut choice = Choice::new(
        vec![
            vec![within(x, scalar(C::U8))],
            vec![Atom::Within(x, Domain::Any)],
        ],
        Vec::new(),
    );
    choice.advance();
    // A generic bounded by nothing may be `u8` or may not.
    assert!(matches!(
        choice.took(x, Quotient::of_name(Name { id: 0, level: 1 })),
        Outcome::Open
    ));
}

#[test]
fn none_is_chosen_where_no_alternative_holds() {
    let [x] = names_of();
    let mut choice = Choice::new(
        vec![
            vec![within(x, scalar(C::U8))],
            vec![within(x, scalar(C::U16))],
        ],
        Vec::new(),
    );
    choice.advance();
    assert!(matches!(
        choice.took(x, Quotient::of_layer(scalar(C::Str))),
        Outcome::None
    ));
}

#[test]
fn what_is_said_of_a_variable_not_read_is_not_checked() {
    let [x, y] = names_of();
    let mut choice = Choice::new(
        vec![vec![within(x, scalar(C::U8)), within(y, scalar(C::U16))]],
        vec![y],
    );
    choice.advance();
    // Chosen with `y` not read: what it says of `y` is what is drawn on it.
    assert_eq!(
        index_of(choice.took(x, Quotient::of_layer(scalar(C::U8)))),
        Some(0)
    );
}

#[test]
fn a_generic_of_a_candidate_stands_for_the_first_variable_taken_where_it_is() {
    // `pick<T>(T, T)`: given `u8` and `u16`, and given `u8` twice.
    for (second, holds) in [(C::U16, false), (C::U8, true)] {
        let [x, y, t] = names_of();
        let mut choice = Choice::new(vec![vec![Atom::Below(x, t), Atom::Below(y, t)]], Vec::new());
        let mut outcome = choice.advance();
        let read = |var: ClassId| -> Quotient<Small> {
            if var == x {
                Quotient::of_layer(scalar(C::U8))
            } else if var == y {
                Quotient::of_layer(scalar(second))
            } else {
                Quotient::of_name(Name { id: 100, level: 1 })
            }
        };
        while let Outcome::Read(var) = outcome {
            outcome = choice.took(var, read(var));
        }
        match outcome {
            Outcome::Chosen(chosen) => {
                assert!(holds, "{second:?}");
                // The candidate's `T` is `x` here.
                assert_eq!(chosen.instead, vec![(t, x)]);
            }
            Outcome::None => assert!(!holds, "{second:?}"),
            _ => panic!("every variable asked for is read"),
        }
    }
}

#[test]
fn what_is_taken_again_for_a_generic_of_a_candidate_is_one_type_with_what_was_first() {
    // `pick<T>(T, T)` given `&mut p` and `&q`, in either order: `&mut` is
    // below `&`, but `T` is one type.
    for swapped in [false, true] {
        let [x, y, p, q, t] = names_of();
        let (first, second) = if swapped { (y, x) } else { (x, y) };
        let mut choice = Choice::new(
            vec![vec![Atom::Below(first, t), Atom::Below(second, t)]],
            Vec::new(),
        );
        let read = |var: ClassId| -> Quotient<Small> {
            if var == x {
                Quotient::of_layer(reference(true, p))
            } else if var == y {
                Quotient::of_layer(reference(false, q))
            } else if var == t {
                Quotient::of_name(Name { id: 100, level: 1 })
            } else {
                Quotient::of_layer(scalar(C::U8))
            }
        };
        let mut outcome = choice.advance();
        while let Outcome::Read(var) = outcome {
            outcome = choice.took(var, read(var));
        }
        assert!(matches!(outcome, Outcome::None), "swapped: {swapped}");
    }
}

/// Reads every variable a choice asks for, as `read` says it is.
fn choose_with<F>(choice: &mut Choice<Small>, read: F) -> Outcome<Small>
where
    F: Fn(ClassId) -> Quotient<Small>,
{
    let mut outcome = choice.advance();
    while let Outcome::Read(var) = outcome {
        outcome = choice.took(var, read(var));
    }
    outcome
}

#[test]
fn an_adjustment_takes_off_or_puts_on_the_difference_of_the_stacks() {
    // `&&u8` to `&u8`, and `u8` to `&u8`.
    let [x, p, core, place, target] = names_of();
    for (value_is_deep, taken_off, put_on) in [(true, 1, 0), (false, 0, 1)] {
        let mut choice = Choice::new(vec![vec![Atom::Adjusted(x, place)]], Vec::new());
        let read = |var: ClassId| -> Quotient<Small> {
            match var {
                v if v == x && value_is_deep => Quotient::of_layer(reference(false, p)),
                v if v == p => Quotient::of_layer(reference(false, core)),
                v if v == place => Quotient::of_layer(reference(false, target)),
                _ => Quotient::of_layer(scalar(C::U8)),
            }
        };
        let Outcome::Chosen(chosen) = choose_with(&mut choice, read) else {
            panic!("the adjustment holds");
        };
        assert_eq!(
            chosen.adjustments,
            vec![Adjustment {
                value: x,
                taken_off,
                put_on,
            }]
        );
    }
}

#[test]
fn an_adjustment_stops_at_an_exclusive_reference() {
    // `&mut u8` to `&u8`: `&mut` is not taken off, and `&mut u8` is below no
    // `u8`.
    let [x, core, place, target] = names_of();
    let mut choice = Choice::new(vec![vec![Atom::Adjusted(x, place)]], Vec::new());
    let read = |var: ClassId| -> Quotient<Small> {
        match var {
            v if v == x => Quotient::of_layer(reference(true, core)),
            v if v == place => Quotient::of_layer(reference(false, target)),
            _ => Quotient::of_layer(scalar(C::U8)),
        }
    };
    assert!(matches!(choose_with(&mut choice, read), Outcome::None));
}

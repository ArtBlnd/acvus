//! `Lift` over a small type system: the laws it carries over, cases drawn
//! by hand, and random graphs drawn in shuffled orders.

use std::collections::BTreeSet;

use super::*;
use crate::graph::Graph;
use crate::solver::Solver;
use crate::system::{Rule, Rules, Shape, Stepped};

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

    fn is_invariant(&self, _: &I, upper: &I, _: &P) -> bool {
        matches!(
            (self, upper),
            (C::Ref, I::Ref { is_mut: true }) | (C::Pair | C::Fn(_), _)
        )
    }

    fn stacked(&self, _: &I) -> Option<P> {
        (*self == C::Ref).then_some(P::Referent)
    }
}

/// What an integer literal may be: `Int` either width, `U16` by default;
/// `Byte` is `U8` alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum R {
    Int,
    Byte,
}

impl R {
    /// The type a literal of this is: one of several, or the one.
    fn of(self) -> Quotient<Small> {
        let of = |constructor| Quotient::of_layer(scalar(constructor));
        match self {
            R::Int => Quotient::either_marked([(of(C::U8), false), (of(C::U16), true)]),
            R::Byte => of(C::U8),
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
        // call takes what they are across it, each parameter onto what is
        // given for it.
        for at in 0..*arity {
            rules.apply(layer.places[&P::Param(at)], operands[&Operand::Arg(at)]);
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
    type Rule = Op;
}

type Model = Lift<Small>;

// -- Drawing -------------------------------------------------------------------

fn value(solver: &mut Solver<Model>, layer: Layer<Small>) -> ClassId {
    let id = solver.variable();
    solver.below(id, Quotient::of_layer(layer));
    id
}

/// A variable whose type is written: at least `layer`.
fn written(solver: &mut Solver<Model>, layer: Layer<Small>) -> ClassId {
    let id = solver.variable();
    solver.below(id, Quotient::of_layer(layer));
    id
}

/// A literal: a variable that what a literal of `range` may be is below.
fn literal(solver: &mut Solver<Model>, range: R) -> ClassId {
    let id = solver.variable();
    solver.below(id, range.of());
    id
}

/// An expression whose type is `!`: `!` is below it.
fn never(solver: &mut Solver<Model>) -> ClassId {
    let id = solver.variable();
    solver.below(id, Quotient::never());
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
///
/// Each argument is used: the use is a variable of its own above what is
/// given, and above the parameter as the call takes it, a variable of its
/// own that the call takes the parameter onto.
fn call(solver: &mut Solver<Model>, function: ClassId, args: &[ClassId]) -> (ClassId, ClassId) {
    let taken: Vec<ClassId> = args
        .iter()
        .map(|given| {
            let used = solver.variable();
            solver.bound(*given, used);
            let parameter = solver.variable();
            solver.bound(parameter, used);
            parameter
        })
        .collect();
    let result = solver.variable();
    let c = solver.variable();
    hold(solver, c, &taken, result);
    solver.gather(call_of(&taken, result), [function], [c]);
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
    if quotient.is_error() {
        return "Error".to_string();
    }
    if quotient.is_never() {
        return "!".to_string();
    }
    // A function does not come up in the small system's tests but as a
    // layer: the system draws none that binds a generic.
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
fn the_join_and_the_meet_of_lift_are_semilattices() {
    let mut graph = Graph::default();
    let [x, y, z] = [(); 3].map(|()| graph.add());
    let layers = [
        scalar(C::U8),
        scalar(C::U16),
        reference(true, x),
        reference(false, y),
        Layer {
            places: BTreeMap::from([(
                P::Referent,
                Holes::of([x, y].map(|id| (id, I::Ref { is_mut: false }))),
            )]),
            ..reference(false, x)
        },
        record(&[("a", x)]),
        record(&[("a", y), ("b", z)]),
        pair(x, y),
    ];
    let error = Quotient::of_layer(scalar(C::U8)).join(&Quotient::of_layer(scalar(C::U16)));
    let quotients: Vec<Quotient<Small>> = [Quotient::never(), error]
        .into_iter()
        .chain(layers.iter().cloned().map(Quotient::of_layer))
        .collect();
    let domains: Vec<Domain> = [
        Domain::at_level(1),
        Domain::at_level(2),
        Domain::in_lambda(1),
        Domain::in_lambda(3),
    ]
    .into_iter()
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

    let meet = |a: &Domain, b: &Domain| SemiLatticeMeet::<Model>::meet(*a, b, &());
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
    assert_eq!(show(&mut solver, one, 4), "u8");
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
        // What is joined is the variable at the place of `either`: the
        // referents and the references to them are as they are.
        let second = if second == C::U8 { "u8" } else { "str" };
        assert_eq!(show(&mut solver, y, 4), "u8");
        assert_eq!(show(&mut solver, z, 4), second);
        assert_eq!(show(&mut solver, to_y, 4), "&u8");
        assert_eq!(show(&mut solver, to_z, 4), format!("&{second}"));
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
fn c11_a_variable_below_two_constructors_is_of_no_candidate_and_they_are_as_they_are() {
    let mut solver = Solver::<Model>::default();
    let small = written(&mut solver, scalar(C::U8));
    let wide = written(&mut solver, scalar(C::U16));
    let a = solver.variable();
    solver.bound(a, small);
    solver.bound(a, wide);
    solved(&mut solver);
    // `a` has nothing below it, so it is what is above it says: the meet of
    // two constructors, of which there is none. What is above it is as it
    // is.
    assert_eq!(show(&mut solver, a, 4), "Error");
    assert_eq!(show(&mut solver, small, 4), "u8");
    assert_eq!(show(&mut solver, wide, 4), "u16");
}

/// `let a; g(a); h(a);` as a program is drawn, in one phase: a call does not
/// bound `a` below the declared parameter, but below a variable of the call,
/// which the parameter is taken across onto by a `gather`.
#[test]
fn c11_drawn_in_one_phase_errs_at_the_calls_and_leaves_the_declarations() {
    let mut solver = Solver::<Model>::default();
    let g_parameter = written(&mut solver, scalar(C::U8));
    let h_parameter = written(&mut solver, scalar(C::U16));
    let a = solver.variable();
    let [at_g, at_h] = [(); 2].map(|()| solver.variable());
    solver.gather(Mapping::Identity, [g_parameter], [at_g]);
    solver.gather(Mapping::Identity, [h_parameter], [at_h]);
    solver.bound(a, at_g);
    solver.bound(a, at_h);
    solved(&mut solver);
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
}

#[test]
fn a_variable_below_two_shared_references_has_a_referent_below_both() {
    let mut solver = Solver::<Model>::default();
    let y1 = value(&mut solver, scalar(C::U8));
    let y2 = value(&mut solver, scalar(C::U8));
    let first = written(&mut solver, reference(false, y1));
    let second = written(&mut solver, reference(false, y2));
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
                }
                Step::Function => {
                    solver.below(id, Quotient::of_layer(function(&[parameter], parameter)))
                }
                Step::Literal => solver.below(one, R::Int.of()),
                Step::Hold if held => hold(&mut solver, c, &[one], r),
                Step::Hold => {}
                Step::Call => {
                    solver.gather(call_of(&[one], r), [id], [c]);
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

/// What a rule takes across a phase is what it was at each place: a copy of
/// a place is one type with it. `fn(&mut &mut u8)`, its parameter taken onto
/// an argument that `&mut &u8` is below too: what the two are to is one type,
/// the copy of what the parameter is to among it, and that is `&u8`, which
/// exceeds `&mut u8`. What `&mut &u8` is to is of that type, and is the
/// error too; the parameter is as it was.
#[test]
fn a_place_taken_across_a_phase_is_one_type_with_what_it_was() {
    let mut solver = Solver::<Model>::default();
    let byte = value(&mut solver, scalar(C::U8));
    let inner = value(&mut solver, reference(true, byte));
    let parameter = value(&mut solver, reference(true, inner));
    let result = value(&mut solver, scalar(C::U8));
    let f = value(&mut solver, function(&[parameter], result));
    let other = value(&mut solver, scalar(C::U8));
    let shared = value(&mut solver, reference(false, other));
    let given = value(&mut solver, reference(true, shared));
    let argument = solver.variable();
    solver.bound(given, argument);
    let (c, r) = (solver.variable(), solver.variable());
    solver.gather(call_of(&[argument], r), [f], [c]);
    solved(&mut solver);
    assert_eq!(show(&mut solver, argument, 4), "&mut Error");
    assert_eq!(show(&mut solver, parameter, 4), "&mut &mut u8");
    assert_eq!(show(&mut solver, given, 4), "&mut Error");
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
    // What is a byte alone is a byte: where it is given for a `u16`, it is
    // the place it is given at that is the error, and not it.
    assert_eq!(show(&mut solver, byte, 4), "u8");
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
    solver.gather(Mapping::Identity, [source], [taken]);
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
fn identity_apply_carries_a_type_across_a_phase() {
    let mut solver = Solver::<Model>::default();
    let source = value(&mut solver, scalar(C::U8));
    let carried = solver.variable();
    solver.gather(Mapping::Identity, [source], [carried]);
    solved(&mut solver);
    assert_eq!(show(&mut solver, carried, 4), "u8");
    assert_ne!(solver.find(carried), solver.find(source));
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
                solver.below(ids[*at], Quotient::of_layer(layer));
            }
            Stmt::Literal(at, range) => solver.below(ids[*at], range.of()),
            Stmt::Bound(lower, upper) => solver.bound(ids[*lower], ids[*upper]),
            Stmt::Call {
                function,
                arg,
                result,
            } => {
                let c = solver.variable();
                hold(&mut solver, c, &[ids[*arg]], ids[*result]);
                solver.gather(call_of(&[ids[*arg]], ids[*result]), [ids[*function]], [c]);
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

// -- A rule on what is a generic -----------------------------------------------------------------
//
// A rule reads a layer, and a generic is read through what it is within: the
// rule is put on the part of the generic, and reads what that is decided as.

/// `f(1u8)`, `f` a variable of a lambda that is in the type of no function:
/// it is no generic and nothing says what it is, so it is `!`, and the call
/// never happens, as where `f` is of no lambda.
#[test]
fn a_rule_on_a_variable_of_a_lambda_that_nothing_says_never_happens() {
    let mut solver = Solver::<Model>::default();
    let f = solver.variable();
    solver.above(f, Domain::in_lambda(1));
    let one = value(&mut solver, scalar(C::U8));
    let (result, c) = call(&mut solver, f, &[one]);
    solved(&mut solver);
    assert_eq!(show(&mut solver, result, 2), "!");
    assert!(!solver.quotient(c).expect("decided").is_error());
}

/// What a value is changed by where it passes into a type that is written:
/// of candidates whose types are decided, the one that goes from the value's
/// outermost layer to the written one is used, and what it gives is the
/// changed value. Two that take `u8` are told apart by what they give.
#[test]
fn a_change_uses_the_candidate_that_goes_to_what_is_written() {
    for (written, expected) in [(C::Str, "str"), (C::U16, "u16")] {
        let mut solver = Solver::<Model>::default();
        let candidates = vec![
            concrete(&mut solver, C::Str, C::U16),
            concrete(&mut solver, C::U8, C::Str),
            concrete(&mut solver, C::U8, C::U16),
        ];
        let given = value(&mut solver, scalar(C::U8));
        let (changed, _) = changed_by(&mut solver, candidates, given, scalar(written));
        solved(&mut solver);
        assert_eq!(show(&mut solver, changed, 4), expected);
    }
}

/// A scheme is chosen by its outermost layers too, a generic of its own
/// going with any, and is used as a function is at a call: an instance of
/// it is made where it meets the use, and what is within is tied there.
/// `u8` passing into `&u8` goes by `fn(T) -> &T` and not by
/// `fn(u8) -> u16`.
#[test]
fn a_scheme_goes_by_its_outermost_layers_and_is_instantiated_where_it_is_used() {
    let mut solver = Solver::<Model>::default();
    let candidates = vec![concrete(&mut solver, C::U8, C::U16), referring(&mut solver)];
    let given = value(&mut solver, scalar(C::U8));
    let byte = written(&mut solver, scalar(C::U8));
    let (changed, _) = changed_by(&mut solver, candidates, given, reference(false, byte));
    solved(&mut solver);
    assert_eq!(show(&mut solver, changed, 4), "&u8");
}

/// What is within is not read in choosing: where the outermost layers go and
/// what is within does not, what is within is the error where it passes
/// into what is written, as anywhere a value passes into a type. `u8`
/// passing into `&u16` goes by `fn(T) -> &T`, and what it gives, `&u8`, is
/// below `&u16`: the `u16` the position refers to is exceeded.
#[test]
fn what_is_within_a_change_that_does_not_fit_is_the_error_of_the_use() {
    let mut solver = Solver::<Model>::default();
    let candidates = vec![referring(&mut solver)];
    let given = value(&mut solver, scalar(C::U8));
    let wide = written(&mut solver, scalar(C::U16));
    let (changed, position) = changed_by(&mut solver, candidates, given, reference(false, wide));
    solved(&mut solver);
    assert_eq!(show(&mut solver, changed, 4), "&u8");
    assert_eq!(show(&mut solver, position, 4), "&Error");
}

/// Where several candidates go, or none does, no one is used: the changed
/// value is the error that there is no candidate, by those that go where
/// several do, and by every candidate where none does.
#[test]
fn a_change_of_several_candidates_or_of_none_is_the_error() {
    for (takes, by) in [([C::U8, C::U8], 2), ([C::Str, C::Str], 2)] {
        let mut solver = Solver::<Model>::default();
        let candidates = vec![
            concrete(&mut solver, takes[0], C::U16),
            concrete(&mut solver, takes[1], C::U16),
            concrete(&mut solver, C::U8, C::Str),
        ];
        let given = value(&mut solver, scalar(C::U8));
        let (changed, _) = changed_by(&mut solver, candidates.clone(), given, scalar(C::U16));
        solved(&mut solver);
        let is = solver.quotient(changed).expect("decided").clone();
        let reasons: Vec<&Reason> = is.broken().into_iter().flat_map(|b| b.reasons()).collect();
        let [Reason::NoCandidate { by: named }] = reasons.as_slice() else {
            panic!("of {takes:?}: {is:?}");
        };
        let expected: Vec<ClassId> = match takes[0] {
            C::U8 => candidates[..by].to_vec(),
            _ => candidates.clone(),
        };
        let named: Vec<ClassId> = named.iter().map(|id| solver.find(id)).collect();
        let expected: Vec<ClassId> = expected.into_iter().map(|id| solver.find(id)).collect();
        assert_eq!(named, expected, "of {takes:?}");
    }
}

/// A value whose outermost layer is below what is written passes as it is,
/// whatever conversion would go too: as it is is the closest change. `u8`
/// passing into `u8` is `u8`, where no candidate goes and where
/// `fn(u8) -> !` does, which would give `!`.
#[test]
fn a_value_that_passes_as_it_is_is_not_changed() {
    for goes in [false, true] {
        let mut solver = Solver::<Model>::default();
        let takes = written(&mut solver, scalar(if goes { C::U8 } else { C::Str }));
        let gives = never(&mut solver);
        let candidates = vec![written(&mut solver, function(&[takes], gives))];
        let given = value(&mut solver, scalar(C::U8));
        let (changed, _) = changed_by(&mut solver, candidates, given, scalar(C::U8));
        solved(&mut solver);
        assert_eq!(
            show(&mut solver, changed, 4),
            "u8",
            "where one goes: {goes}"
        );
    }
}

/// A candidate whose type is decided whole: `fn(takes) -> gives`.
fn concrete(solver: &mut Solver<Model>, takes: C, gives: C) -> ClassId {
    let (takes, gives) = (
        written(solver, scalar(takes)),
        written(solver, scalar(gives)),
    );
    written(solver, function(&[takes], gives))
}

/// The scheme `fn(T) -> &T`, defined at lambda level 1.
fn referring(solver: &mut Solver<Model>) -> ClassId {
    let t = solver.variable();
    solver.above(t, Domain::in_lambda(1));
    let gives = solver.variable();
    solver.above(gives, Domain::in_lambda(1));
    solver.below(gives, Quotient::of_layer(reference(false, t)));
    let scheme = solver.variable();
    let layer = Layer::new(C::Fn(1), I::Unit, [(P::Param(0), t), (P::Result, gives)]);
    crate::type_model::define(1, layer, scheme, solver);
    scheme
}

/// What `given` is changed to by `candidates` where it passes into a type
/// written as `layer`, and the position it is written at: what is changed is
/// a variable a `settle` of [`Demand::Change`] is onto, below the position. The settle reads
/// what is written from a variable of its own, the layer below it with the
/// same parts, which is bound to nothing: the position is above what the
/// settle is onto, so it is of its component, which waits for the settle.
fn changed_by(
    solver: &mut Solver<Model>,
    candidates: Vec<ClassId>,
    given: ClassId,
    layer: Layer<Small>,
) -> (ClassId, ClassId) {
    let (read, position) = (written(solver, layer.clone()), written(solver, layer));
    let changed = solver.variable();
    let demand = Demand::Change {
        parameter: P::Param(0),
        result: P::Result,
    };
    let from = [given, read].into_iter().chain(candidates);
    solver.settle(demand, from, changed);
    solver.bound(changed, position);
    (changed, position)
}

/// `|f| f(1u8)`, `f` the parameter of a function: it is a generic of the
/// function, and the rule of a call does not hold of a generic. The call is
/// the error, by the rule.
#[test]
fn a_rule_does_not_hold_of_a_generic() {
    let mut solver = Solver::<Model>::default();
    let f = solver.variable();
    solver.above(f, Domain::in_lambda(1));
    let one = value(&mut solver, scalar(C::U8));
    let (result, c) = call(&mut solver, f, &[one]);
    let given = solver.variable();
    solver.above(given, Domain::in_lambda(1));
    solver.bound(result, given);
    let function = solver.variable();
    let layer = Layer::new(C::Fn(1), I::Unit, [(P::Param(0), f), (P::Result, given)]);
    crate::type_model::define(1, layer, function, &mut solver);
    solved(&mut solver);
    let called = solver.quotient(c).expect("decided").clone();
    let reasons: Vec<&Reason> = called.broken().expect("the error").reasons().collect();
    assert!(matches!(reasons[..], [Reason::RuleDoesNotHold { .. }]));
}

/// A generic that is one type with a function, by what it meets after it is
/// decided, is read as that function: the rule is put on what the generic is
/// within, and the call is of it.
#[test]
fn a_rule_reads_a_generic_through_what_it_is_within() {
    let mut solver = Solver::<Model>::default();
    let f = solver.variable();
    solver.above(f, Domain::in_lambda(1));
    let one = value(&mut solver, scalar(C::U8));
    let (result, _) = call(&mut solver, f, &[one]);
    // `f` is taken across a phase, and what it is taken to meets a function.
    let taken = solver.variable();
    solver.above(taken, Domain::in_lambda(1));
    solver.gather(Mapping::Identity, [f], [taken]);
    let parameter = written(&mut solver, scalar(C::U8));
    let gives = written(&mut solver, scalar(C::Str));
    let function = written(&mut solver, function(&[parameter], gives));
    let met = solver.variable();
    solver.above(met, Domain::in_lambda(1));
    solver.bound(taken, met);
    solver.bound(function, met);
    solved(&mut solver);
    assert_eq!(show(&mut solver, result, 2), "str");
}

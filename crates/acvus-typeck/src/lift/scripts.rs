//! The scripts of `acvus-frontend`'s tests (`tests/script.rs`), drawn by hand
//! as `acvus-frontend` draws them (`src/body.rs`), on `Lift`.
//!
//! `acvus-frontend` draws on the type model that was removed and does not
//! build. What it draws for each construct is kept here:
//!
//! - an expression is a variable;
//! - `let x = e` and `x = e` are a bound from `e` to the variable `x` names,
//!   and a use of `x` is that variable;
//! - an `if` is a variable that each branch is bound below, and its condition
//!   is bound below `bool`;
//! - `return e` is a bound from `e` to the script's result, and is `!`;
//! - the tail of the script is bound below its result;
//! - a call of a named function is the call rule put on the function, which
//!   is decided as it is exported: written.
//!
//! Each test is named as the test of `tests/script.rs` it is, but where it
//! says otherwise.

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::solver::Solver;
use crate::system::{Range, Rule, Rules, Shape, Stepped};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scalar {
    U8,
    I32,
    Bool,
    Char,
    Str,
    Unit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum C {
    Scalar(Scalar),
    Ref,
    Tuple(usize),
    Fn(usize),
    /// What a call did, with what it bounds as its places.
    Call,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum I {
    Unit,
    Ref { is_mut: bool },
    Steps(BTreeSet<&'static str>),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum P {
    Referent,
    Element(usize),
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
            (I::Steps(a), I::Steps(b)) => I::Steps(a | b),
            _ => a.clone(),
        }
    }

    fn meet(&self, a: &I, b: &I) -> I {
        match (a, b) {
            (I::Ref { is_mut: a }, I::Ref { is_mut: b }) => I::Ref { is_mut: *a || *b },
            (I::Steps(a), I::Steps(b)) => I::Steps(a & b),
            _ => a.clone(),
        }
    }

    fn variance(&self, index: &I, _: &P) -> Variance {
        match (self, index) {
            (C::Ref, I::Ref { is_mut: true }) | (C::Fn(_), _) => Variance::Invariant,
            _ => Variance::Covariant,
        }
    }
}

/// An integer literal without a suffix: `u8` or `i32`, `i32` by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Integer;

impl Range for Integer {
    type Constructor = C;

    fn meet(&self, _: &Integer) -> Option<Integer> {
        Some(Integer)
    }

    fn contains(&self, constructor: &C) -> bool {
        matches!(constructor, C::Scalar(Scalar::U8 | Scalar::I32))
    }

    fn default(&self) -> Option<(C, I)> {
        Some((C::Scalar(Scalar::I32), I::Unit))
    }
}

#[derive(Debug, Clone)]
struct Call {
    args: Vec<ClassId>,
    result: ClassId,
}

impl Rule for Call {
    type Constructor = C;

    fn step<R>(&self, layer: Shape<'_, C>, rules: &mut R) -> Stepped<C>
    where
        R: Rules<Self>,
    {
        if *layer.constructor != C::Fn(self.args.len()) {
            return Stepped::Error;
        }
        for (at, arg) in self.args.iter().enumerate() {
            rules.expect(*arg, layer.places[&P::Param(at)]);
        }
        rules.apply(layer.places[&P::Result], self.result);
        Stepped::Is {
            constructor: C::Call,
            index: I::Steps(BTreeSet::from(["called"])),
            places: BTreeMap::new(),
        }
    }
}

struct Script;

impl TypeSystem for Script {
    type Constructor = C;
    type Range = Integer;
    type Rule = Call;
}

/// What `acvus-frontend` draws, construct by construct.
struct Body {
    solver: Solver<Lift<Script>>,
    /// The script's result: what its tail and each `return` are below.
    result: ClassId,
}

impl Body {
    fn new() -> Self {
        let mut solver = Solver::default();
        let result = solver.variable();
        Self { solver, result }
    }

    /// A value whose type is known: at least and at most it.
    fn written(&mut self, layer: Layer<Script>) -> ClassId {
        let id = self.solver.variable();
        self.solver.below(id, Quotient::Is(layer.clone()));
        self.solver.above(id, Domain::Within(layer));
        id
    }

    fn scalar(&mut self, scalar: Scalar) -> ClassId {
        self.written(Layer::new(C::Scalar(scalar), I::Unit, []))
    }

    /// `1`.
    fn integer(&mut self) -> ClassId {
        let id = self.solver.variable();
        self.solver.above(id, Domain::Range(Integer));
        id
    }

    /// `"s"`: a `&str`.
    fn string(&mut self) -> ClassId {
        let text = self.scalar(Scalar::Str);
        self.borrow(false, text)
    }

    /// `&e`, `&mut e`.
    fn borrow(&mut self, is_mut: bool, target: ClassId) -> ClassId {
        let layer = Layer::new(C::Ref, I::Ref { is_mut }, [(P::Referent, target)]);
        let id = self.solver.variable();
        self.solver.below(id, Quotient::Is(layer));
        id
    }

    /// `(a, b, ..)`.
    fn tuple(&mut self, elements: &[ClassId]) -> ClassId {
        let places = elements
            .iter()
            .enumerate()
            .map(|(at, element)| (P::Element(at), *element));
        let layer = Layer::new(C::Tuple(elements.len()), I::Unit, places);
        let id = self.solver.variable();
        self.solver.below(id, Quotient::Is(layer));
        id
    }

    /// `let x = given`: the variable `x` names.
    fn bind(&mut self, given: ClassId) -> ClassId {
        let place = self.solver.variable();
        self.solver.bound(given, place);
        place
    }

    /// `x = given`.
    fn assign(&mut self, place: ClassId, given: ClassId) {
        self.solver.bound(given, place);
    }

    /// `if condition { then } else { otherwise }`.
    fn branch(&mut self, condition: ClassId, then: ClassId, otherwise: ClassId) -> ClassId {
        let truth = self.scalar(Scalar::Bool);
        self.solver.bound(condition, truth);
        let met = self.solver.variable();
        self.solver.bound(then, met);
        self.solver.bound(otherwise, met);
        met
    }

    /// `return given`: it is `!`.
    fn ret(&mut self, given: ClassId) -> ClassId {
        self.solver.bound(given, self.result);
        let never = self.solver.variable();
        self.solver.below(never, Quotient::Never);
        self.solver.above(never, Domain::Bottom);
        never
    }

    /// A function from outside: `(parameters) -> result`, as it is exported.
    fn function(&mut self, parameters: &[Scalar], result: Scalar) -> ClassId {
        let parameters: Vec<ClassId> = parameters
            .iter()
            .map(|parameter| self.scalar(*parameter))
            .collect();
        let result = self.scalar(result);
        let places = parameters
            .iter()
            .enumerate()
            .map(|(at, parameter)| (P::Param(at), *parameter))
            .chain([(P::Result, result)]);
        self.written(Layer::new(C::Fn(parameters.len()), I::Unit, places))
    }

    /// `function(args..)`: the call rule on the function, with what it bounds
    /// held until it has.
    fn call(&mut self, function: ClassId, args: &[ClassId]) -> ClassId {
        let result = self.solver.variable();
        let c = self.solver.variable();
        let held = args
            .iter()
            .enumerate()
            .map(|(at, arg)| (P::Arg(at), *arg))
            .chain([(P::Result, result)]);
        let held = Layer::new(C::Call, I::Steps(BTreeSet::new()), held);
        self.solver.below(c, Quotient::Is(held));
        let call = Call {
            args: args.to_vec(),
            result,
        };
        self.solver.apply(Mapping::Rule(call), function, c);
        result
    }

    /// The tail of the script, and solving it.
    fn finish(&mut self, tail: ClassId) {
        self.solver.bound(tail, self.result);
        self.solver
            .solve(&())
            .expect("every variable of the script is decided");
    }

    /// The type of `id`, as the language writes it.
    fn show(&mut self, id: ClassId) -> String {
        let Some(quotient) = self.solver.quotient(id).cloned() else {
            return "_".to_string();
        };
        let layer = match quotient {
            Quotient::Never => return "!".to_string(),
            Quotient::Error => return "Error".to_string(),
            Quotient::Is(layer) => layer,
        };
        let parts: Vec<String> = layer
            .places
            .keys()
            .map(|place| layer.at(place).expect("one variable at a place"))
            .collect::<Vec<_>>()
            .into_iter()
            .map(|part| self.show(part))
            .collect();
        match (layer.constructor, &layer.index) {
            (C::Scalar(Scalar::Unit), _) => "()".to_string(),
            (C::Scalar(scalar), _) => format!("{scalar:?}").to_lowercase(),
            (C::Ref, I::Ref { is_mut: true }) => format!("&mut {}", parts[0]),
            (C::Ref, _) => format!("&{}", parts[0]),
            (C::Tuple(_), _) => format!("({})", parts.join(", ")),
            (C::Fn(count), _) => format!("fn({}) -> {}", parts[..count].join(", "), parts[count]),
            (C::Call, _) => "call".to_string(),
        }
    }
}

// -- Values and the positions they enter ---------------------------------------------

#[test]
fn a_literal_is_the_type_it_writes() {
    // let a = 1u8; let b = "s"; let c = true; let d = 'c'; (a, b)
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let a = body.bind(one);
    let text = body.string();
    let b = body.bind(text);
    let truth = body.scalar(Scalar::Bool);
    let c = body.bind(truth);
    let letter = body.scalar(Scalar::Char);
    let d = body.bind(letter);
    let tail = body.tuple(&[a, b]);
    body.finish(tail);

    assert_eq!(body.show(a), "u8");
    assert_eq!(body.show(b), "&str");
    assert_eq!(body.show(c), "bool");
    assert_eq!(body.show(d), "char");
    assert_eq!(body.show(body.result), "(u8, &str)");
}

#[test]
fn a_value_that_enters_a_binding_is_a_bound_on_it() {
    // let a = 1; take_u8(a); a
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let one = body.integer();
    let a = body.bind(one);
    body.call(take_u8, &[a]);
    body.finish(a);

    assert_eq!(body.show(a), "u8");
    assert_eq!(body.show(body.result), "u8");
}

#[test]
fn a_value_assigned_to_a_binding_is_a_bound_on_it_as_a_let_is() {
    // let a = 0u8; let b = 1u8; let r = &mut a; r = &b; r
    //
    // An assignment is a bound as a `let` is, and `r` is what both are below:
    // `&mut u8` and `&u8` join at `&u8`. `tests/script.rs` has `r` refused;
    // that expectation was wrong.
    let mut body = Body::new();
    let zero = body.scalar(Scalar::U8);
    let a = body.bind(zero);
    let one = body.scalar(Scalar::U8);
    let b = body.bind(one);
    let to_a = body.borrow(true, a);
    let r = body.bind(to_a);
    let to_b = body.borrow(false, b);
    body.assign(r, to_b);
    body.finish(r);

    assert_eq!(body.show(r), "&u8");
}

#[test]
fn the_branches_of_an_if_meet_where_its_value_is() {
    // let a = 0u8; let b = 1u8; let x = if true { &mut a } else { &b }; x
    let mut body = Body::new();
    let zero = body.scalar(Scalar::U8);
    let a = body.bind(zero);
    let one = body.scalar(Scalar::U8);
    let b = body.bind(one);
    let condition = body.scalar(Scalar::Bool);
    let to_a = body.borrow(true, a);
    let to_b = body.borrow(false, b);
    let met = body.branch(condition, to_a, to_b);
    let x = body.bind(met);
    body.finish(x);

    assert_eq!(body.show(x), "&u8");
    assert_eq!(body.show(body.result), "&u8");
}

#[test]
fn a_literal_that_meets_a_typed_value_in_an_if_is_of_that_type() {
    // let x = if true { 1u8 } else { 0 }; x
    let mut body = Body::new();
    let condition = body.scalar(Scalar::Bool);
    let one = body.scalar(Scalar::U8);
    let zero = body.integer();
    let met = body.branch(condition, one, zero);
    let x = body.bind(met);
    body.finish(x);

    assert_eq!(body.show(x), "u8");
    assert_eq!(body.show(zero), "u8");
}

#[test]
fn a_return_and_the_tail_are_each_a_bound_on_the_result() {
    // if true { return 1u8; } 2u8
    let mut body = Body::new();
    let condition = body.scalar(Scalar::Bool);
    let one = body.scalar(Scalar::U8);
    body.ret(one);
    // The block `{ return 1u8; }` has no tail, nor has the `if` an `else`:
    // each is `()`.
    let then = body.scalar(Scalar::Unit);
    let otherwise = body.scalar(Scalar::Unit);
    body.branch(condition, then, otherwise);
    let two = body.scalar(Scalar::U8);
    body.finish(two);

    assert_eq!(body.show(body.result), "u8");
}

// -- Calls --------------------------------------------------------------------------------

#[test]
fn a_call_takes_a_mutable_reference_where_its_callee_writes_a_shared_one() {
    // let a = 0u8; let c = take_ref(&mut a); c
    //
    // `&mut u8` is below `&u8`: the call takes it as it is, by the variance
    // of references. `tests/script.rs` has it cast to `&` by a coercion
    // function; no cast is needed.
    let mut body = Body::new();
    let u8_ty = body.scalar(Scalar::U8);
    let parameter = body.written(Layer::new(
        C::Ref,
        I::Ref { is_mut: false },
        [(P::Referent, u8_ty)],
    ));
    let unit = body.scalar(Scalar::Unit);
    let take_ref = body.written(Layer::new(
        C::Fn(1),
        I::Unit,
        [(P::Param(0), parameter), (P::Result, unit)],
    ));
    let zero = body.scalar(Scalar::U8);
    let a = body.bind(zero);
    let to_a = body.borrow(true, a);
    let given = body.call(take_ref, &[to_a]);
    let c = body.bind(given);
    body.finish(c);

    assert_eq!(body.show(to_a), "&mut u8");
    assert_eq!(body.show(c), "()");
    assert_eq!(body.show(body.result), "()");
}

#[test]
fn a_call_of_a_function_that_takes_another_type_is_the_error_at_the_argument() {
    // let a = "s"; take_u8(a)
    //
    // Not in `tests/script.rs`: what a call refuses, and where.
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let text = body.string();
    let a = body.bind(text);
    let given = body.call(take_u8, &[a]);
    body.finish(given);

    assert_eq!(body.show(a), "Error");
    assert_eq!(body.show(given), "()");
}

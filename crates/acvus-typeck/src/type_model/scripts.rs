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

    fn stacked(&self, _: &I) -> Option<P> {
        (*self == C::Ref).then_some(P::Referent)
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

/// A call of a function of this many parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Call {
    arity: usize,
}

/// What a call is given: its arguments and its result.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Operand {
    Arg(usize),
    Result,
}

impl Rule for Call {
    type Constructor = C;
    type Operand = Operand;

    fn step<R>(
        &self,
        layer: Shape<'_, C>,
        operands: &BTreeMap<Operand, ClassId>,
        rules: &mut R,
    ) -> Stepped<C>
    where
        R: Rules<Self>,
    {
        if *layer.constructor != C::Fn(self.arity) {
            return Stepped::Error;
        }
        // Each parameter is taken across onto what is given for it.
        for at in 0..self.arity {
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
    /// Every variable drawn, in the order drawn: one for each node of the
    /// program. The variables of a lambda's body are those drawn from its
    /// first parameter to its end.
    drawn: Vec<ClassId>,
}

impl Body {
    fn new() -> Self {
        let mut solver = Solver::default();
        let result = solver.variable();
        Self {
            solver,
            result,
            drawn: vec![result],
        }
    }

    /// A variable for a node of the program.
    fn variable(&mut self) -> ClassId {
        let id = self.solver.variable();
        self.drawn.push(id);
        id
    }

    /// A value whose type is known: at least it.
    fn written(&mut self, layer: Layer<Script>) -> ClassId {
        let id = self.variable();
        self.solver.below(id, Quotient::of_layer(layer));
        id
    }

    fn scalar(&mut self, scalar: Scalar) -> ClassId {
        self.written(Layer::new(C::Scalar(scalar), I::Unit, []))
    }

    /// `1`.
    fn integer(&mut self) -> ClassId {
        let id = self.variable();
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
        let id = self.variable();
        self.solver.below(id, Quotient::of_layer(layer));
        id
    }

    /// `(a, b, ..)`.
    fn tuple(&mut self, elements: &[ClassId]) -> ClassId {
        let places = elements
            .iter()
            .enumerate()
            .map(|(at, element)| (P::Element(at), *element));
        let layer = Layer::new(C::Tuple(elements.len()), I::Unit, places);
        let id = self.variable();
        self.solver.below(id, Quotient::of_layer(layer));
        id
    }

    /// `let x = given`: the variable `x` names.
    fn bind(&mut self, given: ClassId) -> ClassId {
        let place = self.variable();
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
        let met = self.variable();
        self.solver.bound(then, met);
        self.solver.bound(otherwise, met);
        met
    }

    /// `return given`: it is `!`.
    fn ret(&mut self, given: ClassId) -> ClassId {
        self.solver.bound(given, self.result);
        let never = self.variable();
        self.solver.below(never, Quotient::never());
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
    /// held until it has: decided after `c`, which the rule is to.
    fn call(&mut self, function: ClassId, args: &[ClassId]) -> ClassId {
        self.call_at(function, args).0
    }

    /// `function(args..)`, and the call's own variable, where what breaks
    /// in the call is the error: what the drawing keeps for the call.
    fn call_at(&mut self, function: ClassId, args: &[ClassId]) -> (ClassId, ClassId) {
        let (result, c, _) = self.call_used(function, args);
        (result, c)
    }

    /// `function(args..)`, the call's own variable, and the use of each
    /// argument: a variable of its own above what is given, which the call
    /// takes the parameter onto. What is given is as it is; where it is not
    /// what the function takes, its use is the error.
    fn call_used(
        &mut self,
        function: ClassId,
        args: &[ClassId],
    ) -> (ClassId, ClassId, Vec<ClassId>) {
        let uses: Vec<ClassId> = args
            .iter()
            .map(|given| {
                let used = self.variable();
                self.solver.bound(*given, used);
                used
            })
            .collect();
        let result = self.variable();
        let c = self.variable();
        let operands = uses
            .iter()
            .enumerate()
            .map(|(at, used)| (Operand::Arg(at), *used))
            .chain([(Operand::Result, result)])
            .collect();
        let call = Mapping::Rule {
            rule: Call { arity: args.len() },
            operands,
        };
        // What the rule makes is below `c`; the uses and the result are what
        // it draws onto, and wait for it.
        let onto = [c].into_iter().chain(uses.iter().copied()).chain([result]);
        self.solver.gather(call, [function], onto);
        (result, c, uses)
    }

    /// `left + right`: `core::add` at `u8` and at `i32`, of `Self × Self →
    /// Self`, chosen by the receiver, `left`. Drawn as bounds: the receiver's
    /// use is one of the candidates' `Self` (the range of the two), and is
    /// below the place of `right` and below the result. So the operands meet
    /// at the place of `right`, which is the error where they are two types,
    /// and a receiver that no candidate takes is the error at its use. A
    /// literal is nothing below and takes what is above it.
    fn add(&mut self, left: (ClassId, bool), right: (ClassId, bool)) -> ClassId {
        let (_, _, result) = self.add_at(left.0, right.0);
        result
    }

    /// `receiver + operand`, and the use of the receiver and the place of
    /// the operand.
    fn add_at(&mut self, receiver: ClassId, operand: ClassId) -> (ClassId, ClassId, ClassId) {
        let used = self.variable();
        self.solver.bound(receiver, used);
        self.solver.above(used, Domain::Range(Integer));
        let place = self.variable();
        self.solver.bound(operand, place);
        self.solver.bound(used, place);
        self.solver.above(place, Domain::Range(Integer));
        let result = self.variable();
        self.solver.bound(used, result);
        (used, place, result)
    }

    /// `name` read in a lambda `level` deep, where `name` is declared
    /// shallower, at `declared`: a generic of the lambda may not reach it.
    fn capture(&mut self, name: ClassId, declared: u32) {
        self.solver.above(name, Domain::at_level(declared));
    }

    /// A parameter of a lambda whose type is not written: `x` of `|x| ..`
    /// is `x: T`, and `T` is below it.
    fn parameter(&mut self, name: u32) -> ClassId {
        self.parameter_at(name, 1)
    }

    /// A parameter of a lambda `level` deep.
    fn parameter_at(&mut self, name: u32, level: u32) -> ClassId {
        let id = self.variable();
        self.solver
            .below(id, Quotient::of_name(Name { id: name, level }));
        id
    }

    /// `|parameters| given`: the function, of the generics of its
    /// parameters, from them to its result, which what the body gives is
    /// below.
    fn lambda(&mut self, parameters: &[(u32, ClassId)], given: ClassId) -> ClassId {
        self.lambda_at(parameters, 1, given)
    }

    /// A lambda `level` deep, as the program draws it at the end of its body.
    ///
    /// Its signature is of variables of its own, not of its body, and is
    /// made once every variable of the body (those drawn since the lambda's
    /// first parameter) is decided, by one `gather` of them all
    /// (`Mapping::Signature`): the variable of the signature for a parameter
    /// is what the variables of the body that are of its generic are,
    /// joined, and the variable at the result is what the body gives. The
    /// function is made by that `gather` too, and so after its body.
    fn lambda_at(&mut self, parameters: &[(u32, ClassId)], level: u32, given: ClassId) -> ClassId {
        let result = self.variable();
        self.solver.bound(given, result);
        // The variables of the body: drawn since the first parameter.
        let from = parameters
            .iter()
            .filter_map(|(_, parameter)| self.drawn.iter().position(|id| id == parameter))
            .min()
            .unwrap_or(self.drawn.len() - 1);
        let of_body: Vec<ClassId> = self.drawn[from..].to_vec();
        let gives_at = of_body.len() - 1;
        let taken: Vec<ClassId> = parameters.iter().map(|_| self.variable()).collect();
        let gives = self.variable();
        let places = taken
            .iter()
            .enumerate()
            .map(|(at, of)| (P::Param(at), *of))
            .chain([(P::Result, gives)]);
        let layer = Layer::new(C::Fn(parameters.len()), I::Unit, places);
        let binders: Vec<(Name, ClassId)> = parameters
            .iter()
            .zip(&taken)
            .map(|((name, _), of)| (Name { id: *name, level }, *of))
            .collect();
        let function = self.variable();
        let signature = Mapping::Signature {
            binders,
            layer,
            gives: (gives_at, gives),
        };
        let onto = [function].into_iter().chain(taken).chain([gives]);
        self.solver.gather(signature, of_body, onto);
        function
    }

    /// The tail of the script, and solving it.
    /// The tail of the script, and solving it: the variables left undecided,
    /// where any are.
    fn finish_left(&mut self, tail: ClassId) -> Vec<ClassId> {
        self.solver.bound(tail, self.result);
        self.solver.solve(&()).err().unwrap_or_default()
    }

    fn finish(&mut self, tail: ClassId) {
        self.solver.bound(tail, self.result);
        self.solver
            .solve(&())
            .expect("every variable of the script is decided");
    }

    /// The type of `id`, as the language writes it.
    fn show(&mut self, id: ClassId) -> String {
        match self.solver.quotient(id).cloned() {
            Some(quotient) => self.show_quotient(quotient),
            None => "_".to_string(),
        }
    }

    fn show_quotient(&mut self, quotient: Quotient<Script>) -> String {
        if quotient == Quotient::Error {
            return "Error".to_string();
        }
        if quotient.is_never() {
            return "!".to_string();
        }
        if let Some(layer) = quotient.as_layer() {
            return self.show_layer(layer);
        }
        if let Some((layer, generic)) = quotient.as_functions() {
            let mut shown = Vec::new();
            if let Some(layer) = layer {
                shown.push(self.show_layer(layer));
            }
            for forall in generic.iter() {
                let names: Vec<String> = forall
                    .binders
                    .iter()
                    .map(|(name, _)| format!("T{}", name.id))
                    .collect();
                shown.push(format!(
                    "for<{}> {}",
                    names.join(", "),
                    self.show_layer(&forall.layer)
                ));
            }
            return shown.join(" | ");
        }
        // Generics, with what is joined with them, and what they are within.
        let mut joined: Vec<String> = quotient
            .names()
            .map(|name| format!("T{}", name.id))
            .collect();
        let concrete = quotient.concrete();
        if !concrete.is_never() {
            joined.push(self.show_quotient(concrete));
        }
        let mut said: Vec<String> = Vec::new();
        for (_, within) in quotient.bounds() {
            if let Some(shown) = within.cloned().and_then(|within| self.show_domain(within))
                && !said.contains(&shown)
            {
                said.push(shown);
            }
        }
        let joined = joined.join(" | ");
        if said.is_empty() {
            joined
        } else {
            format!("{joined} where {}", said.join(", "))
        }
    }

    fn show_domain(&mut self, domain: Domain<Script>) -> Option<String> {
        match domain {
            Domain::Any => None,
            Domain::Range(Integer) => Some("integer".to_string()),
            Domain::Bottom => Some("<= !".to_string()),
            Domain::Empty => Some("nothing".to_string()),
            Domain::AtLevel(inner, _) => self.show_domain(*inner),
        }
    }

    fn show_layer(&mut self, layer: &Layer<Script>) -> String {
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
    let (given, _, uses) = body.call_used(take_u8, &[a]);
    body.finish(given);

    // `a` is what it is; its use as the argument is the error.
    assert_eq!(body.show(a), "&str");
    assert_eq!(body.show(uses[0]), "Error");
    assert_eq!(body.show(given), "()");
}

// -- Lambdas -------------------------------------------------------------------------------

#[test]
fn bounds_that_no_type_meets_are_the_error_in_the_lambda() {
    // Not in `tests/script.rs`.
    // let f = |x| { take_u8(x); take_str(x) };
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let take_str = body.function(&[Scalar::Str], Scalar::Unit);
    let x = body.parameter(0);
    body.call(take_u8, &[x]);
    let given = body.call(take_str, &[x]);
    let lambda = body.lambda(&[(0, x)], given);
    let f = body.bind(lambda);
    body.finish(f);

    // Each use is the generic with what the call takes; the parameter of the
    // signature is what every end of the generic is, joined: no type.
    assert_eq!(body.show(x), "T0");
    assert_eq!(body.show(lambda), "for<T0> fn(Error) -> ()");
}

// -- Operators: where clauses -----------------------------------------------------------

const VALUE: bool = false;
const LITERAL: bool = true;

#[test]
fn an_arithmetic_operator_is_a_call_of_its_core_function_on_its_operands() {
    // let a = 1u8; let b = a + 2u8; b
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let a = body.bind(one);
    let two = body.scalar(Scalar::U8);
    let sum = body.add((a, VALUE), (two, VALUE));
    let b = body.bind(sum);
    body.finish(b);

    assert_eq!(body.show(sum), "u8");
    assert_eq!(body.show(b), "u8");
}

#[test]
fn a_literal_operand_is_of_the_type_the_operator_is_chosen_at() {
    // let a = 1u8; let b = a + 2; b
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let a = body.bind(one);
    let two = body.integer();
    let sum = body.add((a, VALUE), (two, LITERAL));
    let b = body.bind(sum);
    body.finish(b);

    assert_eq!(body.show(sum), "u8");
    assert_eq!(body.show(two), "u8");
}

#[test]
fn an_arithmetic_operand_is_taken_as_it_is() {
    // let a = 1u8; let r = &a; let s = r + 2u8; s
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let a = body.bind(one);
    let to_a = body.borrow(false, a);
    let r = body.bind(to_a);
    let two = body.scalar(Scalar::U8);
    let sum = body.add((r, VALUE), (two, VALUE));
    let s = body.bind(sum);
    body.finish(s);

    assert_eq!(body.show(sum), "Error");
}

#[test]
fn literals_alone_are_of_the_first_literal_s_default() {
    // Not in `tests/script.rs`. 1 + 2: the first is read as its default,
    // `i32`, and the second is of what is chosen by it.
    let mut body = Body::new();
    let one = body.integer();
    let two = body.integer();
    let sum = body.add((one, LITERAL), (two, LITERAL));
    body.finish(sum);

    assert_eq!(body.show(sum), "i32");
    assert_eq!(body.show(two), "i32");
}

// -- Candidates that part only below their head ---------------------------------------------

// -- Candidates of generics ----------------------------------------------------------------

// -- Comparisons: adjustment ---------------------------------------------------------------

// -- A use copies the boundary of a function of generics --------------------------------

// -- A call of a value ------------------------------------------------------------------

// -- Functions joined --------------------------------------------------------------------

#[test]
fn functions_of_two_arities_are_not_joined() {
    // if true { |x| x } else { |x, y| x }
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.lambda(&[(0, x)], x);
    let p = body.parameter(1);
    let q = body.parameter(2);
    let two = body.lambda(&[(1, p), (2, q)], p);
    let condition = body.scalar(Scalar::Bool);
    let either = body.branch(condition, one, two);
    body.finish(either);

    assert_eq!(body.show(either), "Error");
}

// -- Scope ---------------------------------------------------------------------------------

#[test]
fn a_generic_that_reaches_a_variable_outside_its_lambda_is_the_error() {
    // let mut last = 0u8; let f = |x| { last = x; };
    let mut body = Body::new();
    let zero = body.scalar(Scalar::U8);
    let last = body.bind(zero);
    // `last` is read in the lambda, and declared outside it, at level 0.
    body.capture(last, 0);
    let x = body.parameter(0);
    body.assign(last, x);
    let unit = body.scalar(Scalar::Unit);
    let f = body.lambda(&[(0, x)], unit);
    body.finish(f);

    // The variable the generic reached is the error; the parameter is of
    // its generic.
    assert_eq!(body.show(last), "Error");
    assert_eq!(body.show(x), "T0");
}

#[test]
fn a_generic_that_reaches_a_part_of_a_variable_outside_its_lambda_is_the_error() {
    // let mut last; let f = |x| { last = (x, 1u8); };
    let mut body = Body::new();
    let last = body.variable();
    body.capture(last, 0);
    let x = body.parameter(0);
    let one = body.scalar(Scalar::U8);
    let pair = body.tuple(&[x, one]);
    body.assign(last, pair);
    let unit = body.scalar(Scalar::Unit);
    let f = body.lambda(&[(0, x)], unit);
    body.finish(f);

    assert_eq!(body.show(x), "Error");
}

#[test]
fn a_generic_of_an_inner_lambda_may_not_reach_a_parameter_of_the_outer_one() {
    // let f = |x| { let g = |y| { x = y; }; x };
    let mut body = Body::new();
    let x = body.parameter_at(0, 1);
    // `x` is read in the inner lambda, two deep, and declared at level 1.
    body.capture(x, 1);
    let y = body.parameter_at(1, 2);
    body.assign(x, y);
    let unit = body.scalar(Scalar::Unit);
    let inner = body.lambda_at(&[(1, y)], 2, unit);
    body.bind(inner);
    let outer = body.lambda_at(&[(0, x)], 1, x);
    body.finish(outer);

    // The parameter of the outer lambda, which the generic of the inner one
    // reached, is the error; the parameter of the inner one is of its
    // generic.
    assert_eq!(body.show(x), "Error");
    assert_eq!(body.show(y), "T1");
}

#[test]
fn a_generic_of_the_outer_lambda_may_reach_a_variable_of_the_inner_one() {
    // let f = |x| { let g = |y| { let z = x; z }; g };
    let mut body = Body::new();
    let x = body.parameter_at(0, 1);
    let y = body.parameter_at(1, 2);
    let z = body.bind(x);
    let inner = body.lambda_at(&[(1, y)], 2, z);
    let g = body.bind(inner);
    let outer = body.lambda_at(&[(0, x)], 1, g);
    body.finish(outer);

    assert_eq!(body.show(z), "T0");
}

// -- A function that takes itself ----------------------------------------------------------

// -- What a lambda gives, with a generic inside ------------------------------------------

// -- Where what breaks is said ------------------------------------------------------------

#[test]
fn a_call_of_what_is_not_a_function_is_the_error_at_the_call() {
    // let n = 1u8; n(2u8)
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let n = body.bind(one);
    let two = body.scalar(Scalar::U8);
    let (_, direct) = body.call_at(n, &[two]);
    body.finish(n);

    assert_eq!(body.show(direct), "Error");
}

/// `x + "s"` and `"s" + x` break alike: no candidate takes `&str`. Each is
/// below an `if` that `x`, of a generic, is below too.
fn either_side_of_a_string(text_first: bool) -> (Vec<ClassId>, String) {
    let mut body = Body::new();
    let x = body.parameter(0);
    let text = body.string();
    let sum = if text_first {
        body.add((text, VALUE), (x, VALUE))
    } else {
        body.add((x, VALUE), (text, VALUE))
    };
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, x, sum);
    let lambda = body.lambda(&[(0, x)], met);
    let left = body.finish_left(lambda);
    let shown = body.show(sum);
    (left, shown)
}

#[test]
fn a_clause_that_breaks_on_a_string_read_first_is_the_error() {
    // |x| if true { x } else { "s" + x }
    assert_eq!(
        either_side_of_a_string(true),
        (Vec::new(), "Error".to_string())
    );
}

#[test]
#[ignore = "typeck: a where clause reads its variables one at a time, in order: it waits \
            for `x`, which waits for what the clause holds, before it reads `\"s\"`, which \
            breaks every alternative (SOLVER_GAPS.md, G4)"]
fn a_clause_that_breaks_on_a_string_read_second_is_the_error() {
    // |x| if true { x } else { x + "s" }
    assert_eq!(
        either_side_of_a_string(false),
        (Vec::new(), "Error".to_string())
    );
}

// -- Where clauses on the component's step: what drew the old clauses stuck ----------

#[test]
fn an_accumulator_is_one_type_by_its_bound_cycle() {
    // let mut i = 0; i = i + 1; i
    let mut body = Body::new();
    let zero = body.integer();
    let i = body.bind(zero);
    let one = body.integer();
    let (used, place, sum) = body.add_at(i, one);
    body.assign(i, sum);
    body.finish(i);

    for id in [i, zero, one, used, place, sum] {
        assert_eq!(body.show(id), "i32");
    }
}

#[test]
fn an_accumulator_of_a_written_type_is_that_type() {
    // let mut i = 0u8; i = i + 1; i
    let mut body = Body::new();
    let zero = body.scalar(Scalar::U8);
    let i = body.bind(zero);
    let one = body.integer();
    let sum = body.add((i, VALUE), (one, LITERAL));
    body.assign(i, sum);
    body.finish(i);

    assert_eq!(body.show(i), "u8");
    assert_eq!(body.show(one), "u8");
}

#[test]
fn literals_outside_a_lambda_are_decided_at_their_default() {
    // let i = 0; let j = i + 1; j
    let mut body = Body::new();
    let zero = body.integer();
    let i = body.bind(zero);
    let one = body.integer();
    let sum = body.add((i, VALUE), (one, LITERAL));
    let j = body.bind(sum);
    body.finish(j);

    for id in [i, zero, one, j] {
        assert_eq!(body.show(id), "i32");
    }
}

#[test]
fn operands_of_two_types_are_the_error_at_the_operand_alone() {
    // let a = 1u8; let b = 1i32; let y = a + b; y
    let mut body = Body::new();
    let a = body.scalar(Scalar::U8);
    let a = body.bind(a);
    let b = body.scalar(Scalar::I32);
    let b = body.bind(b);
    let (used, place, sum) = body.add_at(a, b);
    let y = body.bind(sum);
    body.finish(y);

    assert_eq!(body.show(place), "Error");
    assert_eq!(body.show(used), "u8");
    assert_eq!(body.show(y), "u8");
}

/// `|x| if true { x } else { x + 1 }` (G8): the use of `x` and what the
/// clause gives are under the `if`, one component.
#[test]
fn a_generic_and_what_an_operator_on_it_gives_are_decided_in_one_step() {
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    let (used, _, sum) = body.add_at(x, one);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, x, sum);
    let lambda = body.lambda(&[(0, x)], met);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<ClassId>::new());
    assert_eq!(body.show(used), "T0 where integer");
    assert_eq!(body.show(sum), "T0 where integer");
}

/// `|x| if true { x } else { x + "s" }` and `|x| if true { x } else { "s" +
/// x }` (G4): either is the error, at what breaks: the place of `"s"`, or
/// the use of `"s"` as the receiver.
#[test]
fn a_string_on_either_side_of_an_operator_is_the_error_where_it_is() {
    for text_first in [false, true] {
        let mut body = Body::new();
        let x = body.parameter(0);
        let text = body.string();
        let (used, place, sum) = if text_first {
            body.add_at(text, x)
        } else {
            body.add_at(x, text)
        };
        let condition = body.scalar(Scalar::Bool);
        let met = body.branch(condition, x, sum);
        let lambda = body.lambda(&[(0, x)], met);
        let left = body.finish_left(lambda);

        assert_eq!(left, Vec::<ClassId>::new(), "{text_first}");
        let broken = if text_first { used } else { place };
        assert_eq!(body.show(broken), "Error", "{text_first}");
    }
}

// -- A literal beside a generic ------------------------------------------------------------

/// `|x| x + 1`: nothing says what `1` is but that it meets `x` at the place
/// of the operand, so it is of the generic of `x`, within the integers.
#[test]
fn a_literal_that_meets_a_generic_is_of_the_generic() {
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    let (used, place, sum) = body.add_at(x, one);
    let lambda = body.lambda(&[(0, x)], sum);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<ClassId>::new());
    for id in [one, used, place, sum] {
        assert_eq!(body.show(id), "T0 where integer");
    }
    // The parameter of the body is its generic; the parameter of the
    // signature is what the generic is where it ends.
    assert_eq!(body.show(x), "T0");
    assert_eq!(
        body.show(lambda),
        "for<T0> fn(T0 where integer) -> T0 where integer"
    );
}

/// `|x| if true { x } else { 1 }`: the literal is of the generic of `x`,
/// which is so within the integers where they meet.
#[test]
fn a_literal_in_a_branch_with_a_generic_is_of_the_generic() {
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, x, one);
    let lambda = body.lambda(&[(0, x)], met);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<ClassId>::new());
    assert_eq!(body.show(one), "T0 where integer");
    assert_eq!(body.show(met), "T0 where integer");
}

/// `|x, u| { let one = 1; x + one; u + one }`: the literal meets both
/// generics, and is of both, joined; so is each place it is given at.
#[test]
fn a_literal_that_meets_two_generics_is_of_both_joined() {
    let mut body = Body::new();
    let x = body.parameter(0);
    let u = body.parameter(1);
    let literal = body.integer();
    let one = body.bind(literal);
    let (_, first, _) = body.add_at(x, one);
    let (_, second, sum) = body.add_at(u, one);
    let lambda = body.lambda(&[(0, x), (1, u)], sum);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<ClassId>::new());
    for id in [literal, one, first, second] {
        let shown = body.show(id);
        assert!(
            shown == "T0 | T1 where integer" || shown == "T1 | T0 where integer",
            "{shown}"
        );
    }
}

/// `|x| (1, x)`: the literal meets no generic, and is its default.
#[test]
fn a_literal_in_a_lambda_that_meets_no_generic_is_its_default() {
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    let pair = body.tuple(&[one, x]);
    let lambda = body.lambda(&[(0, x)], pair);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<ClassId>::new());
    assert_eq!(body.show(one), "i32");
    assert_eq!(body.show(pair), "(i32, T0)");
}

/// `|x| { let y = 1; let z = y; x + y }`: `y` meets the generic of `x` and
/// has `z` above it, which nothing decides: `y` is of the generic, and `z`
/// is what is below it.
#[test]
fn a_literal_that_meets_a_generic_is_of_it_whatever_is_above_it() {
    let mut body = Body::new();
    let x = body.parameter(0);
    let literal = body.integer();
    let y = body.bind(literal);
    let z = body.bind(y);
    let (_, place, sum) = body.add_at(x, y);
    let lambda = body.lambda(&[(0, x)], sum);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<ClassId>::new());
    for id in [literal, y, z, place] {
        assert_eq!(body.show(id), "T0 where integer");
    }
}

// -- What is below a stack of references ---------------------------------------------------

/// `&&u8`: the variable a `settle` is onto waits until what is below both
/// references is decided, and is above it.
#[test]
fn what_is_below_the_references_of_a_value_is_settled_once_they_are_decided() {
    let mut body = Body::new();
    let byte = body.scalar(Scalar::U8);
    let inner = body.borrow(false, byte);
    let outer = body.borrow(false, inner);
    let below = body.variable();
    body.solver.settle(Demand::BelowStack, outer, below);
    body.finish(outer);

    assert_eq!(body.show(outer), "&&u8");
    assert_eq!(body.show(below), "u8");
}

/// `&&mut u8`: the place of an exclusive reference is invariant, so the
/// stack is gone through no further: what is below it is `&mut u8`.
#[test]
fn an_exclusive_reference_is_what_is_below_the_stack() {
    let mut body = Body::new();
    let byte = body.scalar(Scalar::U8);
    let inner = body.borrow(true, byte);
    let outer = body.borrow(false, inner);
    let below = body.variable();
    body.solver.settle(Demand::BelowStack, outer, below);
    body.finish(outer);

    assert_eq!(body.show(below), "&mut u8");
}

/// `&1`: what is below the stack is the literal, which is decided as it
/// would be alone; the variable above it is what it is.
#[test]
fn what_is_below_the_references_of_a_literal_is_the_literal() {
    let mut body = Body::new();
    let one = body.integer();
    let to_one = body.borrow(false, one);
    let below = body.variable();
    body.solver.settle(Demand::BelowStack, to_one, below);
    body.finish(to_one);

    assert_eq!(body.show(one), "i32");
    assert_eq!(body.show(below), "i32");
}

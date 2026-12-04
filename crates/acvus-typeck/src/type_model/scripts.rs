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

/// What a candidate takes at a place, or gives: a type written as a layer,
/// or a variable of its declaration (its generic, where it is one).
#[derive(Clone)]
enum Declared {
    Layer(Layer<Script>),
    Var(ClassId),
}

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
        for var in uses.iter().chain([&result]) {
            self.solver.apply(Mapping::After, c, *var);
        }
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
        self.solver.apply(call, function, c);
        (result, c, uses)
    }

    /// `name(args..)` of a function known by name, with these candidates in
    /// their order: one where clause, of every argument and the result at
    /// once, drawn above each, and chosen by reading the arguments that are
    /// not literals (the first argument where all are), the rest held until
    /// it is chosen.
    ///
    /// Each argument is used: the use is a variable of its own above what is
    /// given.
    fn call_named(
        &mut self,
        candidates: &[(Vec<Declared>, Declared)],
        args: &[(ClassId, bool)],
    ) -> ClassId {
        let uses: Vec<(ClassId, bool)> = args
            .iter()
            .map(|(given, is_literal)| {
                let used = self.variable();
                self.solver.bound(*given, used);
                (used, *is_literal)
            })
            .collect();
        let result = self.variable();
        let c = self.variable();
        // What each candidate takes at each place, as a variable of its
        // declaration: a parameter written as a layer is a variable of that
        // type.
        let taken: Vec<Vec<ClassId>> = candidates
            .iter()
            .map(|(parameters, _)| {
                parameters
                    .iter()
                    .map(|parameter| match parameter {
                        Declared::Layer(layer) => self.written(layer.clone()),
                        Declared::Var(var) => *var,
                    })
                    .collect()
            })
            .collect();
        let clause = Constraint::First(
            candidates
                .iter()
                .zip(&taken)
                .map(|((_, gives), parameters)| {
                    let mut atoms: Vec<Constraint<Script>> = uses
                        .iter()
                        .zip(parameters.iter())
                        .map(|((used, _), parameter)| {
                            Constraint::Atom(Atom::Below(*used, *parameter))
                        })
                        .collect();
                    atoms.push(Constraint::Atom(match gives {
                        Declared::Layer(layer) => {
                            Atom::AtLeast(result, Quotient::of_layer(layer.clone()))
                        }
                        Declared::Var(var) => Atom::Above(result, *var),
                    }));
                    Constraint::All(atoms)
                })
                .collect(),
        );
        // What is read to choose: the arguments that are not literals, or
        // the first where all are. The rest, and the result, are held until
        // it is chosen, and what it says of them is drawn on them.
        let mut read: Vec<ClassId> = uses
            .iter()
            .filter(|(_, is_literal)| !is_literal)
            .map(|(used, _)| *used)
            .collect();
        if read.is_empty() {
            read.push(uses[0].0);
        }
        let held: Vec<ClassId> = uses
            .iter()
            .map(|(used, _)| *used)
            .filter(|used| !read.contains(used))
            .chain([result])
            .collect();
        // What the clause draws on is decided after it is chosen: after `c`,
        // which the choosing is to.
        for var in &held {
            self.solver.apply(Mapping::After, c, *var);
        }
        let evaluation = Evaluation::new(clause.alternatives(), held, c);
        super::start(evaluation, &mut self.solver);
        result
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

    /// A function taking `&of` at each of two places, as it is declared: the
    /// referent is a variable of the declaration, written `of`.
    fn by_reference(&mut self, of: Scalar, gives: Scalar) -> (Vec<Declared>, Declared) {
        let referent = self.scalar(of);
        self.by_reference_to(referent, gives)
    }

    /// A function taking `&referent` at each of two places, where `referent`
    /// is a variable of its declaration.
    fn by_reference_to(&mut self, referent: ClassId, gives: Scalar) -> (Vec<Declared>, Declared) {
        let reference = Layer::new(C::Ref, I::Ref { is_mut: false }, [(P::Referent, referent)]);
        let gives = Layer::new(C::Scalar(gives), I::Unit, []);
        (
            vec![
                Declared::Layer(reference.clone()),
                Declared::Layer(reference),
            ],
            Declared::Layer(gives),
        )
    }

    /// A generic of a function declared elsewhere: a variable whose type is
    /// that generic alone.
    fn declared_generic(&mut self, name: u32) -> ClassId {
        self.parameter(name)
    }

    /// `left == right`: `core::eq` at `&u8` giving `bool`, and at `&i32`
    /// giving `char` (so that which is chosen shows), in that order. Each
    /// operand is adjusted to the reference the candidate takes; a literal,
    /// whose stack is empty, is put below what the candidate refers to.
    fn compare(&mut self, left: (ClassId, bool), right: (ClassId, bool)) -> ClassId {
        let mut candidates = Vec::new();
        for (of, gives) in [(Scalar::U8, Scalar::Bool), (Scalar::I32, Scalar::Char)] {
            let referent = self.scalar(of);
            let taken = self.written(Layer::new(
                C::Ref,
                I::Ref { is_mut: false },
                [(P::Referent, referent)],
            ));
            candidates.push((taken, referent, gives));
        }
        let uses: Vec<(ClassId, bool)> = [left, right]
            .into_iter()
            .map(|(given, is_literal)| {
                let used = self.variable();
                self.solver.bound(given, used);
                (used, is_literal)
            })
            .collect();
        let result = self.variable();
        let c = self.variable();
        let clause = Constraint::First(
            candidates
                .iter()
                .map(|(taken, referent, gives)| {
                    let mut atoms: Vec<Constraint<Script>> = uses
                        .iter()
                        .map(|(used, is_literal)| {
                            Constraint::Atom(if *is_literal {
                                Atom::Below(*used, *referent)
                            } else {
                                Atom::Adjusted(*used, *taken)
                            })
                        })
                        .collect();
                    atoms.push(Constraint::Atom(Atom::AtLeast(
                        result,
                        Quotient::of_layer(Layer::new(C::Scalar(*gives), I::Unit, [])),
                    )));
                    Constraint::All(atoms)
                })
                .collect(),
        );
        let read: Vec<ClassId> = uses
            .iter()
            .filter(|(_, is_literal)| !is_literal)
            .map(|(used, _)| *used)
            .collect();
        let held: Vec<ClassId> = uses
            .iter()
            .map(|(used, _)| *used)
            .filter(|used| !read.contains(used))
            .chain([result])
            .collect();
        // What the clause draws on is decided after it is chosen: after `c`,
        // which the choosing is to.
        for var in &held {
            self.solver.apply(Mapping::After, c, *var);
        }
        let evaluation = Evaluation::new(clause.alternatives(), held, c);
        super::start(evaluation, &mut self.solver);
        result
    }

    /// `callee(args..)` where `callee` is a value whose function the drawing
    /// does not know: a parameter of a lambda, or what one reaches. The call
    /// is a where clause on the use of the callee, of every argument and the
    /// result at once: it is chosen once the callee is a function, which is
    /// at each use of the lambda where the callee is a parameter of it.
    fn call_value(&mut self, callee: ClassId, args: &[(ClassId, bool)]) -> ClassId {
        self.call_value_at(callee, args).0
    }

    /// `callee(args..)` of a value, and the call's own variable.
    fn call_value_at(&mut self, callee: ClassId, args: &[(ClassId, bool)]) -> (ClassId, ClassId) {
        let used = self.variable();
        self.solver.bound(callee, used);
        let result = self.variable();
        let c = self.variable();
        let operands = args
            .iter()
            .enumerate()
            .map(|(at, (arg, _))| (Operand::Arg(at), *arg))
            .chain([(Operand::Result, result)])
            .collect();
        let rule = Call { arity: args.len() };
        let clause = Constraint::Atom(Atom::Applies(used, rule, operands));
        // What the call draws on is held until it is chosen: every argument
        // and the result.
        let held: Vec<ClassId> = args.iter().map(|(arg, _)| *arg).chain([result]).collect();
        for var in &held {
            self.solver.apply(Mapping::After, c, *var);
        }
        let evaluation = Evaluation::new(clause.alternatives(), held, c);
        super::start(evaluation, &mut self.solver);
        (result, c)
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
    /// Its signature is of variables of its own, not of its body. The
    /// variable of the signature for a parameter waits for every variable of
    /// the body (those drawn since the lambda's first parameter), each of
    /// which the parameter's generic may have ended at, and is what those
    /// that are of the generic are, joined (`Demand::Generic`). The variable
    /// at the result is what the body gives (`Demand::Gives`).
    fn lambda_at(&mut self, parameters: &[(u32, ClassId)], level: u32, given: ClassId) -> ClassId {
        let result = self.variable();
        self.solver.bound(given, result);
        // The variables of the body: drawn since the first parameter.
        let from = parameters
            .iter()
            .filter_map(|(_, parameter)| self.drawn.iter().position(|id| id == parameter))
            .min()
            .unwrap_or(self.drawn.len());
        let of_body: Vec<ClassId> = self.drawn[from..].to_vec();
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
        for (name, of) in &binders {
            for end in &of_body {
                let demand = Demand::Generic {
                    of: *of,
                    name: *name,
                };
                self.solver.expect(demand, *of, *end);
            }
        }
        self.solver
            .expect(Demand::Gives { of: gives }, gives, result);
        let function = self.variable();
        let forall = Forall { binders, layer };
        self.solver
            .below(function, Quotient::of_functions([forall]));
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

/// `eq(&u8, &u8)` and `eq(&i32, &i32)`, in that order, which give apart (`bool`
/// and `char`) so that which is chosen shows.
fn eq_candidates(body: &mut Body) -> Vec<(Vec<Declared>, Declared)> {
    vec![
        body.by_reference(Scalar::U8, Scalar::Bool),
        body.by_reference(Scalar::I32, Scalar::Char),
    ]
}

#[test]
fn candidates_that_take_references_are_told_apart_by_what_is_referred_to() {
    // Not in `tests/script.rs`. eq(&a, &b) with a, b: i32, and with u8.
    for (of, chosen) in [(Scalar::I32, "char"), (Scalar::U8, "bool")] {
        let mut body = Body::new();
        let candidates = eq_candidates(&mut body);
        let one = body.scalar(of);
        let a = body.bind(one);
        let two = body.scalar(of);
        let b = body.bind(two);
        let to_a = body.borrow(false, a);
        let to_b = body.borrow(false, b);
        let given = body.call_named(&candidates, &[(to_a, VALUE), (to_b, VALUE)]);
        body.finish(given);

        assert_eq!(body.show(given), chosen, "{of:?}");
    }
}

#[test]
fn no_candidate_takes_a_reference_to_one_type_and_one_to_another() {
    // Not in `tests/script.rs`. eq(&1u8, &2i32)
    let mut body = Body::new();
    let candidates = eq_candidates(&mut body);
    let one = body.scalar(Scalar::U8);
    let two = body.scalar(Scalar::I32);
    let to_one = body.borrow(false, one);
    let to_two = body.borrow(false, two);
    let given = body.call_named(&candidates, &[(to_one, VALUE), (to_two, VALUE)]);
    body.finish(given);

    assert_eq!(body.show(given), "Error");
}

#[test]
fn a_reference_to_a_literal_is_of_what_the_candidate_chosen_refers_to() {
    // Not in `tests/script.rs`. eq(&a, &2) with a: i32: the literal is held
    // and is what the chosen candidate refers to.
    let mut body = Body::new();
    let candidates = eq_candidates(&mut body);
    let one = body.scalar(Scalar::I32);
    let a = body.bind(one);
    let to_a = body.borrow(false, a);
    let two = body.integer();
    let to_two = body.borrow(false, two);
    let given = body.call_named(&candidates, &[(to_a, VALUE), (to_two, LITERAL)]);
    body.finish(given);

    assert_eq!(body.show(given), "char");
    assert_eq!(body.show(two), "i32");
}

// -- Candidates of generics ----------------------------------------------------------------

/// `eq(&u8, &u8) -> bool`, then `eq<T>(&T, &T) -> char`.
fn eq_then_generic(body: &mut Body) -> Vec<(Vec<Declared>, Declared)> {
    let first = body.by_reference(Scalar::U8, Scalar::Bool);
    let t = body.declared_generic(100);
    let second = body.by_reference_to(t, Scalar::Char);
    vec![first, second]
}

#[test]
fn a_generic_candidate_takes_what_the_earlier_ones_do_not() {
    // Not in `tests/script.rs`.
    for (of, chosen) in [
        (Scalar::U8, "bool"),
        (Scalar::I32, "char"),
        (Scalar::Bool, "char"),
    ] {
        let mut body = Body::new();
        let candidates = eq_then_generic(&mut body);
        let one = body.scalar(of);
        let two = body.scalar(of);
        let to_one = body.borrow(false, one);
        let to_two = body.borrow(false, two);
        let given = body.call_named(&candidates, &[(to_one, VALUE), (to_two, VALUE)]);
        body.finish(given);

        assert_eq!(body.show(given), chosen, "{of:?}");
    }
}

#[test]
fn a_generic_of_a_candidate_is_one_type_at_every_place_it_is_taken() {
    // Not in `tests/script.rs`. eq<T>(&T, &T) given &i32 and &bool.
    let mut body = Body::new();
    let candidates = eq_then_generic(&mut body);
    let one = body.scalar(Scalar::I32);
    let two = body.scalar(Scalar::Bool);
    let to_one = body.borrow(false, one);
    let to_two = body.borrow(false, two);
    let given = body.call_named(&candidates, &[(to_one, VALUE), (to_two, VALUE)]);
    body.finish(given);

    assert_eq!(body.show(given), "Error");
}

#[test]
fn what_a_generic_candidate_gives_is_what_was_taken_for_its_generic() {
    // Not in `tests/script.rs`. pick<T>(T, T) -> T given 1u8 and 2.
    let mut body = Body::new();
    let t = body.declared_generic(100);
    let pick = vec![(vec![Declared::Var(t), Declared::Var(t)], Declared::Var(t))];
    let one = body.scalar(Scalar::U8);
    let two = body.integer();
    let given = body.call_named(&pick, &[(one, VALUE), (two, LITERAL)]);
    body.finish(given);

    assert_eq!(body.show(given), "u8");
    assert_eq!(body.show(two), "u8");
    // The generic of the declaration is not what it is at this use.
    assert_eq!(body.show(t), "T100");
}

#[test]
fn a_generic_of_a_candidate_is_one_type_where_it_is_taken_twice() {
    // Not in `tests/script.rs`. pick<T>(T, T) given &mut a and &b.
    let mut body = Body::new();
    let t = body.declared_generic(100);
    let pick = vec![(vec![Declared::Var(t), Declared::Var(t)], Declared::Var(t))];
    let zero = body.scalar(Scalar::U8);
    let a = body.bind(zero);
    let one = body.scalar(Scalar::U8);
    let b = body.bind(one);
    let to_a = body.borrow(true, a);
    let to_b = body.borrow(false, b);
    let given = body.call_named(&pick, &[(to_a, VALUE), (to_b, VALUE)]);
    body.finish(given);

    assert_eq!(body.show(given), "Error");
}

// -- Comparisons: adjustment ---------------------------------------------------------------

#[test]
fn an_operand_of_a_comparison_is_adjusted_to_the_reference_it_takes() {
    // let a = 1u8; let r = &a; let rr = &r; let s = rr == a; s
    // `&&u8` has one reference too many, and `u8` one too few.
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let a = body.bind(one);
    let to_a = body.borrow(false, a);
    let r = body.bind(to_a);
    let to_r = body.borrow(false, r);
    let rr = body.bind(to_r);
    let compared = body.compare((rr, VALUE), (a, VALUE));
    let s = body.bind(compared);
    body.finish(s);

    assert_eq!(body.show(s), "bool");
}

#[test]
fn a_literal_operand_of_a_comparison_is_of_the_type_it_is_compared_with() {
    // let a = 1u8; let s = a == 2; s  (ignored in `tests/script.rs`)
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let a = body.bind(one);
    let two = body.integer();
    let compared = body.compare((a, VALUE), (two, LITERAL));
    let s = body.bind(compared);
    body.finish(s);

    assert_eq!(body.show(s), "bool");
    assert_eq!(body.show(two), "u8");
}

#[test]
fn an_exclusive_reference_is_no_operand_of_a_comparison() {
    // let a = 1u8; let m = &mut a; let s = m == 2u8; s
    // `&mut` is not a layer an adjustment takes off: what is below the
    // stack is `&mut u8`, which is below no `u8`.
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let a = body.bind(one);
    let to_a = body.borrow(true, a);
    let m = body.bind(to_a);
    let two = body.scalar(Scalar::U8);
    let compared = body.compare((m, VALUE), (two, VALUE));
    let s = body.bind(compared);
    body.finish(s);

    assert_eq!(body.show(s), "Error");
}

#[test]
fn a_comparison_chooses_the_candidate_by_what_is_below_the_stack() {
    // Not in `tests/script.rs`. let a = 1i32; let r = &a; r == a
    let mut body = Body::new();
    let one = body.scalar(Scalar::I32);
    let a = body.bind(one);
    let to_a = body.borrow(false, a);
    let r = body.bind(to_a);
    let compared = body.compare((r, VALUE), (a, VALUE));
    body.finish(compared);

    assert_eq!(body.show(compared), "char");
}

// -- A use copies the boundary of a function of generics --------------------------------

// -- A call of a value ------------------------------------------------------------------

#[test]
fn a_value_that_is_a_known_function_is_called_where_it_is_drawn() {
    // let f = take_u8; f(1)
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let f = body.bind(take_u8);
    let one = body.integer();
    let given = body.call_value(f, &[(one, LITERAL)]);
    body.finish(given);

    assert_eq!(body.show(given), "()");
    assert_eq!(body.show(one), "u8");
}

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

/// A call of a value holds its arguments until it is drawn, and it is drawn
/// once the callee is decided. An argument that waits for the callee's group
/// is one whose type has the callee's in it: a function that takes itself,
/// which no type is (the occurs check). It is left undecided, as the
/// waiting does not end.
#[test]
fn a_lambda_that_calls_its_parameter_with_itself_is_left_undecided() {
    // let w = |f| f(f);
    let mut body = Body::new();
    let f = body.parameter(0);
    let called = body.call_value(f, &[(f, VALUE)]);
    let w = body.lambda(&[(0, f)], called);
    let left = body.finish_left(w);

    let f = body.solver.find(f);
    assert!(left.contains(&f), "{left:?}");
}

#[test]
fn a_lambda_that_calls_its_parameter_with_what_has_it_inside_is_left_undecided() {
    // let w = |f| f((f, 1u8));
    let mut body = Body::new();
    let f = body.parameter(0);
    let one = body.scalar(Scalar::U8);
    let pair = body.tuple(&[f, one]);
    let called = body.call_value(f, &[(pair, VALUE)]);
    let w = body.lambda(&[(0, f)], called);
    let left = body.finish_left(w);

    let f = body.solver.find(f);
    assert!(left.contains(&f), "{left:?}");
}

#[test]
fn a_lambda_that_calls_its_parameter_with_what_has_another_inside_is_decided() {
    // let w = |f, g| f((g, 1u8));
    let mut body = Body::new();
    let f = body.parameter(0);
    let g = body.parameter(1);
    let one = body.scalar(Scalar::U8);
    let pair = body.tuple(&[g, one]);
    let called = body.call_value(f, &[(pair, VALUE)]);
    let w = body.lambda(&[(0, f), (1, g)], called);
    let left = body.finish_left(w);

    assert_eq!(left, Vec::new());
    assert_eq!(body.show(f), "T0 where one of [callable with 1]");
}

#[test]
fn a_generic_given_to_a_known_function_value_is_bounded_by_what_it_takes() {
    // let k = take_u8; let f = |x| k(x);
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let k = body.bind(take_u8);
    let x = body.parameter(0);
    let called = body.call_value(k, &[(x, VALUE)]);
    let f = body.lambda(&[(0, x)], called);
    body.finish(f);

    // `x` is given where `u8` is taken: its generic is one type with `u8`.
    assert_eq!(body.show(x), "T0 | u8");
}

// -- What a lambda gives, with a generic inside ------------------------------------------

#[test]
fn a_generic_of_a_candidate_that_no_argument_stands_for_is_fresh_at_each_use() {
    // make<T>(u8) -> T: let a: u8 = make(0u8); let b: &str = make(0u8);
    let mut body = Body::new();
    let t = body.declared_generic(100);
    let byte_layer = Layer::new(C::Scalar(Scalar::U8), I::Unit, []);
    let make = vec![(vec![Declared::Layer(byte_layer)], Declared::Var(t))];
    let zero = body.scalar(Scalar::U8);
    let a = body.call_named(&make, &[(zero, VALUE)]);
    let byte = body.scalar(Scalar::U8);
    body.solver.bound(a, byte);
    let other = body.scalar(Scalar::U8);
    let b = body.call_named(&make, &[(other, VALUE)]);
    let text = body.string();
    body.solver.bound(b, text);
    body.finish(a);

    assert_eq!(body.show(a), "u8");
    assert_eq!(body.show(b), "&str");
    assert_eq!(body.show(t), "T100");
}

// -- Where what breaks is said ------------------------------------------------------------

#[test]
fn a_call_of_what_is_not_a_function_is_the_error_at_the_call() {
    // let n = 1u8; n(2u8); n(3u8) as a value
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let n = body.bind(one);
    let two = body.scalar(Scalar::U8);
    let (_, direct) = body.call_at(n, &[two]);
    let three = body.scalar(Scalar::U8);
    let (_, valued) = body.call_value_at(n, &[(three, VALUE)]);
    body.finish(n);

    assert_eq!(body.show(direct), "Error");
    assert_eq!(body.show(valued), "Error");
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

/// `let w = |f| f(|x| f(x));`. Returns what is left undecided and `f`.
fn calls_itself_through_a_lambda() -> (Vec<ClassId>, ClassId, Body) {
    let mut body = Body::new();
    let f = body.parameter_at(0, 1);
    body.capture(f, 1);
    let x = body.parameter_at(1, 2);
    let inner = body.call_value(f, &[(x, VALUE)]);
    let lam = body.lambda_at(&[(1, x)], 2, inner);
    let outer = body.call_value(f, &[(lam, VALUE)]);
    let w = body.lambda_at(&[(0, f)], 1, outer);
    let w = body.bind(w);
    let left = body.finish_left(w);
    (left, f, body)
}

#[test]
#[ignore = "typeck: two calls of one generic are two where clauses, related at a use alone: \
            that `f` takes `x` and takes `|x| f(x)` is not met where `f` is drawn \
            (SOLVER_GAPS.md, G6)"]
fn a_function_given_itself_through_a_lambda_is_refused_where_it_is_drawn() {
    // let w = |f| f(|x| f(x));  -- `α = α -> β`
    let (left, f, mut body) = calls_itself_through_a_lambda();
    let f = body.solver.find(f);
    assert!(
        left.contains(&f) || body.show(f) == "Error",
        "{left:?} {}",
        body.show(f)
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

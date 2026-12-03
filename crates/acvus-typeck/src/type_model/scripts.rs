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
        for at in 0..self.arity {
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
    /// held until it has: decided after `c`, which the rule is to.
    fn call(&mut self, function: ClassId, args: &[ClassId]) -> ClassId {
        self.call_at(function, args).0
    }

    /// `function(args..)`, and the call's own variable, where what breaks
    /// in the call is the error: what the drawing keeps for the call.
    fn call_at(&mut self, function: ClassId, args: &[ClassId]) -> (ClassId, ClassId) {
        let result = self.solver.variable();
        let c = self.solver.variable();
        for var in args.iter().chain([&result]) {
            self.solver.apply(Mapping::After, c, *var);
        }
        let operands = args
            .iter()
            .enumerate()
            .map(|(at, arg)| (Operand::Arg(at), *arg))
            .chain([(Operand::Result, result)])
            .collect();
        let call = Mapping::Rule {
            rule: Call { arity: args.len() },
            operands,
        };
        self.solver.apply(call, function, c);
        (result, c)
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
                let used = self.solver.variable();
                self.solver.bound(*given, used);
                (used, *is_literal)
            })
            .collect();
        let result = self.solver.variable();
        let c = self.solver.variable();
        let clause = Constraint::First(
            candidates
                .iter()
                .map(|(parameters, gives)| {
                    let mut atoms: Vec<Constraint<Script>> = uses
                        .iter()
                        .zip(parameters.iter())
                        .map(|((used, _), parameter)| {
                            Constraint::Atom(match parameter {
                                Declared::Layer(layer) => {
                                    Atom::Within(Subject::Var(*used), Domain::Within(layer.clone()))
                                }
                                Declared::Var(var) => Atom::Below(Subject::Var(*used), *var),
                            })
                        })
                        .collect();
                    atoms.push(Constraint::Atom(match gives {
                        Declared::Layer(layer) => {
                            Atom::AtLeast(Subject::Var(result), Quotient::Is(layer.clone()))
                        }
                        Declared::Var(var) => Atom::Above(Subject::Var(result), *var),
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
        // The clause is above every use but a literal that is read, which is
        // of its default as any literal read before it is taken (B7-3).
        for (used, is_literal) in &uses {
            if *is_literal && read.contains(used) {
                continue;
            }
            let clause = Clause {
                constraint: clause.clone(),
                focus: *used,
                held: held.clone(),
            };
            self.solver.above(
                *used,
                Domain::Where(Box::new(Domain::Any), vec![clause], None),
            );
        }
        let of_result = Clause {
            constraint: clause.clone(),
            focus: result,
            held: held.clone(),
        };
        self.solver.above(
            result,
            Domain::Where(Box::new(Domain::Any), vec![of_result], None),
        );
        // What the clause draws on is decided after it is chosen: after `c`,
        // which the choosing is to.
        for var in &held {
            self.solver.apply(Mapping::After, c, *var);
        }
        let evaluation = Evaluation::new(clause.alternatives(), held, c, None);
        super::start(evaluation, &mut self.solver);
        result
    }

    /// `left + right`: `core::add` at `u8` and at `i32`, in that order.
    fn add(&mut self, left: (ClassId, bool), right: (ClassId, bool)) -> ClassId {
        let scalar = |of: Scalar| Declared::Layer(Layer::new(C::Scalar(of), I::Unit, []));
        self.call_named(
            &[
                (
                    vec![scalar(Scalar::U8), scalar(Scalar::U8)],
                    scalar(Scalar::U8),
                ),
                (
                    vec![scalar(Scalar::I32), scalar(Scalar::I32)],
                    scalar(Scalar::I32),
                ),
            ],
            &[left, right],
        )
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
                let used = self.solver.variable();
                self.solver.bound(given, used);
                (used, is_literal)
            })
            .collect();
        let result = self.solver.variable();
        let c = self.solver.variable();
        let clause = Constraint::First(
            candidates
                .iter()
                .map(|(taken, referent, gives)| {
                    let mut atoms: Vec<Constraint<Script>> = uses
                        .iter()
                        .map(|(used, is_literal)| {
                            Constraint::Atom(if *is_literal {
                                Atom::Below(Subject::Var(*used), *referent)
                            } else {
                                Atom::Adjusted(Subject::Var(*used), *taken)
                            })
                        })
                        .collect();
                    atoms.push(Constraint::Atom(Atom::AtLeast(
                        Subject::Var(result),
                        Quotient::Is(Layer::new(C::Scalar(*gives), I::Unit, [])),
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
        for (used, is_literal) in &uses {
            if *is_literal {
                continue;
            }
            let clause = Clause {
                constraint: clause.clone(),
                focus: *used,
                held: held.clone(),
            };
            self.solver.above(
                *used,
                Domain::Where(Box::new(Domain::Any), vec![clause], None),
            );
        }
        // What the clause draws on is decided after it is chosen: after `c`,
        // which the choosing is to.
        for var in &held {
            self.solver.apply(Mapping::After, c, *var);
        }
        let evaluation = Evaluation::new(clause.alternatives(), held, c, None);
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
        let used = self.solver.variable();
        self.solver.bound(callee, used);
        let result = self.solver.variable();
        let c = self.solver.variable();
        let operands = args
            .iter()
            .enumerate()
            .map(|(at, (arg, _))| (Operand::Arg(at), Subject::Var(*arg)))
            .chain([(Operand::Result, Subject::Var(result))])
            .collect();
        let rule = Call { arity: args.len() };
        let clause = Constraint::Atom(Atom::Applies(Subject::Var(used), rule, operands));
        // What the call draws on is held until it is chosen: every argument
        // and the result.
        let held: Vec<ClassId> = args.iter().map(|(arg, _)| *arg).chain([result]).collect();
        for var in &held {
            self.solver.apply(Mapping::After, c, *var);
        }
        // The clause is above the callee's use, each argument and the
        // result: where one of them is of the callee's group, the clause
        // says so.
        let foci = [used, result]
            .into_iter()
            .chain(args.iter().map(|(arg, _)| *arg));
        for focus in foci {
            let clause = Clause {
                constraint: clause.clone(),
                focus,
                held: held.clone(),
            };
            self.solver.above(
                focus,
                Domain::Where(Box::new(Domain::Any), vec![clause], None),
            );
        }
        let evaluation = Evaluation::new(clause.alternatives(), held, c, None);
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
        let id = self.solver.variable();
        self.solver
            .below(id, Quotient::generic(Name { id: name, level }));
        id
    }

    /// `|parameters| given`: the function, of the generics of its
    /// parameters, from them to its result, which what the body gives is
    /// below.
    fn lambda(&mut self, parameters: &[(u32, ClassId)], given: ClassId) -> ClassId {
        self.lambda_at(parameters, 1, given)
    }

    /// A lambda `level` deep.
    fn lambda_at(&mut self, parameters: &[(u32, ClassId)], level: u32, given: ClassId) -> ClassId {
        let result = self.solver.variable();
        self.solver.bound(given, result);
        let places = parameters
            .iter()
            .enumerate()
            .map(|(at, (_, parameter))| (P::Param(at), *parameter))
            .chain([(P::Result, result)]);
        let forall = Forall {
            binders: parameters
                .iter()
                .map(|(name, parameter)| {
                    let name = Name { id: *name, level };
                    (name, *parameter)
                })
                .collect(),
            layer: Layer::new(C::Fn(parameters.len()), I::Unit, places),
        };
        let id = self.solver.variable();
        self.solver.below(id, Quotient::Forall(vec![forall]));
        id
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
        match quotient {
            Quotient::Never => "!".to_string(),
            Quotient::Error => "Error".to_string(),
            Quotient::Is(layer) => self.show_layer(&layer),
            Quotient::Generic(generic) => {
                let mut joined: Vec<String> = generic
                    .names
                    .iter()
                    .map(|name| format!("T{}", name.id))
                    .collect();
                if *generic.concrete != Quotient::Never {
                    joined.push(self.show_quotient(*generic.concrete));
                }
                let joined = if joined.is_empty() {
                    "_".to_string()
                } else {
                    joined.join(" | ")
                };
                let mut said: Vec<String> = self.show_domain(generic.bound).into_iter().collect();
                for clause in &generic.wheres {
                    // What each alternative says of the group itself.
                    let mut alternatives = Vec::new();
                    for atoms in clause.constraint.alternatives() {
                        let mut of_this = Vec::new();
                        for atom in atoms {
                            match atom {
                                Atom::Within(Subject::This, domain) => {
                                    of_this.extend(self.show_domain(domain));
                                }
                                Atom::AtLeast(Subject::This, quotient) => {
                                    of_this.push(format!(">= {}", self.show_quotient(quotient)));
                                }
                                Atom::Applies(Subject::This, rule, _) => {
                                    of_this.push(format!("callable with {}", rule.arity));
                                }
                                Atom::Within(..)
                                | Atom::AtLeast(..)
                                | Atom::Below(..)
                                | Atom::Above(..)
                                | Atom::Adjusted(..)
                                | Atom::Applies(..) => {}
                            }
                        }
                        alternatives.push(of_this.join(", "));
                    }
                    said.push(format!("one of [{}]", alternatives.join("; ")));
                }
                if said.is_empty() {
                    joined
                } else {
                    format!("{joined} where {}", said.join(", "))
                }
            }
            Quotient::Boundary(_) => "boundary".to_string(),
            Quotient::Forall(each) => {
                let mut shown = Vec::new();
                for forall in each {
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
                shown.join(" | ")
            }
        }
    }

    fn show_domain(&mut self, domain: Domain<Script>) -> Option<String> {
        match domain {
            Domain::Any => None,
            Domain::Range(Integer) => Some("integer".to_string()),
            Domain::Within(layer) => Some(format!("<= {}", self.show_layer(&layer))),
            Domain::Bottom => Some("<= !".to_string()),
            Domain::Empty => Some("nothing".to_string()),
            Domain::Where(inner, _, _) => self.show_domain(*inner),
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
    let given = body.call(take_u8, &[a]);
    body.finish(given);

    assert_eq!(body.show(a), "Error");
    assert_eq!(body.show(given), "()");
}

// -- Lambdas -------------------------------------------------------------------------------

#[test]
fn a_lambda_is_a_function_of_its_own_used_at_what_it_is_given() {
    // let f = |x| -> x; let a = f(1u8); let b = f("s"); a
    let mut body = Body::new();
    let x = body.parameter(0);
    let lambda = body.lambda(&[(0, x)], x);
    let f = body.bind(lambda);
    let one = body.scalar(Scalar::U8);
    let given = body.call(f, &[one]);
    let a = body.bind(given);
    let text = body.string();
    let given = body.call(f, &[text]);
    let b = body.bind(given);
    body.finish(a);

    assert_eq!(body.show(a), "u8");
    assert_eq!(body.show(b), "&str");
    assert_eq!(body.show(x), "T0");
    assert_eq!(body.show(f), "for<T0> fn(T0) -> T0");
}

#[test]
fn a_binding_in_a_lambda_is_of_each_use_of_the_lambda() {
    // let f = |y| -> { let z = y; z }; let a = f(1u8); let b = f("s"); a
    let mut body = Body::new();
    let y = body.parameter(0);
    let z = body.bind(y);
    let lambda = body.lambda(&[(0, y)], z);
    let f = body.bind(lambda);
    let one = body.scalar(Scalar::U8);
    let given = body.call(f, &[one]);
    let a = body.bind(given);
    let text = body.string();
    let given = body.call(f, &[text]);
    let b = body.bind(given);
    body.finish(a);

    assert_eq!(body.show(a), "u8");
    assert_eq!(body.show(b), "&str");
    assert_eq!(body.show(z), "T0");
}

#[test]
fn a_bound_met_anywhere_in_a_lambda_is_held_at_each_use() {
    // Not in `tests/script.rs`.
    // let f = |x| { let y = x; take_u8(y); x }; let a = f(1u8); let b = f("s");
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let x = body.parameter(0);
    let y = body.bind(x);
    body.call(take_u8, &[y]);
    let lambda = body.lambda(&[(0, x)], x);
    let f = body.bind(lambda);
    let one = body.scalar(Scalar::U8);
    let given = body.call(f, &[one]);
    let a = body.bind(given);
    let text = body.string();
    let given = body.call(f, &[text]);
    let b = body.bind(given);
    body.finish(a);

    // What the cursor shows over `y`, and over `x`: one generic, one bound.
    assert_eq!(body.show(y), "T0 where <= u8");
    assert_eq!(body.show(x), "T0 where <= u8");
    assert_eq!(body.show(a), "u8");
    // The use that breaks the bound is where it is broken.
    assert_eq!(body.show(text), "Error");
    assert_eq!(body.show(b), "Error");
}

#[test]
fn a_lambda_that_joins_its_parameter_with_a_captured_value_is_of_both_at_each_use() {
    // Not in `tests/script.rs`.
    // let cap = 1u8; let f = |x| if true { x } else { cap }; f(1u8); f(1i32)
    let mut body = Body::new();
    let byte = body.scalar(Scalar::U8);
    let cap = body.bind(byte);
    let x = body.parameter(0);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, x, cap);
    let lambda = body.lambda(&[(0, x)], met);
    let f = body.bind(lambda);
    let one = body.scalar(Scalar::U8);
    let same = body.call(f, &[one]);
    let wide = body.scalar(Scalar::I32);
    let other = body.call(f, &[wide]);
    body.finish(same);

    assert_eq!(body.show(met), "T0 | u8");
    assert_eq!(body.show(same), "u8");
    assert_eq!(body.show(other), "Error");
    assert_eq!(body.show(cap), "u8");
}

#[test]
fn two_generics_that_meet_are_one_join_at_each_use() {
    // Not in `tests/script.rs`.
    // let f = |x, y| if true { x } else { y }; f(1u8, 2u8); f(1u8, "s")
    let mut body = Body::new();
    let x = body.parameter(0);
    let y = body.parameter(1);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, x, y);
    let lambda = body.lambda(&[(0, x), (1, y)], met);
    let f = body.bind(lambda);
    let [one, two] = [(); 2].map(|()| body.scalar(Scalar::U8));
    let same = body.call(f, &[one, two]);
    let byte = body.scalar(Scalar::U8);
    let text = body.string();
    let other = body.call(f, &[byte, text]);
    body.finish(same);

    assert_eq!(body.show(met), "T0 | T1");
    assert_eq!(body.show(same), "u8");
    assert_eq!(body.show(other), "Error");
}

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

    assert_eq!(body.show(x), "Error");
}

#[test]
fn a_literal_a_generic_reaches_bounds_the_generic() {
    // Not in `tests/script.rs`.
    // let f = |x| if true { x } else { 1 }; f(2u8); f("s")
    let mut body = Body::new();
    let x = body.parameter(0);
    let condition = body.scalar(Scalar::Bool);
    let one = body.integer();
    let met = body.branch(condition, x, one);
    let lambda = body.lambda(&[(0, x)], met);
    let f = body.bind(lambda);
    let two = body.scalar(Scalar::U8);
    let same = body.call(f, &[two]);
    let text = body.string();
    let other = body.call(f, &[text]);
    body.finish(same);

    assert_eq!(body.show(x), "T0 where integer");
    assert_eq!(body.show(same), "u8");
    assert_eq!(body.show(text), "Error");
    assert_eq!(body.show(other), "Error");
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

#[test]
fn an_operator_on_a_generic_is_chosen_at_each_use() {
    // Not in `tests/script.rs`.
    // let f = |x| x + 1; f(2u8); f(2i32); f("s")
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    let sum = body.add((x, VALUE), (one, LITERAL));
    let lambda = body.lambda(&[(0, x)], sum);
    let f = body.bind(lambda);
    let byte = body.scalar(Scalar::U8);
    let small = body.call(f, &[byte]);
    let wide = body.scalar(Scalar::I32);
    let large = body.call(f, &[wide]);
    let text = body.string();
    let wrong = body.call(f, &[text]);
    body.finish(small);

    assert_eq!(body.show(x), "T0 where one of [<= u8; <= i32]");
    assert_eq!(body.show(small), "u8");
    assert_eq!(body.show(large), "i32");
    assert_eq!(body.show(wrong), "Error");
}

#[test]
fn a_bound_in_the_lambda_chooses_the_operator_in_the_lambda() {
    // Not in `tests/script.rs`.
    // let f = |x| { take_u8(x); x + 1 }; f(2u8)
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let x = body.parameter(0);
    body.call(take_u8, &[x]);
    let one = body.integer();
    let sum = body.add((x, VALUE), (one, LITERAL));
    let lambda = body.lambda(&[(0, x)], sum);
    let f = body.bind(lambda);
    let byte = body.scalar(Scalar::U8);
    let given = body.call(f, &[byte]);
    body.finish(given);

    // The `i32` alternative is struck out by the bound: `add` at `u8` is
    // chosen in the lambda, once for every use.
    assert_eq!(body.show(x), "T0 where <= u8, one of [<= u8]");
    assert_eq!(body.show(one), "u8");
    assert_eq!(body.show(sum), "u8");
    assert_eq!(body.show(given), "u8");
}

#[test]
fn two_generics_under_one_operator_are_chosen_together() {
    // Not in `tests/script.rs`.
    // let f = |x, y| x + y; f(1u8, 2u8); f(1u8, 2i32)
    let mut body = Body::new();
    let x = body.parameter(0);
    let y = body.parameter(1);
    let sum = body.add((x, VALUE), (y, VALUE));
    let lambda = body.lambda(&[(0, x), (1, y)], sum);
    let f = body.bind(lambda);
    let [one, two] = [(); 2].map(|()| body.scalar(Scalar::U8));
    let same = body.call(f, &[one, two]);
    let three = body.scalar(Scalar::U8);
    let four = body.scalar(Scalar::I32);
    let mixed = body.call(f, &[three, four]);
    body.finish(same);

    assert_eq!(body.show(same), "u8");
    // No alternative takes `u8` and `i32` at once.
    assert_eq!(body.show(mixed), "Error");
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

#[test]
fn a_use_of_a_function_of_two_generics_gives_what_its_copy_gives() {
    // let f = |x, y| x + y; f(0u8, 0u8); f(0i32, 0i32); f(0u8, 0i32)
    let mut body = Body::new();
    let x = body.parameter(0);
    let y = body.parameter(1);
    let sum = body.add((x, VALUE), (y, VALUE));
    let lambda = body.lambda(&[(0, x), (1, y)], sum);
    let f = body.bind(lambda);
    let use_at = |body: &mut Body, a: Scalar, b: Scalar| {
        let a = body.scalar(a);
        let b = body.scalar(b);
        body.call(f, &[a, b])
    };
    let small = use_at(&mut body, Scalar::U8, Scalar::U8);
    let large = use_at(&mut body, Scalar::I32, Scalar::I32);
    let mixed = use_at(&mut body, Scalar::U8, Scalar::I32);
    body.finish(small);

    assert_eq!(body.show(small), "u8");
    assert_eq!(body.show(large), "i32");
    assert_eq!(body.show(mixed), "Error");
    // In the body they are what they are of the generics.
    assert_eq!(body.show(x), "T0 where one of [<= u8; <= i32]");
    assert_eq!(body.show(sum), "_ where one of [>= u8; >= i32]");
}

#[test]
fn a_literal_of_the_body_is_what_each_use_makes_it_and_stays_what_the_body_says() {
    // let f = |x| x + 1; f(2u8); f(2i32); f("s")
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    let sum = body.add((x, VALUE), (one, LITERAL));
    let lambda = body.lambda(&[(0, x)], sum);
    let f = body.bind(lambda);
    let byte = body.scalar(Scalar::U8);
    let small = body.call(f, &[byte]);
    let wide = body.scalar(Scalar::I32);
    let large = body.call(f, &[wide]);
    let text = body.string();
    let wrong = body.call(f, &[text]);
    body.finish(small);

    assert_eq!(body.show(small), "u8");
    assert_eq!(body.show(large), "i32");
    assert_eq!(body.show(wrong), "Error");
    assert_eq!(body.show(one), "_ where integer, one of [<= u8; <= i32]");
}

#[test]
fn a_clause_whose_result_is_not_given_breaks_the_use_it_is_copied_at() {
    // let f = |x| { x + 1; () }; f(2u8); f("s")
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    body.add((x, VALUE), (one, LITERAL));
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[(0, x)], unit);
    let f = body.bind(lambda);
    let byte = body.scalar(Scalar::U8);
    let fine = body.call(f, &[byte]);
    let text = body.string();
    let wrong = body.call(f, &[text]);
    body.finish(fine);

    assert_eq!(body.show(fine), "()");
    // No candidate takes `&str`: the use is the error.
    assert_eq!(body.show(wrong), "Error");
}

#[test]
fn a_clause_on_what_a_clause_gives_is_chosen_after_it_at_each_use() {
    // let f = |x| (x + 1) + 2; f(3i32); f(3u8)
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    let inner = body.add((x, VALUE), (one, LITERAL));
    let two = body.integer();
    let outer = body.add((inner, VALUE), (two, LITERAL));
    let lambda = body.lambda(&[(0, x)], outer);
    let f = body.bind(lambda);
    let three = body.scalar(Scalar::I32);
    let large = body.call(f, &[three]);
    let four = body.scalar(Scalar::U8);
    let small = body.call(f, &[four]);
    body.finish(large);

    assert_eq!(body.show(large), "i32");
    assert_eq!(body.show(small), "u8");
    // Not chosen in the body: what it reads depends on the clause before.
    assert_eq!(body.show(two), "_ where integer, one of [<= u8; <= i32]");
}

// -- A call of a value ------------------------------------------------------------------

#[test]
fn a_lambda_given_to_a_lambda_is_called_at_each_use() {
    // let h = |g| g(1u8); h(|x| x); h(|x| x + 1)
    let mut body = Body::new();
    let g = body.parameter(0);
    let one = body.scalar(Scalar::U8);
    let called = body.call_value(g, &[(one, VALUE)]);
    let h = body.lambda(&[(0, g)], called);
    let h = body.bind(h);

    let x = body.parameter(1);
    let id = body.lambda(&[(1, x)], x);
    let same = body.call(h, &[id]);

    let y = body.parameter(2);
    let two = body.integer();
    let sum = body.add((y, VALUE), (two, LITERAL));
    let succ = body.lambda(&[(2, y)], sum);
    let next = body.call(h, &[succ]);
    body.finish(same);

    assert_eq!(body.show(same), "u8");
    assert_eq!(body.show(next), "u8");
    // In `h`, `g` is what can be called with one argument.
    assert_eq!(body.show(g), "T0 where one of [callable with 1]");
}

#[test]
fn a_lambda_given_to_a_lambda_is_used_at_what_it_gives() {
    // let h = |g| g(1u8); h(|x| "s")
    let mut body = Body::new();
    let g = body.parameter(0);
    let one = body.scalar(Scalar::U8);
    let called = body.call_value(g, &[(one, VALUE)]);
    let h = body.lambda(&[(0, g)], called);
    let h = body.bind(h);
    let x = body.parameter(1);
    let text = body.string();
    let constant = body.lambda(&[(1, x)], text);
    let given = body.call(h, &[constant]);
    body.finish(given);

    assert_eq!(body.show(given), "&str");
}

#[test]
fn a_function_given_that_takes_another_type_breaks_at_its_argument() {
    // let h = |g| g(1u8); h(take_str)
    let mut body = Body::new();
    let g = body.parameter(0);
    let one = body.scalar(Scalar::U8);
    let called = body.call_value(g, &[(one, VALUE)]);
    let h = body.lambda(&[(0, g)], called);
    let h = body.bind(h);
    let take_str = body.function(&[Scalar::Str], Scalar::Unit);
    let given = body.call(h, &[take_str]);
    body.finish(given);

    // `take_str` cannot take the `u8` it is given in `h`: this use of `h`
    // breaks, and is the error.
    assert_eq!(body.show(given), "Error");
}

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
fn a_call_of_either_of_two_lambdas_is_of_what_both_give() {
    // let f = if true { |x| x } else { |y| y + 1 }; f(2u8); f(2i32); f("s")
    let mut body = Body::new();
    let x = body.parameter(0);
    let id = body.lambda(&[(0, x)], x);
    let y = body.parameter(1);
    let one = body.integer();
    let sum = body.add((y, VALUE), (one, LITERAL));
    let succ = body.lambda(&[(1, y)], sum);
    let condition = body.scalar(Scalar::Bool);
    let either = body.branch(condition, id, succ);
    let f = body.bind(either);
    let byte = body.scalar(Scalar::U8);
    let small = body.call(f, &[byte]);
    let wide = body.scalar(Scalar::I32);
    let large = body.call(f, &[wide]);
    let text = body.string();
    let wrong = body.call(f, &[text]);
    body.finish(small);

    assert_eq!(
        body.show(f),
        "for<T0> fn(T0) -> T0 \
         | for<T1> fn(T1 where one of [<= u8; <= i32]) -> _ where one of [>= u8; >= i32]"
    );
    assert_eq!(body.show(small), "u8");
    assert_eq!(body.show(large), "i32");
    // `|x| x` takes `&str`, `|y| y + 1` does not: either may be called.
    assert_eq!(body.show(wrong), "Error");
}

#[test]
fn a_lambda_joined_with_another_requires_nothing_of_the_other_where_it_is_used_alone() {
    // let a = |x| x; let b = |y| { take_u8(y); y };
    // let f = if true { a } else { b }; a("s"); f("s")
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let x = body.parameter(0);
    let a = body.lambda(&[(0, x)], x);
    let a = body.bind(a);
    let y = body.parameter(1);
    body.call(take_u8, &[y]);
    let b = body.lambda(&[(1, y)], y);
    let b = body.bind(b);
    let condition = body.scalar(Scalar::Bool);
    let either = body.branch(condition, a, b);
    let f = body.bind(either);
    let text = body.string();
    let alone = body.call(a, &[text]);
    let other = body.string();
    let joined = body.call(f, &[other]);
    body.finish(alone);

    assert_eq!(body.show(alone), "&str");
    assert_eq!(body.show(joined), "Error");
    assert_eq!(body.show(x), "T0");
}

#[test]
fn what_two_lambdas_give_is_joined_at_a_call_of_either() {
    // let f = if true { |x| 1u8 } else { |y| "s" }; f(0u8)
    let mut body = Body::new();
    let x = body.parameter(0);
    let byte = body.scalar(Scalar::U8);
    let first = body.lambda(&[(0, x)], byte);
    let y = body.parameter(1);
    let text = body.string();
    let second = body.lambda(&[(1, y)], text);
    let condition = body.scalar(Scalar::Bool);
    let either = body.branch(condition, first, second);
    let f = body.bind(either);
    let zero = body.scalar(Scalar::U8);
    let given = body.call(f, &[zero]);
    body.finish(given);

    assert_eq!(body.show(given), "Error");
}

#[test]
fn one_lambda_reached_twice_is_one_function() {
    // let a = |x| x; let f = if true { a } else { a }; f(1u8)
    let mut body = Body::new();
    let x = body.parameter(0);
    let a = body.lambda(&[(0, x)], x);
    let a = body.bind(a);
    let condition = body.scalar(Scalar::Bool);
    let either = body.branch(condition, a, a);
    let f = body.bind(either);
    let one = body.scalar(Scalar::U8);
    let given = body.call(f, &[one]);
    body.finish(given);

    assert_eq!(body.show(f), "for<T0> fn(T0) -> T0");
    assert_eq!(body.show(given), "u8");
}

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

#[test]
fn a_function_of_no_generic_joins_with_a_lambda() {
    // let f = if true { take_u8 } else { |x| () }; f(1u8); f("s")
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let x = body.parameter(0);
    let unit = body.scalar(Scalar::Unit);
    let ignore = body.lambda(&[(0, x)], unit);
    let condition = body.scalar(Scalar::Bool);
    let either = body.branch(condition, take_u8, ignore);
    let f = body.bind(either);
    let one = body.scalar(Scalar::U8);
    let fine = body.call(f, &[one]);
    let text = body.string();
    let wrong = body.call(f, &[text]);
    body.finish(fine);

    assert_eq!(body.show(fine), "()");
    // `take_u8` does not take `&str`: the argument is the error where it is
    // taken, as at any call of `take_u8`.
    assert_eq!(body.show(text), "Error");
    assert_eq!(body.show(wrong), "()");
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

    assert_eq!(body.show(x), "Error");
}

#[test]
fn a_generic_that_reaches_a_part_of_a_variable_outside_its_lambda_is_the_error() {
    // let mut last; let f = |x| { last = (x, 1u8); };
    let mut body = Body::new();
    let last = body.solver.variable();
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
fn a_variable_outside_a_lambda_read_in_it_is_not_reached_by_its_generic() {
    // let cap = 1u8; let f = |x| if true { x } else { cap }; f(1u8)
    let mut body = Body::new();
    let byte = body.scalar(Scalar::U8);
    let cap = body.bind(byte);
    body.capture(cap, 0);
    let x = body.parameter(0);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, x, cap);
    let lambda = body.lambda(&[(0, x)], met);
    let f = body.bind(lambda);
    let one = body.scalar(Scalar::U8);
    let given = body.call(f, &[one]);
    body.finish(given);

    assert_eq!(body.show(cap), "u8");
    assert_eq!(body.show(met), "T0 | u8");
    assert_eq!(body.show(given), "u8");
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

    assert_eq!(body.show(y), "Error");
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

    assert_eq!(body.show(x), "T0 where <= u8, one of []");
}

// -- What a lambda gives, with a generic inside ------------------------------------------

#[test]
fn a_generic_inside_what_a_lambda_gives_is_what_the_use_gives_for_it() {
    // let f = |x| (x, 1u8); f(2i32); f("s")
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.scalar(Scalar::U8);
    let pair = body.tuple(&[x, one]);
    let f = body.lambda(&[(0, x)], pair);
    let two = body.scalar(Scalar::I32);
    let wide = body.call(f, &[two]);
    let text = body.string();
    let other = body.call(f, &[text]);
    body.finish(wide);

    assert_eq!(body.show(wide), "(i32, u8)");
    assert_eq!(body.show(other), "(&str, u8)");
}

#[test]
fn a_generic_two_layers_inside_what_a_lambda_gives_is_what_the_use_gives_for_it() {
    // let f = |x| (x, (1u8, x)); f(2i32)
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.scalar(Scalar::U8);
    let inner = body.tuple(&[one, x]);
    let outer = body.tuple(&[x, inner]);
    let f = body.lambda(&[(0, x)], outer);
    let two = body.scalar(Scalar::I32);
    let given = body.call(f, &[two]);
    body.finish(given);

    assert_eq!(body.show(given), "(i32, (u8, i32))");
}

#[test]
fn a_lambda_that_calls_its_parameter_with_what_it_gave_is_decided() {
    // let w = |f| f(f(1u8)); w(|x| x)
    let mut body = Body::new();
    let f = body.parameter(0);
    let one = body.scalar(Scalar::U8);
    let inner = body.call_value(f, &[(one, VALUE)]);
    let outer = body.call_value(f, &[(inner, VALUE)]);
    let w = body.lambda(&[(0, f)], outer);
    let x = body.parameter(1);
    let id = body.lambda(&[(1, x)], x);
    let given = body.call(w, &[id]);
    let left = body.finish_left(given);

    assert_eq!(left, Vec::new());
    assert_eq!(body.show(given), "u8");
}

#[test]
#[ignore = "typeck: an inner function's use takes its boundary once its groups are decided, \
            and an outer generic's group is among them: what the use says of it comes \
            after the group is decided (SOLVER_GAPS.md, E2)"]
fn a_bound_an_inner_lambda_gives_an_outer_generic_reaches_it() {
    // let f = |x| { let g = |y| x; take_u8(g(1u8)); x }; f("s")
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let x = body.parameter_at(0, 1);
    body.capture(x, 1);
    let y = body.parameter_at(1, 2);
    let inner = body.lambda_at(&[(1, y)], 2, x);
    let g = body.bind(inner);
    let one = body.scalar(Scalar::U8);
    let called = body.call(g, &[one]);
    body.call(take_u8, &[called]);
    let f = body.lambda_at(&[(0, x)], 1, x);
    let f = body.bind(f);
    let text = body.string();
    let wrong = body.call(f, &[text]);
    body.finish(wrong);

    assert_eq!(body.show(x), "T0 where <= u8");
    assert_eq!(body.show(wrong), "Error");
}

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

#[test]
#[ignore = "typeck: the clause of `x + 1` holds what it gives until it is chosen, and reads \
            `x`, whose generic's group grows to take in the `if`, which what it gives is \
            below: the group waits for what is held, which waits for the group \
            (SOLVER_GAPS.md, G8)"]
fn a_group_of_a_generic_and_of_what_a_clause_makes_is_chosen_at_each_use() {
    // let f = |x| if true { x } else { x + 1 }; f(2u8); f(2i32); f("s")
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    let sum = body.add((x, VALUE), (one, LITERAL));
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, x, sum);
    let lambda = body.lambda(&[(0, x)], met);
    let f = body.bind(lambda);
    let byte = body.scalar(Scalar::U8);
    let small = body.call(f, &[byte]);
    let wide = body.scalar(Scalar::I32);
    let large = body.call(f, &[wide]);
    let text = body.string();
    let wrong = body.call(f, &[text]);
    body.finish(small);

    assert_eq!(body.show(small), "u8");
    assert_eq!(body.show(large), "i32");
    assert_eq!(body.show(wrong), "Error");
}

// -- Where what breaks is said ------------------------------------------------------------

#[test]
fn a_bound_a_generic_takes_from_a_declaration_is_kept_apart_at_each_use() {
    // let f = |x| take_ref(x); f(&1u8); f(&2i32); f(&3u8)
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
    let x = body.parameter(0);
    let called = body.call(take_ref, &[x]);
    let f = body.lambda(&[(0, x)], called);
    let f = body.bind(f);
    let mut given = Vec::new();
    for of in [Scalar::U8, Scalar::I32, Scalar::U8] {
        let value = body.scalar(of);
        let to = body.borrow(false, value);
        body.call(f, &[to]);
        given.push(to);
    }
    body.finish(x);

    assert_eq!(body.show(x), "T0 where <= &u8");
    assert_eq!(body.show(given[0]), "&u8");
    // What the second use breaks is where it is given, and at no other use.
    assert_eq!(body.show(given[1]), "&Error");
    assert_eq!(body.show(given[2]), "&u8");
}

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

#[test]
#[ignore = "typeck: a use tells the groups it copies apart by their quotients, and copies \
            two groups related by a call, each `()`, as one: the call drawn again goes from \
            the copy to itself (SOLVER_GAPS.md, G3)"]
fn a_use_copies_two_groups_of_one_type_apart() {
    // let k = take_u8; let f = |x| k(x); f(1u8); f("s")
    // What `take_u8` gives, what `k(x)` gives and what `f` gives are each
    // `()`, and three groups: the call drawn again at a use relates two.
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let k = body.bind(take_u8);
    let x = body.parameter(0);
    let called = body.call_value(k, &[(x, VALUE)]);
    let f = body.lambda(&[(0, x)], called);
    let f = body.bind(f);
    let one = body.scalar(Scalar::U8);
    let fine = body.call(f, &[one]);
    let text = body.string();
    let wrong = body.call(f, &[text]);
    let left = body.finish_left(fine);

    assert_eq!(left, Vec::new());
    assert_eq!(body.show(fine), "()");
    assert_eq!(body.show(wrong), "Error");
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

/// `let w = |f| f(|x| f(x));`, and `w(w)` where `applied`. Returns what is
/// left undecided and `f`.
fn calls_itself_through_a_lambda(applied: bool) -> (Vec<ClassId>, ClassId, Body) {
    let mut body = Body::new();
    let f = body.parameter_at(0, 1);
    body.capture(f, 1);
    let x = body.parameter_at(1, 2);
    let inner = body.call_value(f, &[(x, VALUE)]);
    let lam = body.lambda_at(&[(1, x)], 2, inner);
    let outer = body.call_value(f, &[(lam, VALUE)]);
    let w = body.lambda_at(&[(0, f)], 1, outer);
    let w = body.bind(w);
    let tail = if applied { body.call(w, &[w]) } else { w };
    let left = body.finish_left(tail);
    (left, f, body)
}

#[test]
fn a_function_given_itself_through_a_lambda_ends_and_is_not_decided_at_the_use() {
    let (left, _, _) = calls_itself_through_a_lambda(true);
    assert!(!left.is_empty());
}

#[test]
#[ignore = "typeck: two calls of one generic are two where clauses, related at a use alone: \
            that `f` takes `x` and takes `|x| f(x)` is not met where `f` is drawn \
            (SOLVER_GAPS.md, G6)"]
fn a_function_given_itself_through_a_lambda_is_refused_where_it_is_drawn() {
    // let w = |f| f(|x| f(x));  -- `α = α -> β`
    let (left, f, mut body) = calls_itself_through_a_lambda(false);
    let f = body.solver.find(f);
    assert!(
        left.contains(&f) || body.show(f) == "Error",
        "{left:?} {}",
        body.show(f)
    );
}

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
    /// Where a call records what it made of a function of generics.
    Record,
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

#[derive(Debug, Clone)]
struct Call {
    args: Vec<ClassId>,
    result: ClassId,
    record: ClassId,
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
        rules.record(self.record);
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
    /// held until it has.
    fn call(&mut self, function: ClassId, args: &[ClassId]) -> ClassId {
        self.call_recorded(function, args).0
    }

    /// `function(args..)`, and the variable it records what it made of a
    /// function of generics at, held with what it bounds.
    fn call_recorded(&mut self, function: ClassId, args: &[ClassId]) -> (ClassId, ClassId) {
        let result = self.solver.variable();
        let record = self.solver.variable();
        let c = self.solver.variable();
        // What the call bounds is decided after the call is: after `c`,
        // which the call rule is to. The record is where it is found.
        for var in args.iter().chain([&result, &record]) {
            self.solver.apply(Mapping::After, c, *var);
        }
        let held = Layer::new(C::Call, I::Steps(BTreeSet::new()), [(P::Record, record)]);
        self.solver.below(c, Quotient::Is(held));
        let call = Call {
            args: args.to_vec(),
            result,
            record,
        };
        self.solver.apply(Mapping::Rule(call), function, c);
        (result, record)
    }

    /// What `record` says the variable `of` of the function is at that use.
    fn at_use(&mut self, record: ClassId, of: ClassId) -> String {
        let Some(Quotient::Copied(map)) = self.solver.quotient(record).cloned() else {
            return "no copy".to_string();
        };
        let of = self.solver.find(of);
        let copied = map
            .iter()
            .find(|(from, _)| self.solver.find(*from) == of)
            .map(|(_, copied)| *copied);
        match copied {
            Some(copied) => self.show(copied),
            None => "not copied".to_string(),
        }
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
            self.solver
                .above(*used, Domain::Where(Box::new(Domain::Any), vec![clause]));
        }
        let of_result = Clause {
            constraint: clause.clone(),
            focus: result,
            held: held.clone(),
        };
        self.solver.above(
            result,
            Domain::Where(Box::new(Domain::Any), vec![of_result]),
        );
        // What the clause draws on is decided after it is chosen: after `c`,
        // which the choosing is to.
        for var in &held {
            self.solver.apply(Mapping::After, c, *var);
        }
        let evaluation = Evaluation::new(clause.alternatives(), held, None, c);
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
            self.solver
                .above(*used, Domain::Where(Box::new(Domain::Any), vec![clause]));
        }
        // What the clause draws on is decided after it is chosen: after `c`,
        // which the choosing is to.
        for var in &held {
            self.solver.apply(Mapping::After, c, *var);
        }
        let evaluation = Evaluation::new(clause.alternatives(), held, None, c);
        super::start(evaluation, &mut self.solver);
        result
    }

    /// A parameter of a lambda whose type is not written: `x` of `|x| ..`
    /// is `x: T`, and `T` is below it.
    fn parameter(&mut self, name: u32) -> ClassId {
        let id = self.solver.variable();
        self.solver.below(id, Quotient::generic(Name(name)));
        id
    }

    /// `|parameters| given`: the function, of the generics of its
    /// parameters, from them to its result, which what the body gives is
    /// below.
    fn lambda(&mut self, parameters: &[(u32, ClassId)], given: ClassId) -> ClassId {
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
                .map(|(name, parameter)| (Name(*name), *parameter))
                .collect(),
            layer: Layer::new(C::Fn(parameters.len()), I::Unit, places),
        };
        let id = self.solver.variable();
        self.solver.below(id, Quotient::Forall(forall));
        id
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
                    .map(|Name(name)| format!("T{name}"))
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
                                Atom::Within(..)
                                | Atom::AtLeast(..)
                                | Atom::Below(..)
                                | Atom::Above(..)
                                | Atom::Adjusted(..) => {}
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
            Quotient::Copied(map) => format!("copied {map:?}"),
            Quotient::Forall(forall) => {
                let names: Vec<String> = forall
                    .binders
                    .iter()
                    .map(|(Name(name), _)| format!("T{name}"))
                    .collect();
                format!(
                    "for<{}> {}",
                    names.join(", "),
                    self.show_layer(&forall.layer)
                )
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
            Domain::Where(inner, _) => self.show_domain(*inner),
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
fn a_use_of_a_function_of_two_generics_copies_its_boundary_once() {
    // let f = |x, y| x + y; f(0u8, 0u8)
    let mut body = Body::new();
    let x = body.parameter(0);
    let y = body.parameter(1);
    let sum = body.add((x, VALUE), (y, VALUE));
    let lambda = body.lambda(&[(0, x), (1, y)], sum);
    let f = body.bind(lambda);
    let [zero, other] = [(); 2].map(|()| body.scalar(Scalar::U8));
    let (given, record) = body.call_recorded(f, &[zero, other]);
    body.finish(given);

    assert_eq!(body.show(given), "u8");
    // At this use: `x`, `y`, and what `+` gives in the body.
    assert_eq!(body.at_use(record, x), "u8");
    assert_eq!(body.at_use(record, y), "u8");
    assert_eq!(body.at_use(record, sum), "u8");
    // In the body they are what they are of the generics.
    assert_eq!(body.show(x), "T0 where one of [<= u8; <= i32]");
}

#[test]
fn each_use_has_its_own_copy_of_a_literal_of_the_body() {
    // let f = |x| x + 1; f(2u8); f(2i32); f("s")
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    let sum = body.add((x, VALUE), (one, LITERAL));
    let lambda = body.lambda(&[(0, x)], sum);
    let f = body.bind(lambda);
    let byte = body.scalar(Scalar::U8);
    let (small, at_small) = body.call_recorded(f, &[byte]);
    let wide = body.scalar(Scalar::I32);
    let (large, at_large) = body.call_recorded(f, &[wide]);
    let text = body.string();
    let (wrong, at_wrong) = body.call_recorded(f, &[text]);
    body.finish(small);

    assert_eq!(
        (body.show(small), body.at_use(at_small, one)),
        ("u8".into(), "u8".into())
    );
    assert_eq!(
        (body.show(large), body.at_use(at_large, one)),
        ("i32".into(), "i32".into())
    );
    assert_eq!(
        (body.show(wrong), body.at_use(at_wrong, one)),
        ("Error".into(), "Error".into())
    );
    // The literal of the body is not any of them.
    assert_eq!(body.show(one), "_ where integer, one of [<= u8; <= i32]");
}

#[test]
fn a_clause_whose_result_is_not_given_is_still_chosen_at_the_use() {
    // let f = |x| { x + 1; () }; f("s")
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    body.add((x, VALUE), (one, LITERAL));
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[(0, x)], unit);
    let f = body.bind(lambda);
    let text = body.string();
    let (given, record) = body.call_recorded(f, &[text]);
    body.finish(given);

    assert_eq!(body.show(given), "()");
    // No candidate takes `&str`: what the clause draws on is the error there.
    assert_eq!(body.at_use(record, one), "Error");
}

#[test]
fn a_clause_on_what_a_clause_gives_is_copied_and_chosen_after_it() {
    // let f = |x| (x + 1) + 2; f(3i32)
    let mut body = Body::new();
    let x = body.parameter(0);
    let one = body.integer();
    let inner = body.add((x, VALUE), (one, LITERAL));
    let two = body.integer();
    let outer = body.add((inner, VALUE), (two, LITERAL));
    let lambda = body.lambda(&[(0, x)], outer);
    let f = body.bind(lambda);
    let three = body.scalar(Scalar::I32);
    let (given, record) = body.call_recorded(f, &[three]);
    body.finish(given);

    assert_eq!(body.show(given), "i32");
    assert_eq!(body.at_use(record, one), "i32");
    assert_eq!(body.at_use(record, inner), "i32");
    assert_eq!(body.at_use(record, two), "i32");
}

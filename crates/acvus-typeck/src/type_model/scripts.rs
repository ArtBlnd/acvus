//! The scripts of `acvus-frontend`'s tests (`tests/script.rs`), drawn by hand
//! as `acvus-frontend` draws them (`src/body.rs`), with [`Typing`], and read
//! from [`Types`]: what a lowerer has, and nothing under it.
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
//! - every variable is of the depth it is drawn at: 0 outside every lambda;
//! - a lambda is a function of its depth, from its parameters to its result;
//! - a call is a variable that the function is bound below, with a function
//!   from what the call takes to what it gives below it too: the function as
//!   the call takes it. A function from outside is a function of no lambda;
//! - a call of the function being defined, in its own body, is no call of a
//!   function's value: what is given is bound with the function's own
//!   parameter, and what the call gives is the function's own result. So the
//!   calls of one recursion are of one type, and the function is of generics
//!   once it is defined;
//! - a read of a field is a variable that what is read of is bound below,
//!   with a record of that field alone below it too, whose field is what is
//!   read.
//!
//! Each test is named as the test of `tests/script.rs` it is, but where it
//! says otherwise.

use std::collections::{BTreeMap, BTreeSet};

use crate::graph::ClassId;
use crate::signature::{Signature, Term, Unexported};
use crate::system::{Constructor, Rule, Rules, Shape, Stepped, TypeSystem};
use crate::typing::{Case, Error, Generic, Layer, Lower, Reason, Type, Types, Typing, Variable};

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
    /// A record: its index is the names of its fields.
    Record,
    Fn(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum I {
    Unit,
    Ref { is_mut: bool },
    Fields(BTreeSet<&'static str>),
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum P {
    Referent,
    Element(usize),
    Field(&'static str),
    Param(usize),
    Result,
}

impl Constructor for C {
    type Index = I;
    type Place = P;

    fn join(&self, a: &I, b: &I) -> I {
        match (a, b) {
            (I::Ref { is_mut: a }, I::Ref { is_mut: b }) => I::Ref { is_mut: *a && *b },
            (I::Fields(a), I::Fields(b)) => I::Fields(a | b),
            _ => a.clone(),
        }
    }

    fn meet(&self, a: &I, b: &I) -> I {
        match (a, b) {
            (I::Ref { is_mut: a }, I::Ref { is_mut: b }) => I::Ref { is_mut: *a || *b },
            (I::Fields(a), I::Fields(b)) => I::Fields(a & b),
            _ => a.clone(),
        }
    }

    fn is_invariant(&self, _: &I, upper: &I, _: &P) -> bool {
        matches!(
            (self, upper),
            (C::Ref, I::Ref { is_mut: true }) | (C::Fn(_), _)
        )
    }

    fn stacked(&self, _: &I) -> Option<P> {
        (*self == C::Ref).then_some(P::Referent)
    }
}

/// No rule reads a layer: a call and a read of a field are joins.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Use {}

/// What a use is given: nothing, there being none.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum Operand {}

impl Rule for Use {
    type Constructor = C;
    type Operand = Operand;

    fn step<R>(&self, _: Shape<'_, C>, _: &BTreeMap<Operand, ClassId>, _: &mut R) -> Stepped<C>
    where
        R: Rules<Self>,
    {
        match *self {}
    }
}

struct Script;

impl TypeSystem for Script {
    type Constructor = C;
    type Rule = Use;
}

/// What `acvus-frontend` draws, construct by construct.
struct Body {
    /// The program, until it is solved.
    typing: Option<Typing<Script>>,
    /// Its types, once it is.
    types: Option<Types<Script>>,
    /// The script's result: what its tail and each `return` are below.
    result: Variable,
    /// The generics shown, in the order they were first shown: `T0`, `T1`.
    shown: Vec<Generic>,
    /// What the generics of the type being shown are within, each once, by
    /// the generic: the cases it is one of, as they are written.
    wheres: Vec<(Generic, String)>,
}

/// The layer of `scalar`.
fn scalar(scalar: Scalar) -> Layer<Script> {
    Layer::new(C::Scalar(scalar), I::Unit, [])
}

impl Body {
    fn new() -> Self {
        let mut typing = Typing::default();
        let result = typing.variable();
        Self {
            typing: Some(typing),
            types: None,
            result,
            shown: Vec::new(),
            wheres: Vec::new(),
        }
    }

    /// The program being drawn.
    fn drawing(&mut self) -> &mut Typing<Script> {
        self.typing.as_mut().expect("the script is not solved yet")
    }

    /// The types of the solved program.
    fn types(&self) -> &Types<Script> {
        self.types.as_ref().expect("the script is solved")
    }

    /// A variable for a node of the program: of the lambda it is drawn in.
    fn variable(&mut self) -> Variable {
        self.drawing().variable()
    }

    /// A function from outside, `layer`, as it is exported: a function of
    /// its own, that binds no generic.
    fn known(&mut self, layer: Layer<Script>) -> Variable {
        self.drawing().enter();
        self.drawing().function(layer)
    }

    /// A value whose type is known: at least it.
    fn written(&mut self, layer: Layer<Script>) -> Variable {
        let id = self.variable();
        self.drawing().bound(layer, id);
        id
    }

    fn scalar(&mut self, of: Scalar) -> Variable {
        self.written(scalar(of))
    }

    /// `1`.
    fn integer(&mut self) -> Variable {
        let id = self.variable();
        let cases = [
            Case::of(scalar(Scalar::U8)),
            Case::of(scalar(Scalar::I32)).by_default(),
        ];
        self.drawing().bound(Lower::one_of(cases), id);
        id
    }

    /// `"s"`: a `&str`.
    fn string(&mut self) -> Variable {
        let text = self.scalar(Scalar::Str);
        self.borrow(false, text)
    }

    /// `&e`, `&mut e`.
    fn borrow(&mut self, is_mut: bool, target: Variable) -> Variable {
        self.written(Layer::new(
            C::Ref,
            I::Ref { is_mut },
            [(P::Referent, target)],
        ))
    }

    /// `(a, b, ..)`.
    fn tuple(&mut self, elements: &[Variable]) -> Variable {
        let places = elements
            .iter()
            .enumerate()
            .map(|(at, element)| (P::Element(at), *element));
        self.written(Layer::new(C::Tuple(elements.len()), I::Unit, places))
    }

    /// `{name: value, ..}`.
    fn record(&mut self, fields: &[(&'static str, Variable)]) -> Variable {
        let names = fields.iter().map(|(name, _)| *name).collect();
        let places = fields.iter().map(|(name, id)| (P::Field(name), *id));
        self.written(Layer::new(C::Record, I::Fields(names), places))
    }

    /// `of.name`: what is below the references of `of`, which is decided
    /// first, is below the read's own variable, and so is a record of that
    /// field alone, whose field is what is read: the two are joined, and
    /// what is read is with the field of that name. Returns what is read,
    /// and the read's own variable, where what breaks in it is the error.
    fn field(&mut self, of: Variable, name: &'static str) -> (Variable, Variable) {
        // `of.name` is what is below the references of `of` at least a record
        // of the field: what is read is what it has there.
        let below = self.drawing().below_references(of);
        let read = self.variable();
        let layer = Layer::new(
            C::Record,
            I::Fields(BTreeSet::from([name])),
            [(P::Field(name), read)],
        );
        self.drawing().bound(layer, below);
        (read, below)
    }

    /// What is below the references of `of`: `of` is decided before it. A
    /// method and a read of a field see their receiver so.
    fn below_stack(&mut self, of: Variable) -> Variable {
        self.drawing().below_references(of)
    }

    /// `let x = given`: the variable `x` names.
    fn bind(&mut self, given: Variable) -> Variable {
        let place = self.variable();
        self.drawing().bound(given, place);
        place
    }

    /// `x = given`.
    fn assign(&mut self, place: Variable, given: Variable) {
        self.drawing().bound(given, place);
    }

    /// `if condition { then } else { otherwise }`.
    fn branch(&mut self, condition: Variable, then: Variable, otherwise: Variable) -> Variable {
        let truth = self.scalar(Scalar::Bool);
        self.drawing().bound(condition, truth);
        let met = self.variable();
        self.drawing().bound(then, met);
        self.drawing().bound(otherwise, met);
        met
    }

    /// `return given`: it is `!`.
    fn ret(&mut self, given: Variable) -> Variable {
        let result = self.result;
        self.drawing().bound(given, result);
        let never = self.variable();
        self.drawing().bound(Lower::Never, never);
        never
    }

    /// A function from outside: `(parameters) -> result`, as it is exported.
    fn function(&mut self, parameters: &[Scalar], result: Scalar) -> Variable {
        let parameters: Vec<Variable> = parameters
            .iter()
            .map(|parameter| self.scalar(*parameter))
            .collect();
        let result = self.scalar(result);
        let places = parameters
            .iter()
            .enumerate()
            .map(|(at, parameter)| (P::Param(at), *parameter))
            .chain([(P::Result, result)]);
        let layer = Layer::new(C::Fn(parameters.len()), I::Unit, places);
        self.known(layer)
    }

    /// A function from outside that is several: `(T, ..) -> T` of
    /// `parameters` parameters, where `T` is one of `cases`. It is one
    /// function, of one generic, and that it is several is what the generic
    /// is within: the first of them `or` the second.
    fn function_where(&mut self, parameters: usize, cases: &[Scalar]) -> Variable {
        self.function_within(parameters, |_| {
            cases.iter().map(|case| Case::of(scalar(*case))).collect()
        })
    }

    /// A function from outside, `(T, ..) -> T` of `parameters` parameters,
    /// where `T` is one of the cases `within` draws, in the function.
    fn function_within<F>(&mut self, parameters: usize, within: F) -> Variable
    where
        F: FnOnce(&mut Self) -> Vec<Case<Script>>,
    {
        self.drawing().enter();
        let generic = self.drawing().generic();
        let within = within(self);
        self.drawing().within(generic, within);
        let places: Vec<Variable> = (0..=parameters)
            .map(|_| {
                let place = self.variable();
                self.drawing().bound(generic, place);
                place
            })
            .collect();
        let places = (0..parameters).map(P::Param).chain([P::Result]).zip(places);
        let layer = Layer::new(C::Fn(parameters), I::Unit, places);
        self.drawing().function(layer)
    }

    /// A function from outside whose result is by what it takes: `fn(T) -> U`
    /// where `T` is one of `cases`, and `U` is what is beside the case:
    /// `where T: u8 then U: i32 or T: i32 then U: &str`. It is one function
    /// of two generics; that it is several is the cases `T` is one of, and
    /// what `U` is is what holds where `T` is each.
    fn function_then(&mut self, cases: &[(Scalar, Scalar)]) -> Variable {
        self.drawing().enter();
        let taken = self.drawing().generic();
        let given = self.drawing().generic();
        let cases: Vec<Case<Script>> = cases
            .iter()
            .map(|(of, then)| {
                let is = self.scalar(*then);
                Case::of(scalar(*of)).then(given, is)
            })
            .collect();
        self.drawing().within(taken, cases);
        let parameter = self.variable();
        self.drawing().bound(taken, parameter);
        let result = self.variable();
        self.drawing().bound(given, result);
        let places = [(P::Param(0), parameter), (P::Result, result)];
        self.drawing()
            .function(Layer::new(C::Fn(1), I::Unit, places))
    }

    /// What is one of `cases`, the first `or` the next: declared so, as
    /// what a function that is several takes is.
    fn one_of(&mut self, cases: &[Scalar]) -> Variable {
        let id = self.variable();
        let cases = cases.iter().map(|case| Case::of(scalar(*case)));
        self.drawing().bound(Lower::one_of(cases), id);
        id
    }

    /// `function(args..)`: what the call gives.
    fn call(&mut self, function: Variable, args: &[Variable]) -> Variable {
        self.call_at(function, args).0
    }

    /// `function(args..)`, and the call's own variable: the function as the
    /// call takes it, and the error where what is called is no function of
    /// that many parameters.
    fn call_at(&mut self, function: Variable, args: &[Variable]) -> (Variable, Variable) {
        let (result, c, _) = self.call_used(function, args);
        (result, c)
    }

    /// `function(args..)`, the call's own variable, and the use of each
    /// argument: a variable of its own above what is given. What is given is
    /// as it is; where it is not what the function takes, its use is the
    /// error.
    fn call_used(
        &mut self,
        function: Variable,
        args: &[Variable],
    ) -> (Variable, Variable, Vec<Variable>) {
        let (result, c, uses, _) = self.call_taken(function, args);
        (result, c, uses)
    }

    /// `function(args..)`, the call's own variable, the use of each
    /// argument, and each parameter as the call takes it.
    ///
    /// The call's own variable is the function as the call takes it: the
    /// function flows to it, and it is a function from what the call takes
    /// to what it gives. Where the function is of generics, what the
    /// variable is is an instance of it; what is no function of that many
    /// parameters is the error there.
    ///
    /// What is given and what is taken both flow to the use: so where they
    /// are two types, the use is the error by the two of them, each a
    /// variable of the program.
    fn call_taken(
        &mut self,
        function: Variable,
        args: &[Variable],
    ) -> (Variable, Variable, Vec<Variable>, Vec<Variable>) {
        let mut uses = Vec::with_capacity(args.len());
        let mut taken = Vec::with_capacity(args.len());
        for given in args {
            let used = self.variable();
            self.drawing().bound(*given, used);
            let parameter = self.variable();
            self.drawing().bound(used, parameter);
            uses.push(used);
            taken.push(parameter);
        }
        let result = self.variable();
        let c = self.variable();
        self.drawing().bound(function, c);
        let places = taken
            .iter()
            .enumerate()
            .map(|(at, parameter)| (P::Param(at), *parameter))
            .chain([(P::Result, result)]);
        let layer = Layer::new(C::Fn(args.len()), I::Unit, places);
        self.drawing().bound(layer, c);
        (result, c, uses, taken)
    }

    /// `id`, which is the error.
    fn error(&self, id: Variable) -> Error<Script> {
        match self.types().of(id) {
            Type::Error(error) => error,
            other => panic!("the error: {other:?}"),
        }
    }

    /// Each reason a check or a rule gave that `id` is the error.
    fn reasons(&mut self, id: Variable) -> Vec<Reason> {
        self.error(id).reasons
    }

    /// The variables `id`, the error, was made of: each by the variable
    /// that names its class.
    fn by(&mut self, id: Variable) -> BTreeSet<Variable> {
        let by = self.error(id).by;
        self.classes(&by)
    }

    /// The classes of `ids`: each by the variable that names its class. Two
    /// variables that are one class are one of them.
    fn classes(&mut self, ids: &[Variable]) -> BTreeSet<Variable> {
        ids.iter().map(|id| self.types().class(*id)).collect()
    }

    /// The types that met in `id`, the error, each as the language writes
    /// it, in the order of what is written.
    fn met(&mut self, id: Variable) -> Vec<String> {
        let met = self.error(id).met;
        let mut shown: Vec<String> = met
            .into_iter()
            .map(|cases| self.show_cases(cases))
            .collect();
        shown.sort();
        shown
    }

    /// `base` under `references`, the innermost first: `&&mut u8` is `u8`
    /// under `[true, false]`.
    fn stack(&mut self, base: Scalar, references: &[bool]) -> Variable {
        let mut value = self.scalar(base);
        for is_mut in references {
            value = self.borrow(*is_mut, value);
        }
        value
    }

    /// A function from outside whose one parameter, `self`, is written as
    /// `references` over `of`, and which gives `gives`.
    fn function_of_self(&mut self, references: &[bool], of: Scalar, gives: Scalar) -> Variable {
        let this = self.stack(of, references);
        let result = self.scalar(gives);
        let layer = Layer::new(
            C::Fn(1),
            I::Unit,
            [(P::Param(0), this), (P::Result, result)],
        );
        self.known(layer)
    }

    /// `receiver.function(args..)`, `function` known, its `self` written as
    /// `references` over a type (the innermost first): the receiver is
    /// adjusted to what `self` is written as. What is below the references
    /// of the receiver is settled, the receiver decided first; the adjusted
    /// receiver is the references of `self` over that, and is what the
    /// function is called with. Returns the result, the call's own
    /// variable, and the use of the adjusted receiver.
    fn method(
        &mut self,
        function: Variable,
        references: &[bool],
        receiver: Variable,
        args: &[Variable],
    ) -> (Variable, Variable, Variable) {
        let below = self.drawing().below_references(receiver);
        let mut adjusted = below;
        for is_mut in references {
            adjusted = self.borrow(*is_mut, adjusted);
        }
        let given: Vec<Variable> = [adjusted].into_iter().chain(args.iter().copied()).collect();
        let (result, c, uses) = self.call_used(function, &given);
        (result, c, uses[0])
    }

    /// `left + right`: `core::add` at `u8` and at `i32`, of `Self × Self →
    /// Self`, chosen by the receiver, `left`. Drawn as flows: the receiver's
    /// use is one of the candidates' `Self` (the one or the other), and
    /// flows to the place of `right` and to the result. So the operands meet
    /// at the place of `right`, which is the error where they are two types,
    /// and a receiver that no candidate takes is the error at its use.
    fn add(&mut self, left: (Variable, bool), right: (Variable, bool)) -> Variable {
        let (_, _, result) = self.add_at(left.0, right.0);
        result
    }

    /// `receiver + operand`, and the use of the receiver and the place of
    /// the operand.
    fn add_at(&mut self, receiver: Variable, operand: Variable) -> (Variable, Variable, Variable) {
        // What `+` takes is said of the receiver itself: it is one of these.
        let cases = [Case::of(scalar(Scalar::U8)), Case::of(scalar(Scalar::I32))];
        self.drawing().bound(Lower::one_of(cases), receiver);
        let used = self.variable();
        self.drawing().bound(receiver, used);
        let place = self.variable();
        self.drawing().bound(operand, place);
        self.drawing().bound(used, place);
        let result = self.variable();
        self.drawing().bound(used, result);
        (used, place, result)
    }

    /// `|..| ..` begins: what is drawn until [`lambda`](Self::lambda) is
    /// drawn in it.
    fn open(&mut self) {
        self.drawing().enter();
    }

    /// A parameter of the lambda being drawn, whose type is not written: a
    /// variable of the lambda.
    fn parameter(&mut self) -> Variable {
        self.variable()
    }

    /// `|parameters| given`, the lambda being drawn, ends: the function from
    /// its parameters to its result, which what the body gives flows to. Its
    /// places are the variables of the body as they are.
    fn lambda(&mut self, parameters: &[Variable], given: Variable) -> Variable {
        let result = self.variable();
        self.drawing().bound(given, result);
        let places = parameters
            .iter()
            .enumerate()
            .map(|(at, parameter)| (P::Param(at), *parameter))
            .chain([(P::Result, result)]);
        let layer = Layer::new(C::Fn(parameters.len()), I::Unit, places);
        self.drawing().function(layer)
    }

    /// The tail of the script, and solving it: the variables left undecided,
    /// where any are.
    fn finish_left(&mut self, tail: Variable) -> Vec<Variable> {
        let result = self.result;
        self.drawing().bound(tail, result);
        let typing = self.typing.take().expect("the script is not solved yet");
        match typing.solve() {
            Ok(types) => {
                self.types = Some(types);
                Vec::new()
            }
            Err(unsolved) => unsolved.left,
        }
    }

    fn finish(&mut self, tail: Variable) {
        let left = self.finish_left(tail);
        assert!(
            left.is_empty(),
            "every variable of the script is decided: {left:?}"
        );
    }

    /// The type of `id`, as the language writes it. A function says what it
    /// binds, each generic with the cases it is one of: `forall<T0: u8 or
    /// i32> fn(T0, T0) -> T0`; one that binds nothing is written as its
    /// layer. What a generic that no function shown binds is within is
    /// after the type: `T0 where T0: u8 or i32`.
    fn show(&mut self, id: Variable) -> String {
        let outer = std::mem::take(&mut self.wheres);
        let shown = self.shown_of(id);
        let wheres = std::mem::replace(&mut self.wheres, outer);
        if wheres.is_empty() {
            return shown;
        }
        let wheres: Vec<String> = wheres
            .into_iter()
            .map(|(generic, cases)| format!("{}: {cases}", self.named(generic)))
            .collect();
        format!("{shown} where {}", wheres.join(", "))
    }

    /// The type of `id` without what its generics are within, which is
    /// kept for the whole type it is in (`wheres`).
    fn shown_of(&mut self, id: Variable) -> String {
        let of = self.types().of(id);
        self.show_type(of)
    }

    /// A generic as it is shown: `T` and how many were shown before it.
    fn named(&mut self, generic: Generic) -> String {
        let at = match self.shown.iter().position(|shown| *shown == generic) {
            Some(at) => at,
            None => {
                self.shown.push(generic);
                self.shown.len() - 1
            }
        };
        format!("T{at}")
    }

    fn show_type(&mut self, of: Type<Script>) -> String {
        match of {
            Type::Error(_) => "Error".to_string(),
            Type::Never => "!".to_string(),
            Type::Layer(layer) | Type::Instance { layer, .. } => self.show_layer(&layer),
            // A function says what it binds before its layer, each generic
            // with the cases it is one of.
            Type::Function { layer, bound, .. } => {
                let shown = self.show_layer(&layer);
                if bound.is_empty() {
                    return shown;
                }
                let mut binds: Vec<String> = Vec::new();
                for generic in bound {
                    let name = self.named(generic);
                    let at = self.wheres.iter().position(|(of, _)| *of == generic);
                    binds.push(match at.map(|at| self.wheres.remove(at)) {
                        Some((_, cases)) => format!("{name}: {cases}"),
                        None => name,
                    });
                }
                binds.sort();
                format!("forall<{}> {shown}", binds.join(", "))
            }
            // What a generic is within, the cases it is one of, is said
            // once: by the function that binds it, or of the whole type.
            Type::Generic { generic, cases } => {
                let name = self.named(generic);
                let is_said = self.wheres.iter().any(|(of, _)| *of == generic);
                if !cases.is_empty() && !is_said {
                    let cases = cases.into_iter().map(|case| case.is).collect();
                    let cases = self.show_cases(cases);
                    self.wheres.push((generic, cases));
                }
                name
            }
        }
    }

    /// Each case, `or` the next.
    fn show_cases(&mut self, cases: Vec<Type<Script>>) -> String {
        let cases: Vec<String> = cases.into_iter().map(|case| self.show_type(case)).collect();
        cases.join(" or ")
    }

    fn show_layer(&mut self, layer: &Layer<Script>) -> String {
        let parts: Vec<String> = layer
            .places
            .values()
            .map(|part| self.shown_of(*part))
            .collect();
        match (layer.constructor, &layer.index) {
            (C::Scalar(Scalar::Unit), _) => "()".to_string(),
            (C::Scalar(scalar), _) => format!("{scalar:?}").to_lowercase(),
            (C::Ref, I::Ref { is_mut: true }) => format!("&mut {}", parts[0]),
            (C::Ref, _) => format!("&{}", parts[0]),
            (C::Tuple(_), _) => format!("({})", parts.join(", ")),
            (C::Record, _) => {
                let fields: Vec<String> = layer
                    .places
                    .keys()
                    .zip(&parts)
                    .map(|(place, shown)| match place {
                        P::Field(name) => format!("{name}: {shown}"),
                        _ => unreachable!("a record has fields"),
                    })
                    .collect();
                format!("{{{}}}", fields.join(", "))
            }
            (C::Fn(count), _) => format!("fn({}) -> {}", parts[..count].join(", "), parts[count]),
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
    let take_ref = body.known(Layer::new(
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
fn a_call_of_a_function_that_takes_another_type_is_the_error_at_the_parameter() {
    // let a = "s"; take_u8(a)
    //
    // Not in `tests/script.rs`: what a call refuses, and where.
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let text = body.string();
    let a = body.bind(text);
    let (given, _, uses, taken) = body.call_taken(take_u8, &[a]);
    body.finish(given);

    // `a` is what it is, and so is its use as the argument: it goes to the
    // parameter, which is the error, where it meets what the function takes.
    assert_eq!(body.show(a), "&str");
    assert_eq!(body.show(uses[0]), "&str");
    assert_eq!(body.show(taken[0]), "Error");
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
    body.open();
    let x = body.parameter();
    let (_, _, at_u8) = body.call_used(take_u8, &[x]);
    let (given, _, at_str) = body.call_used(take_str, &[x]);
    let lambda = body.lambda(&[x], given);
    let f = body.bind(lambda);
    body.finish(f);

    // The parameter and its two uses are one type, which is to be what
    // both calls take: no type is. The error is the parameter and each use.
    for id in [x, at_u8[0], at_str[0]] {
        assert_eq!(body.show(id), "Error");
    }
    assert_eq!(body.show(lambda), "fn(Error) -> ()");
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
    body.open();
    let x = body.parameter();
    let one = body.lambda(&[x], x);
    body.open();
    let p = body.parameter();
    let q = body.parameter();
    let two = body.lambda(&[p, q], p);
    let condition = body.scalar(Scalar::Bool);
    let either = body.branch(condition, one, two);
    body.finish(either);

    assert_eq!(body.show(either), "Error");
}

// -- Scope ---------------------------------------------------------------------------------

#[test]
fn a_parameter_that_reaches_a_variable_outside_its_lambda_is_what_the_variable_is() {
    // let mut last = 0u8; let f = |x| { last = x; };
    let mut body = Body::new();
    let zero = body.scalar(Scalar::U8);
    let last = body.bind(zero);
    body.open();
    let x = body.parameter();
    body.assign(last, x);
    let unit = body.scalar(Scalar::Unit);
    let f = body.lambda(&[x], unit);
    body.finish(f);

    // The parameter and the variable it reached are one type, and the
    // variable says what: no generic is named.
    assert_eq!(body.show(last), "u8");
    assert_eq!(body.show(x), "u8");
    assert_eq!(body.show(f), "fn(u8) -> ()");
}

#[test]
fn a_generic_that_reaches_a_variable_outside_its_lambda_is_the_error() {
    // let mut last; let f = |x| { last = x; };
    let mut body = Body::new();
    let last = body.variable();
    body.open();
    let x = body.parameter();
    body.assign(last, x);
    let unit = body.scalar(Scalar::Unit);
    let f = body.lambda(&[x], unit);
    body.finish(f);

    // Nothing says what the parameter and the variable it reached are: they
    // would be a generic of the lambda, which no variable outside the lambda
    // may be. The error, for both.
    assert_eq!(body.show(last), "Error");
    assert_eq!(body.show(x), "Error");
}

#[test]
fn a_generic_that_reaches_a_part_of_a_variable_outside_its_lambda_is_the_error() {
    // let mut last; let f = |x| { last = (x, 1u8); };
    let mut body = Body::new();
    let last = body.variable();
    body.open();
    let x = body.parameter();
    let one = body.scalar(Scalar::U8);
    let pair = body.tuple(&[x, one]);
    body.assign(last, pair);
    let unit = body.scalar(Scalar::Unit);
    let f = body.lambda(&[x], unit);
    body.finish(f);

    // `last` is a pair, and what is at its places may no more be a generic
    // of the lambda than `last` may.
    assert_eq!(body.show(x), "Error");
    assert_eq!(body.show(last), "(Error, u8)");
}

#[test]
fn a_parameter_of_an_inner_lambda_that_reaches_one_of_the_outer_is_the_outer_s_generic() {
    // let f = |x| { let g = |y| { x = y; }; x };
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    body.open();
    let y = body.parameter();
    body.assign(x, y);
    let unit = body.scalar(Scalar::Unit);
    let inner = body.lambda(&[y], unit);
    let g = body.bind(inner);
    let outer = body.lambda(&[x], x);
    body.finish(outer);

    // The parameter of the inner lambda and that of the outer one are one
    // type, a generic of the shallower lambda, the outer one: the inner
    // lambda is of no generic of its own.
    assert_eq!(body.show(x), "T0");
    assert_eq!(body.show(y), "T0");
    assert_eq!(body.show(g), "fn(T0) -> ()");
    assert_eq!(body.show(outer), "forall<T0> fn(T0) -> T0");
}

#[test]
fn a_generic_of_the_outer_lambda_may_reach_a_variable_of_the_inner_one() {
    // let f = |x| { let g = |y| { let z = x; z }; g };
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    body.open();
    let y = body.parameter();
    let z = body.bind(x);
    let inner = body.lambda(&[y], z);
    let g = body.bind(inner);
    let outer = body.lambda(&[x], g);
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
fn either_side_of_a_string(text_first: bool) -> (Vec<Variable>, String) {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let text = body.string();
    let sum = if text_first {
        body.add((text, VALUE), (x, VALUE))
    } else {
        body.add((x, VALUE), (text, VALUE))
    };
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, x, sum);
    let lambda = body.lambda(&[x], met);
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
    body.open();
    let x = body.parameter();
    let one = body.integer();
    let (used, _, sum) = body.add_at(x, one);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, x, sum);
    let lambda = body.lambda(&[x], met);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<Variable>::new());
    assert_eq!(body.show(used), "T0 where T0: u8 or i32");
    assert_eq!(body.show(sum), "T0 where T0: u8 or i32");
}

/// `|x| if true { x } else { x + "s" }` and `|x| if true { x } else { "s" +
/// x }` (G4): either is the error, at what breaks: the place of `"s"`, or
/// the use of `"s"` as the receiver.
#[test]
fn a_string_on_either_side_of_an_operator_is_the_error_where_it_is() {
    for text_first in [false, true] {
        let mut body = Body::new();
        body.open();
        let x = body.parameter();
        let text = body.string();
        let (used, place, sum) = if text_first {
            body.add_at(text, x)
        } else {
            body.add_at(x, text)
        };
        let condition = body.scalar(Scalar::Bool);
        let met = body.branch(condition, x, sum);
        let lambda = body.lambda(&[x], met);
        let left = body.finish_left(lambda);

        assert_eq!(left, Vec::<Variable>::new(), "{text_first}");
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
    body.open();
    let x = body.parameter();
    let one = body.integer();
    let (used, place, sum) = body.add_at(x, one);
    let lambda = body.lambda(&[x], sum);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<Variable>::new());
    // The parameter is of the partition its generic reaches, and says what
    // the generic is within as each variable of it does: it is the
    // parameter of the function itself.
    for id in [x, one, used, place, sum] {
        assert_eq!(body.show(id), "T0 where T0: u8 or i32");
    }
    assert_eq!(body.show(lambda), "forall<T0: u8 or i32> fn(T0) -> T0");
}

/// `|x| if true { x } else { 1 }`: the literal is of the generic of `x`,
/// which is so within the integers where they meet.
#[test]
fn a_literal_in_a_branch_with_a_generic_is_of_the_generic() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let one = body.integer();
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, x, one);
    let lambda = body.lambda(&[x], met);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<Variable>::new());
    assert_eq!(body.show(one), "T0 where T0: u8 or i32");
    assert_eq!(body.show(met), "T0 where T0: u8 or i32");
}

/// `|x, u| { let one = 1; x + one; u + one }`: the literal meets both
/// parameters, and nothing says what any of them is: they are one type,
/// one generic within the integers.
#[test]
fn parameters_that_meet_one_literal_are_one_generic() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let u = body.parameter();
    let literal = body.integer();
    let one = body.bind(literal);
    let (_, first, _) = body.add_at(x, one);
    let (_, second, sum) = body.add_at(u, one);
    let lambda = body.lambda(&[x, u], sum);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<Variable>::new());
    for id in [x, u, literal, one, first, second] {
        assert_eq!(body.show(id), "T0 where T0: u8 or i32");
    }
}

/// `|x| (1, x)`: nothing says what the literal is, and it is in the lambda:
/// it is a generic of the lambda within the integers, another than the
/// parameter's. Each use of the lambda says what it is.
#[test]
fn a_literal_in_a_lambda_that_nothing_says_is_a_generic_of_the_lambda() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let one = body.integer();
    let pair = body.tuple(&[one, x]);
    let lambda = body.lambda(&[x], pair);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<Variable>::new());
    assert_eq!(body.show(one), "T0 where T0: u8 or i32");
    assert_eq!(body.show(pair), "(T0, T1) where T0: u8 or i32");
    assert_eq!(
        body.show(lambda),
        "forall<T0: u8 or i32, T1> fn(T1) -> (T0, T1)"
    );
}

/// `|x| { let y = 1; let z = y; x + y }`: `y` meets the generic of `x` and
/// has `z` above it, which nothing decides: `y` is of the generic, and `z`
/// is what is below it.
#[test]
fn a_literal_that_meets_a_generic_is_of_it_whatever_is_above_it() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let literal = body.integer();
    let y = body.bind(literal);
    let z = body.bind(y);
    let (_, place, sum) = body.add_at(x, y);
    let lambda = body.lambda(&[x], sum);
    let left = body.finish_left(lambda);

    assert_eq!(left, Vec::<Variable>::new());
    for id in [literal, y, z, place] {
        assert_eq!(body.show(id), "T0 where T0: u8 or i32");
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
    let below = body.below_stack(outer);
    body.finish(outer);

    assert_eq!(body.show(outer), "&&u8");
    assert_eq!(body.show(below), "u8");
}

/// `&&mut u8`: an exclusive reference is a layer of the stack as a shared
/// one is, and is gone through: what is below the stack is `u8`.
#[test]
fn an_exclusive_reference_is_gone_through_as_a_shared_one_is() {
    let mut body = Body::new();
    let byte = body.scalar(Scalar::U8);
    let inner = body.borrow(true, byte);
    let outer = body.borrow(false, inner);
    let below = body.below_stack(outer);
    body.finish(outer);

    assert_eq!(body.show(below), "u8");
}

/// `&1`: what is below the stack is the literal, which is decided as it
/// would be alone; the variable above it is what it is.
#[test]
fn what_is_below_the_references_of_a_literal_is_the_literal() {
    let mut body = Body::new();
    let one = body.integer();
    let to_one = body.borrow(false, one);
    let below = body.below_stack(to_one);
    body.finish(to_one);

    assert_eq!(body.show(one), "i32");
    assert_eq!(body.show(below), "i32");
}

// -- Method receivers ----------------------------------------------------------------------

/// `let x = 0u8; x.f()` with `f(&mut self)`: the receiver is given the
/// reference `self` is written with. `x` is as it is.
#[test]
fn a_receiver_is_given_the_reference_self_is_written_with() {
    let mut body = Body::new();
    let f = body.function_of_self(&[true], Scalar::U8, Scalar::Unit);
    let x = body.stack(Scalar::U8, &[]);
    let (given, _, adjusted) = body.method(f, &[true], x, &[]);
    body.finish(given);

    assert_eq!(body.show(x), "u8");
    assert_eq!(body.show(adjusted), "&mut u8");
    assert_eq!(body.show(given), "()");
}

/// `x.f()` with `x: &&mut u8` and `f(&self) -> u8`: the references of the
/// receiver are taken off, the exclusive one as the shared one, and the one
/// `self` is written with is put on.
#[test]
fn the_references_of_a_receiver_are_taken_off_and_those_of_self_put_on() {
    let mut body = Body::new();
    let f = body.function_of_self(&[false], Scalar::U8, Scalar::U8);
    let x = body.stack(Scalar::U8, &[true, false]);
    let (given, _, adjusted) = body.method(f, &[false], x, &[]);
    body.finish(given);

    assert_eq!(body.show(x), "&&mut u8");
    assert_eq!(body.show(adjusted), "&u8");
    assert_eq!(body.show(given), "u8");
}

/// `x.f()` with `x: &&u8` and `f(self)`: `self` is written with no
/// reference, and the receiver is given as what is below its own.
#[test]
fn a_receiver_under_references_is_given_by_value_where_self_is() {
    let mut body = Body::new();
    let f = body.function_of_self(&[], Scalar::U8, Scalar::Unit);
    let x = body.stack(Scalar::U8, &[false, false]);
    let (given, _, adjusted) = body.method(f, &[], x, &[]);
    body.finish(given);

    assert_eq!(body.show(x), "&&u8");
    assert_eq!(body.show(adjusted), "u8");
}

/// `x.f()` with `x: &mut u8` and `f(&self)` of `str`: what is below the
/// references of the receiver is not what `self` is of. The error is at the
/// parameter, at what it is a reference to; `x` is as it is.
#[test]
fn a_receiver_of_another_type_is_the_error_at_the_parameter_it_is_given_to() {
    let mut body = Body::new();
    let f = body.function_of_self(&[false], Scalar::Str, Scalar::Unit);
    let x = body.stack(Scalar::U8, &[true]);
    let (given, called, adjusted) = body.method(f, &[false], x, &[]);
    body.finish(given);

    assert_eq!(body.show(x), "&mut u8");
    assert_eq!(body.show(adjusted), "&u8");
    assert_eq!(body.show(called), "fn(&Error) -> ()");
    assert_eq!(body.show(given), "()");
}

/// `(&1).f()` with `f(&self)` of `u8`: the receiver is decided before it is
/// adjusted, so the literal is its default, whatever `self` is of.
#[test]
fn a_receiver_is_decided_before_it_is_adjusted() {
    let mut body = Body::new();
    let f = body.function_of_self(&[false], Scalar::U8, Scalar::Unit);
    let one = body.integer();
    let x = body.borrow(false, one);
    let (given, _, adjusted) = body.method(f, &[false], x, &[]);
    body.finish(given);

    assert_eq!(body.show(x), "&i32");
    assert_eq!(body.show(adjusted), "&i32");
}

// -- Fields ---------------------------------------------------------------------------------

/// `let r = {a: 1u8, b: "s"}; r.a; r.b`: a field is what is at its name.
#[test]
fn a_field_of_a_record_is_what_is_at_its_name() {
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let text = body.string();
    let r = body.record(&[("a", one), ("b", text)]);
    let (a, _) = body.field(r, "a");
    let (b, _) = body.field(r, "b");
    body.finish(r);

    assert_eq!(body.show(r), "{a: u8, b: &str}");
    assert_eq!(body.show(a), "u8");
    assert_eq!(body.show(b), "&str");
}

/// `let x = if c { {a: 1u8} } else { {a: 2, b: "s"} };`: the records are
/// joined name by name. What each has at `a` is below one field `a`, so the
/// literal is `u8`; `b` is the field of the one that has it. Each record is
/// as it is.
#[test]
fn records_are_joined_name_by_name() {
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let first = body.record(&[("a", one)]);
    let two = body.integer();
    let text = body.string();
    let second = body.record(&[("a", two), ("b", text)]);
    let condition = body.scalar(Scalar::Bool);
    let x = body.branch(condition, first, second);
    let (a, _) = body.field(x, "a");
    let (b, _) = body.field(x, "b");
    body.finish(x);

    assert_eq!(body.show(x), "{a: u8, b: &str}");
    assert_eq!(body.show(two), "u8");
    assert_eq!(body.show(a), "u8");
    assert_eq!(body.show(b), "&str");
    assert_eq!(body.show(first), "{a: u8}");
    assert_eq!(body.show(second), "{a: u8, b: &str}");
}

/// `let r = {a: 1u8}; let p = &&mut r; p.a`: a field is read below the
/// references of what it is read of.
#[test]
fn a_field_is_read_below_the_references_of_what_it_is_read_of() {
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let r = body.record(&[("a", one)]);
    let inner = body.borrow(true, r);
    let p = body.borrow(false, inner);
    let (a, _) = body.field(p, "a");
    body.finish(a);

    assert_eq!(body.show(p), "&&mut {a: u8}");
    assert_eq!(body.show(a), "u8");
}

/// `r.z` where `r` has no `z`, and `n.a` where `n` is no record. What is
/// read of is what is below its references, below and above: a record of
/// `z` below `r`, which is decided without it, is the error that the two
/// differ, and what is read is what nothing is at, `!`. What is no record
/// meets the record of the read, and the error is there too. What is read
/// of is as it is.
///
/// `tests/script.rs` has the field that is not there as the error.
#[test]
fn a_field_that_is_not_there_differs_and_a_field_of_no_record_is_the_error() {
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let r = body.record(&[("a", one)]);
    let (read, missing) = body.field(r, "z");
    let n = body.scalar(Scalar::U8);
    let (_, of_no_record) = body.field(n, "a");
    body.finish(r);

    assert_eq!(body.show(missing), "Error");
    assert_eq!(body.show(read), "!");
    assert_eq!(body.show(of_no_record), "Error");
    assert_eq!(body.met(of_no_record), ["u8", "{a: !}"]);
    assert_eq!(body.show(r), "{a: u8}");
    assert_eq!(body.show(n), "u8");
}

// -- Why the error is ---------------------------------------------------------------------

/// `let a = "s"; take_u8(a);`: the parameter as the call takes it is the
/// error, by the use of the argument, which is what is given.
#[test]
fn an_argument_of_another_type_makes_the_parameter_the_error_by_its_use() {
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let text = body.string();
    let a = body.bind(text);
    let (given, _, uses, taken) = body.call_taken(take_u8, &[a]);
    body.finish(given);

    // What is given goes to the parameter as it is; the parameter is the
    // error. No check says why: what met is in it, and what it was made of.
    assert_eq!(body.show(uses[0]), "&str");
    assert_eq!(body.reasons(taken[0]), []);
    assert_eq!(body.met(taken[0]), ["&str", "u8"]);
    assert_eq!(body.by(taken[0]), body.classes(&[uses[0]]));
    assert_eq!(body.show(a), "&str");
}

/// `let n = 1u8; n(2u8);`: the call is the error by what is called. What
/// met there is what is called and a function from what the call takes: no
/// check gave a reason, and what the two are says it.
#[test]
fn a_call_of_what_is_not_a_function_is_the_error_by_what_is_called() {
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let n = body.bind(one);
    let two = body.scalar(Scalar::U8);
    let (_, call) = body.call_at(n, &[two]);
    body.finish(n);

    assert_eq!(body.show(call), "Error");
    assert_eq!(body.reasons(call), []);
    assert_eq!(body.met(call), ["fn(u8) -> !", "u8"]);
    assert_eq!(body.by(call), body.classes(&[n]));
}

/// `let s = r + 2u8; let rr = {a: s}; let v = rr.a;` with `r: &u8`: the
/// error is made at the receiver of `+`, where `r` meets what `+` takes, and
/// is propagated from there. What is read and `v` are one type with the field of the read, and
/// are the error propagated from `s`, which is below them.
#[test]
fn the_error_is_made_at_one_variable_and_propagated_from_it() {
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let a = body.bind(one);
    let to_a = body.borrow(false, a);
    let r = body.bind(to_a);
    let two = body.scalar(Scalar::U8);
    let (used, place, sum) = body.add_at(r, two);
    let s = body.bind(sum);
    let record = body.record(&[("a", s)]);
    let rr = body.bind(record);
    let (read, _) = body.field(rr, "a");
    let v = body.bind(read);
    body.finish(v);

    // `r` is the error: what `+` takes is said of it. No check says why:
    // what met is in it, and what it was made of.
    assert_eq!(body.reasons(r), []);
    assert_eq!(body.met(r), ["&u8", "u8 or i32"]);
    assert_eq!(body.by(r), body.classes(&[to_a]));
    let from = |body: &mut Body, id| {
        let by = vec![body.types().class(id)];
        [Reason::Propagated { by }]
    };
    assert_eq!(body.reasons(used), from(&mut body, r));
    assert_eq!(body.reasons(place), from(&mut body, used));
    assert_eq!(body.reasons(sum), from(&mut body, used));
    assert_eq!(body.reasons(s), from(&mut body, sum));
    // What is read is the error propagated from the field of what is read
    // of, a variable of its own.
    for read in [read, v] {
        let reasons = body.reasons(read);
        assert!(matches!(reasons.as_slice(), [Reason::Propagated { .. }]));
    }
    assert_eq!(body.show(rr), "{a: Error}");
}

/// `let t; take_u8(t); take_str(t);`: nothing is said of `t` from below, so
/// it is one type with both uses, and what is above them says what they
/// are: what the two calls take, which no type is below both. The three are
/// the error that there is no candidate, by the two parameters taken.
#[test]
fn what_nothing_below_says_is_of_no_candidate_where_what_is_above_it_is_of_two_constructors() {
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let take_str = body.function(&[Scalar::Str], Scalar::Unit);
    let t = body.variable();
    let (_, _, at_u8, taken_u8) = body.call_taken(take_u8, &[t]);
    let (given, _, at_str, taken_str) = body.call_taken(take_str, &[t]);
    body.finish(given);

    let taken = body.classes(&[taken_u8[0], taken_str[0]]);
    for one in [t, at_u8[0], at_str[0]] {
        let reasons = body.reasons(one);
        let [Reason::NoCandidate { by }] = reasons.as_slice() else {
            panic!("no candidate: {reasons:?}");
        };
        assert_eq!(by.iter().copied().collect::<BTreeSet<_>>(), taken);
    }
    assert_eq!(body.show(taken_u8[0]), "u8");
    assert_eq!(body.show(taken_str[0]), "str");
}

// -- Functions that are called ---------------------------------------------------------------

/// `take_u8(1); take_u8("s");`: two calls of one function are decided
/// apart.
#[test]
fn two_calls_of_one_function_are_decided_apart() {
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let literal = body.integer();
    let (_, _, first) = body.call_used(take_u8, &[literal]);
    let text = body.string();
    let (given, _, second) = body.call_used(take_u8, &[text]);
    body.finish(given);

    assert_eq!(body.show(literal), "u8");
    assert_eq!(body.show(first[0]), "u8");
    assert_eq!(body.show(second[0]), "&str");
    assert_eq!(body.show(take_u8), "fn(u8) -> ()");
}

/// `let both = |f| (f(1u8), f("s"));`: a parameter is one type, and so one
/// function: what it is called with meets at its parameter.
#[test]
fn a_parameter_called_with_two_types_is_the_error_where_they_meet() {
    let mut body = Body::new();
    body.open();
    let f = body.parameter();
    let one = body.scalar(Scalar::U8);
    let (first, _) = body.call_at(f, &[one]);
    let text = body.string();
    let (second, _) = body.call_at(f, &[text]);
    let pair = body.tuple(&[first, second]);
    let lambda = body.lambda(&[f], pair);
    let both = body.bind(lambda);
    body.finish(both);

    assert_eq!(body.show(f), "fn(Error) -> T0");
    assert_eq!(
        body.show(both),
        "forall<T0> fn(fn(Error) -> T0) -> (T0, T0)"
    );
}

// -- A field read is bound above the field -------------------------------------------------

/// `let x = {a: 1}; let v = x.a; take_u8(v);`: what is said of what is read
/// of a field is said of the field.
#[test]
fn what_is_said_of_what_is_read_of_a_field_is_said_of_the_field() {
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let literal = body.integer();
    let record = body.record(&[("a", literal)]);
    let x = body.bind(record);
    let (read, _) = body.field(x, "a");
    let v = body.bind(read);
    let (given, _, uses) = body.call_used(take_u8, &[v]);
    body.finish(given);

    assert_eq!(body.show(literal), "u8");
    assert_eq!(body.show(x), "{a: u8}");
    assert_eq!(body.show(v), "u8");
    assert_eq!(body.show(uses[0]), "u8");
}

/// `let f = |x| { let r = {a: x}; r.a + 1; () };`: what a generic is within
/// by what is read of a field it is at is in the function's type.
#[test]
fn what_a_generic_is_within_by_a_field_read_is_in_the_function_s_type() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let record = body.record(&[("a", x)]);
    let r = body.bind(record);
    let (read, _) = body.field(r, "a");
    let one = body.integer();
    body.add_at(read, one);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "T0 where T0: u8 or i32");
    assert_eq!(body.show(f), "forall<T0: u8 or i32> fn(T0) -> ()");
}

/// `let mut r = {a: 1u8}; r = {a: r.a};`: a record given what is read of
/// its own field is decided: the field and what is read of it are one.
#[test]
fn a_record_given_what_is_read_of_its_own_field_is_decided() {
    let mut body = Body::new();
    let one = body.scalar(Scalar::U8);
    let first = body.record(&[("a", one)]);
    let r = body.bind(first);
    let (read, _) = body.field(r, "a");
    let second = body.record(&[("a", read)]);
    body.assign(r, second);
    let left = body.finish_left(r);

    assert_eq!(left, Vec::<Variable>::new());
    assert_eq!(body.show(r), "{a: u8}");
    assert_eq!(body.show(read), "u8");
}

// -- What a generic meets after it is decided ----------------------------------------------
//
// A parameter nothing says anything of is a generic once its lambda's variables
// are decided, and a use that sees it below its references (a method, a read
// of a field) meets it after. What it meets there is said of its part, which
// is decided after everything the generic reaches. In each of these the
// parameter is seen so.

/// `|x| { x + 1; () }`: what is one of several, which the generic meets, is
/// what it is within.
#[test]
fn a_generic_is_within_the_range_it_meets_after_it_is_decided() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let seen = body.below_stack(x);
    let one = body.integer();
    body.add_at(seen, one);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "T0 where T0: u8 or i32");
    assert_eq!(body.show(f), "forall<T0: u8 or i32> fn(T0) -> ()");
}

/// `|x| { take_u8(x); () }`: a type the generic meets is what it is within.
#[test]
fn a_generic_is_within_the_type_it_meets_after_it_is_decided() {
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    body.open();
    let x = body.parameter();
    let seen = body.below_stack(x);
    body.call(take_u8, &[seen]);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "u8");
    assert_eq!(body.show(f), "fn(u8) -> ()");
}

/// `|x| x.a + 1`: the generic is within a record of the field read, whose
/// field is a generic of its own, within the integers; the lambda gives that
/// one.
#[test]
fn a_generic_a_field_is_read_of_is_within_a_record_of_the_field() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let (read, _) = body.field(x, "a");
    let one = body.integer();
    let sum = body.add((read, false), (one, false));
    let lambda = body.lambda(&[x], sum);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "{a: T0} where T0: u8 or i32");
    assert_eq!(body.show(f), "forall<T0: u8 or i32> fn({a: T0}) -> T0");
}

/// `|x| { x.a; x.b }`: two reads are one record the generic is within.
#[test]
fn two_fields_read_of_a_generic_are_one_record_it_is_within() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    body.field(x, "a");
    let (b, _) = body.field(x, "b");
    let lambda = body.lambda(&[x], b);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "{a: T0, b: T1}");
    assert_eq!(body.show(f), "forall<T0, T1> fn({a: T0, b: T1}) -> T1");
}

/// `|x| x(1u8)`: a generic that is called is within a function from what it
/// is given.
#[test]
fn a_generic_that_is_called_is_within_a_function() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let seen = body.below_stack(x);
    let one = body.scalar(Scalar::U8);
    let given = body.call(seen, &[one]);
    let lambda = body.lambda(&[x], given);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "fn(u8) -> T0");
    assert_eq!(body.show(f), "forall<T0> fn(fn(u8) -> T0) -> T0");
}

/// `|x| { take_u8(x); take_str(x); () }`: two types the generic meets are
/// the error in what it is within, and nowhere else: `x` is the generic.
#[test]
fn a_generic_that_meets_two_types_is_within_the_error() {
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let take_str = body.function(&[Scalar::Str], Scalar::Unit);
    body.open();
    let x = body.parameter();
    let seen = body.below_stack(x);
    body.call(take_u8, &[seen]);
    body.call(take_str, &[seen]);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "Error");
}

/// `|x| { x + 1; x.a }`: what is one of several and a type that is none of
/// them are the error
/// in what the generic is within.
#[test]
fn a_generic_that_meets_a_range_and_a_type_not_of_it_is_within_the_error() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let seen = body.below_stack(x);
    let one = body.integer();
    body.add_at(seen, one);
    let (read, _) = body.field(x, "a");
    let lambda = body.lambda(&[x], read);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "Error");
}

/// `|x, y| { x + y; () }`: two generics that meet are joined as layers are:
/// what each is within is below one variable, and the two are one generic.
#[test]
fn two_generics_that_meet_are_within_one_generic() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let y = body.parameter();
    let (a, b) = (body.below_stack(x), body.below_stack(y));
    body.add_at(a, b);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x, y], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "T0 where T0: u8 or i32");
    assert_eq!(body.show(y), "T0 where T0: u8 or i32");
}

/// `|x| { let r = &x; take(r); () }` with `take: fn(&u8)`: a generic under
/// a reference is within what the referent meets.
#[test]
fn a_generic_under_a_reference_is_within_what_the_referent_meets() {
    let mut body = Body::new();
    let take = body.function_of_self(&[false], Scalar::U8, Scalar::Unit);
    body.open();
    let x = body.parameter();
    let seen = body.below_stack(x);
    let r = body.borrow(false, seen);
    body.call(take, &[r]);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "u8");
}

/// `|x| x.f()` with `f(&self)` of `u8`: the receiver is a generic, which is
/// no reference; it is adjusted to `&`, and is within what `self` is.
#[test]
fn a_generic_a_method_is_called_on_is_within_what_self_is() {
    let mut body = Body::new();
    let f = body.function_of_self(&[false], Scalar::U8, Scalar::Unit);
    body.open();
    let x = body.parameter();
    let (given, _, _) = body.method(f, &[false], x, &[]);
    let lambda = body.lambda(&[x], given);
    let g = body.bind(lambda);
    body.finish(g);

    assert_eq!(body.show(x), "u8");
    assert_eq!(body.show(g), "fn(u8) -> ()");
}

/// `|x| if c { x } else { 1u8 }`: a generic and a type in one place are a
/// generic within the type, and so is the one that met there.
#[test]
fn a_generic_and_a_type_in_one_place_are_a_generic_within_the_type() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let seen = body.below_stack(x);
    let one = body.scalar(Scalar::U8);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, seen, one);
    let lambda = body.lambda(&[x], met);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "u8");
    assert_eq!(body.show(f), "fn(u8) -> u8");
}

/// `|x| { let g = || x + 1; () }`, `g` not called: what a generic meets in a
/// lambda deeper than its own is what it is within.
#[test]
fn a_generic_is_within_what_it_meets_in_a_deeper_lambda() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let seen = body.below_stack(x);
    body.open();
    let one = body.integer();
    let sum = body.add((seen, false), (one, false));
    let inner = body.lambda(&[], sum);
    body.bind(inner);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "T0 where T0: u8 or i32");
}

/// `|x| { let g = |y| if c { x } else { {a: y} }; () }`: a generic of a
/// deeper lambda may not be in what one of a shallower lambda is within: it
/// is the error at the place it would be at.
#[test]
fn a_generic_of_a_deeper_lambda_is_the_error_in_what_a_shallower_one_is_within() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let seen = body.below_stack(x);
    body.open();
    let y = body.parameter();
    let inner_seen = body.below_stack(y);
    let record = body.record(&[("a", inner_seen)]);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, seen, record);
    let inner = body.lambda(&[y], met);
    body.bind(inner);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "{a: Error}");
    assert_eq!(body.show(y), "T0");
}

/// `|x| (x.a, 1u8)`: what a function binds is placed once its type is all
/// read. The pair is decided before what is read of `x` is, and a generic
/// placed as bound then would wait, by its part, for the rest of the type,
/// which waits for that part.
#[test]
fn what_a_function_binds_is_placed_once_its_type_is_all_read() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let (read, _) = body.field(x, "a");
    let one = body.scalar(Scalar::U8);
    let pair = body.tuple(&[read, one]);
    let lambda = body.lambda(&[x], pair);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "{a: T0}");
    assert_eq!(body.show(f), "forall<T0> fn({a: T0}) -> (T0, u8)");
}

// -- A function that is several ---------------------------------------------------------------
//
// A function is one layer. That it is several is said of its generics: what
// each is within is one of several cases.

/// `let v: u8 or i32; if c { v } else { 1u8 }`, and with `"s"`: what is one
/// of several is the case another type leaves, and the error where it
/// leaves none. It is one type with what it meets, as what nothing is said
/// of is.
#[test]
fn what_is_one_of_several_is_the_case_what_it_meets_leaves() {
    let mut body = Body::new();
    let v = body.one_of(&[Scalar::U8, Scalar::I32]);
    let one = body.scalar(Scalar::U8);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, v, one);
    body.finish(met);
    assert_eq!(body.show(v), "u8");
    assert_eq!(body.show(met), "u8");

    let mut body = Body::new();
    let v = body.one_of(&[Scalar::U8, Scalar::I32]);
    let text = body.scalar(Scalar::Str);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, v, text);
    body.finish(met);
    assert_eq!(body.show(met), "Error");
}

/// Outside every lambda, what is still one of several is the default of
/// what is above it, where that is one of them: with a literal, `i32` of
/// `u8 or i32`, and `u8` of `u8 or str`, a literal being no `str`. Where
/// nothing above it has a default, nothing says which it is: the error.
#[test]
fn what_is_one_of_several_outside_a_lambda_is_the_default_among_them() {
    for (cases, is) in [
        ([Scalar::U8, Scalar::I32], "i32"),
        ([Scalar::U8, Scalar::Str], "u8"),
    ] {
        let mut body = Body::new();
        let v = body.one_of(&cases);
        let literal = body.integer();
        let condition = body.scalar(Scalar::Bool);
        let met = body.branch(condition, v, literal);
        body.finish(met);
        assert_eq!(body.show(v), is);
        assert_eq!(body.show(literal), is);
    }

    let mut body = Body::new();
    let v = body.one_of(&[Scalar::U8, Scalar::I32]);
    body.finish(v);
    assert_eq!(body.reasons(v), [Reason::NoDefault { by: Vec::new() }]);
}

/// `|x| if c { x } else { v }` with `v: u8 or i32`: in a lambda, what is
/// still one of several is a generic of the lambda, and the cases are what
/// the generic is within.
#[test]
fn what_is_one_of_several_in_a_lambda_is_a_generic_within_them() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let v = body.one_of(&[Scalar::U8, Scalar::I32]);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, x, v);
    let lambda = body.lambda(&[x], met);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "T0 where T0: u8 or i32");
    assert_eq!(body.show(f), "forall<T0: u8 or i32> fn(T0) -> T0");
}

/// The same, with `x` seen below its references: it is a generic before it
/// meets `v`, and what it meets, one of several, is what it is within.
#[test]
fn a_generic_that_meets_what_is_one_of_several_is_within_them() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let seen = body.below_stack(x);
    let v = body.one_of(&[Scalar::U8, Scalar::I32]);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, seen, v);
    let lambda = body.lambda(&[x], met);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "T0 where T0: u8 or i32");
    assert_eq!(body.show(f), "forall<T0: u8 or i32> fn(T0) -> T0");
}

/// `add`, at `u8` and at `i32`: one function of one generic, `fn(T, T) ->
/// T`, where `T` is `u8` or `i32`. It binds `T`, and nothing is free in it.
#[test]
fn a_function_that_is_several_is_one_function_whose_generic_is_one_case_or_another() {
    let mut body = Body::new();
    let add = body.function_where(2, &[Scalar::U8, Scalar::I32]);
    body.finish(add);

    assert_eq!(body.show(add), "forall<T0: u8 or i32> fn(T0, T0) -> T0");
    let Type::Function { bound, free, .. } = body.types().of(add) else {
        panic!("a function");
    };
    assert_eq!(bound.len(), 1);
    assert!(free.is_empty());
}

// -- Instances ---------------------------------------------------------------------------------
//
// What meets a function of generics meets an instance of it: the function's
// layer with fresh variables, and a fresh variable for each generic the
// function binds. The function is as it was, wherever it is met.

impl Body {
    /// `|x| x`, bound to a name.
    fn identity(&mut self) -> Variable {
        self.open();
        let x = self.parameter();
        let lambda = self.lambda(&[x], x);
        self.bind(lambda)
    }

    /// What each generic of the function is in the instance that `call`,
    /// the variable of a call, is, as the language writes it.
    fn instance(&mut self, call: Variable) -> Vec<String> {
        let Type::Instance { mapping, .. } = self.types().of(call) else {
            panic!("an instance");
        };
        mapping
            .into_iter()
            .map(|(_, variable)| self.show(variable))
            .collect()
    }
}

/// `let id = |x| x; id(1u8); id("s");`: each call has an instance of its
/// own, which the call's variable is: it says what the generic is in it.
/// `id` is as it was.
#[test]
fn each_call_of_a_function_of_generics_has_an_instance_of_its_own() {
    let mut body = Body::new();
    let id = body.identity();
    let one = body.scalar(Scalar::U8);
    let (first, at_first) = body.call_at(id, &[one]);
    let text = body.string();
    let (second, at_second) = body.call_at(id, &[text]);
    body.finish(second);

    assert_eq!(body.show(id), "forall<T0> fn(T0) -> T0");
    assert_eq!(body.show(first), "u8");
    assert_eq!(body.show(second), "&str");
    assert_eq!(body.instance(at_first), ["u8"]);
    assert_eq!(body.instance(at_second), ["&str"]);
    assert_eq!(body.show(at_first), "fn(u8) -> u8");
}

/// `add(1u8, 2u8)` and `add(1u8, "s")`, `add` being `fn(T, T) -> T` where
/// `T` is `u8` or `i32`: what the generic is within is within the instance
/// too, and the call leaves the case its operands are, or none.
#[test]
fn an_instance_is_one_of_the_cases_the_generic_is() {
    let mut body = Body::new();
    let add = body.function_where(2, &[Scalar::U8, Scalar::I32]);
    let one = body.scalar(Scalar::U8);
    let two = body.scalar(Scalar::U8);
    let given = body.call(add, &[one, two]);
    body.finish(given);
    assert_eq!(body.show(given), "u8");

    let mut body = Body::new();
    let add = body.function_where(2, &[Scalar::U8, Scalar::I32]);
    let one = body.scalar(Scalar::U8);
    let text = body.scalar(Scalar::Str);
    let (given, _, uses) = body.call_used(add, &[one, text]);
    body.finish(given);
    assert_eq!(body.show(uses[1]), "str");
    assert_eq!(body.show(given), "Error");
}

/// `|x| add(x, 1)`: where the call leaves several cases, the parameter is
/// a generic of the lambda that is one of them: the `where` of `add` is the
/// `where` of the lambda.
#[test]
fn a_lambda_that_calls_a_function_that_is_several_is_within_its_cases() {
    let mut body = Body::new();
    let add = body.function_where(2, &[Scalar::U8, Scalar::I32]);
    body.open();
    let x = body.parameter();
    let one = body.integer();
    let given = body.call(add, &[x, one]);
    let lambda = body.lambda(&[x], given);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "T0 where T0: u8 or i32");
    assert_eq!(body.show(f), "forall<T0: u8 or i32> fn(T0) -> T0");
}

/// `|x| { let g = || x; g() + 1; () }`: a generic of the outer lambda in
/// the type of a function the lambda calls is not the function's: it is in
/// the instance as it is, and what it meets there is what it is within.
#[test]
fn a_generic_of_an_outer_lambda_is_in_an_instance_as_it_is() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    body.open();
    let inner = body.lambda(&[], x);
    let g = body.bind(inner);
    let called = body.call(g, &[]);
    let one = body.integer();
    body.add_at(called, one);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "T0 where T0: u8 or i32");
    assert_eq!(body.show(f), "forall<T0: u8 or i32> fn(T0) -> ()");
}

/// `|x| { let r = &mut x; take(r); () }` with `take: fn(&mut u8)`: a call
/// has variables of its own for what the function takes, so what is given
/// at an invariant place is not the function's variable, and the function
/// is as it was.
#[test]
fn a_call_has_its_own_variables_for_what_the_function_takes() {
    let mut body = Body::new();
    let take = body.function_of_self(&[true], Scalar::U8, Scalar::Unit);
    body.open();
    let x = body.parameter();
    let seen = body.below_stack(x);
    let r = body.borrow(true, seen);
    body.call(take, &[r]);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(x), "u8");
    assert_eq!(body.show(take), "fn(&mut u8) -> ()");
}

/// `let f2 = |f| f(1u8); f2(id); id("s");`: a function of generics given
/// where a function is taken meets what is taken there, and it is an
/// instance of it that does: `id` is as it was, and is called with another
/// type after.
#[test]
fn a_function_of_generics_given_to_a_function_is_as_it_was() {
    let mut body = Body::new();
    let id = body.identity();
    body.open();
    let f = body.parameter();
    let one = body.scalar(Scalar::U8);
    let called = body.call(f, &[one]);
    let lambda = body.lambda(&[f], called);
    let f2 = body.bind(lambda);
    let first = body.call(f2, &[id]);
    let text = body.string();
    let second = body.call(id, &[text]);
    body.finish(second);

    assert_eq!(body.show(id), "forall<T0> fn(T0) -> T0");
    assert_eq!(body.show(f2), "forall<T1> fn(fn(u8) -> T1) -> T1");
    assert_eq!(body.show(first), "u8");
    assert_eq!(body.show(second), "&str");
}

// -- What a function is of ---------------------------------------------------------------------
//
// A function is a type once its type is all read: its layer, the generics of
// its own lambda in it, which it binds, and those of a lambda it is in, which
// are free in it.

/// `|x| { let g = || x; () }`: `g` binds nothing, and the generic of the
/// lambda it is in is free in it.
#[test]
fn a_generic_of_an_outer_lambda_is_free_in_a_function() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    body.open();
    let inner = body.lambda(&[], x);
    let g = body.bind(inner);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x], unit);
    let f = body.bind(lambda);
    body.finish(f);

    let Type::Function { bound, free, .. } = body.types().of(g) else {
        panic!("a function");
    };
    assert!(bound.is_empty());
    assert_eq!(free.len(), 1);
    assert_eq!(body.show(g), "fn() -> T0");
}

/// `let mk = |x| |y| (x, y); let g1 = mk(1u8); g1("s"); g1('c');`: the
/// function `mk` gives has a generic of `mk` free in it, so it is opened
/// with `mk`, whole: what `mk(1u8)` gives is a function of no generic, one
/// type, and the two calls of it meet at what it takes.
#[test]
fn a_function_a_generic_of_the_opened_one_is_free_in_is_opened_with_it() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    body.open();
    let y = body.parameter();
    let pair = body.tuple(&[x, y]);
    let inner = body.lambda(&[y], pair);
    let outer = body.lambda(&[x], inner);
    let mk = body.bind(outer);
    let one = body.scalar(Scalar::U8);
    let made = body.call(mk, &[one]);
    let g1 = body.bind(made);
    let text = body.string();
    let first = body.call(g1, &[text]);
    let letter = body.scalar(Scalar::Char);
    let second = body.call(g1, &[letter]);
    body.finish(second);

    assert_eq!(
        body.show(mk),
        "forall<T0> fn(T0) -> forall<T1> fn(T1) -> (T0, T1)"
    );
    assert_eq!(body.show(g1), "fn(Error) -> (u8, Error)");
    assert_eq!(body.show(first), "(u8, Error)");
}

/// `let f = |x| { take_u8(x); |v| v }; let g = f(1u8); g("s"); g('c');`: no
/// generic of `f` is free in the function it gives, which is in an instance
/// of `f` as it is, a function of its own generic still.
#[test]
fn a_function_no_generic_of_the_opened_one_is_free_in_is_as_it_is() {
    let mut body = Body::new();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    body.open();
    let x = body.parameter();
    body.call(take_u8, &[x]);
    body.open();
    let v = body.parameter();
    let inner = body.lambda(&[v], v);
    let outer = body.lambda(&[x], inner);
    let f = body.bind(outer);
    let one = body.scalar(Scalar::U8);
    let made = body.call(f, &[one]);
    let g = body.bind(made);
    let text = body.string();
    let first = body.call(g, &[text]);
    let letter = body.scalar(Scalar::Char);
    let second = body.call(g, &[letter]);
    body.finish(second);

    assert_eq!(body.show(g), "forall<T0> fn(T0) -> T0");
    assert_eq!(body.show(first), "&str");
    assert_eq!(body.show(second), "char");
}

/// `let f = |x| f(x);`, the call drawn as any call is, of the function's
/// value: a function is a type once its type is read, and the type of this
/// one waits for the function. It is not decided. A call of the function
/// being defined is not drawn so (`call_own`).
#[test]
fn a_call_of_the_function_being_defined_drawn_as_any_call_is_not_decided() {
    let mut body = Body::new();
    let f = body.variable();
    body.open();
    let x = body.parameter();
    let given = body.call(f, &[x]);
    let lambda = body.lambda(&[x], given);
    body.assign(f, lambda);

    assert!(!body.finish_left(f).is_empty());
}

/// `f: fn(T) -> T where T: {a: U} or u8`, called with `{a: 1u8}`, with
/// `{a: "s"}` and with `2u8`: the places of the cases a generic is one of
/// are the instance's own, so two calls say two things of them.
#[test]
fn the_places_of_the_cases_of_a_generic_are_an_instance_s_own() {
    let mut body = Body::new();
    let f = body.function_within(1, |body| {
        let field = body.variable();
        let record = Layer::new(
            C::Record,
            I::Fields(BTreeSet::from(["a"])),
            [(P::Field("a"), field)],
        );
        vec![Case::of(record), Case::of(scalar(Scalar::U8))]
    });
    let one = body.scalar(Scalar::U8);
    let of_byte = body.record(&[("a", one)]);
    let first = body.call(f, &[of_byte]);
    let text = body.string();
    let of_text = body.record(&[("a", text)]);
    let second = body.call(f, &[of_text]);
    let two = body.scalar(Scalar::U8);
    let third = body.call(f, &[two]);
    body.finish(third);

    assert_eq!(body.show(f), "forall<T0: {a: T1} or u8, T1> fn(T0) -> T0");
    assert_eq!(body.show(first), "{a: u8}");
    assert_eq!(body.show(second), "{a: &str}");
    assert_eq!(body.show(third), "u8");
}

// -- Recursion ---------------------------------------------------------------------------------
//
// A function that calls itself is drawn with its own result made before its
// body, and each call of it in its body bound to its own parameters and
// result: the calls of one recursion are one image of the function. Nothing
// is said of recursion in the model: the function's value is not read in its
// own body, so nothing waits for it, and what a call at another type would be
// is a type that has itself as a part, which the solver leaves undecided.

impl Body {
    /// `f(args..)` in the body of `f` itself, whose parameters and result
    /// are `parameters` and `result`: what is given is bound with the
    /// parameter, and what the call gives is the result.
    fn call_own(
        &mut self,
        parameters: &[Variable],
        result: Variable,
        args: &[Variable],
    ) -> Variable {
        assert_eq!(parameters.len(), args.len(), "a call gives each parameter");
        for (given, parameter) in args.iter().zip(parameters) {
            let used = self.variable();
            self.drawing().bound(*given, used);
            self.drawing().bound(*parameter, used);
        }
        result
    }
}

/// `let fact = |n| if c { 1u8 } else { fact(n) }; fact(2u8); fact("s");`: in
/// its own body the function is one type, what it is being defined as; once
/// defined it is a function of generics, and each call of it outside has an
/// instance of its own.
#[test]
fn a_function_that_calls_itself_is_one_type_in_its_body_and_of_generics_outside() {
    let mut body = Body::new();
    body.open();
    let n = body.parameter();
    let own = body.variable();
    let again = body.call_own(&[n], own, &[n]);
    let one = body.scalar(Scalar::U8);
    let condition = body.scalar(Scalar::Bool);
    let given = body.branch(condition, one, again);
    body.assign(own, given);
    let lambda = body.lambda(&[n], own);
    let fact = body.bind(lambda);
    let two = body.scalar(Scalar::U8);
    let first = body.call(fact, &[two]);
    let text = body.string();
    let second = body.call(fact, &[text]);
    body.finish(second);

    assert_eq!(body.show(fact), "forall<T0> fn(T0) -> u8");
    assert_eq!(body.show(first), "u8");
    assert_eq!(body.show(second), "u8");
}

/// `let f = |x| f(x);`: what never gives anything gives what each use says.
#[test]
fn a_function_that_only_calls_itself_gives_a_generic() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let own = body.variable();
    let again = body.call_own(&[x], own, &[x]);
    body.assign(own, again);
    let lambda = body.lambda(&[x], own);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(f), "forall<T0, T1> fn(T0) -> T1");
}

/// `let f = |x| f(&x);`: a function called at another type in its own body
/// would take what has itself as a part, `x` being `&x`. The solver does not
/// decide it: no rule of recursion says so.
#[test]
fn a_function_that_calls_itself_at_another_type_is_not_decided() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let own = body.variable();
    let reference = body.borrow(false, x);
    let again = body.call_own(&[x], own, &[reference]);
    body.assign(own, again);
    let lambda = body.lambda(&[x], own);
    let f = body.bind(lambda);

    assert!(!body.finish_left(f).is_empty());
}

// -- A function whose result is by what it takes -----------------------------------------------
//
// `widen: fn(T) -> U where T: u8 then U: i32 or T: i32 then U: &str`. It is
// one function of two generics. The cases are of `T` alone, by its head; what
// `U` is holds where `T` is each case, and is said once that case is the one
// left.

impl Body {
    fn widen(&mut self) -> Variable {
        self.function_then(&[(Scalar::U8, Scalar::I32), (Scalar::I32, Scalar::Str)])
    }
}

/// `widen(1u8)`, `widen(2i32)`, `widen(true)`: what it gives is what holds
/// of the case what it takes leaves, and what leaves none is the error.
#[test]
fn what_a_call_gives_is_what_holds_of_the_case_it_leaves() {
    let mut body = Body::new();
    let widen = body.widen();
    let byte = body.scalar(Scalar::U8);
    let first = body.call(widen, &[byte]);
    let int = body.scalar(Scalar::I32);
    let second = body.call(widen, &[int]);
    let flag = body.scalar(Scalar::Bool);
    let (_, _, uses, taken) = body.call_taken(widen, &[flag]);
    body.finish(second);

    assert_eq!(body.show(widen), "forall<T0: u8 or i32, T1> fn(T0) -> T1");
    assert_eq!(body.show(first), "i32");
    assert_eq!(body.show(second), "str");
    assert_eq!(body.show(uses[0]), "bool");
    assert_eq!(body.show(taken[0]), "Error");
}

/// `widen(1)`: a literal leaves both cases, and is the one that is its
/// default, `i32`: what holds of that case is what the call gives.
#[test]
fn a_literal_given_is_its_default_and_what_holds_of_that_case_is_given() {
    let mut body = Body::new();
    let widen = body.widen();
    let literal = body.integer();
    let given = body.call(widen, &[literal]);
    body.finish(given);

    assert_eq!(body.show(literal), "i32");
    assert_eq!(body.show(given), "str");
}

/// `take_u8(widen(1u8))`: what a case says a result is and what the result
/// is used as are joined as any two types are: `i32` and `u8`, the error
/// where they meet.
#[test]
fn what_holds_of_a_case_meets_what_the_result_is_used_as() {
    let mut body = Body::new();
    let widen = body.widen();
    let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
    let byte = body.scalar(Scalar::U8);
    let given = body.call(widen, &[byte]);
    let (done, _, uses, taken) = body.call_taken(take_u8, &[given]);
    body.finish(done);

    assert_eq!(body.show(given), "i32");
    assert_eq!(body.show(uses[0]), "i32");
    assert_eq!(body.show(taken[0]), "Error");
}

/// `let f = |x| widen(x); f(1u8); f(2i32);`: where a call leaves both
/// cases, they are what the lambda's parameter is within, each with what
/// holds of it, and each call of the lambda leaves its own.
#[test]
fn what_holds_of_each_case_is_the_lambda_s_where_and_is_said_at_each_call() {
    let mut body = Body::new();
    let widen = body.widen();
    body.open();
    let x = body.parameter();
    let given = body.call(widen, &[x]);
    let lambda = body.lambda(&[x], given);
    let f = body.bind(lambda);
    let byte = body.scalar(Scalar::U8);
    let first = body.call(f, &[byte]);
    let int = body.scalar(Scalar::I32);
    let second = body.call(f, &[int]);
    body.finish(second);

    assert_eq!(body.show(f), "forall<T0: u8 or i32, T1> fn(T0) -> T1");
    assert_eq!(body.show(first), "i32");
    assert_eq!(body.show(second), "str");
}

// -- What is read of a `where`, and what a variable is of ---------------------------------------

/// `widen: fn(T) -> U where T: u8 then U: i32 or T: i32 then U: &str`, and
/// a literal: what a generic is one of is read case by case, each with what
/// holds where it is the case, and whether it is the default.
#[test]
fn the_cases_of_a_generic_are_read_with_what_holds_of_each_and_the_default() {
    let mut body = Body::new();
    let widen = body.widen();
    body.open();
    let literal = body.integer();
    let lambda = body.lambda(&[], literal);
    let gives = body.bind(lambda);
    body.finish(gives);

    let Type::Function { layer, bound, .. } = body.types().of(widen) else {
        panic!("a function");
    };
    assert_eq!(bound.len(), 2);
    let Type::Generic { cases, .. } = body.types().of(layer.places[&P::Param(0)]) else {
        panic!("a generic");
    };
    let Type::Generic { generic: given, .. } = body.types().of(layer.places[&P::Result]) else {
        panic!("a generic");
    };
    // Each case says one thing more: what flows to what the result is.
    let mut said = Vec::new();
    for case in cases {
        let [(from, to)] = case.then[..] else {
            panic!("one thing holds of each case");
        };
        assert!(!case.is_default);
        let Type::Generic { generic, .. } = body.types().of(to) else {
            panic!("what holds is of a generic");
        };
        assert_eq!(generic, given);
        said.push((body.show_type(case.is), body.show(from)));
    }
    said.sort();
    assert_eq!(
        said,
        [
            ("i32".to_string(), "str".to_string()),
            ("u8".to_string(), "i32".to_string())
        ]
    );

    // A literal in a lambda: `u8`, or `i32` by default.
    let Type::Function { layer, .. } = body.types().of(gives) else {
        panic!("a function");
    };
    let Type::Generic { cases, .. } = body.types().of(layer.places[&P::Result]) else {
        panic!("a generic");
    };
    let mut defaults: Vec<(String, bool)> = Vec::new();
    for case in cases {
        defaults.push((body.show_type(case.is), case.is_default));
    }
    defaults.sort();
    assert_eq!(
        defaults,
        [("i32".to_string(), true), ("u8".to_string(), false)]
    );
}

/// A variable of one program is said nothing of in another.
#[test]
#[should_panic(expected = "a variable of another program is said nothing of in this one")]
fn a_variable_of_another_program_is_not_drawn_with() {
    let mut other = Body::new();
    let theirs = other.scalar(Scalar::U8);
    let mut body = Body::new();
    let ours = body.variable();
    body.drawing().bound(theirs, ours);
}

/// Nor is it read in another: where the two have a variable of that number,
/// what would be read is the type of another variable.
#[test]
#[should_panic(expected = "a variable of another program is read nothing of in this one")]
fn a_variable_of_another_program_is_not_read() {
    let mut other = Body::new();
    let theirs = other.scalar(Scalar::Bool);
    other.finish(theirs);
    let mut body = Body::new();
    let ours = body.scalar(Scalar::U8);
    body.finish(ours);
    body.types().of(theirs);
}

/// The types of a solved program are read from any thread, by any number of
/// readers: nothing of them changes.
#[test]
fn the_types_of_a_program_are_shared_between_threads() {
    fn shared<T>()
    where
        T: Send + Sync,
    {
    }
    shared::<Types<Script>>();
}

/// A program whose lambda is not ended is not solved.
#[test]
#[should_panic(expected = "a lambda that was entered is not ended")]
fn a_program_with_a_lambda_that_is_not_ended_is_not_solved() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    body.finish(x);
}

// -- What a lambda reaches outside it ----------------------------------------------------------
//
// A variable of no lambda is no generic, whatever lambda reaches it. So what
// is one type with it is what it is outside every lambda.

/// `let n = 1; let f = || n; f()`: a literal of no lambda that a lambda
/// gives is its default, as it is where no lambda reaches it.
#[test]
fn a_literal_of_no_lambda_that_a_lambda_reaches_is_its_default() {
    let mut body = Body::new();
    let literal = body.integer();
    let n = body.bind(literal);
    body.open();
    let lambda = body.lambda(&[], n);
    let f = body.bind(lambda);
    let given = body.call(f, &[]);
    body.finish(given);

    assert_eq!(body.show(n), "i32");
    assert_eq!(body.show(f), "fn() -> i32");
    assert_eq!(body.show(given), "i32");
}

/// `let n = 1; let f = |x| x + n; f(2u8)`: the parameter is one type with
/// `n`, which is of no lambda, so it is no generic: the lambda is decided
/// where it is defined, `fn(i32) -> i32`, and a `u8` given to it is the
/// error at the parameter.
#[test]
fn a_parameter_that_is_one_type_with_a_variable_of_no_lambda_is_no_generic() {
    let mut body = Body::new();
    let literal = body.integer();
    let n = body.bind(literal);
    body.open();
    let x = body.parameter();
    let sum = body.add((x, VALUE), (n, VALUE));
    let lambda = body.lambda(&[x], sum);
    let f = body.bind(lambda);
    let two = body.scalar(Scalar::U8);
    let (_, _, uses, taken) = body.call_taken(f, &[two]);
    body.finish(f);

    assert_eq!(body.show(n), "i32");
    assert_eq!(body.show(f), "fn(i32) -> i32");
    assert_eq!(body.show(uses[0]), "u8");
    assert_eq!(body.show(taken[0]), "Error");
}

/// `let mut acc = 0; let f = |x| { acc = acc + x; };`: what a lambda puts
/// into a variable of no lambda is of that variable's type.
#[test]
fn what_a_lambda_assigns_to_a_variable_of_no_lambda_is_of_its_type() {
    let mut body = Body::new();
    let zero = body.integer();
    let acc = body.bind(zero);
    body.open();
    let x = body.parameter();
    let sum = body.add((acc, VALUE), (x, VALUE));
    body.assign(acc, sum);
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[x], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(acc), "i32");
    assert_eq!(body.show(f), "fn(i32) -> ()");
}

/// `let s: u8 or i32; let f = || s;` and `let v; let f = || v;`: what is
/// one of several with no default is the error for that, as it is outside
/// every lambda; and what nothing says anything of would be a generic of
/// the lambda, which a variable of no lambda cannot be.
#[test]
fn what_has_no_default_and_what_nothing_says_are_the_error_where_a_lambda_reaches_them() {
    let mut body = Body::new();
    let s = body.one_of(&[Scalar::U8, Scalar::I32]);
    body.open();
    let lambda = body.lambda(&[], s);
    let f = body.bind(lambda);
    body.finish(f);
    assert_eq!(body.reasons(s), [Reason::NoDefault { by: Vec::new() }]);

    let mut body = Body::new();
    let v = body.variable();
    body.open();
    let lambda = body.lambda(&[], v);
    let f = body.bind(lambda);
    body.finish(f);
    assert!(matches!(
        body.reasons(v)[..],
        [Reason::GenericEscapes { .. }]
    ));
}

// -- A function of a lambda in a lambda, used in the outer one -----------------------------------
//
// A function is a type where its lambda ends, and its places are parts of
// it. So a use of it in the lambda it is in takes its places as they are
// decided, and a generic of the outer lambda at one of them goes to the use
// before what the generic is within is decided.

/// `let f = |x| { let g = |y| x; g(1u8) };`: what `g` gives is `x`, a
/// generic of `f`, and so is what the call of it gives.
#[test]
fn a_function_that_gives_a_generic_of_the_lambda_it_is_in_gives_it_to_a_use_there() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    body.open();
    let y = body.parameter();
    let inner = body.lambda(&[y], x);
    let g = body.bind(inner);
    let one = body.scalar(Scalar::U8);
    let called = body.call(g, &[one]);
    let outer = body.lambda(&[x], called);
    let f = body.bind(outer);
    body.finish(f);

    assert_eq!(body.show(f), "forall<T0> fn(T0) -> T0");
    assert_eq!(body.show(g), "forall<T1> fn(T1) -> T0");
}

/// `let f = |x| { let g = |y| (x, y); g(1u8) };`: the generic of `f` is at
/// a place of what `g` gives.
#[test]
fn a_generic_of_the_outer_lambda_at_a_place_of_what_the_inner_one_gives_goes_to_a_use() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    body.open();
    let y = body.parameter();
    let pair = body.tuple(&[x, y]);
    let inner = body.lambda(&[y], pair);
    let g = body.bind(inner);
    let one = body.scalar(Scalar::U8);
    let called = body.call(g, &[one]);
    let outer = body.lambda(&[x], called);
    let f = body.bind(outer);
    body.finish(f);

    assert_eq!(body.show(f), "forall<T0> fn(T0) -> (T0, u8)");
}

/// `let f = |x| { let g = |y| x; g(1u8) + 1 };`: what the generic of `f`
/// meets where the call gives it is what it is within.
#[test]
fn a_generic_of_the_outer_lambda_is_within_what_it_meets_where_a_use_gives_it() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    body.open();
    let y = body.parameter();
    let inner = body.lambda(&[y], x);
    let g = body.bind(inner);
    let one = body.scalar(Scalar::U8);
    let called = body.call(g, &[one]);
    let literal = body.integer();
    let sum = body.add((called, VALUE), (literal, LITERAL));
    let outer = body.lambda(&[x], sum);
    let f = body.bind(outer);
    body.finish(f);

    assert_eq!(body.show(f), "forall<T0: u8 or i32> fn(T0) -> T0");
}

// -- What an instance makes is of the lambda the use is in ------------------------------------
//
// An instance is made where a function is used, and the variables it makes
// are of the lambda the use is drawn in, as one a lowerer draws there is: one
// that nothing says anything of is a generic of that lambda.

/// `let pair = |u| |v| (u, v); let g = |a| pair(a); g(1u8)("s")`: the
/// function `pair(a)` gives is opened with `pair`, and what it takes is a
/// variable the instance made, which nothing in `g` says anything of. It is
/// a generic of `g`, and each use of `g` says what it is.
#[test]
fn a_variable_an_instance_makes_in_a_lambda_is_a_generic_of_the_lambda() {
    let mut body = Body::new();
    body.open();
    let u = body.parameter();
    body.open();
    let v = body.parameter();
    let both = body.tuple(&[u, v]);
    let inner = body.lambda(&[v], both);
    let outer = body.lambda(&[u], inner);
    let pair = body.bind(outer);
    body.open();
    let a = body.parameter();
    let given = body.call(pair, &[a]);
    let lambda = body.lambda(&[a], given);
    let g = body.bind(lambda);
    let one = body.scalar(Scalar::U8);
    let h = body.call(g, &[one]);
    let text = body.string();
    let first = body.call(h, &[text]);
    let other = body.scalar(Scalar::Char);
    let again = body.call(g, &[other]);
    let flag = body.scalar(Scalar::Bool);
    let second = body.call(again, &[flag]);
    body.finish(second);

    assert_eq!(body.show(g), "forall<T0, T1> fn(T0) -> fn(T1) -> (T0, T1)");
    assert_eq!(body.show(first), "(u8, &str)");
    assert_eq!(body.show(second), "(char, bool)");
}

/// `let h = |x| f(x);` with `f: fn(T) -> T where T: {a: U} or u8`: the
/// place of a case the generic is one of is a variable the instance made,
/// and is a generic of `h` too.
#[test]
fn the_place_of_a_case_an_instance_makes_in_a_lambda_is_a_generic_of_the_lambda() {
    let mut body = Body::new();
    let f = body.function_within(1, |body| {
        let field = body.variable();
        let record = Layer::new(
            C::Record,
            I::Fields(BTreeSet::from(["a"])),
            [(P::Field("a"), field)],
        );
        vec![Case::of(record), Case::of(scalar(Scalar::U8))]
    });
    body.open();
    let x = body.parameter();
    let given = body.call(f, &[x]);
    let lambda = body.lambda(&[x], given);
    let h = body.bind(lambda);
    let text = body.string();
    let of_text = body.record(&[("a", text)]);
    let first = body.call(h, &[of_text]);
    let byte = body.scalar(Scalar::U8);
    let second = body.call(h, &[byte]);
    body.finish(second);

    assert_eq!(body.show(h), "forall<T0: {a: T1} or u8, T1> fn(T0) -> T0");
    assert_eq!(body.show(first), "{a: &str}");
    assert_eq!(body.show(second), "u8");
}

// -- A generic is in the type of a function -------------------------------------------------------
//
// What each use of a function says is what is in the function's type. A
// variable of a lambda that is in the type of no function of it is said by
// no use: it is no generic, and is what it is outside every lambda, once
// everything in the lambda that could say what it is has.

/// `let f = |x| { let n = 1; x };`: the literal is in the lambda and not in
/// its type. It is its default, and the lambda binds the parameter alone.
#[test]
fn a_literal_in_a_lambda_and_not_in_its_type_is_its_default() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    let one = body.integer();
    let n = body.bind(one);
    let lambda = body.lambda(&[x], x);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(n), "i32");
    assert_eq!(body.show(f), "forall<T0> fn(T0) -> T0");
}

/// `|| { let v; () }`: what nothing says anything of, and is in the type of
/// no function, is `!`, as it is outside every lambda.
#[test]
fn what_nothing_says_in_a_lambda_and_is_not_in_its_type_is_never() {
    let mut body = Body::new();
    body.open();
    let v = body.variable();
    let unit = body.scalar(Scalar::Unit);
    let lambda = body.lambda(&[], unit);
    let f = body.bind(lambda);
    body.finish(f);

    assert_eq!(body.show(v), "!");
    assert_eq!(body.show(f), "fn() -> ()");
}

/// `|| { let v; let g = |y| { v = y; }; g(1u8); () }`: `v` is in the type
/// of `g` and of no function of its own lambda. What says what it is in
/// that lambda says so before it is decided: it is `u8`, by the call of
/// `g`.
#[test]
fn what_is_not_in_the_type_of_its_lambda_is_what_the_lambda_says_it_is() {
    let mut body = Body::new();
    body.open();
    let v = body.variable();
    body.open();
    let y = body.parameter();
    body.assign(v, y);
    let unit = body.scalar(Scalar::Unit);
    let inner = body.lambda(&[y], unit);
    let g = body.bind(inner);
    let byte = body.scalar(Scalar::U8);
    body.call(g, &[byte]);
    let unit = body.scalar(Scalar::Unit);
    let outer = body.lambda(&[], unit);
    let f = body.bind(outer);
    body.finish(f);

    assert_eq!(body.show(v), "u8");
    assert_eq!(body.show(g), "fn(u8) -> ()");
}

/// `let f = || { let v; |y| { v = y; } }; f()(1u8)`: `v` is in the type of
/// the function `f` gives, which is in the type of `f`: it is a generic of
/// `f`, and each use of `f` says what it is.
#[test]
fn what_is_in_the_type_of_a_function_in_the_type_of_its_lambda_is_a_generic() {
    let mut body = Body::new();
    body.open();
    let v = body.variable();
    body.open();
    let y = body.parameter();
    body.assign(v, y);
    let unit = body.scalar(Scalar::Unit);
    let inner = body.lambda(&[y], unit);
    let outer = body.lambda(&[], inner);
    let f = body.bind(outer);
    let g = body.call(f, &[]);
    let byte = body.scalar(Scalar::U8);
    let done = body.call(g, &[byte]);
    body.finish(done);

    assert_eq!(body.show(f), "forall<T0> fn() -> fn(T0) -> ()");
    assert_eq!(body.show(g), "fn(u8) -> ()");
}

/// `let f = || widen(1); f()`: the literal is in the type of no function,
/// so it is its default, `i32`, and what holds of that case is what `f`
/// gives: `str`, as `widen(1)` is outside every lambda.
#[test]
fn a_case_chosen_by_default_in_a_lambda_says_what_holds_of_it() {
    let mut body = Body::new();
    let widen = body.widen();
    body.open();
    let literal = body.integer();
    let given = body.call(widen, &[literal]);
    let lambda = body.lambda(&[], given);
    let f = body.bind(lambda);
    let got = body.call(f, &[]);
    body.finish(got);

    assert_eq!(body.show(literal), "i32");
    assert_eq!(body.show(f), "fn() -> str");
    assert_eq!(body.show(got), "str");
}

/// `let f = |x| { let r = widen(x); take_i32(r); r }; f(1u8); f(2i32);`:
/// what a case says something of is `i32` in `f`, and no generic of it. An
/// instance has a variable of its own for it, in its mapping: where `x` is
/// `u8` the case says `i32` of it, which holds; where `x` is `i32` the case
/// says `str`, and the variable is the error.
#[test]
fn what_a_case_says_of_what_is_no_generic_is_checked_in_each_instance() {
    let mut body = Body::new();
    let widen = body.widen();
    let take_i32 = body.function(&[Scalar::I32], Scalar::Unit);
    body.open();
    let x = body.parameter();
    let got = body.call(widen, &[x]);
    body.call(take_i32, &[got]);
    let lambda = body.lambda(&[x], got);
    let f = body.bind(lambda);
    let byte = body.scalar(Scalar::U8);
    let (first, at_first) = body.call_at(f, &[byte]);
    let int = body.scalar(Scalar::I32);
    let (_, at_second) = body.call_at(f, &[int]);
    body.finish(first);

    assert_eq!(body.show(f), "forall<T0: u8 or i32> fn(T0) -> i32");
    assert_eq!(body.show(first), "i32");
    let mapping = |body: &mut Body, call| {
        let mut shown = body.instance(call);
        shown.sort();
        shown
    };
    assert_eq!(mapping(&mut body, at_first), ["i32", "u8"]);
    assert_eq!(mapping(&mut body, at_second), ["Error", "i32"]);
}

/// `pick: fn(T) -> U where T: fn(u8) -> u8 then U: u8 or T: u8 then U:
/// i32`, given `|x| x` and given `|x| "s"`: a function that meets a case
/// something holds of meets an instance of itself, as one that meets a
/// layer does. What holds is said, and what the function gives is checked
/// against what the case takes it to give.
#[test]
fn a_function_that_meets_a_case_something_holds_of_is_an_instance() {
    let pick = |body: &mut Body| {
        body.drawing().enter();
        let taken = body.drawing().generic();
        let given = body.drawing().generic();
        let (takes, gives) = (body.scalar(Scalar::U8), body.scalar(Scalar::U8));
        let function = Layer::new(
            C::Fn(1),
            I::Unit,
            [(P::Param(0), takes), (P::Result, gives)],
        );
        let (byte, int) = (body.scalar(Scalar::U8), body.scalar(Scalar::I32));
        let cases = [
            Case::of(function).then(given, byte),
            Case::of(scalar(Scalar::U8)).then(given, int),
        ];
        body.drawing().within(taken, cases);
        let parameter = body.variable();
        body.drawing().bound(taken, parameter);
        let result = body.variable();
        body.drawing().bound(given, result);
        let places = [(P::Param(0), parameter), (P::Result, result)];
        body.drawing()
            .function(Layer::new(C::Fn(1), I::Unit, places))
    };

    let mut body = Body::new();
    let pick_of = pick(&mut body);
    let id = body.identity();
    let (first, _, uses) = body.call_used(pick_of, &[id]);
    body.finish(first);
    assert_eq!(body.show(first), "u8");
    assert_eq!(body.show(uses[0]), "forall<T0> fn(T0) -> T0");

    let mut body = Body::new();
    let pick_of = pick(&mut body);
    body.open();
    let x = body.parameter();
    let text = body.string();
    let lambda = body.lambda(&[x], text);
    let (second, _, uses) = body.call_used(pick_of, &[lambda]);
    body.finish(second);
    assert_eq!(body.show(second), "u8");
    assert_eq!(body.show(uses[0]), "forall<T0> fn(T0) -> &str");
}

// -- What is given to what it is, or to what is of it ----------------------------------------------
//
// A function given to itself, and a record given to a function that is a
// field of it, are of one component with what the call takes: what is given
// and what is called are one variable, or one is a part of the other. The
// call waits there for a part of what is decided below it, and the solver
// lets that go. No type of these has itself as a part; one that would is
// not decided.

/// `let id = |x| x; id(id)`: what it takes is `id` itself, a function of
/// generics, and so is what it gives. `id` is as it was.
#[test]
fn a_function_given_to_itself_is_decided() {
    let mut body = Body::new();
    let id = body.identity();
    let (given, _, uses) = body.call_used(id, &[id]);
    let got = body.bind(given);
    let one = body.scalar(Scalar::U8);
    let first = body.call(got, &[one]);
    let text = body.string();
    let second = body.call(got, &[text]);
    body.finish(second);

    assert_eq!(body.show(id), "forall<T0> fn(T0) -> T0");
    assert_eq!(body.show(uses[0]), "forall<T0> fn(T0) -> T0");
    assert_eq!(body.show(got), "forall<T0> fn(T0) -> T0");
    assert_eq!(body.show(first), "u8");
    assert_eq!(body.show(second), "&str");
}

/// `let obj = {m: |s| 1u8, n: 2u8}; obj.m(obj)`: the function is read of
/// the record it is given.
#[test]
fn a_record_given_to_a_function_that_is_a_field_of_it_is_decided() {
    let mut body = Body::new();
    body.open();
    let s = body.parameter();
    let one = body.scalar(Scalar::U8);
    let method = body.lambda(&[s], one);
    let two = body.scalar(Scalar::U8);
    let record = body.record(&[("m", method), ("n", two)]);
    let obj = body.bind(record);
    let (m, _) = body.field(obj, "m");
    let (given, _, uses) = body.call_used(m, &[obj]);
    body.finish(given);

    assert_eq!(body.show(given), "u8");
    assert_eq!(body.show(obj), "{m: forall<T0> fn(T0) -> u8, n: u8}");
    assert_eq!(body.show(uses[0]), "{m: forall<T0> fn(T0) -> u8, n: u8}");
}

/// `let f = |x| { let g = |y| x; g(g) + 1 }; f`: in a lambda, with a generic
/// of it in the type of the function that is given to itself: the generic
/// is within what it meets where the call gives it.
#[test]
fn a_function_of_a_generic_of_the_lambda_it_is_in_given_to_itself_is_decided() {
    let mut body = Body::new();
    body.open();
    let x = body.parameter();
    body.open();
    let y = body.parameter();
    let inner = body.lambda(&[y], x);
    let g = body.bind(inner);
    let called = body.call(g, &[g]);
    let literal = body.integer();
    let sum = body.add((called, VALUE), (literal, LITERAL));
    let outer = body.lambda(&[x], sum);
    let f = body.bind(outer);
    body.finish(f);

    assert_eq!(body.show(f), "forall<T0: u8 or i32> fn(T0) -> T0");
}

/// `let h = if c { f } else { f(f2) };`: a function and what a call of it
/// gives meet at one variable.
#[test]
fn a_function_and_what_a_call_of_it_gives_meet() {
    let mut body = Body::new();
    let f = body.identity();
    let f2 = body.identity();
    let called = body.call(f, &[f2]);
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, f, called);
    let h = body.bind(met);
    let one = body.scalar(Scalar::U8);
    let given = body.call(h, &[one]);
    body.finish(given);

    assert_eq!(body.show(given), "u8");
}

/// `|h| h(h)` and `|o| o.m(o)`: what is called would take itself: a
/// function whose parameter is the function, a record whose field takes the
/// record. These have themselves as a part, and are not decided.
#[test]
fn what_would_take_itself_is_not_decided() {
    let mut body = Body::new();
    body.open();
    let h = body.parameter();
    let called = body.call(h, &[h]);
    let lambda = body.lambda(&[h], called);
    let f = body.bind(lambda);
    assert!(!body.finish_left(f).is_empty());

    let mut body = Body::new();
    body.open();
    let o = body.parameter();
    let (m, _) = body.field(o, "m");
    let called = body.call(m, &[o]);
    let lambda = body.lambda(&[o], called);
    let f = body.bind(lambda);
    assert!(!body.finish_left(f).is_empty());

    let mut body = Body::new();
    let x = body.variable();
    let reference = body.borrow(false, x);
    body.assign(x, reference);
    assert!(!body.finish_left(x).is_empty());
}

// -- What a program exports, and another imports ---------------------------------------------------
//
// A program is solved alone. What another has of it is the signature of a
// variable: its type, whole, with no variable in it. It is read of the one
// program with what a lowerer reads, and drawn in the other with what a
// lowerer draws.

impl Body {
    /// The signature of `id`, which has one.
    fn export(&self, id: Variable) -> Signature<Script> {
        self.types().signature(id).expect("a signature")
    }

    /// `signature`, drawn here.
    fn import(&mut self, signature: &Signature<Script>) -> Variable {
        self.drawing().import(signature)
    }

    /// `|x| x.a + 1`, bound to a name.
    fn field_plus(&mut self) -> Variable {
        self.open();
        let x = self.parameter();
        let (read, _) = self.field(x, "a");
        let one = self.integer();
        let sum = self.add((read, VALUE), (one, LITERAL));
        let lambda = self.lambda(&[x], sum);
        self.bind(lambda)
    }

    /// `|u| |v| (u, v)`, bound to a name.
    fn pair_of(&mut self) -> Variable {
        self.open();
        let u = self.parameter();
        self.open();
        let v = self.parameter();
        let both = self.tuple(&[u, v]);
        let inner = self.lambda(&[v], both);
        let outer = self.lambda(&[u], inner);
        self.bind(outer)
    }

    /// `|f, v| f(f(v))`, bound to a name.
    fn twice(&mut self) -> Variable {
        self.open();
        let f = self.parameter();
        let v = self.parameter();
        let once = self.call(f, &[v]);
        let again = self.call(f, &[once]);
        let lambda = self.lambda(&[f, v], again);
        self.bind(lambda)
    }

    /// `|x| { let r = widen(x); take_i32(r); r }`, bound to a name: a case
    /// of its `where` says something of what is no generic of it.
    fn widened_to_i32(&mut self) -> Variable {
        let widen = self.widen();
        let take_i32 = self.function(&[Scalar::I32], Scalar::Unit);
        self.open();
        let x = self.parameter();
        let got = self.call(widen, &[x]);
        self.call(take_i32, &[got]);
        let lambda = self.lambda(&[x], got);
        self.bind(lambda)
    }
}

/// What draws a value a program exports.
type Drawn = fn(&mut Body) -> Variable;

/// What uses a value, and gives the variables whose types the use shows.
type Used = fn(&mut Body, Variable) -> Vec<Variable>;

/// Each of what a program may export: a function of a generic, of a generic
/// within a record, that gives a function, that is several, whose result is
/// by what it takes, that takes a function, whose `where` says something of
/// what is no generic, that gives a literal, a record of functions, and a
/// value.
fn exported() -> Vec<(&'static str, Drawn)> {
    vec![
        ("id", |body| body.identity()),
        ("field_plus", |body| body.field_plus()),
        ("pair_of", |body| body.pair_of()),
        ("add", |body| {
            body.function_where(2, &[Scalar::U8, Scalar::I32])
        }),
        ("widen", |body| body.widen()),
        ("twice", |body| body.twice()),
        ("widened_to_i32", |body| body.widened_to_i32()),
        ("literal", |body| {
            body.open();
            let one = body.integer();
            let lambda = body.lambda(&[], one);
            body.bind(lambda)
        }),
        ("record", |body| {
            let id = body.identity();
            let byte = body.scalar(Scalar::U8);
            let text = body.string();
            let record = body.record(&[("f", id), ("n", byte), ("s", text)]);
            body.bind(record)
        }),
    ]
}

/// Law 2: the signature of what is imported is the signature that was
/// imported, and the type is written the same in both programs.
#[test]
fn the_signature_of_what_is_imported_is_the_signature_imported() {
    for (name, draw) in exported() {
        let mut from = Body::new();
        let exported = draw(&mut from);
        from.finish(exported);
        let signature = from.export(exported);

        let mut to = Body::new();
        let imported = to.import(&signature);
        to.finish(imported);
        assert_eq!(to.export(imported), signature, "{name}");
        assert_eq!(to.show(imported), from.show(exported), "{name}");
    }
}

/// Law 3: what an imported function is used as is what the function it was
/// read of is used as. Each of the uses below is drawn of the function
/// itself, and of what is imported of it into another program.
#[test]
fn what_is_imported_is_used_as_what_it_was_read_of_is() {
    let uses: Vec<(&str, Drawn, Used)> = vec![
        (
            "id",
            |body| body.identity(),
            |body, id| {
                let byte = body.scalar(Scalar::U8);
                let text = body.string();
                vec![body.call(id, &[byte]), body.call(id, &[text])]
            },
        ),
        (
            "field_plus",
            |body| body.field_plus(),
            |body, f| {
                let byte = body.scalar(Scalar::U8);
                let of_byte = body.record(&[("a", byte)]);
                let text = body.string();
                let of_text = body.record(&[("a", text)]);
                let wrong = body.call_used(f, &[of_text]).2;
                vec![body.call(f, &[of_byte]), wrong[0]]
            },
        ),
        (
            "pair_of",
            |body| body.pair_of(),
            |body, pair| {
                let byte = body.scalar(Scalar::U8);
                let given = body.call(pair, &[byte]);
                let text = body.string();
                vec![body.call(given, &[text])]
            },
        ),
        (
            "add",
            |body| body.function_where(2, &[Scalar::U8, Scalar::I32]),
            |body, add| {
                let (one, two) = (body.scalar(Scalar::U8), body.scalar(Scalar::U8));
                let text = body.string();
                let byte = body.scalar(Scalar::U8);
                let wrong = body.call_used(add, &[byte, text]).2;
                body.open();
                let x = body.parameter();
                let literal = body.integer();
                let sum = body.call(add, &[x, literal]);
                let lambda = body.lambda(&[x], sum);
                vec![body.call(add, &[one, two]), wrong[1], lambda]
            },
        ),
        (
            "widen",
            |body| body.widen(),
            |body, widen| {
                let byte = body.scalar(Scalar::U8);
                let int = body.scalar(Scalar::I32);
                let literal = body.integer();
                vec![
                    body.call(widen, &[byte]),
                    body.call(widen, &[int]),
                    body.call(widen, &[literal]),
                ]
            },
        ),
        (
            "twice",
            |body| body.twice(),
            |body, twice| {
                let id = body.identity();
                let byte = body.scalar(Scalar::U8);
                vec![body.call(twice, &[id, byte])]
            },
        ),
        (
            "literal",
            |body| {
                body.open();
                let one = body.integer();
                let lambda = body.lambda(&[], one);
                body.bind(lambda)
            },
            |body, f| {
                let take_u8 = body.function(&[Scalar::U8], Scalar::Unit);
                let given = body.call(f, &[]);
                let again = body.call(f, &[]);
                let taken = body.call_used(take_u8, &[again]).2;
                vec![given, taken[0]]
            },
        ),
    ];
    for (name, draw, used) in uses {
        let mut from = Body::new();
        let exported = draw(&mut from);
        let of_itself = used(&mut from, exported);
        from.finish(exported);
        let signature = from.export(exported);

        let mut to = Body::new();
        let imported = to.import(&signature);
        let of_imported = used(&mut to, imported);
        to.finish(imported);

        let shown = |body: &mut Body, ids: &[Variable]| -> Vec<String> {
            ids.iter().map(|id| body.show(*id)).collect()
        };
        assert_eq!(
            shown(&mut to, &of_imported),
            shown(&mut from, &of_itself),
            "{name}"
        );
    }
}

/// What a case says of what is no generic is said in a program that imports
/// the function too: `f(2i32)` has the error in its mapping, and `f(1u8)`
/// has none.
#[test]
fn what_a_case_says_of_what_is_no_generic_is_imported_with_it() {
    let mut from = Body::new();
    let exported = from.widened_to_i32();
    from.finish(exported);
    let signature = from.export(exported);

    let mut to = Body::new();
    let f = to.import(&signature);
    let byte = to.scalar(Scalar::U8);
    let (first, at_first) = to.call_at(f, &[byte]);
    let int = to.scalar(Scalar::I32);
    let (_, at_second) = to.call_at(f, &[int]);
    to.finish(first);

    assert_eq!(to.show(first), "i32");
    assert!(!to.instance(at_first).contains(&"Error".to_string()));
    assert!(to.instance(at_second).contains(&"Error".to_string()));
}

/// The signature of `|x| x`: one function that binds one generic, which is
/// at both its places, and may be any type.
#[test]
fn a_signature_is_a_type_with_its_generics_numbered() {
    let mut body = Body::new();
    let id = body.identity();
    body.finish(id);
    let signature = body.export(id);

    assert_eq!(signature.generics.len(), 1);
    assert!(signature.generics[0].is_empty());
    let Term::Function { binds, layer } = &signature.is else {
        panic!("a function");
    };
    assert_eq!(binds, &[0]);
    assert_eq!(layer.places[&P::Param(0)], Term::Generic(0));
    assert_eq!(layer.places[&P::Result], Term::Generic(0));
}

/// What has the error in its type, and a function a generic of a lambda it
/// is in is free in, have no signature.
#[test]
fn what_is_the_error_or_of_a_generic_of_a_lambda_it_is_in_has_no_signature() {
    let mut body = Body::new();
    let byte = body.scalar(Scalar::U8);
    let text = body.string();
    let condition = body.scalar(Scalar::Bool);
    let met = body.branch(condition, byte, text);
    let record = body.record(&[("a", met)]);
    body.open();
    let x = body.parameter();
    body.open();
    let y = body.parameter();
    let inner = body.lambda(&[y], x);
    let g = body.bind(inner);
    let outer = body.lambda(&[x], g);
    let f = body.bind(outer);
    body.finish(f);

    assert_eq!(body.types().signature(record), Err(Unexported::Error(met)));
    assert!(matches!(
        body.types().signature(g),
        Err(Unexported::Free(_))
    ));
    assert!(body.types().signature(f).is_ok());
}

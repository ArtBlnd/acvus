//! What a lowerer draws a program with, and reads its types from.
//!
//! A program is drawn as variables and what is said of them ([`Typing`]),
//! solved once, and read as types ([`Types`]). It is the type model
//! ([`Lift`]) in its own words, and no more: neither an edge of the solver
//! nor a construct of a language is here. A call, a read of a field, a
//! method, a recursion are what a language draws with these.
//!
//! A lowerer says what it knows from the syntax alone:
//!
//! - a node of the program is a [`variable`](Typing::variable);
//! - what is below a variable, one relation ([`bound`](Typing::bound)):
//!   another variable, as a value goes where it is used; or what is
//!   written, a layer, one of several, a declared generic, `!` ([`Lower`]);
//!   and two variables that are one type ([`unify`](Typing::unify));
//! - a lambda begins ([`enter`](Typing::enter)) and ends as a function of
//!   its parameters and result ([`function`](Typing::function));
//! - what is read of a variable once it is decided:
//!   [`below_references`](Typing::below_references),
//!   [`rule`](Typing::rule).
//!
//! What it does not know, it does not say: which variables are generics,
//! what a function binds, which instance a call is. Those are read, after
//! [`solve`](Typing::solve).
//!
//! What is read is in normal form ([`Type`]): one layer with one variable at
//! each place; a generic only where it is one, with the cases it is one of;
//! a function with the generics bound and free in it; an instance with what
//! each generic of its function is in it.
//!
//! A [`Variable`] is of the program it was made in. Given to another, it is
//! a panic: nothing of one program is said or read in another.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{self, AtomicU32};

use crate::graph::ClassId;
use crate::model::{Draw, Polarity};
use crate::solver::Solver;
use crate::system::{Constructor, Rule, TypeSystem};
use crate::type_model::{self, Demand, Domain, Lift, Mapping, Name, Quotient, merged};

type ConstructorOf<S> = <S as TypeSystem>::Constructor;
type IndexOf<S> = <ConstructorOf<S> as Constructor>::Index;
type PlaceOf<S> = <ConstructorOf<S> as Constructor>::Place;

/// The programs made so far: each is told from the others by its number.
static PROGRAMS: AtomicU32 = AtomicU32::new(0);

/// A variable of a program: a node of it, or a place of a type of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Variable {
    id: ClassId,
    /// The program it is of.
    of: u32,
}

impl Ord for Variable {
    fn cmp(&self, other: &Self) -> Ordering {
        (self.of, self.id.index()).cmp(&(other.of, other.id.index()))
    }
}

impl PartialOrd for Variable {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// One layer of a type: a constructor, an index of it, and the one variable
/// at each of its places. `&T` is the constructor of references with `T`'s
/// variable at its one place.
pub struct Layer<S>
where
    S: TypeSystem,
{
    pub constructor: ConstructorOf<S>,
    pub index: IndexOf<S>,
    pub places: BTreeMap<PlaceOf<S>, Variable>,
}

impl<S> Layer<S>
where
    S: TypeSystem,
{
    pub fn new<I>(constructor: ConstructorOf<S>, index: IndexOf<S>, places: I) -> Self
    where
        I: IntoIterator<Item = (PlaceOf<S>, Variable)>,
    {
        Self {
            constructor,
            index,
            places: places.into_iter().collect(),
        }
    }
}

/// A generic a lowerer declared ([`Typing::generic`]): `T` of `fn f<T>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Declared {
    /// The variable that is what the generic is within, which names it.
    part: ClassId,
    /// How deep the lambda it is of is.
    level: u32,
    /// The program it is of.
    of: u32,
}

/// A generic that is read of a type ([`Type`]). Two are one generic where
/// they are equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Generic {
    /// The variable that is what the generic is within, which names it.
    part: ClassId,
    /// The program it is of.
    of: u32,
}

/// One case of what is one of several, as it is said: a layer, whether it is
/// the one to be where nothing says which, and what holds where it is the
/// case.
pub struct Case<S>
where
    S: TypeSystem,
{
    layer: Layer<S>,
    is_default: bool,
    then: Vec<(Variable, Said)>,
}

/// What a case says something of: a declared generic, or a variable.
#[derive(Clone, Copy)]
enum Said {
    Generic(Declared),
    Variable(Variable),
}

impl<S> Case<S>
where
    S: TypeSystem,
{
    /// The case of `layer`.
    pub fn of(layer: Layer<S>) -> Self {
        Self {
            layer,
            is_default: false,
            then: Vec::new(),
        }
    }

    /// This, as the case that is where nothing says which: `i32`, of what an
    /// integer literal may be.
    #[must_use]
    pub fn by_default(mut self) -> Self {
        self.is_default = true;
        self
    }

    /// This, and where it is the case, `is` flows to what `generic` is:
    /// `where T: u8 then U: i32`. It is said once this is the case that is
    /// left, and is not said where it is not.
    #[must_use]
    pub fn then(mut self, generic: Declared, is: Variable) -> Self {
        self.then.push((is, Said::Generic(generic)));
        self
    }

    /// This, and where it is the case, `is` flows to `of`, a variable that
    /// is no declared generic: `where T: u8 then i32: i32`, what the case
    /// says being of what is one type whatever `T` is. Each use of the
    /// function says it of a variable of its own, which is the error where
    /// it does not hold.
    #[must_use]
    pub fn then_of(mut self, of: Variable, is: Variable) -> Self {
        self.then.push((is, Said::Variable(of)));
        self
    }
}

/// What is drawn below a variable ([`Typing::bound`]): another variable, or a
/// type the variable is at least.
pub enum Lower<S>
where
    S: TypeSystem,
{
    /// A variable: what it is flows to the one above.
    Variable(Variable),
    /// One layer.
    Layer(Layer<S>),
    /// One of several, what a literal may be, with the one it is by default:
    /// what is above leaves the cases below it, the one left is what it is,
    /// and none is the error.
    OneOf(Vec<Case<S>>),
    /// The declared generic.
    Generic(Declared),
    /// `!`: what never is.
    Never,
}

impl<S> From<Variable> for Lower<S>
where
    S: TypeSystem,
{
    fn from(variable: Variable) -> Self {
        Self::Variable(variable)
    }
}

impl<S> From<Layer<S>> for Lower<S>
where
    S: TypeSystem,
{
    fn from(layer: Layer<S>) -> Self {
        Self::Layer(layer)
    }
}

impl<S> From<Declared> for Lower<S>
where
    S: TypeSystem,
{
    fn from(generic: Declared) -> Self {
        Self::Generic(generic)
    }
}

impl<S> Lower<S>
where
    S: TypeSystem,
{
    /// One of `cases`.
    pub fn one_of<I>(cases: I) -> Self
    where
        I: IntoIterator<Item = Case<S>>,
    {
        Self::OneOf(cases.into_iter().collect())
    }
}

/// A program being drawn.
pub struct Typing<S>
where
    S: TypeSystem,
{
    solver: Solver<Lift<S>>,
    /// How deep in lambdas what is drawn now is: 0 outside every lambda.
    depth: u32,
    /// The number of the program: what its variables are of.
    program: u32,
}

impl<S> Default for Typing<S>
where
    S: TypeSystem,
{
    fn default() -> Self {
        Self {
            solver: Solver::default(),
            depth: 0,
            program: PROGRAMS.fetch_add(1, atomic::Ordering::Relaxed),
        }
    }
}

impl<S> Typing<S>
where
    S: TypeSystem,
{
    /// A variable for a node of the program, of the lambda being drawn.
    /// Where nothing says what it is, it is a generic of that lambda, and
    /// `!` outside every lambda.
    pub fn variable(&mut self) -> Variable {
        let id = self.solver.variable();
        self.solver.above(id, Domain::in_lambda(self.depth));
        self.named(id)
    }

    /// `lower` is below `upper`: what `upper` is, is at least that. A
    /// variable below another flows to it; a type below a variable is what
    /// the variable is at least.
    ///
    /// A type is below a variable alone: what is above a variable is a
    /// variable, whose type is what is below it.
    ///
    /// # Panics
    /// `lower` is one of no case.
    pub fn bound<L>(&mut self, lower: L, upper: Variable)
    where
        L: Into<Lower<S>>,
    {
        let upper = self.id(upper);
        match lower.into() {
            Lower::Variable(lower) => {
                let lower = self.id(lower);
                self.solver.bound(lower, upper);
            }
            Lower::Layer(layer) => {
                let layer = self.layer(layer);
                self.solver.below(upper, Quotient::of_layer(layer));
            }
            Lower::OneOf(cases) => {
                let cases = self.cases(cases);
                self.solver.below(upper, cases);
            }
            Lower::Generic(generic) => {
                let name = self.name(generic);
                self.solver.below(upper, Quotient::of_name(name));
            }
            Lower::Never => self.solver.below(upper, Quotient::never()),
        }
    }

    /// `a` and `b` are one type: each is below the other.
    pub fn unify(&mut self, a: Variable, b: Variable) {
        let (a, b) = (self.id(a), self.id(b));
        self.solver.unify(a, b);
    }

    /// A lambda begins: what is drawn until [`function`](Self::function) is
    /// of it. A declared function begins so too.
    pub fn enter(&mut self) {
        self.depth += 1;
    }

    /// The lambda being drawn ends: the function `layer`, whose places are
    /// the variables of its parameters and result as they are. It is a
    /// variable of the lambda outside.
    ///
    /// The function binds the generics of its lambda in its type, which each
    /// use of it has anew; what a use of it is is an instance of it.
    ///
    /// # Panics
    /// No lambda is being drawn.
    pub fn function(&mut self, layer: Layer<S>) -> Variable {
        assert!(self.depth > 0, "a function ends a lambda that was entered");
        let layer = self.layer(layer);
        let level = self.depth;
        self.depth -= 1;
        let function = self.variable();
        type_model::define(level, layer, function.id, &mut self.solver);
        function
    }

    /// A generic of the lambda being drawn, as it is declared: `fn f<T>`.
    ///
    /// # Panics
    /// No lambda is being drawn.
    pub fn generic(&mut self) -> Declared {
        assert!(self.depth > 0, "a generic is of a lambda");
        Declared {
            part: self.solver.variable(),
            level: self.depth,
            of: self.program,
        }
    }

    /// The declared generic `generic` is one of `cases`: its `where`. Said
    /// twice, both hold.
    ///
    /// # Panics
    /// `cases` is empty.
    pub fn within<I>(&mut self, generic: Declared, cases: I)
    where
        I: IntoIterator<Item = Case<S>>,
    {
        let (name, cases) = (self.name(generic), self.cases(cases));
        self.solver.below(name.part, cases);
    }

    /// What is below the references of `of`, once `of` is decided: a
    /// variable of the lambda being drawn that is that type, below it and
    /// above it. A receiver is seen so: what it is is read of the variable,
    /// and what is below the variable is said of what is below the
    /// references, as what a field read or an operator takes is.
    pub fn below_references(&mut self, of: Variable) -> Variable {
        let of = self.id(of);
        let below = self.variable();
        self.solver
            .settle(Demand::BelowStack, of, below.id, Polarity::Unify);
        below
    }

    /// Puts `rule`, given `operands`, on `of`: once `of` is decided, `rule`
    /// reads its layer, and what it makes is what is returned, a variable of
    /// the lambda being drawn.
    pub fn rule<I>(&mut self, rule: S::Rule, operands: I, of: Variable) -> Variable
    where
        I: IntoIterator<Item = (<S::Rule as Rule>::Operand, Variable)>,
    {
        let of = self.id(of);
        let operands: BTreeMap<_, _> = operands
            .into_iter()
            .map(|(operand, variable)| (operand, self.id(variable)))
            .collect();
        let made = self.variable();
        self.solver
            .gather(Mapping::Rule { rule, operands }, [of], [made.id]);
        made
    }

    /// The types of the program, where every variable of it is decided; the
    /// variables that are not, otherwise.
    ///
    /// # Panics
    /// A lambda that was entered is not ended.
    pub fn solve(mut self) -> Result<Types<S>, Unsolved> {
        assert!(self.depth == 0, "a lambda that was entered is not ended");
        match self.solver.solve(&()) {
            Ok(()) => Ok(Types {
                names: self.solver.names(),
                solver: self.solver,
                program: self.program,
            }),
            Err(left) => Err(Unsolved {
                left: left.into_iter().map(|id| self.named(id)).collect(),
            }),
        }
    }

    /// `id`, as a variable of this program.
    fn named(&self, id: ClassId) -> Variable {
        Variable {
            id,
            of: self.program,
        }
    }

    /// The variable of the solver `variable` is.
    ///
    /// # Panics
    /// `variable` is of another program.
    fn id(&self, variable: Variable) -> ClassId {
        assert!(
            variable.of == self.program,
            "a variable of another program is said nothing of in this one"
        );
        variable.id
    }

    /// The generic of the model `generic` is.
    ///
    /// # Panics
    /// `generic` is of another program.
    fn name(&self, generic: Declared) -> Name {
        assert!(
            generic.of == self.program,
            "a generic of another program is said nothing of in this one"
        );
        Name {
            part: generic.part,
            level: generic.level,
        }
    }

    /// `layer`, as the model has it.
    fn layer(&self, layer: Layer<S>) -> type_model::Layer<S> {
        let places = layer.places.into_iter();
        let places = places.map(|(place, variable)| (place, self.id(variable)));
        type_model::Layer::new(layer.constructor, layer.index, places.collect::<Vec<_>>())
    }

    /// What is one of `cases`, as the model has it.
    fn cases<I>(&self, cases: I) -> Quotient<S>
    where
        I: IntoIterator<Item = Case<S>>,
    {
        let cases: Vec<(Quotient<S>, bool)> = cases
            .into_iter()
            .map(|case| {
                let then: Vec<(ClassId, ClassId)> = case
                    .then
                    .iter()
                    .map(|(is, of)| {
                        let of = match of {
                            Said::Generic(generic) => self.name(*generic).part,
                            Said::Variable(variable) => self.id(*variable),
                        };
                        (self.id(*is), of)
                    })
                    .collect();
                let layer = Quotient::of_layer(self.layer(case.layer));
                let said = if then.is_empty() {
                    layer
                } else {
                    layer.then(then)
                };
                (said, case.is_default)
            })
            .collect();
        Quotient::either_marked(cases)
    }
}

/// A program that is not solved: a type of it would be a part of itself, as
/// `x` is where it is `&x`. The program has no types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Unsolved {
    /// The variables that are not decided.
    pub left: Vec<Variable>,
}

/// The types of a solved program. Nothing of it changes: it is read by any
/// number of readers at once.
pub struct Types<S>
where
    S: TypeSystem,
{
    solver: Solver<Lift<S>>,
    /// The variable that names the class of each variable, by its index:
    /// no class is made one with another once the program is solved, so it
    /// is found once.
    names: Vec<ClassId>,
    /// The number of the program: what its variables are of.
    program: u32,
}

/// A type in normal form: one layer of it, with a variable at each place,
/// which is read in turn ([`Types::of`]).
pub enum Type<S>
where
    S: TypeSystem,
{
    /// `!`.
    Never,
    /// One layer.
    Layer(Layer<S>),
    /// A function as it is defined: its layer, the generics it binds, which
    /// each use of it has anew, and those of a lambda it is in.
    Function {
        layer: Layer<S>,
        bound: Vec<Generic>,
        free: Vec<Generic>,
    },
    /// An instance of a function, as the variable of a call is: its layer,
    /// and what the instance has anew, each by what it is of the function:
    /// for each generic the function binds, the variable it is in this
    /// instance; and for each variable a case of its `where` says something
    /// of that is no generic of it, the variable the case says it of here.
    /// Where what a case says does not hold, that variable is the error.
    Instance {
        layer: Layer<S>,
        mapping: Vec<(Generic, Variable)>,
    },
    /// A generic, and the cases it is one of: its `where`. Any type where
    /// there is none.
    Generic {
        generic: Generic,
        cases: Vec<Alternative<S>>,
    },
    /// No type.
    Error(Error<S>),
}

/// One case a generic is one of, as it is read.
pub struct Alternative<S>
where
    S: TypeSystem,
{
    /// What the generic is in this case.
    pub is: Type<S>,
    /// Whether it is the case that is where nothing says which.
    pub is_default: bool,
    /// What holds where it is the case: each pair is a variable and the one
    /// it flows to.
    pub then: Vec<(Variable, Variable)>,
}

/// What is no type, and why.
pub struct Error<S>
where
    S: TypeSystem,
{
    /// The reasons a check or a rule gave. None where it is types that met
    /// that are no one type: `met` says which.
    pub reasons: Vec<Reason>,
    /// What met in it: each the cases it is one of, one where it is a type.
    pub met: Vec<Vec<Type<S>>>,
    /// The variables it was made of.
    pub by: Vec<Variable>,
}

/// Why a variable is the error, where a check or a rule says so, and the
/// variables it is the error by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Reason {
    /// A generic of a lambda deeper than the variable is below it. By the
    /// variables that are below it.
    GenericEscapes { generic: Generic, by: Vec<Variable> },
    /// Nothing says which of several the variable is, and no one of them is
    /// the default. By the variables it is one type with.
    NoDefault { by: Vec<Variable> },
    /// A rule does not hold of the type it reads. By the variable it reads.
    RuleDoesNotHold { by: Vec<Variable> },
    /// A variable the variable is made of is the error already. By those
    /// variables.
    Propagated { by: Vec<Variable> },
    /// What is above the variable says what it is, nothing being below it,
    /// and no type is below all of it. By the variables above it.
    NoCandidate { by: Vec<Variable> },
    /// The variable is below a decided type, and is not below it. By the
    /// decided variable.
    Exceeds { by: Vec<Variable> },
    /// The variable is one type with a decided type, and is another. By the
    /// decided variable.
    Differs { by: Vec<Variable> },
    /// What the variable would be has the variable itself as a part. By the
    /// part of it the way back is by.
    Cyclic { by: Vec<Variable> },
}

impl<S> Types<S>
where
    S: TypeSystem,
{
    /// The type of `variable`.
    ///
    /// # Panics
    /// `variable` is of another program.
    pub fn of(&self, variable: Variable) -> Type<S> {
        let id = self.id(variable);
        let Some(quotient) = self.read(id) else {
            panic!("every variable of a solved program is decided");
        };
        self.normal(quotient)
    }

    /// The variable that names the class of `variable`: two variables that
    /// are one, as the ends of an invariant place are, have one.
    ///
    /// # Panics
    /// `variable` is of another program.
    pub fn class(&self, variable: Variable) -> Variable {
        let id = self.id(variable);
        self.named(self.names[id.index()])
    }

    fn named(&self, id: ClassId) -> Variable {
        Variable {
            id,
            of: self.program,
        }
    }

    fn id(&self, variable: Variable) -> ClassId {
        assert!(
            variable.of == self.program,
            "a variable of another program is read nothing of in this one"
        );
        variable.id
    }

    fn generic(&self, name: Name) -> Generic {
        Generic {
            part: name.part,
            of: self.program,
        }
    }

    fn read(&self, id: ClassId) -> Option<Quotient<S>> {
        self.solver.decided(self.names[id.index()]).cloned()
    }

    /// `layer` of a decided variable, which has one variable at each place.
    fn layer(&self, layer: &type_model::Layer<S>) -> Layer<S> {
        let places = layer.places.keys().map(|place| {
            let Some(id) = layer.at(place) else {
                panic!("a decided layer has one variable at each place");
            };
            (place.clone(), self.named(id))
        });
        Layer::new(layer.constructor.clone(), layer.index.clone(), places)
    }

    /// `quotient` as a type: each generic of it that is one type with what
    /// it is within is that.
    fn normal(&self, quotient: Quotient<S>) -> Type<S> {
        let quotient = merged(quotient, &mut |id| self.read(id));
        if let Some(broken) = quotient.broken() {
            let variables = |by: &type_model::Vars| by.iter().map(|id| self.named(id)).collect();
            let reasons = broken.reasons().map(|reason| match reason {
                type_model::Reason::GenericEscapesLevel { name, by } => Reason::GenericEscapes {
                    generic: self.generic(*name),
                    by: variables(by),
                },
                type_model::Reason::NoDefault { by } => Reason::NoDefault { by: variables(by) },
                type_model::Reason::RuleDoesNotHold { by } => {
                    Reason::RuleDoesNotHold { by: variables(by) }
                }
                type_model::Reason::Propagated { by } => Reason::Propagated { by: variables(by) },
                type_model::Reason::NoCandidate { by } => Reason::NoCandidate { by: variables(by) },
                type_model::Reason::Exceeds { by } => Reason::Exceeds { by: variables(by) },
                type_model::Reason::Differs { by } => Reason::Differs { by: variables(by) },
                type_model::Reason::Cyclic { by } => Reason::Cyclic { by: variables(by) },
            });
            let met = broken.met().into_iter().map(|met| {
                let cases = met.cases().into_iter();
                cases.map(|case| self.normal(case)).collect()
            });
            return Type::Error(Error {
                reasons: reasons.collect(),
                met: met.collect(),
                by: variables(broken.by()),
            });
        }
        if quotient.is_never() {
            return Type::Never;
        }
        // What holds where a variable is a case is of the case, and not of
        // the type.
        let quotient = quotient.without_consequents();
        if let Some(layer) = quotient.as_layer() {
            return Type::Layer(self.layer(layer));
        }
        if let Some(forall) = quotient.as_forall() {
            // The generics in its type are what a part of it is.
            let generics = self.read(forall.generics);
            let (bound, free) = generics
                .and_then(|generics| generics.as_generics())
                .unwrap_or_default();
            return Type::Function {
                layer: self.layer(&forall.layer),
                bound: bound
                    .into_iter()
                    .map(|(name, _)| self.generic(name))
                    .collect(),
                free: free.into_iter().map(|name| self.generic(name)).collect(),
            };
        }
        if let Some(instance) = quotient.as_instance() {
            // What each generic is in it is what a part of it is.
            let mappings = instance.mapping.iter().filter_map(|id| self.read(id));
            let pairs = mappings.flat_map(|mapping| mapping.as_mapping().unwrap_or_default());
            let mapping = pairs.map(|(part, is)| {
                let generic = Generic {
                    part,
                    of: self.program,
                };
                (generic, self.named(is))
            });
            return Type::Instance {
                layer: self.layer(&instance.layer),
                mapping: mapping.collect(),
            };
        }
        // A generic: what its part is, the generic with no part, says the
        // cases it is one of.
        let name = match (quotient.as_generic(), quotient.names().next()) {
            (Some((name, _)), _) | (None, Some(name)) => name,
            (None, None) => panic!("a decided variable is a type in normal form"),
        };
        let either = self
            .read(name.part)
            .and_then(|part| part.as_generic().map(|(_, either)| either));
        let cases = either.map_or(Vec::new(), |either| self.alternatives(&either));
        Type::Generic {
            generic: self.generic(name),
            cases,
        }
    }

    /// The cases `either` is one of, as they are read: none where it is `!`.
    fn alternatives(&self, either: &Quotient<S>) -> Vec<Alternative<S>> {
        if either.is_never() {
            return Vec::new();
        }
        let cases = either.marked().into_iter();
        let cases = cases.map(|(case, is_default)| {
            let then = case.consequents().into_iter();
            Alternative {
                then: then
                    .map(|(from, to)| (self.named(from), self.named(to)))
                    .collect(),
                is: self.normal(case),
                is_default,
            }
        });
        cases.collect()
    }
}

impl<S> Clone for Layer<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            constructor: self.constructor.clone(),
            index: self.index.clone(),
            places: self.places.clone(),
        }
    }
}

impl<S> fmt::Debug for Layer<S>
where
    S: TypeSystem,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Layer")
            .field("constructor", &self.constructor)
            .field("index", &self.index)
            .field("places", &self.places)
            .finish()
    }
}

impl<S> fmt::Debug for Type<S>
where
    S: TypeSystem,
    Layer<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Never => f.write_str("!"),
            Self::Layer(layer) => layer.fmt(f),
            Self::Function { layer, bound, free } => f
                .debug_struct("Function")
                .field("layer", layer)
                .field("bound", bound)
                .field("free", free)
                .finish(),
            Self::Instance { layer, mapping } => f
                .debug_struct("Instance")
                .field("layer", layer)
                .field("mapping", mapping)
                .finish(),
            Self::Generic { generic, cases } => f
                .debug_struct("Generic")
                .field("generic", generic)
                .field(
                    "cases",
                    &cases.iter().map(|case| &case.is).collect::<Vec<_>>(),
                )
                .finish(),
            Self::Error(error) => f
                .debug_struct("Error")
                .field("reasons", &error.reasons)
                .field("met", &error.met)
                .field("by", &error.by)
                .finish(),
        }
    }
}

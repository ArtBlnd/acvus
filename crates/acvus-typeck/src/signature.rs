//! The type of what a program exports, with no variable of the program in
//! it.
//!
//! A program is solved alone. What another program has of it is a
//! [`Signature`]: the type of a variable, read whole ([`Types::signature`]),
//! and drawn again in the other ([`Typing::import`]). A signature has no
//! variable and no solver in it: it is a tree of constructors, indices and
//! places, and the generics the functions in it bind, each with its `where`.
//! So nothing of one program is in another, and a program is solved with
//! what the others gave, whether or not they are still there.
//!
//! Both are said with what a lowerer has ([`Types::of`], and what [`Typing`]
//! draws), and with nothing under it.
//!
//! # Laws
//!
//! 1. Reading a signature changes nothing of the program it is read of.
//! 2. The signature of what is imported is the signature that was imported.
//! 3. What an imported function is used as is what the function it was
//!    read of is used as.

use std::collections::BTreeMap;
use std::fmt;

use crate::system::{Constructor, TypeSystem};
use crate::typing::{
    Alternative, Case, Declared, Generic, Layer, Lower, Type, Types, Typing, Variable,
};

type ConstructorOf<S> = <S as TypeSystem>::Constructor;
type IndexOf<S> = <ConstructorOf<S> as Constructor>::Index;
type PlaceOf<S> = <ConstructorOf<S> as Constructor>::Place;

/// A type with no variable in it: what a program exports.
///
/// A generic is a number: where it is in [`generics`](Self::generics), which
/// has its `where`. It is numbered as it is first met, reading the type
/// place by place in the order of the places, and the `where` of each
/// generic as it is met. So two signatures of one type are equal.
pub struct Signature<S>
where
    S: TypeSystem,
{
    /// What each generic is one of, by its number: none where it may be any
    /// type.
    pub generics: Vec<Vec<Clause<S>>>,
    /// The type.
    pub is: Term<S>,
}

/// A type of a [`Signature`], whole: each place of it is a type so too.
pub enum Term<S>
where
    S: TypeSystem,
{
    /// `!`.
    Never,
    /// One layer.
    Layer(Structure<S>),
    /// A function as it is defined: its layer, and the generics it binds,
    /// by their numbers, in order.
    Function {
        binds: Vec<usize>,
        layer: Structure<S>,
    },
    /// The generic of this number, which a function this is in binds.
    Generic(usize),
}

/// One layer of a [`Term`]: a constructor, an index of it, and the type at
/// each of its places.
pub struct Structure<S>
where
    S: TypeSystem,
{
    pub constructor: ConstructorOf<S>,
    pub index: IndexOf<S>,
    pub places: BTreeMap<PlaceOf<S>, Term<S>>,
}

/// One case of the `where` of a generic.
pub struct Clause<S>
where
    S: TypeSystem,
{
    /// What the generic is in this case.
    pub is: Term<S>,
    /// Whether it is the case that is where nothing says which.
    pub is_default: bool,
    /// What holds where it is the case: each pair is a type, and the type
    /// that it flows to.
    pub then: Vec<(Term<S>, Term<S>)>,
}

/// Why a variable has no signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Unexported {
    /// The variable, or a variable in its type, is the error.
    Error(Variable),
    /// A generic in its type is bound by no function in the type: it is of
    /// a lambda the variable is in.
    Free(Generic),
}

impl<S> Types<S>
where
    S: TypeSystem,
{
    /// The type of `variable`, whole, with no variable in it.
    ///
    /// # Panics
    /// `variable` is of another program.
    pub fn signature(&self, variable: Variable) -> Result<Signature<S>, Unexported> {
        let mut export = Export {
            types: self,
            numbered: Vec::new(),
            generics: Vec::new(),
            bound: Vec::new(),
        };
        let is = export.variable(variable)?;
        Ok(Signature {
            generics: export.generics,
            is,
        })
    }
}

/// A signature being read of a program.
struct Export<'t, S>
where
    S: TypeSystem,
{
    types: &'t Types<S>,
    /// The generics met, each where its number is.
    numbered: Vec<Generic>,
    /// The `where` of each generic met.
    generics: Vec<Vec<Clause<S>>>,
    /// The generics that the functions read so far bind.
    bound: Vec<Generic>,
}

impl<S> Export<'_, S>
where
    S: TypeSystem,
{
    fn variable(&mut self, variable: Variable) -> Result<Term<S>, Unexported> {
        let of = self.types.of(variable);
        self.term(of, variable)
    }

    /// `of`, whole; `at` is the variable it is the type of, or a variable it
    /// is in the type of.
    fn term(&mut self, of: Type<S>, at: Variable) -> Result<Term<S>, Unexported> {
        match of {
            Type::Never => Ok(Term::Never),
            Type::Layer(layer) | Type::Instance { layer, .. } => {
                Ok(Term::Layer(self.structure(layer)?))
            }
            Type::Function { layer, bound, free } => {
                // A generic free in it is bound by a function it is in.
                if let Some(free) = free.iter().find(|free| !self.bound.contains(free)) {
                    return Err(Unexported::Free(*free));
                }
                self.bound.extend(bound.iter().copied());
                let layer = self.structure(layer)?;
                let numbers = bound.iter().map(|generic| {
                    let number = self.numbered.iter().position(|met| met == generic);
                    number.expect("a generic a function binds is in its type")
                });
                let mut binds: Vec<usize> = numbers.collect();
                binds.sort_unstable();
                Ok(Term::Function { binds, layer })
            }
            Type::Generic { generic, cases } => {
                if let Some(number) = self.numbered.iter().position(|met| *met == generic) {
                    return Ok(Term::Generic(number));
                }
                if !self.bound.contains(&generic) {
                    return Err(Unexported::Free(generic));
                }
                let number = self.numbered.len();
                self.numbered.push(generic);
                self.generics.push(Vec::new());
                let mut clauses = Vec::with_capacity(cases.len());
                for case in cases {
                    clauses.push(self.clause(case, at)?);
                }
                self.generics[number] = clauses;
                Ok(Term::Generic(number))
            }
            Type::Error(_) => Err(Unexported::Error(at)),
        }
    }

    fn structure(&mut self, layer: Layer<S>) -> Result<Structure<S>, Unexported> {
        let mut places = BTreeMap::new();
        for (place, variable) in layer.places {
            places.insert(place, self.variable(variable)?);
        }
        Ok(Structure {
            constructor: layer.constructor,
            index: layer.index,
            places,
        })
    }

    fn clause(&mut self, case: Alternative<S>, at: Variable) -> Result<Clause<S>, Unexported> {
        let is = self.term(case.is, at)?;
        let mut then = Vec::with_capacity(case.then.len());
        for (from, to) in case.then {
            then.push((self.variable(from)?, self.variable(to)?));
        }
        Ok(Clause {
            is,
            is_default: case.is_default,
            then,
        })
    }
}

impl<S> Typing<S>
where
    S: TypeSystem,
{
    /// A variable of the lambda being drawn that is `signature`: the type
    /// another program exports, drawn here with variables of this one.
    ///
    /// # Panics
    /// `signature` is of a generic that no function in it binds, or a case
    /// of a `where` in it is no layer: it was not read of a program.
    pub fn import(&mut self, signature: &Signature<S>) -> Variable {
        let mut import = Import {
            signature,
            declared: vec![None; signature.generics.len()],
        };
        import.term(self, &signature.is)
    }
}

/// A signature being drawn in a program.
struct Import<'s, S>
where
    S: TypeSystem,
{
    signature: &'s Signature<S>,
    /// The generic declared for each number, once the function that binds
    /// it is drawn.
    declared: Vec<Option<Declared>>,
}

impl<S> Import<'_, S>
where
    S: TypeSystem,
{
    fn term(&mut self, typing: &mut Typing<S>, term: &Term<S>) -> Variable {
        match term {
            Term::Never => {
                let variable = typing.variable();
                typing.bound(Lower::Never, variable);
                variable
            }
            Term::Layer(structure) => {
                let layer = self.layer(typing, structure);
                let variable = typing.variable();
                typing.bound(layer, variable);
                variable
            }
            Term::Function { binds, layer } => {
                typing.enter();
                // Each is declared before the `where` of any: a case may say
                // something of another of them.
                for &number in binds {
                    self.declared[number] = Some(typing.generic());
                }
                for &number in binds {
                    let clauses = &self.signature.generics[number];
                    let cases: Vec<Case<S>> = clauses
                        .iter()
                        .map(|clause| self.case(typing, clause))
                        .collect();
                    if !cases.is_empty() {
                        typing.within(self.generic(number), cases);
                    }
                }
                let layer = self.layer(typing, layer);
                typing.function(layer)
            }
            Term::Generic(number) => {
                let variable = typing.variable();
                typing.bound(self.generic(*number), variable);
                variable
            }
        }
    }

    fn generic(&self, number: usize) -> Declared {
        let declared = self.declared.get(number).copied().flatten();
        declared.expect("a generic of a signature is bound by a function it is in")
    }

    fn layer(&mut self, typing: &mut Typing<S>, structure: &Structure<S>) -> Layer<S> {
        let places: Vec<(PlaceOf<S>, Variable)> = structure
            .places
            .iter()
            .map(|(place, term)| (place.clone(), self.term(typing, term)))
            .collect();
        Layer::new(
            structure.constructor.clone(),
            structure.index.clone(),
            places,
        )
    }

    fn case(&mut self, typing: &mut Typing<S>, clause: &Clause<S>) -> Case<S> {
        let Term::Layer(structure) = &clause.is else {
            panic!("a case of a `where` is a layer");
        };
        let mut case = Case::of(self.layer(typing, structure));
        if clause.is_default {
            case = case.by_default();
        }
        for (from, to) in &clause.then {
            let is = self.term(typing, from);
            case = match to {
                Term::Generic(number) => case.then(self.generic(*number), is),
                to => {
                    let of = self.term(typing, to);
                    case.then_of(of, is)
                }
            };
        }
        case
    }
}

impl<S> Clone for Signature<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            generics: self.generics.clone(),
            is: self.is.clone(),
        }
    }
}

impl<S> Clone for Term<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Never => Self::Never,
            Self::Layer(structure) => Self::Layer(structure.clone()),
            Self::Function { binds, layer } => Self::Function {
                binds: binds.clone(),
                layer: layer.clone(),
            },
            Self::Generic(number) => Self::Generic(*number),
        }
    }
}

impl<S> Clone for Structure<S>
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

impl<S> Clone for Clause<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            is: self.is.clone(),
            is_default: self.is_default,
            then: self.then.clone(),
        }
    }
}

impl<S> PartialEq for Signature<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.generics == other.generics && self.is == other.is
    }
}

impl<S> PartialEq for Term<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Never, Self::Never) => true,
            (Self::Layer(a), Self::Layer(b)) => a == b,
            (
                Self::Function { binds, layer },
                Self::Function {
                    binds: other_binds,
                    layer: other_layer,
                },
            ) => binds == other_binds && layer == other_layer,
            (Self::Generic(a), Self::Generic(b)) => a == b,
            _ => false,
        }
    }
}

impl<S> PartialEq for Structure<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.constructor == other.constructor
            && self.index == other.index
            && self.places == other.places
    }
}

impl<S> PartialEq for Clause<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.is == other.is && self.is_default == other.is_default && self.then == other.then
    }
}

impl<S> fmt::Debug for Signature<S>
where
    S: TypeSystem,
    Term<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Signature")
            .field("generics", &self.generics)
            .field("is", &self.is)
            .finish()
    }
}

impl<S> fmt::Debug for Term<S>
where
    S: TypeSystem,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Never => f.write_str("!"),
            Self::Layer(structure) => structure.fmt(f),
            Self::Function { binds, layer } => f
                .debug_struct("Function")
                .field("binds", binds)
                .field("layer", layer)
                .finish(),
            Self::Generic(number) => write!(f, "T{number}"),
        }
    }
}

impl<S> fmt::Debug for Structure<S>
where
    S: TypeSystem,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Structure")
            .field("constructor", &self.constructor)
            .field("index", &self.index)
            .field("places", &self.places)
            .finish()
    }
}

impl<S> fmt::Debug for Clause<S>
where
    S: TypeSystem,
    Term<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Clause")
            .field("is", &self.is)
            .field("is_default", &self.is_default)
            .field("then", &self.then)
            .finish()
    }
}

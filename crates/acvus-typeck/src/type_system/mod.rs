//! The type system of the language: its constructors, each defined alone,
//! and their sum.
//!
//! A constructor says the lattice of its indices and how its places relate
//! parts ([`Constructor`](system::Constructor)), and nothing of any other.
//! Each kind of them is a module here. [`Kind`] is the sum: one of them,
//! with [`Index`] an index of it and [`Place`] a place of it, each said by
//! the constructor it is of.
//!
//! | module | types |
//! |---|---|
//! | [`scalar`](mod@scalar) | `bool`, `char`, the integers, `usize`, the floats, `str`, `String` |
//! | [`reference`](mod@reference) | `&T`, `&mut T` |
//! | [`lifetime`](mod@lifetime) | how long a reference lends |
//! | [`tuple`](mod@tuple) | `(A, B)`, `()` |
//! | [`sequence`] | `[T; n]`, `[T]` |
//! | [`record`](mod@record) | `{a: T, b: U}` |
//! | [`enumeration`](mod@enumeration) | `A(T) \| B(U)`, an enum with no name |
//! | [`closed`] | `Option<T>`, `Result<T, E>` |
//! | [`function`](mod@function) | `fn(A, B) -> R` |
//! | [`nominal`](mod@nominal) | a struct, an enum, a type from outside, at its types |
//!
//! What is not here is no part of a type system: what a literal may be is a
//! type that is one of several, said where it is drawn ([`integer`],
//! [`float`]); and a field, a method, an operator are functions, chosen by
//! what they take where one is several.
//!
//! No rule reads a layer: a call, a read of a field, a method are drawn as
//! joins ([`Never`] is the rules there are).

pub mod closed;
pub mod enumeration;
pub mod function;
pub mod lifetime;
pub mod nominal;
pub mod record;
pub mod reference;
pub mod scalar;
pub mod sequence;
#[cfg(test)]
mod tests;
pub mod tuple;

use std::collections::BTreeMap;

use acvus_utils::Astr;

pub use closed::Closed;
pub use enumeration::Enum;
pub use function::Function;
pub use lifetime::Lifetime;
pub use nominal::Nominal;
pub use record::Record;
pub use reference::Reference;
pub use scalar::Scalar;
pub use sequence::Sequence;
pub use tuple::Tuple;

use crate::graph::ClassId;
use crate::system::{self, Rules, Shape, Stepped, TypeSystem};
use crate::typing::{Case, Variable};

/// The type system of the language.
pub struct Acvus;

impl TypeSystem for Acvus {
    type Constructor = Kind;
    type Rule = Never;
}

/// A layer of a type of the language.
pub type Layer = crate::typing::Layer<Acvus>;

/// A constructor of the language: one of a kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Scalar(Scalar),
    Reference(Reference),
    Lifetime(Lifetime),
    Tuple(Tuple),
    Sequence(Sequence),
    Record(Record),
    Enum(Enum),
    Closed(Closed),
    Function(Function),
    Nominal(Nominal),
}

/// An index of a constructor: of the kind the constructor is of.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Index {
    /// Of a constructor of one index: a scalar, a tuple, a sequence, an
    /// enum whose variants are fixed, a function, a nominal type.
    Unit,
    Reference(reference::Exclusive),
    Lifetime(lifetime::Origins),
    Record(record::Fields),
    Enum(enumeration::Variants),
}

/// A place of a constructor: of the kind the constructor is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Place {
    Reference(reference::Part),
    Tuple(tuple::Element),
    Sequence(sequence::Item),
    Record(record::Field),
    Enum(enumeration::Variant),
    Closed(closed::Holding),
    Function(function::Signature),
    Nominal(nominal::Argument),
}

impl system::Constructor for Kind {
    type Index = Index;
    type Place = Place;

    fn join(&self, a: &Index, b: &Index) -> Index {
        match (self, a, b) {
            (Self::Reference(of), Index::Reference(a), Index::Reference(b)) => {
                Index::Reference(of.join(a, b))
            }
            (Self::Lifetime(of), Index::Lifetime(a), Index::Lifetime(b)) => {
                Index::Lifetime(of.join(a, b))
            }
            (Self::Record(of), Index::Record(a), Index::Record(b)) => Index::Record(of.join(a, b)),
            (Self::Enum(of), Index::Enum(a), Index::Enum(b)) => Index::Enum(of.join(a, b)),
            (_, Index::Unit, Index::Unit) if self.is_of_one_index() => Index::Unit,
            _ => panic!("{self:?} is given {a:?} and {b:?}, indices of another constructor"),
        }
    }

    fn meet(&self, a: &Index, b: &Index) -> Index {
        match (self, a, b) {
            (Self::Reference(of), Index::Reference(a), Index::Reference(b)) => {
                Index::Reference(of.meet(a, b))
            }
            (Self::Lifetime(of), Index::Lifetime(a), Index::Lifetime(b)) => {
                Index::Lifetime(of.meet(a, b))
            }
            (Self::Record(of), Index::Record(a), Index::Record(b)) => Index::Record(of.meet(a, b)),
            (Self::Enum(of), Index::Enum(a), Index::Enum(b)) => Index::Enum(of.meet(a, b)),
            (_, Index::Unit, Index::Unit) if self.is_of_one_index() => Index::Unit,
            _ => panic!("{self:?} is given {a:?} and {b:?}, indices of another constructor"),
        }
    }

    fn is_invariant(&self, lower: &Index, upper: &Index, place: &Place) -> bool {
        match (self, lower, upper, place) {
            (Self::Scalar(of), Index::Unit, Index::Unit, _) => {
                panic!("{of:?} is given {place:?}, and has no place")
            }
            (Self::Lifetime(_), Index::Lifetime(_), Index::Lifetime(_), _) => {
                panic!("a lifetime is given {place:?}, and has no place")
            }
            (
                Self::Reference(of),
                Index::Reference(lower),
                Index::Reference(upper),
                Place::Reference(place),
            ) => of.is_invariant(lower, upper, place),
            (Self::Tuple(of), Index::Unit, Index::Unit, Place::Tuple(place)) => {
                of.is_invariant(&(), &(), place)
            }
            (Self::Sequence(of), Index::Unit, Index::Unit, Place::Sequence(place)) => {
                of.is_invariant(&(), &(), place)
            }
            (
                Self::Record(of),
                Index::Record(lower),
                Index::Record(upper),
                Place::Record(place),
            ) => of.is_invariant(lower, upper, place),
            (Self::Enum(of), Index::Enum(lower), Index::Enum(upper), Place::Enum(place)) => {
                of.is_invariant(lower, upper, place)
            }
            (Self::Closed(of), Index::Unit, Index::Unit, Place::Closed(place)) => {
                of.is_invariant(&(), &(), place)
            }
            (Self::Function(of), Index::Unit, Index::Unit, Place::Function(place)) => {
                of.is_invariant(&(), &(), place)
            }
            (Self::Nominal(of), Index::Unit, Index::Unit, Place::Nominal(place)) => {
                of.is_invariant(&(), &(), place)
            }
            _ => panic!(
                "{self:?} is given {lower:?}, {upper:?} and {place:?}, of another constructor"
            ),
        }
    }

    fn stacked(&self, index: &Index) -> Option<Place> {
        match (self, index) {
            (Self::Reference(of), Index::Reference(index)) => {
                of.stacked(index).map(Place::Reference)
            }
            _ => None,
        }
    }
}

impl Kind {
    /// Whether the constructor has one index, [`Index::Unit`].
    fn is_of_one_index(&self) -> bool {
        !matches!(
            self,
            Self::Reference(_) | Self::Lifetime(_) | Self::Record(_) | Self::Enum(_)
        )
    }
}

/// The rules of the language: none. What a rule would read is drawn as a
/// join.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Never {}

impl system::Rule for Never {
    type Constructor = Kind;
    type Operand = Never;

    fn step<R>(&self, _: Shape<'_, Kind>, _: &BTreeMap<Never, ClassId>, _: &mut R) -> Stepped<Kind>
    where
        R: Rules<Self>,
    {
        match *self {}
    }
}

impl PartialOrd for Never {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Never {
    fn cmp(&self, _: &Self) -> std::cmp::Ordering {
        match *self {}
    }
}

// -- The layers, as they are written ---------------------------------------------

/// `bool`, `u8`, `str`: a scalar.
pub fn scalar(of: Scalar) -> Layer {
    Layer::new(Kind::Scalar(of), Index::Unit, [])
}

/// `&referent`, or `&mut referent` where it `is_exclusive`, lent for
/// `lifetime`.
pub fn reference(is_exclusive: bool, referent: Variable, lifetime: Variable) -> Layer {
    let index = Index::Reference(reference::Exclusive(is_exclusive));
    let places = [
        (Place::Reference(reference::Part::Referent), referent),
        (Place::Reference(reference::Part::Lifetime), lifetime),
    ];
    Layer::new(Kind::Reference(Reference), index, places)
}

/// The lifetime of the loans `origins`: of one, what one lend makes; of
/// none, what lends nothing of the program.
pub fn lifetime<I>(origins: I) -> Layer
where
    I: IntoIterator<Item = lifetime::Origin>,
{
    let index = Index::Lifetime(lifetime::Origins(origins.into_iter().collect()));
    Layer::new(Kind::Lifetime(Lifetime), index, [])
}

/// `(a, b)`: a tuple of `elements`, and `()` of none.
pub fn tuple<I>(elements: I) -> Layer
where
    I: IntoIterator<Item = Variable>,
{
    let elements = elements.into_iter().enumerate();
    let places: Vec<(Place, Variable)> = elements
        .map(|(at, element)| (Place::Tuple(tuple::Element(at)), element))
        .collect();
    Layer::new(Kind::Tuple(Tuple(places.len())), Index::Unit, places)
}

/// `[item; length]`.
pub fn array(length: u128, item: Variable) -> Layer {
    let places = [(Place::Sequence(sequence::Item), item)];
    Layer::new(Kind::Sequence(Sequence::Array(length)), Index::Unit, places)
}

/// `[item]`.
pub fn slice(item: Variable) -> Layer {
    let places = [(Place::Sequence(sequence::Item), item)];
    Layer::new(Kind::Sequence(Sequence::Slice), Index::Unit, places)
}

/// `{name: field, ..}`: a record of `fields`.
pub fn record<I>(fields: I) -> Layer
where
    I: IntoIterator<Item = (Astr, Variable)>,
{
    let places: Vec<(Place, Variable)> = fields
        .into_iter()
        .map(|(name, field)| (Place::Record(record::Field(name)), field))
        .collect();
    let names = places.iter().map(|(place, _)| match place {
        Place::Record(record::Field(name)) => *name,
        _ => unreachable!("a place of a record is a field"),
    });
    let index = Index::Record(record::Fields(names.collect()));
    Layer::new(Kind::Record(Record), index, places)
}

/// `A(a) | B(b) ..`: an enum of `variants`, each with what it holds; a
/// variant that holds nothing holds `()`.
pub fn enumeration<I>(variants: I) -> Layer
where
    I: IntoIterator<Item = (Astr, Variable)>,
{
    let places: Vec<(Place, Variable)> = variants
        .into_iter()
        .map(|(name, holds)| (Place::Enum(enumeration::Variant(name)), holds))
        .collect();
    let names = places.iter().map(|(place, _)| match place {
        Place::Enum(enumeration::Variant(name)) => *name,
        _ => unreachable!("a place of an enum is a variant"),
    });
    let index = Index::Enum(enumeration::Variants(names.collect()));
    Layer::new(Kind::Enum(Enum), index, places)
}

/// `Option<some>`.
pub fn option(some: Variable) -> Layer {
    let places = [(Place::Closed(closed::Holding::Some), some)];
    Layer::new(Kind::Closed(Closed::Option), Index::Unit, places)
}

/// `Result<ok, err>`.
pub fn result(ok: Variable, err: Variable) -> Layer {
    let places = [
        (Place::Closed(closed::Holding::Ok), ok),
        (Place::Closed(closed::Holding::Err), err),
    ];
    Layer::new(Kind::Closed(Closed::Result), Index::Unit, places)
}

/// `fn(parameters..) -> result`.
pub fn function<I>(parameters: I, result: Variable) -> Layer
where
    I: IntoIterator<Item = Variable>,
{
    let parameters = parameters.into_iter().enumerate();
    let mut places: Vec<(Place, Variable)> = parameters
        .map(|(at, parameter)| {
            let place = Place::Function(function::Signature::Parameter(at));
            (place, parameter)
        })
        .collect();
    let count = places.len();
    places.push((Place::Function(function::Signature::Result), result));
    Layer::new(Kind::Function(Function(count)), Index::Unit, places)
}

/// `Name<arguments..>`: the nominal type `of` at `arguments`.
pub fn nominal<I>(of: Nominal, arguments: I) -> Layer
where
    I: IntoIterator<Item = Variable>,
{
    let arguments = arguments.into_iter().enumerate();
    let places = arguments.map(|(at, argument)| (Place::Nominal(nominal::Argument(at)), argument));
    Layer::new(Kind::Nominal(of), Index::Unit, places)
}

/// What an integer literal with no suffix may be: each integer, `i32`
/// where nothing says which.
pub fn integer() -> Vec<Case<Acvus>> {
    literal(&Scalar::INTEGERS, Scalar::INTEGER)
}

/// What a float literal may be: `f32` or `f64`, `f64` where nothing says
/// which.
pub fn float() -> Vec<Case<Acvus>> {
    literal(&Scalar::FLOATS, Scalar::FLOAT)
}

fn literal(of: &[Scalar], default: Scalar) -> Vec<Case<Acvus>> {
    let case = |of: &Scalar| match *of == default {
        true => Case::of(scalar(*of)).by_default(),
        false => Case::of(scalar(*of)),
    };
    of.iter().map(case).collect()
}

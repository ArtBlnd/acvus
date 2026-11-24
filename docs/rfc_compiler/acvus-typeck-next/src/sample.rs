//! A vocabulary for this crate's own tests and doctests. It is not part of
//! the primitives.

use std::collections::BTreeSet;

use crate::order::{Domain, Head, Vocabulary};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Sample {}

/// The domain a literal without a suffix records.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Literal {
    Integer,
    Float,
    Empty,
}

impl Domain<Sample> for Literal {
    fn meet(self, other: Self) -> Self {
        if self == other { self } else { Literal::Empty }
    }

    fn is_empty(&self) -> bool {
        *self == Literal::Empty
    }

    fn contains(&self, head: &Head<Sample>) -> bool {
        match (self, head) {
            (Literal::Integer, Head::Point("u8" | "u16" | "u32" | "i32")) => true,
            (Literal::Float, Head::Point("f32" | "f64")) => true,
            (Literal::Integer | Literal::Float | Literal::Empty, _) => false,
        }
    }

    fn fallback(&self) -> Head<Sample> {
        match self {
            Literal::Integer => Head::Point("i32"),
            Literal::Float => Head::Point("f64"),
            Literal::Empty => Head::Never,
        }
    }
}

impl Vocabulary for Sample {
    type Point = &'static str;
    type Field = &'static str;
    type Closure = u32;
    type Enum = &'static str;
    type Variant = &'static str;
    type Key = &'static str;
    type Domain = Literal;
    type Origin = &'static str;

    fn keys(head: &Head<Self>) -> BTreeSet<&'static str> {
        match head {
            Head::Reference(_) => BTreeSet::from(["target"]),
            Head::Object(fields) => fields.iter().copied().collect(),
            // A variant is a key; its payload is the part there.
            Head::Enum(_, variants) | Head::Error(variants) => variants.iter().copied().collect(),
            Head::Point("Vec") => BTreeSet::from(["T"]),
            Head::Point("Option") => BTreeSet::from(["Some"]),
            Head::Never | Head::FunctionValue(_) | Head::Point(_) => BTreeSet::new(),
        }
    }
}

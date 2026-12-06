//! The scalars: types of no part.

use crate::system::{Constructor, Variance};

/// A scalar. Each is a constructor of its own: two of them are one type
/// only where they are the same.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Scalar {
    Bool,
    Char,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    /// What `&str` is a reference to.
    Str,
}

impl Scalar {
    /// What an integer literal with no suffix may be.
    pub const INTEGERS: [Scalar; 8] = [
        Scalar::I8,
        Scalar::I16,
        Scalar::I32,
        Scalar::I64,
        Scalar::U8,
        Scalar::U16,
        Scalar::U32,
        Scalar::U64,
    ];

    /// What an integer literal is where nothing says which.
    pub const INTEGER: Scalar = Scalar::I32;

    /// What a float literal may be.
    pub const FLOATS: [Scalar; 2] = [Scalar::F32, Scalar::F64];

    /// What a float literal is where nothing says which.
    pub const FLOAT: Scalar = Scalar::F64;
}

/// A scalar has no place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Nowhere {}

impl Constructor for Scalar {
    type Index = ();
    type Place = Nowhere;

    fn join(&self, (): &(), (): &()) {}

    fn meet(&self, (): &(), (): &()) {}

    fn variance(&self, (): &(), place: &Nowhere) -> Variance {
        match *place {}
    }
}

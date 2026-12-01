//! What is known of a class before it has a quotient: which constructors it
//! may take.

use super::Scalar;

/// A subset of the nine Acvus integer scalar types stored as a `u16` bitmask.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IntRange(u16);

impl IntRange {
    const I8_BIT: u16 = 1 << 0;
    const I16_BIT: u16 = 1 << 1;
    const I32_BIT: u16 = 1 << 2;
    const I64_BIT: u16 = 1 << 3;
    const U8_BIT: u16 = 1 << 4;
    const U16_BIT: u16 = 1 << 5;
    const U32_BIT: u16 = 1 << 6;
    const U64_BIT: u16 = 1 << 7;
    const USIZE_BIT: u16 = 1 << 8;

    /// Every integer scalar type.
    pub const ALL: Self = Self(
        Self::I8_BIT
            | Self::I16_BIT
            | Self::I32_BIT
            | Self::I64_BIT
            | Self::U8_BIT
            | Self::U16_BIT
            | Self::U32_BIT
            | Self::U64_BIT
            | Self::USIZE_BIT,
    );

    /// No integer scalar type.
    pub const EMPTY: Self = Self(0);

    /// The integer scalar types that can represent `value`.
    pub fn for_signed(value: i128) -> Self {
        let mut bits = 0u16;
        if i8::try_from(value).is_ok() {
            bits |= Self::I8_BIT;
        }
        if i16::try_from(value).is_ok() {
            bits |= Self::I16_BIT;
        }
        if i32::try_from(value).is_ok() {
            bits |= Self::I32_BIT;
        }
        if i64::try_from(value).is_ok() {
            bits |= Self::I64_BIT;
        }
        if u8::try_from(value).is_ok() {
            bits |= Self::U8_BIT;
        }
        if u16::try_from(value).is_ok() {
            bits |= Self::U16_BIT;
        }
        if u32::try_from(value).is_ok() {
            bits |= Self::U32_BIT | Self::USIZE_BIT;
        }
        if u64::try_from(value).is_ok() {
            bits |= Self::U64_BIT;
        }
        Self(bits)
    }

    /// The integer scalar types that can represent `value`.
    pub fn for_unsigned(value: u128) -> Self {
        match i128::try_from(value) {
            Ok(signed) => Self::for_signed(signed),
            Err(_) => Self::EMPTY,
        }
    }

    fn bit_of(scalar: Scalar) -> Option<u16> {
        match scalar {
            Scalar::I8 => Some(Self::I8_BIT),
            Scalar::I16 => Some(Self::I16_BIT),
            Scalar::I32 => Some(Self::I32_BIT),
            Scalar::I64 => Some(Self::I64_BIT),
            Scalar::U8 => Some(Self::U8_BIT),
            Scalar::U16 => Some(Self::U16_BIT),
            Scalar::U32 => Some(Self::U32_BIT),
            Scalar::U64 => Some(Self::U64_BIT),
            Scalar::Usize => Some(Self::USIZE_BIT),
            _ => None,
        }
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn intersect(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }

    pub fn contains(self, scalar: Scalar) -> bool {
        Self::bit_of(scalar).is_some_and(|bit| (self.0 & bit) != 0)
    }

    pub fn default_scalar(self) -> Option<Scalar> {
        self.contains(Scalar::I32).then_some(Scalar::I32)
    }
}

/// A constraint restricting which constructor a type class may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeDomain {
    /// A metavariable: something of which nothing is known yet, and which is
    /// to be found out here.
    Any,
    /// A hole: a type that may be left open for good, as a generic of a
    /// signature is. While nothing else is of its class, nothing decides it,
    /// and each instance decides its own copy. Once it is one class with
    /// what has a type, or with a literal, it is that type as anything else
    /// is.
    Hole,
    /// Unsuffixed integer literal restricted to representable integer scalars.
    Integer(IntRange),
    /// Unsuffixed floating-point literal (`f32` or `f64`).
    Float,
    /// What never comes to be a value: where a `return` or the like is
    /// written. It is the empty type, and adds nothing to a class: a class it
    /// is of is what anything else in the class makes it, as though this
    /// were not there. A class nothing else is in is never.
    Never,
}

impl TypeDomain {
    /// Whether this is a literal. Which type it is, is still to come; but
    /// its structure is not: it is a scalar, so it is no reference and has
    /// no parts.
    pub fn is_literal(self) -> bool {
        match self {
            TypeDomain::Integer(_) | TypeDomain::Float => true,
            TypeDomain::Any | TypeDomain::Hole | TypeDomain::Never => false,
        }
    }

    /// Whether no structure is to come of this by itself: a literal is a
    /// scalar whichever, and never is nothing. What waits for references and
    /// parts does not wait for it.
    pub fn is_structureless(self) -> bool {
        match self {
            TypeDomain::Integer(_) | TypeDomain::Float | TypeDomain::Never => true,
            TypeDomain::Any | TypeDomain::Hole => false,
        }
    }
}

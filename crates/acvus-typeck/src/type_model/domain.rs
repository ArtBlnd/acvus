//! What is known of a graph vertex before it has a quotient.
//!
//! `Domain` is small and `Copy`: multi-argument apply specs and declared
//! signature sets live in append-only tables on [`super::Context`].

use super::{AdaptPolicy, ApplySpecId, Context, Exact, Scalar, ScopeId, SigId, TypeHead};
use crate::ClassId;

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

/// A constraint restricting which [`TypeHead`] a type class may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TypeDomain {
    /// Unconstrained type hole.
    Any,
    /// Unsuffixed integer literal restricted to representable integer scalars.
    Integer(IntRange),
    /// Unsuffixed floating-point literal (`f32` or `f64`).
    Float,
    /// Generalizable parameter whose pending constraints are lifted into
    /// `where` clauses during generalization.
    Parameter,
    /// Brand position restricted to brands visible in `scope`.
    Brand(ScopeId),
}

/// The intersected type-domain state of one equivalence class, accumulated
/// without heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffectiveDomain {
    pub kind: EffectiveKind,
    pub is_parameter: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectiveKind {
    Any,
    Integer(IntRange),
    Float,
    Brand(ScopeId),
}

impl Default for EffectiveDomain {
    fn default() -> Self {
        Self {
            kind: EffectiveKind::Any,
            is_parameter: false,
        }
    }
}

impl EffectiveDomain {
    /// Incorporates one [`TypeDomain`] into `self`, returning `None` if the
    /// intersection becomes empty.
    pub fn intersect_with(mut self, domain: TypeDomain, context: &Context) -> Option<Self> {
        match domain {
            TypeDomain::Any => Some(self),
            TypeDomain::Parameter => {
                self.is_parameter = true;
                Some(self)
            }
            TypeDomain::Integer(range) => {
                if range.is_empty() {
                    return None;
                }
                self.kind = match self.kind {
                    EffectiveKind::Any => EffectiveKind::Integer(range),
                    EffectiveKind::Integer(prev) => {
                        let both = prev.intersect(range);
                        if both.is_empty() {
                            return None;
                        }
                        EffectiveKind::Integer(both)
                    }
                    EffectiveKind::Float | EffectiveKind::Brand(_) => return None,
                };
                Some(self)
            }
            TypeDomain::Float => {
                self.kind = match self.kind {
                    EffectiveKind::Any | EffectiveKind::Float => EffectiveKind::Float,
                    EffectiveKind::Integer(_) | EffectiveKind::Brand(_) => return None,
                };
                Some(self)
            }
            TypeDomain::Brand(scope) => {
                self.kind = match self.kind {
                    EffectiveKind::Any => EffectiveKind::Brand(scope),
                    EffectiveKind::Brand(prev) => {
                        EffectiveKind::Brand(context.scope_lca(prev, scope))
                    }
                    EffectiveKind::Integer(_) | EffectiveKind::Float => return None,
                };
                Some(self)
            }
        }
    }

    /// Whether `head` satisfies this domain constraint.
    pub fn accepts(self, head: TypeHead, context: &Context) -> bool {
        if head == TypeHead::Bottom {
            return true;
        }
        match self.kind {
            EffectiveKind::Any => true,
            EffectiveKind::Integer(range) => {
                matches!(head, TypeHead::Exact(Exact::Scalar(s)) if range.contains(s))
            }
            EffectiveKind::Float => {
                matches!(head, TypeHead::Exact(Exact::Scalar(s)) if s.is_float())
            }
            EffectiveKind::Brand(scope) => match head {
                TypeHead::Exact(Exact::Brand(brand)) => {
                    context.scope_contains(context.brand_scope(brand), scope)
                }
                _ => false,
            },
        }
    }

    /// The fixpoint default head for this domain, if any.
    pub fn default_head(self) -> Option<TypeHead> {
        if self.is_parameter {
            return None;
        }
        match self.kind {
            EffectiveKind::Integer(range) => range
                .default_scalar()
                .map(|scalar| TypeHead::Exact(Exact::Scalar(scalar))),
            EffectiveKind::Float => Some(TypeHead::Exact(Exact::Scalar(Scalar::F64))),
            EffectiveKind::Any | EffectiveKind::Brand(_) => None,
        }
    }

    /// Whether this domain requires settling a numeric default before
    /// generalizing to downstream `Detach` (`as _`) vertices.
    pub fn awaits_numeric_default(self) -> bool {
        !self.is_parameter && matches!(self.kind, EffectiveKind::Integer(_) | EffectiveKind::Float)
    }
}

/// Application arguments and return target stored in [`super::Context`] under
/// [`ApplySpecId`], keeping [`Domain`] compact and `Copy`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApplySpec {
    pub args: Box<[(ClassId, AdaptPolicy)]>,
    pub ret: ClassId,
}

/// What a valueless graph vertex represents.
///
/// Compact and `Copy`: no syntactic notions (`call`, `receiver`, `method`) and
/// no dummy policy-driver vertices exist.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Domain {
    /// A type equivalence class with an optional domain constraint.
    Type(TypeDomain),
    /// A declared signature or overload set stored in [`super::Context`].
    /// Generalizes immediately to [`super::Signature::Candidates`].
    Declared(SigId),
    /// A boundary adaptation vertex from `src` to `dst` under `policy`.
    /// Driven by `flow(src, node)` (or `flow(dst, node)` when driven by target).
    Adapt {
        src: ClassId,
        dst: ClassId,
        policy: AdaptPolicy,
    },
    /// A one-way detachment vertex (`as _`). Driven by `flow(src, self)`:
    /// waits until `src` settles (including numeric defaults) and then takes
    /// `src`'s settled type as its own quotient without letting upper bounds
    /// flow back into `src`.
    Detach,
    /// A signature/overload application vertex whose arguments and return
    /// target are stored in [`super::Context`] under [`ApplySpecId`]. Driven by
    /// one or more `flow(sig_node, self)` edges.
    Apply(ApplySpecId),
}

impl Domain {
    pub const fn hole() -> Self {
        Self::Type(TypeDomain::Any)
    }

    pub const fn parameter() -> Self {
        Self::Type(TypeDomain::Parameter)
    }

    pub const fn integer(range: IntRange) -> Self {
        Self::Type(TypeDomain::Integer(range))
    }

    pub const fn float() -> Self {
        Self::Type(TypeDomain::Float)
    }

    pub const fn brand(scope: ScopeId) -> Self {
        Self::Type(TypeDomain::Brand(scope))
    }

    pub const fn as_type_domain(self) -> Option<TypeDomain> {
        match self {
            Self::Type(domain) => Some(domain),
            _ => None,
        }
    }
}

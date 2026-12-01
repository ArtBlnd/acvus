//! The types that are above no type but themselves.

use acvus_utils::QualifiedRef;

use super::{BrandId, JoinError};

/// A type with no part.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Scalar {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    /// An integer type of its own, whose width the host gives. It is no
    /// other integer type, whatever that width is.
    Usize,
    F32,
    F64,
    Bool,
    Char,
    Str,
    String,
    /// `()`.
    Unit,
}

impl Scalar {
    pub fn is_integer(self) -> bool {
        match self {
            Scalar::I8
            | Scalar::I16
            | Scalar::I32
            | Scalar::I64
            | Scalar::U8
            | Scalar::U16
            | Scalar::U32
            | Scalar::U64
            | Scalar::Usize => true,
            Scalar::F32
            | Scalar::F64
            | Scalar::Bool
            | Scalar::Char
            | Scalar::Str
            | Scalar::String
            | Scalar::Unit => false,
        }
    }

    pub fn is_float(self) -> bool {
        match self {
            Scalar::F32 | Scalar::F64 => true,
            Scalar::I8
            | Scalar::I16
            | Scalar::I32
            | Scalar::I64
            | Scalar::U8
            | Scalar::U16
            | Scalar::U32
            | Scalar::U64
            | Scalar::Usize
            | Scalar::Bool
            | Scalar::Char
            | Scalar::Str
            | Scalar::String
            | Scalar::Unit => false,
        }
    }
}

/// A constructor that is one type by itself: two types of it differ only in
/// their parts. Such a type is above itself and the bottom type and nothing
/// else.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Exact {
    Scalar(Scalar),
    /// A tuple of this many elements.
    Tuple(usize),
    /// An array of this length.
    Array(usize),
    Slice,
    Option,
    Result,
    /// A function type of this many parameters.
    Fn(usize),
    /// The `struct` declared by this name.
    Struct(QualifiedRef),
    /// The extern type declared by this name.
    Extern(QualifiedRef),
    /// `Error<E>`, the error that names no variant.
    Error,
    /// An existential brand type scoped to the lexical scope that created it.
    Brand(BrandId),
}

impl Exact {
    /// The least constructor above both, which there is exactly when they
    /// are the same.
    ///
    /// # Errors
    /// The constructors differ.
    pub fn join(self, other: Exact) -> Result<Exact, JoinError> {
        if self == other {
            Ok(self)
        } else {
            Err(JoinError::DifferentConstructors)
        }
    }

    /// Whether the structure of a type goes on through this constructor:
    /// whether two types of it that meet may still differ in their parts.
    /// Where it does not, the structure of a type ends.
    pub fn is_structural(self) -> bool {
        match self {
            Exact::Tuple(_)
            | Exact::Array(_)
            | Exact::Slice
            | Exact::Option
            | Exact::Result
            | Exact::Error => true,
            Exact::Scalar(_)
            | Exact::Fn(_)
            | Exact::Struct(_)
            | Exact::Extern(_)
            | Exact::Brand(_) => false,
        }
    }

    /// The expected number of child parts for this constructor, when fixed by
    /// the constructor itself. `Struct` and `Extern` have arities fixed by
    /// their declarations, not by the constructor alone.
    pub fn fixed_arity(self) -> Option<usize> {
        match self {
            Exact::Scalar(_) | Exact::Brand(_) => Some(0),
            Exact::Array(_) | Exact::Slice | Exact::Option | Exact::Error => Some(1),
            Exact::Result => Some(2),
            Exact::Tuple(len) => Some(len),
            Exact::Fn(params) => Some(params + 1),
            Exact::Struct(_) | Exact::Extern(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use acvus_utils::Interner;

    use super::*;

    #[test]
    fn a_constructor_joins_with_itself_and_with_no_other() {
        let interner = Interner::new();
        let [a, b] = ["A", "B"].map(|name| QualifiedRef::root(interner.intern(name)));
        let mut context = crate::type_model::Context::default();
        let root = crate::type_model::ScopeId(0);
        context.declare_scope(root, None);
        let [brand_a, brand_b] = [context.fresh_brand(root), context.fresh_brand(root)];
        let constructors = [
            Exact::Scalar(Scalar::U8),
            Exact::Scalar(Scalar::I32),
            Exact::Tuple(2),
            Exact::Tuple(3),
            Exact::Array(2),
            Exact::Slice,
            Exact::Option,
            Exact::Result,
            Exact::Fn(2),
            Exact::Struct(a),
            Exact::Struct(b),
            Exact::Extern(a),
            Exact::Error,
            Exact::Brand(brand_a),
            Exact::Brand(brand_b),
        ];

        for (i, left) in constructors.into_iter().enumerate() {
            for (j, right) in constructors.into_iter().enumerate() {
                let joined = if i == j {
                    Ok(left)
                } else {
                    Err(JoinError::DifferentConstructors)
                };
                assert_eq!(left.join(right), joined, "{left:?}, {right:?}");
            }
        }
    }
}

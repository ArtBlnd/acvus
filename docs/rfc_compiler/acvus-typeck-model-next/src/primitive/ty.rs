//! Dimension 1 type and scheme algebra (`T1`–`T4`): constructors, heads,
//! variances, child positions, and closed types.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use super::{BrandId, ClosureId, Name, RigidId};
use crate::store::id::Id;

/// Reference mutability index (`T1`: `Exclusive` $\sqsubset$ `Shared`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Mutability {
    /// `&mut` (bottom of the reference index semilattice).
    Exclusive,
    /// `&` (top of the reference index semilattice).
    Shared,
}

impl Mutability {
    pub fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Exclusive, Self::Exclusive) => Self::Exclusive,
            _ => Self::Shared,
        }
    }

    pub fn le(self, other: Self) -> bool {
        self.join(other) == other
    }
}

/// Builtin scalar types.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Scalar {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    Usize,
    F32,
    F64,
    Bool,
    Char,
}

impl Scalar {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::I8 => "i8",
            Self::I16 => "i16",
            Self::I32 => "i32",
            Self::I64 => "i64",
            Self::U8 => "u8",
            Self::U16 => "u16",
            Self::U32 => "u32",
            Self::U64 => "u64",
            Self::Usize => "usize",
            Self::F32 => "f32",
            Self::F64 => "f64",
            Self::Bool => "bool",
            Self::Char => "char",
        }
    }

    /// Returns all integer scalar types capable of holding `value`.
    pub fn integer_domain_for(value: u128, negative: bool) -> BTreeSet<Self> {
        let mut out = BTreeSet::new();
        if negative {
            if value <= (i8::MAX as u128) + 1 {
                out.insert(Self::I8);
            }
            if value <= (i16::MAX as u128) + 1 {
                out.insert(Self::I16);
            }
            if value <= (i32::MAX as u128) + 1 {
                out.insert(Self::I32);
            }
            if value <= (i64::MAX as u128) + 1 {
                out.insert(Self::I64);
            }
        } else {
            if value <= i8::MAX as u128 {
                out.insert(Self::I8);
            }
            if value <= i16::MAX as u128 {
                out.insert(Self::I16);
            }
            if value <= i32::MAX as u128 {
                out.insert(Self::I32);
            }
            if value <= i64::MAX as u128 {
                out.insert(Self::I64);
            }
            if value <= u8::MAX as u128 {
                out.insert(Self::U8);
            }
            if value <= u16::MAX as u128 {
                out.insert(Self::U16);
            }
            if value <= u32::MAX as u128 {
                out.insert(Self::U32);
                out.insert(Self::Usize);
            }
            if value <= u64::MAX as u128 {
                out.insert(Self::U64);
            }
        }
        out
    }
}

impl fmt::Display for Scalar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Constructor symbol identifying the join-semilattice component (`§1.1`, `S3`).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Constructor {
    Ref,
    Tuple(usize),
    Array(usize),
    Slice,
    Option,
    Result,
    VariantError,
    AnonError,
    Fn(usize),
    /// Polymorphic function scheme (not in `Type`, `§1.1`, `P1`).
    Scheme,
    Object,
    Enum(Name),
    Struct(Name, usize),
    Extern {
        name: Name,
        arity: usize,
        branded: bool,
    },
    Brand(BrandId),
    Rigid(RigidId, Name),
    Scalar(Scalar),
    String,
    Str,
    Unit,
}

impl fmt::Display for Constructor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Ref => f.write_str("reference"),
            Self::Tuple(n) => write!(f, "tuple/{n}"),
            Self::Array(n) => write!(f, "array/{n}"),
            Self::Slice => f.write_str("slice"),
            Self::Option => f.write_str("Option"),
            Self::Result => f.write_str("Result"),
            Self::VariantError => f.write_str("Error{..}"),
            Self::AnonError => f.write_str("Error<..>"),
            Self::Fn(n) => write!(f, "Fn/{n}"),
            Self::Scheme => f.write_str("scheme"),
            Self::Object => f.write_str("object"),
            Self::Enum(name) => write!(f, "enum {name}"),
            Self::Struct(name, _) => write!(f, "struct {name}"),
            Self::Extern { name, .. } => write!(f, "extern {name}"),
            Self::Brand(b) => write!(f, "brand#{}", b.index()),
            Self::Rigid(_, name) => write!(f, "rigid {name}"),
            Self::Scalar(s) => write!(f, "{s}"),
            Self::String => f.write_str("String"),
            Self::Str => f.write_str("str"),
            Self::Unit => f.write_str("()"),
        }
    }
}

/// Variance of a child position on a type head (`T4`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Variance {
    Covariant,
    Invariant,
}

/// Discriminator for variant payload child positions (`T3`).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum VariantOf {
    Option,
    Result,
    VariantError,
    Enum(Name),
}

/// Child position identifier of a type head (`§1.1`).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum PartKey {
    Target,
    Component(usize),
    Elem,
    Field(Name),
    Payload(VariantOf, Name),
    Param(usize),
    Result,
    Arg(usize),
    Brand,
}

impl fmt::Display for PartKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Target => f.write_str(".*"),
            Self::Component(i) => write!(f, ".{i}"),
            Self::Elem => f.write_str(".[]"),
            Self::Field(name) => write!(f, ".{name}"),
            Self::Payload(_, variant) => write!(f, ".{variant}"),
            Self::Param(i) => write!(f, ".param({i})"),
            Self::Result => f.write_str(".return"),
            Self::Arg(i) => write!(f, ".arg({i})"),
            Self::Brand => f.write_str(".brand"),
        }
    }
}

/// Head element of the separated-sum join-semilattice (`§1.1`, `T1`, `T2`).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Head {
    /// Bottom element `!` (`T2-1`). Has neither constructor nor child positions.
    Never,
    Ref(Mutability),
    Tuple(usize),
    Array(usize),
    Slice,
    Option,
    Result,
    VariantError(BTreeSet<Name>),
    AnonError,
    Fn(usize),
    Scheme(BTreeSet<ClosureId>),
    Object(BTreeSet<Name>),
    Enum(Name, BTreeSet<Name>),
    Struct(Name, usize),
    Extern {
        name: Name,
        arity: usize,
        branded: bool,
    },
    Brand(BrandId),
    Rigid(RigidId, Name),
    Scalar(Scalar),
    String,
    Str,
    Unit,
}

impl Head {
    /// Returns the constructor of `self`, or `None` for `!` (`§1.1`).
    pub fn constructor(&self) -> Option<Constructor> {
        match self {
            Self::Never => None,
            Self::Ref(_) => Some(Constructor::Ref),
            Self::Tuple(n) => Some(Constructor::Tuple(*n)),
            Self::Array(n) => Some(Constructor::Array(*n)),
            Self::Slice => Some(Constructor::Slice),
            Self::Option => Some(Constructor::Option),
            Self::Result => Some(Constructor::Result),
            Self::VariantError(_) => Some(Constructor::VariantError),
            Self::AnonError => Some(Constructor::AnonError),
            Self::Fn(n) => Some(Constructor::Fn(*n)),
            Self::Scheme(_) => Some(Constructor::Scheme),
            Self::Object(_) => Some(Constructor::Object),
            Self::Enum(name, _) => Some(Constructor::Enum(name.clone())),
            Self::Struct(name, arity) => Some(Constructor::Struct(name.clone(), *arity)),
            Self::Extern {
                name,
                arity,
                branded,
            } => Some(Constructor::Extern {
                name: name.clone(),
                arity: *arity,
                branded: *branded,
            }),
            Self::Brand(b) => Some(Constructor::Brand(*b)),
            Self::Rigid(id, name) => Some(Constructor::Rigid(*id, name.clone())),
            Self::Scalar(s) => Some(Constructor::Scalar(*s)),
            Self::String => Some(Constructor::String),
            Self::Str => Some(Constructor::Str),
            Self::Unit => Some(Constructor::Unit),
        }
    }

    /// Returns whether `self` belongs to the codomain of a `TypeVertex` (`P1`).
    pub fn is_monotype_head(&self) -> bool {
        !matches!(self, Self::Scheme(_))
    }

    /// Separated-sum least upper bound $h_1 \sqcup h_2$ (`T1`, `T2`).
    pub fn join(&self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Self::Never, h) | (h, Self::Never) => Some(h.clone()),
            (Self::Ref(a), Self::Ref(b)) => Some(Self::Ref(a.join(*b))),
            (Self::Object(a), Self::Object(b)) => {
                Some(Self::Object(a.union(b).cloned().collect()))
            }
            (Self::VariantError(a), Self::VariantError(b)) => {
                Some(Self::VariantError(a.union(b).cloned().collect()))
            }
            (Self::Enum(na, va), Self::Enum(nb, vb)) if na == nb => {
                Some(Self::Enum(na.clone(), va.union(vb).cloned().collect()))
            }
            (Self::Scheme(a), Self::Scheme(b)) => {
                Some(Self::Scheme(a.union(b).copied().collect()))
            }
            (a, b) if a == b => Some(a.clone()),
            _ => None,
        }
    }

    /// Separated-sum partial order $h_1 \sqsubseteq h_2$ (`T2`).
    pub fn le(&self, other: &Self) -> bool {
        self.join(other).as_ref() == Some(other)
    }

    /// Least upper bound of a finite set of heads (`S6` Stage 1).
    /// Returns `Some(Head::Never)` for an empty iterator, `None` if no join exists.
    pub fn join_all<'a, I>(heads: I) -> Option<Self>
    where
        I: IntoIterator<Item = &'a Self>,
    {
        let mut acc = Self::Never;
        for head in heads {
            acc = acc.join(head)?;
        }
        Some(acc)
    }

    /// Canonical ordered list of child positions of `self` (`§1.1`, `T3`).
    pub fn parts(&self) -> Vec<PartKey> {
        match self {
            Self::Never
            | Self::Scheme(_)
            | Self::Brand(_)
            | Self::Rigid(_, _)
            | Self::Scalar(_)
            | Self::String
            | Self::Str
            | Self::Unit => Vec::new(),
            Self::Ref(_) => vec![PartKey::Target],
            Self::Tuple(n) => (0..*n).map(PartKey::Component).collect(),
            Self::Array(_) | Self::Slice => vec![PartKey::Elem],
            Self::Option => vec![PartKey::Payload(VariantOf::Option, Name::new("Some"))],
            Self::Result => vec![
                PartKey::Payload(VariantOf::Result, Name::new("Ok")),
                PartKey::Payload(VariantOf::Result, Name::new("Err")),
            ],
            Self::VariantError(variants) => variants
                .iter()
                .map(|v| PartKey::Payload(VariantOf::VariantError, v.clone()))
                .collect(),
            Self::AnonError => vec![PartKey::Arg(0)],
            Self::Fn(n) => (0..*n)
                .map(PartKey::Param)
                .chain([PartKey::Result])
                .collect(),
            Self::Object(fields) => fields.iter().cloned().map(PartKey::Field).collect(),
            Self::Enum(enum_name, variants) => variants
                .iter()
                .map(|v| PartKey::Payload(VariantOf::Enum(enum_name.clone()), v.clone()))
                .collect(),
            Self::Struct(_, arity) => (0..*arity).map(PartKey::Arg).collect(),
            Self::Extern { arity, branded, .. } => {
                let mut keys: Vec<PartKey> = (0..*arity).map(PartKey::Arg).collect();
                if *branded {
                    keys.push(PartKey::Brand);
                }
                keys
            }
        }
    }

    /// Variance of child position `key` on `self` (`T4`).
    pub fn variance(&self, key: &PartKey) -> Variance {
        match self {
            Self::Ref(Mutability::Shared)
            | Self::Tuple(_)
            | Self::Array(_)
            | Self::Slice
            | Self::Option
            | Self::Result
            | Self::VariantError(_)
            | Self::AnonError
            | Self::Object(_)
            | Self::Enum(_, _) => Variance::Covariant,
            Self::Ref(Mutability::Exclusive)
            | Self::Fn(_)
            | Self::Struct(_, _)
            | Self::Extern { .. } => Variance::Invariant,
            Self::Never
            | Self::Scheme(_)
            | Self::Brand(_)
            | Self::Rigid(_, _)
            | Self::Scalar(_)
            | Self::String
            | Self::Str
            | Self::Unit => {
                unreachable!("head {self:?} has no child position {key:?}")
            }
        }
    }
}

impl fmt::Display for Head {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Never => f.write_str("!"),
            Self::Ref(Mutability::Shared) => f.write_str("&"),
            Self::Ref(Mutability::Exclusive) => f.write_str("&mut"),
            Self::Tuple(n) => write!(f, "tuple/{n}"),
            Self::Array(n) => write!(f, "[_; {n}]"),
            Self::Slice => f.write_str("[_]"),
            Self::Option => f.write_str("Option"),
            Self::Result => f.write_str("Result"),
            Self::VariantError(vs) => {
                let names: Vec<&str> = vs.iter().map(Name::as_str).collect();
                write!(f, "Error{{{}}}", names.join(", "))
            }
            Self::AnonError => f.write_str("Error<_>"),
            Self::Fn(n) => write!(f, "Fn/{n}"),
            Self::Scheme(cs) => {
                let ids: Vec<String> = cs.iter().map(|c| format!("c#{}", c.index())).collect();
                write!(f, "scheme{{{}}}", ids.join(", "))
            }
            Self::Object(fs) => {
                let names: Vec<&str> = fs.iter().map(Name::as_str).collect();
                write!(f, "{{{}}}", names.join(", "))
            }
            Self::Enum(name, vs) => {
                let names: Vec<&str> = vs.iter().map(Name::as_str).collect();
                write!(f, "{name}{{{}}}", names.join(", "))
            }
            Self::Struct(name, _) => write!(f, "{name}"),
            Self::Extern { name, .. } => write!(f, "{name}"),
            Self::Brand(b) => write!(f, "#{}", b.index()),
            Self::Rigid(_, name) => write!(f, "{name}"),
            Self::Scalar(s) => write!(f, "{s}"),
            Self::String => f.write_str("String"),
            Self::Str => f.write_str("str"),
            Self::Unit => f.write_str("()"),
        }
    }
}

/// Finite tree representation of a solved value's monotype or polymorphic
/// scheme (`§1.1`), also supporting type parameters `Param(Name)` in signatures.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Type {
    /// Type variable / parameter in a signature (`T`).
    Param(Name),
    /// Placeholder `_` in a `fn` or method declaration (`P7`).
    Infer,
    Never,
    Unit,
    Scalar(Scalar),
    String,
    Str,
    Ref(Mutability, Box<Type>),
    Tuple(Vec<Type>),
    Array(usize, Box<Type>),
    Slice(Box<Type>),
    Option(Box<Type>),
    Result(Box<Type>, Box<Type>),
    VariantError(BTreeMap<Name, Type>),
    AnonError(Box<Type>),
    Fn(Vec<Type>, Box<Type>),
    Scheme(BTreeSet<ClosureId>),
    Object(BTreeMap<Name, Type>),
    Enum(Name, BTreeMap<Name, Type>),
    Struct(Name, Vec<Type>),
    Extern {
        name: Name,
        args: Vec<Type>,
        brand: Option<Box<Type>>,
    },
    Brand(BrandId),
    Rigid(RigidId, Name),
}

impl Type {
    /// Returns the root [`Head`] of a non-variable, non-placeholder [`Type`].
    pub fn head(&self) -> Option<Head> {
        match self {
            Self::Param(_) | Self::Infer => None,
            Self::Never => Some(Head::Never),
            Self::Unit => Some(Head::Unit),
            Self::Scalar(s) => Some(Head::Scalar(*s)),
            Self::String => Some(Head::String),
            Self::Str => Some(Head::Str),
            Self::Ref(m, _) => Some(Head::Ref(*m)),
            Self::Tuple(items) => Some(Head::Tuple(items.len())),
            Self::Array(len, _) => Some(Head::Array(*len)),
            Self::Slice(_) => Some(Head::Slice),
            Self::Option(_) => Some(Head::Option),
            Self::Result(_, _) => Some(Head::Result),
            Self::VariantError(vs) => Some(Head::VariantError(vs.keys().cloned().collect())),
            Self::AnonError(_) => Some(Head::AnonError),
            Self::Fn(params, _) => Some(Head::Fn(params.len())),
            Self::Scheme(cs) => Some(Head::Scheme(cs.clone())),
            Self::Object(fs) => Some(Head::Object(fs.keys().cloned().collect())),
            Self::Enum(name, vs) => Some(Head::Enum(name.clone(), vs.keys().cloned().collect())),
            Self::Struct(name, args) => Some(Head::Struct(name.clone(), args.len())),
            Self::Extern { name, args, brand } => Some(Head::Extern {
                name: name.clone(),
                arity: args.len(),
                branded: brand.is_some(),
            }),
            Self::Brand(b) => Some(Head::Brand(*b)),
            Self::Rigid(id, name) => Some(Head::Rigid(*id, name.clone())),
        }
    }

    /// Child sub-type at `key`, if present.
    pub fn child(&self, key: &PartKey) -> Option<&Type> {
        match (self, key) {
            (Self::Ref(_, target), PartKey::Target) => Some(target),
            (Self::Tuple(items), PartKey::Component(i)) => items.get(*i),
            (Self::Array(_, elem) | Self::Slice(elem), PartKey::Elem) => Some(elem),
            (Self::Option(some), PartKey::Payload(VariantOf::Option, name))
                if name.as_str() == "Some" =>
            {
                Some(some)
            }
            (Self::Result(ok, _), PartKey::Payload(VariantOf::Result, name))
                if name.as_str() == "Ok" =>
            {
                Some(ok)
            }
            (Self::Result(_, err), PartKey::Payload(VariantOf::Result, name))
                if name.as_str() == "Err" =>
            {
                Some(err)
            }
            (Self::VariantError(vs), PartKey::Payload(VariantOf::VariantError, name)) => {
                vs.get(name)
            }
            (Self::AnonError(err), PartKey::Arg(0)) => Some(err),
            (Self::Fn(params, _), PartKey::Param(i)) => params.get(*i),
            (Self::Fn(_, ret), PartKey::Result) => Some(ret),
            (Self::Object(fs), PartKey::Field(name)) => fs.get(name),
            (Self::Enum(en, vs), PartKey::Payload(VariantOf::Enum(of), name)) if en == of => {
                vs.get(name)
            }
            (Self::Struct(_, args), PartKey::Arg(i)) => args.get(*i),
            (Self::Extern { args, .. }, PartKey::Arg(i)) => args.get(*i),
            (Self::Extern { brand: Some(b), .. }, PartKey::Brand) => Some(b),
            _ => None,
        }
    }

    /// Collects all `Type::Param` names occurring anywhere in `self`.
    pub fn collect_params(&self, out: &mut BTreeSet<Name>) {
        match self {
            Self::Param(name) => {
                out.insert(name.clone());
            }
            Self::Infer
            | Self::Never
            | Self::Unit
            | Self::Scalar(_)
            | Self::String
            | Self::Str
            | Self::Scheme(_)
            | Self::Brand(_)
            | Self::Rigid(_, _) => {}
            Self::Ref(_, inner)
            | Self::Array(_, inner)
            | Self::Slice(inner)
            | Self::Option(inner)
            | Self::AnonError(inner) => inner.collect_params(out),
            Self::Result(ok, err) => {
                ok.collect_params(out);
                err.collect_params(out);
            }
            Self::Tuple(items) | Self::Struct(_, items) => {
                for item in items {
                    item.collect_params(out);
                }
            }
            Self::VariantError(map) | Self::Object(map) | Self::Enum(_, map) => {
                for ty in map.values() {
                    ty.collect_params(out);
                }
            }
            Self::Fn(params, ret) => {
                for param in params {
                    param.collect_params(out);
                }
                ret.collect_params(out);
            }
            Self::Extern { args, brand, .. } => {
                for arg in args {
                    arg.collect_params(out);
                }
                if let Some(b) = brand {
                    b.collect_params(out);
                }
            }
        }
    }

    /// Returns whether `Type::Infer` (`_`) appears anywhere in `self`.
    pub fn contains_infer(&self) -> bool {
        match self {
            Self::Infer => true,
            Self::Param(_)
            | Self::Never
            | Self::Unit
            | Self::Scalar(_)
            | Self::String
            | Self::Str
            | Self::Scheme(_)
            | Self::Brand(_)
            | Self::Rigid(_, _) => false,
            Self::Ref(_, inner)
            | Self::Array(_, inner)
            | Self::Slice(inner)
            | Self::Option(inner)
            | Self::AnonError(inner) => inner.contains_infer(),
            Self::Result(ok, err) => ok.contains_infer() || err.contains_infer(),
            Self::Tuple(items) | Self::Struct(_, items) => items.iter().any(Self::contains_infer),
            Self::VariantError(map) | Self::Object(map) | Self::Enum(_, map) => {
                map.values().any(Self::contains_infer)
            }
            Self::Fn(params, ret) => {
                params.iter().any(Self::contains_infer) || ret.contains_infer()
            }
            Self::Extern { args, brand, .. } => {
                args.iter().any(Self::contains_infer)
                    || brand.as_deref().is_some_and(Self::contains_infer)
            }
        }
    }

    /// Substitutes `Type::Param` occurrences according to `subst`.
    pub fn substitute(&self, subst: &BTreeMap<Name, Type>) -> Type {
        match self {
            Self::Param(name) => subst.get(name).cloned().unwrap_or_else(|| self.clone()),
            Self::Infer
            | Self::Never
            | Self::Unit
            | Self::Scalar(_)
            | Self::String
            | Self::Str
            | Self::Scheme(_)
            | Self::Brand(_)
            | Self::Rigid(_, _) => self.clone(),
            Self::Ref(m, inner) => Self::Ref(*m, Box::new(inner.substitute(subst))),
            Self::Tuple(items) => {
                Self::Tuple(items.iter().map(|t| t.substitute(subst)).collect())
            }
            Self::Array(n, inner) => Self::Array(*n, Box::new(inner.substitute(subst))),
            Self::Slice(inner) => Self::Slice(Box::new(inner.substitute(subst))),
            Self::Option(inner) => Self::Option(Box::new(inner.substitute(subst))),
            Self::Result(ok, err) => Self::Result(
                Box::new(ok.substitute(subst)),
                Box::new(err.substitute(subst)),
            ),
            Self::VariantError(map) => Self::VariantError(
                map.iter()
                    .map(|(k, v)| (k.clone(), v.substitute(subst)))
                    .collect(),
            ),
            Self::AnonError(inner) => Self::AnonError(Box::new(inner.substitute(subst))),
            Self::Fn(params, ret) => Self::Fn(
                params.iter().map(|p| p.substitute(subst)).collect(),
                Box::new(ret.substitute(subst)),
            ),
            Self::Object(map) => Self::Object(
                map.iter()
                    .map(|(k, v)| (k.clone(), v.substitute(subst)))
                    .collect(),
            ),
            Self::Enum(name, map) => Self::Enum(
                name.clone(),
                map.iter()
                    .map(|(k, v)| (k.clone(), v.substitute(subst)))
                    .collect(),
            ),
            Self::Struct(name, args) => Self::Struct(
                name.clone(),
                args.iter().map(|a| a.substitute(subst)).collect(),
            ),
            Self::Extern { name, args, brand } => Self::Extern {
                name: name.clone(),
                args: args.iter().map(|a| a.substitute(subst)).collect(),
                brand: brand.as_ref().map(|b| Box::new(b.substitute(subst))),
            },
        }
    }

    /// Maximum constructor nesting depth of `self` (used by `B2` conversion finiteness).
    pub fn depth(&self) -> usize {
        match self {
            Self::Param(_)
            | Self::Infer
            | Self::Never
            | Self::Unit
            | Self::Scalar(_)
            | Self::String
            | Self::Str
            | Self::Scheme(_)
            | Self::Brand(_)
            | Self::Rigid(_, _) => 1,
            Self::Ref(_, inner)
            | Self::Array(_, inner)
            | Self::Slice(inner)
            | Self::Option(inner)
            | Self::AnonError(inner) => 1 + inner.depth(),
            Self::Result(ok, err) => 1 + ok.depth().max(err.depth()),
            Self::Tuple(items) | Self::Struct(_, items) => {
                1 + items.iter().map(Self::depth).max().unwrap_or(0)
            }
            Self::VariantError(map) | Self::Object(map) | Self::Enum(_, map) => {
                1 + map.values().map(Self::depth).max().unwrap_or(0)
            }
            Self::Fn(params, ret) => {
                let max_p = params.iter().map(Self::depth).max().unwrap_or(0);
                1 + max_p.max(ret.depth())
            }
            Self::Extern { args, brand, .. } => {
                let max_a = args.iter().map(Self::depth).max().unwrap_or(0);
                let max_b = brand.as_deref().map_or(0, Self::depth);
                1 + max_a.max(max_b)
            }
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Param(name) | Self::Rigid(_, name) => write!(f, "{name}"),
            Self::Infer => f.write_str("_"),
            Self::Never => f.write_str("!"),
            Self::Unit => f.write_str("()"),
            Self::Scalar(s) => write!(f, "{s}"),
            Self::String => f.write_str("String"),
            Self::Str => f.write_str("str"),
            Self::Ref(Mutability::Shared, inner) => write!(f, "&{inner}"),
            Self::Ref(Mutability::Exclusive, inner) => write!(f, "&mut {inner}"),
            Self::Tuple(items) => {
                f.write_str("(")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{item}")?;
                }
                if items.len() == 1 {
                    f.write_str(",")?;
                }
                f.write_str(")")
            }
            Self::Array(len, elem) => write!(f, "[{elem}; {len}]"),
            Self::Slice(elem) => write!(f, "[{elem}]"),
            Self::Option(some) => write!(f, "Option<{some}>"),
            Self::Result(ok, err) => write!(f, "Result<{ok}, {err}>"),
            Self::VariantError(vs) => {
                f.write_str("Error{")?;
                for (i, (k, v)) in vs.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{k}({v})")?;
                }
                f.write_str("}")
            }
            Self::AnonError(err) => write!(f, "Error<{err}>"),
            Self::Fn(params, ret) => {
                f.write_str("Fn(")?;
                for (i, p) in params.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{p}")?;
                }
                write!(f, ") -> {ret}")
            }
            Self::Scheme(cs) => {
                let ids: Vec<String> = cs.iter().map(|c| format!("c#{}", c.index())).collect();
                write!(f, "scheme{{{}}}", ids.join(", "))
            }
            Self::Object(fs) => {
                f.write_str("{")?;
                for (i, (k, v)) in fs.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{k}: {v}")?;
                }
                f.write_str("}")
            }
            Self::Enum(name, vs) => {
                write!(f, "{name}{{")?;
                for (i, (k, v)) in vs.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{k}({v})")?;
                }
                f.write_str("}")
            }
            Self::Struct(name, args) => {
                write!(f, "{name}")?;
                if !args.is_empty() {
                    f.write_str("<")?;
                    for (i, a) in args.iter().enumerate() {
                        if i > 0 {
                            f.write_str(", ")?;
                        }
                        write!(f, "{a}")?;
                    }
                    f.write_str(">")?;
                }
                Ok(())
            }
            Self::Extern { name, args, brand } => {
                write!(f, "{name}")?;
                if !args.is_empty() || brand.is_some() {
                    f.write_str("<")?;
                    for (i, a) in args.iter().enumerate() {
                        if i > 0 {
                            f.write_str(", ")?;
                        }
                        write!(f, "{a}")?;
                    }
                    if let Some(b) = brand {
                        f.write_str("; ")?;
                        write!(f, "{b}")?;
                    }
                    f.write_str(">")?;
                }
                Ok(())
            }
            Self::Brand(b) => write!(f, "#{}", b.index()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn head_semilattice_laws() {
        let m = Head::Ref(Mutability::Exclusive);
        let s = Head::Ref(Mutability::Shared);
        assert!(Head::Never.le(&m));
        assert!(m.le(&s));
        assert!(!s.le(&m));
        assert_eq!(m.join(&s), Some(s));

        let u8_h = Head::Scalar(Scalar::U8);
        let u16_h = Head::Scalar(Scalar::U16);
        assert_eq!(u8_h.join(&u16_h), None);
        assert_eq!(Head::Never.join(&u8_h), Some(u8_h));
    }
}

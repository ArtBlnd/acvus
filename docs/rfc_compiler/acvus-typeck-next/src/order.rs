//! Dimension 1 (§3): heads, their separated-sum order, child positions,
//! variance, lexical scopes and domains.
//!
//! Signature: `Head::join`, `Head::leq`, `Head::positions`, `Head::variance`,
//! `Domain::admits`, `Scopes::join`.
//! Axioms: T1 (each constructor's indices form a join semilattice), T2 (`!`
//! is least, heads of different constructors have no upper bound), T4 (the
//! variance of a position is a function of the head), T5/T6 (a domain is a
//! set of heads closed under intersection).

use std::collections::BTreeSet;
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Scalar {
    U8,
    U16,
    U32,
    U64,
    I8,
    I16,
    I32,
    I64,
    F32,
    F64,
    Bool,
    Str,
    String,
    Unit,
}

impl Scalar {
    pub const INTEGERS: [Scalar; 8] = [
        Scalar::U8,
        Scalar::U16,
        Scalar::U32,
        Scalar::U64,
        Scalar::I8,
        Scalar::I16,
        Scalar::I32,
        Scalar::I64,
    ];
    pub const FLOATS: [Scalar; 2] = [Scalar::F32, Scalar::F64];

    pub fn from_name(name: &str) -> Option<Scalar> {
        Some(match name {
            "u8" => Scalar::U8,
            "u16" => Scalar::U16,
            "u32" => Scalar::U32,
            "u64" => Scalar::U64,
            "i8" => Scalar::I8,
            "i16" => Scalar::I16,
            "i32" => Scalar::I32,
            "i64" => Scalar::I64,
            "f32" => Scalar::F32,
            "f64" => Scalar::F64,
            "bool" => Scalar::Bool,
            "str" => Scalar::Str,
            "String" => Scalar::String,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Scalar::U8 => "u8",
            Scalar::U16 => "u16",
            Scalar::U32 => "u32",
            Scalar::U64 => "u64",
            Scalar::I8 => "i8",
            Scalar::I16 => "i16",
            Scalar::I32 => "i32",
            Scalar::I64 => "i64",
            Scalar::F32 => "f32",
            Scalar::F64 => "f64",
            Scalar::Bool => "bool",
            Scalar::Str => "str",
            Scalar::String => "String",
            Scalar::Unit => "()",
        }
    }

    /// The inclusive range of an integer scalar; `None` for the others.
    fn integer_range(self) -> Option<(i128, i128)> {
        Some(match self {
            Scalar::U8 => (0, u8::MAX as i128),
            Scalar::U16 => (0, u16::MAX as i128),
            Scalar::U32 => (0, u32::MAX as i128),
            Scalar::U64 => (0, u64::MAX as i128),
            Scalar::I8 => (i8::MIN as i128, i8::MAX as i128),
            Scalar::I16 => (i16::MIN as i128, i16::MAX as i128),
            Scalar::I32 => (i32::MIN as i128, i32::MAX as i128),
            Scalar::I64 => (i64::MIN as i128, i64::MAX as i128),
            _ => return None,
        })
    }
}

/// T1: `Mut` is below `Shared`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RefKind {
    Mut,
    Shared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClosureId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BrandId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ScopeId(pub u32);

/// §1.1: the symbol naming one join semilattice of heads. The polymorphic
/// function scheme is the one constructor that is not a type constructor.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Ctor {
    Ref,
    Record,
    /// A named `enum`, with the variants its declaration gives a payload:
    /// the others have no payload position (§1.1).
    Enum(String, Rc<BTreeSet<String>>),
    VariantError,
    AnonError,
    Tuple(usize),
    Array(u64),
    Slice,
    Option,
    Result,
    Fn(usize),
    Struct { name: String, params: usize },
    Extern { name: String, params: usize, brands: usize },
    Scalar(Scalar),
    Brand(BrandId),
    /// P7-1: a declared type parameter while its own body is solved.
    Rigid(String),
    Scheme,
}

impl Ctor {
    pub fn is_type(&self) -> bool {
        !matches!(self, Ctor::Scheme)
    }
}

/// T1: an element of the semilattice attached to a constructor.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Index {
    Unit,
    Ref(RefKind),
    Names(BTreeSet<String>),
    Closures(BTreeSet<ClosureId>),
}

impl Index {
    /// T1, the column of joins: two indices of one constructor.
    fn join(&self, other: &Index) -> Index {
        match (self, other) {
            // A reference: shared if either is.
            (Index::Ref(a), Index::Ref(b)) => Index::Ref(*a.max(b)),
            // A record, an `enum`, a variant `Error`: the union of names.
            (Index::Names(a), Index::Names(b)) => Index::Names(a.union(b).cloned().collect()),
            // A scheme: the union of closures.
            (Index::Closures(a), Index::Closures(b)) => {
                Index::Closures(a.union(b).copied().collect())
            }
            // Every other constructor: the one index.
            _ => Index::Unit,
        }
    }

    /// T1, the column of orders.
    fn leq(&self, other: &Index) -> bool {
        match (self, other) {
            (Index::Ref(a), Index::Ref(b)) => a <= b,
            (Index::Names(a), Index::Names(b)) => a.is_subset(b),
            (Index::Closures(a), Index::Closures(b)) => a.is_subset(b),
            _ => true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Position {
    Target,
    Elem,
    Item(usize),
    Field(String),
    Payload(String),
    Param(usize),
    Ret,
    TypeParam(usize),
    BrandParam(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variance {
    Covariant,
    Invariant,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Head {
    Bottom,
    Of { ctor: Ctor, index: Index },
}

impl Head {
    pub fn of(ctor: Ctor) -> Head {
        Head::Of { ctor, index: Index::Unit }
    }

    pub fn scalar(scalar: Scalar) -> Head {
        Head::of(Ctor::Scalar(scalar))
    }

    pub fn reference(kind: RefKind) -> Head {
        Head::Of { ctor: Ctor::Ref, index: Index::Ref(kind) }
    }

    pub fn names<I>(ctor: Ctor, names: I) -> Head
    where
        I: IntoIterator<Item = String>,
    {
        Head::Of { ctor, index: Index::Names(names.into_iter().collect()) }
    }

    pub fn scheme(closure: ClosureId) -> Head {
        Head::Of { ctor: Ctor::Scheme, index: Index::Closures(BTreeSet::from([closure])) }
    }

    pub fn ctor(&self) -> Option<&Ctor> {
        match self {
            Head::Bottom => None,
            Head::Of { ctor, .. } => Some(ctor),
        }
    }

    pub fn closures(&self) -> Option<&BTreeSet<ClosureId>> {
        match self {
            Head::Of { index: Index::Closures(set), .. } => Some(set),
            _ => None,
        }
    }

    /// T2: the least upper bound, `None` where the two have no upper bound.
    pub fn join(&self, other: &Head) -> Option<Head> {
        match (self, other) {
            // T2-1: `!` joined with a head is that head.
            (Head::Bottom, head) | (head, Head::Bottom) => Some(head.clone()),
            // T2-2: heads of one constructor join by its index (T1); heads
            // of two constructors have no upper bound.
            (Head::Of { ctor: c1, index: i1 }, Head::Of { ctor: c2, index: i2 }) => {
                (c1 == c2).then(|| Head::Of { ctor: c1.clone(), index: i1.join(i2) })
            }
        }
    }

    pub fn join_all<'a, I>(heads: I) -> Option<Head>
    where
        I: IntoIterator<Item = &'a Head>,
    {
        heads.into_iter().try_fold(Head::Bottom, |acc, head| acc.join(head))
    }

    /// T2: `!` is below every head (T2-1); two other heads are ordered
    /// where they are of one constructor, by its index (T2-2).
    pub fn leq(&self, other: &Head) -> bool {
        match (self, other) {
            (Head::Bottom, _) => true,
            (_, Head::Bottom) => false,
            (Head::Of { ctor: c1, index: i1 }, Head::Of { ctor: c2, index: i2 }) => {
                c1 == c2 && i1.leq(i2)
            }
        }
    }

    /// The positions whose child vertex is there as soon as the head is:
    /// all but the payloads of a declared `enum`. The payload of a variant
    /// has the declared type (T3), and a declared `enum` may hold itself
    /// there, so its written type is no finite tree of written vertices.
    /// The child vertex of a payload is made where something comes to it,
    /// and has the declared type written on it then (`Solver::child`).
    pub fn eager_positions(&self) -> Vec<Position> {
        match self {
            Head::Of { ctor: Ctor::Enum(..), .. } => Vec::new(),
            _ => self.positions(),
        }
    }

    /// §1.1: the child positions the head determines.
    pub fn positions(&self) -> Vec<Position> {
        let Head::Of { ctor, index } = self else {
            return Vec::new();
        };
        match (ctor, index) {
            (Ctor::Ref, _) => vec![Position::Target],
            (Ctor::Array(_) | Ctor::Slice | Ctor::AnonError, _) => vec![Position::Elem],
            (Ctor::Tuple(n), _) => (0..*n).map(Position::Item).collect(),
            (Ctor::Record, Index::Names(names)) => {
                names.iter().cloned().map(Position::Field).collect()
            }
            (Ctor::Enum(_, with_payload), Index::Names(names)) => {
                names.iter().filter(|name| with_payload.contains(*name)).cloned().map(Position::Payload).collect()
            }
            (Ctor::VariantError, Index::Names(names)) => names.iter().cloned().map(Position::Payload).collect(),
            (Ctor::Option, _) => vec![Position::Payload("Some".into())],
            (Ctor::Result, _) => {
                vec![Position::Payload("Ok".into()), Position::Payload("Err".into())]
            }
            (Ctor::Fn(n), _) => {
                (0..*n).map(Position::Param).chain([Position::Ret]).collect()
            }
            (Ctor::Struct { params, .. }, _) => (0..*params).map(Position::TypeParam).collect(),
            (Ctor::Extern { params, brands, .. }, _) => (0..*params)
                .map(Position::TypeParam)
                .chain((0..*brands).map(Position::BrandParam))
                .collect(),
            _ => Vec::new(),
        }
    }

    /// T4: the variance of every child position of the head.
    pub fn variance(&self) -> Variance {
        match self {
            // Invariant: the target of `&mut`; every parameter and the
            // result of `Fn`; every position of a `struct` and of an
            // external type, brand positions included.
            Head::Of { ctor: Ctor::Ref, index: Index::Ref(RefKind::Mut) } => Variance::Invariant,
            Head::Of { ctor: Ctor::Fn(_) | Ctor::Struct { .. } | Ctor::Extern { .. }, .. } => {
                Variance::Invariant
            }
            // Covariant: `&`, tuples, arrays, slices, `Option`, `Result`,
            // both kinds of `Error`, `enum`s and records. (The heads left
            // have no position.)
            _ => Variance::Covariant,
        }
    }
}

/// §1.1: lexical scopes form a tree by containment.
#[derive(Clone, Debug, Default)]
pub struct Scopes {
    parent: Vec<Option<ScopeId>>,
    brand_scope: Vec<ScopeId>,
}

impl Scopes {
    pub fn root(&mut self) -> ScopeId {
        self.push(None)
    }

    pub fn child(&mut self, parent: ScopeId) -> ScopeId {
        self.push(Some(parent))
    }

    fn push(&mut self, parent: Option<ScopeId>) -> ScopeId {
        self.parent.push(parent);
        ScopeId(self.parent.len() as u32 - 1)
    }

    fn ancestors(&self, scope: ScopeId) -> impl Iterator<Item = ScopeId> + '_ {
        std::iter::successors(Some(scope), |s| self.parent[s.0 as usize])
    }

    pub fn contains(&self, outer: ScopeId, inner: ScopeId) -> bool {
        self.ancestors(inner).any(|s| s == outer)
    }

    /// T6-3: the innermost scope containing both; `None` for two scopes of
    /// separately solved bodies.
    pub fn join(&self, a: ScopeId, b: ScopeId) -> Option<ScopeId> {
        self.ancestors(a).find(|s| self.contains(*s, b))
    }

    /// T6-1: a brand created by a call belongs to the scope of the call.
    pub fn new_brand(&mut self, scope: ScopeId) -> BrandId {
        self.brand_scope.push(scope);
        BrandId(self.brand_scope.len() as u32 - 1)
    }

    pub fn scope_of(&self, brand: BrandId) -> ScopeId {
        self.brand_scope[brand.0 as usize]
    }
}

/// T5: a registered set of admitted heads.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Domain {
    IntLit(i128),
    FloatLit,
    /// The brands created in scopes that contain this scope.
    Brand(ScopeId),
}

impl Domain {
    /// T5, the column of admitted heads.
    pub fn admits(&self, head: &Head, scopes: &Scopes) -> bool {
        match (self, head.ctor()) {
            // The integer types that can hold the value of the literal.
            (Domain::IntLit(value), Some(Ctor::Scalar(scalar))) => scalar
                .integer_range()
                .is_some_and(|(low, high)| (low..=high).contains(value)),
            // The floating-point types.
            (Domain::FloatLit, Some(Ctor::Scalar(scalar))) => Scalar::FLOATS.contains(scalar),
            // The brands made in the scopes that contain the scope of the
            // vertex (T6-1, T6-3).
            (Domain::Brand(scope), Some(Ctor::Brand(brand))) => {
                scopes.contains(scopes.scope_of(*brand), *scope)
            }
            // P7-1: a declared brand parameter, rigid throughout its body.
            (Domain::Brand(_), Some(Ctor::Rigid(_))) => true,
            _ => false,
        }
    }

    /// T5, the column of default types; a brand domain has none.
    pub fn default_head(&self) -> Option<Head> {
        match self {
            Domain::IntLit(_) => Some(Head::scalar(Scalar::I32)),
            Domain::FloatLit => Some(Head::scalar(Scalar::F64)),
            Domain::Brand(_) => None,
        }
    }

    /// T5: whether the intersection of two registered domains holds a
    /// head at all; where it holds none the vertex is rejected.
    pub fn meets(&self, other: &Domain, scopes: &Scopes) -> bool {
        match (self, other) {
            (Domain::Brand(a), Domain::Brand(b)) => scopes.join(*a, *b).is_some(),
            (Domain::Brand(_), _) | (_, Domain::Brand(_)) => false,
            _ => Scalar::INTEGERS
                .iter()
                .chain(&Scalar::FLOATS)
                .map(|s| Head::scalar(*s))
                .any(|head| self.admits(&head, scopes) && other.admits(&head, scopes)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples() -> Vec<Head> {
        vec![
            Head::Bottom,
            Head::reference(RefKind::Mut),
            Head::reference(RefKind::Shared),
            Head::scalar(Scalar::U8),
            Head::names(Ctor::Record, ["a".to_string()]),
            Head::names(Ctor::Record, ["b".to_string()]),
            Head::scheme(ClosureId(0)),
            Head::scheme(ClosureId(1)),
            Head::of(Ctor::Tuple(2)),
        ]
    }

    #[test]
    fn join_is_the_least_upper_bound_of_leq() {
        let heads = samples();
        for a in &heads {
            for b in &heads {
                assert_eq!(a.join(b), b.join(a));
                let Some(j) = a.join(b) else {
                    assert!(!heads.iter().any(|u| a.leq(u) && b.leq(u)));
                    continue;
                };
                assert!(a.leq(&j) && b.leq(&j));
                for u in heads.iter().filter(|u| a.leq(u) && b.leq(u)) {
                    assert!(j.leq(u));
                }
            }
        }
    }

    #[test]
    fn a_mutable_and_a_shared_reference_join_to_shared() {
        let joined = Head::reference(RefKind::Mut).join(&Head::reference(RefKind::Shared));
        assert_eq!(joined, Some(Head::reference(RefKind::Shared)));
    }

    #[test]
    fn a_brand_is_admitted_only_inside_its_scope() {
        let mut scopes = Scopes::default();
        let outer = scopes.root();
        let inner = scopes.child(outer);
        let brand = Head::of(Ctor::Brand(scopes.new_brand(inner)));
        assert!(Domain::Brand(inner).admits(&brand, &scopes));
        assert!(!Domain::Brand(outer).admits(&brand, &scopes));
    }
}

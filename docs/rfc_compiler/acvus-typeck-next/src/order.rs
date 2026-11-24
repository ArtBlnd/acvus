//! The order of heads (§3).
//!
//! A head is a constructor and a rest. Each constructor has one
//! join-semilattice of rests, and the whole order is the separated sum of
//! those semilattices: rests of different constructors are not compared, and
//! `!` is below all. The sum is not a function here: [`Semilattice::join`]
//! joins two rests of one constructor, and no operation takes two heads.
//! Which rests meet is decided by where they are kept (`store`), so "the two
//! constructors are equal" is never asked.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;

/// A join-semilattice: `join` is commutative, associative and idempotent.
pub trait Semilattice
where
    Self: Sized,
{
    fn join(self, other: Self) -> Self;
}

/// The rest of a reference head. `&mut` is below `&`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Borrow {
    Mut,
    Shared,
}

impl Semilattice for Borrow {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Borrow::Mut, Borrow::Mut) => Borrow::Mut,
            (Borrow::Shared, _) | (_, Borrow::Shared) => Borrow::Shared,
        }
    }
}

/// The rest of a head whose rest is a set of members: the fields of an
/// object, the closures of a function value, the variants of an enum or of
/// `Error`.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Members<M>(BTreeSet<M>);

impl<M> Members<M>
where
    M: Ord,
{
    pub fn iter(&self) -> impl Iterator<Item = &M> {
        self.0.iter()
    }

    pub fn contains(&self, member: &M) -> bool {
        self.0.contains(member)
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl<M> FromIterator<M> for Members<M>
where
    M: Ord,
{
    fn from_iter<I>(members: I) -> Self
    where
        I: IntoIterator<Item = M>,
    {
        Members(members.into_iter().collect())
    }
}

impl<M> Semilattice for Members<M>
where
    M: Ord,
{
    fn join(mut self, other: Self) -> Self {
        self.0.extend(other.0);
        self
    }
}

/// The rest of a constructor that has none (`u8`, `Vec`): one point.
impl Semilattice for () {
    fn join(self, (): ()) {}
}

/// A set of types a node's type must lie in (§4), as far as heads go.
/// `meet` is the intersection: commutative, associative and idempotent.
pub trait Domain<V>
where
    Self: Sized,
    V: Vocabulary,
{
    fn meet(self, other: Self) -> Self;

    /// An empty domain rejects the node it is recorded at.
    fn is_empty(&self) -> bool;

    fn contains(&self, head: &Head<V>) -> bool;

    /// The head a node takes when it has neither a lower bound nor an upper
    /// bound (`i32` for an integer literal).
    fn fallback(&self) -> Head<V>;
}

/// What a language supplies to the order: the constructors without a rest,
/// the members, the keys of parts, the domains, and where a fact came from.
pub trait Vocabulary
where
    Self: Sized + Clone + Ord + Debug + 'static,
{
    /// A constructor whose rest is one point.
    type Point: Clone + Ord + Debug + 'static;
    type Field: Clone + Ord + Debug + 'static;
    type Closure: Clone + Ord + Debug + 'static;
    /// The name of an enum. Each enum is a constructor of its own.
    type Enum: Clone + Ord + Debug + 'static;
    /// The name of a variant. Variants of one name are one variant (§3).
    type Variant: Clone + Ord + Debug + 'static;
    type Key: Clone + Ord + Debug + 'static;
    type Domain: Domain<Self> + Clone + Ord + Debug + 'static;
    /// The text position or the rule a fact came from (§11).
    type Origin: Clone + Ord + Debug + 'static;

    /// The keys at which a type with this head has parts.
    fn keys(head: &Head<Self>) -> BTreeSet<Self::Key>;
}

/// The component of a head that says which semilattice it is in.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Constructor<V>
where
    V: Vocabulary,
{
    Reference,
    Object,
    FunctionValue,
    Enum(V::Enum),
    Error,
    Point(V::Point),
}

/// A head: `!`, or a constructor together with a rest of that constructor's
/// semilattice.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Head<V>
where
    V: Vocabulary,
{
    Never,
    Reference(Borrow),
    Object(Members<V::Field>),
    FunctionValue(Members<V::Closure>),
    Enum(V::Enum, Members<V::Variant>),
    Error(Members<V::Variant>),
    Point(V::Point),
}

impl<V> Head<V>
where
    V: Vocabulary,
{
    /// `!` has no constructor.
    pub fn constructor(&self) -> Option<Constructor<V>> {
        match self {
            Head::Never => None,
            Head::Reference(_) => Some(Constructor::Reference),
            Head::Object(_) => Some(Constructor::Object),
            Head::FunctionValue(_) => Some(Constructor::FunctionValue),
            Head::Enum(name, _) => Some(Constructor::Enum(name.clone())),
            Head::Error(_) => Some(Constructor::Error),
            Head::Point(point) => Some(Constructor::Point(point.clone())),
        }
    }
}

/// A type: one head, and one part at each key of the head (§1.1).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Type<V>
where
    V: Vocabulary,
{
    pub head: Head<V>,
    pub parts: BTreeMap<V::Key, Type<V>>,
}

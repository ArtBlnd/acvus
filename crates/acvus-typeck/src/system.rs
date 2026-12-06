//! A type system as a set of constructors.
//!
//! [`TypeModel`](crate::model::TypeModel) is what the solver asks, and says nothing
//! of what a type is. A [`TypeSystem`] says what a type is, and nothing of
//! solving: it is a set of [`Constructor`]s. [`Lift`](crate::type_model::Lift) is the
//! homomorphism from a `TypeSystem` to a `TypeModel`.
//!
//! A type is one layer at a time: a constructor, an index of the
//! constructor, and a variable at each of its places. Between two
//! constructors there is no order but through `!` (the bottom, below every
//! type) and the error (the top, above every type): that is the separated sum
//! of the constructors (`INITIAL_DESIGN.md` T2), and it is the same for every
//! type system, so it is in [`Lift`](crate::type_model::Lift) and not here. What a type
//! system says is the order within each constructor, and its [`Rule`]s: what
//! a call, or any other step from a type to a type, makes of one layer. What
//! a variable with no type yet may be, as a literal is, is no part of it: it
//! is a type that is one of several.

use std::collections::BTreeMap;

use crate::graph::ClassId;

/// One constructor: the lattice of its indices, and how its places relate
/// parts (`INITIAL_DESIGN.md` T1, T4).
///
/// A value of the type that implements this is one constructor. Its methods
/// are said of indices of that constructor only: an index of another
/// constructor is never given to them.
///
/// # Laws
///
/// For each constructor, its indices with [`join`](Self::join) and
/// [`meet`](Self::meet) are a lattice:
///
/// 1. Each is commutative, associative and idempotent.
/// 2. They absorb each other: `join(a, meet(a, b)) == a` and
///    `meet(a, join(a, b)) == a`.
///
/// So `a` is below `b` exactly where `join(a, b) == b`.
///
/// The places of a type are given with the type, not by its index. Where two
/// types are joined, the places of the join are the places of either; where
/// they are met, those of both. An index whose join or meet has other places
/// than these is not said by this trait.
pub trait Constructor
where
    Self: Clone + Eq,
{
    /// An index of the constructor: the mutability of a reference, the set of
    /// fields of a record.
    type Index: Clone + Eq;

    /// The name of a place: the referent, a field, the nth element.
    type Place: Clone + Ord;

    /// The least index above both.
    fn join(&self, a: &Self::Index, b: &Self::Index) -> Self::Index;

    /// The greatest index below both.
    fn meet(&self, a: &Self::Index, b: &Self::Index) -> Self::Index;

    /// Where a type of this constructor at `lower` is below one at `upper`,
    /// whether the parts the two have at `place` are one type. Where they are
    /// not, the part of the lower is below the part of the upper: the
    /// direction is the bound's, which relates the two types.
    ///
    /// It is said of a place both have: a place one of them has alone, as a
    /// field of one record and not of the other, relates no part.
    fn is_invariant(&self, lower: &Self::Index, upper: &Self::Index, place: &Self::Place) -> bool;

    /// Where a type of this constructor at `index` is a layer of a stack
    /// that an adjustment may take off or put on (a reference), the place the
    /// stack goes on below it.
    fn stacked(&self, _index: &Self::Index) -> Option<Self::Place> {
        None
    }
}

/// One decided layer of a type, as a [`Rule`] reads it: a constructor, an
/// index of it, and the one variable at each of its places.
pub struct Shape<'a, C>
where
    C: Constructor,
{
    pub constructor: &'a C,
    pub index: &'a C::Index,
    pub places: &'a BTreeMap<C::Place, ClassId>,
}

/// What a [`Rule`] makes of a layer: what the variable it is put to is at
/// least.
pub enum Stepped<C>
where
    C: Constructor,
{
    /// A layer of this constructor and index, with these variables at its
    /// places.
    Is {
        constructor: C,
        index: C::Index,
        places: BTreeMap<C::Place, ClassId>,
    },
    /// The rule does not hold of the layer.
    Error,
}

/// What a [`Rule`] may draw while it reads a layer.
///
/// It never binds two variables that are there already to each other: it
/// relates them through a variable between them
/// ([`bound_between`](Self::bound_between)), or across a phase, where what
/// one is crosses to the other once it is decided ([`apply`](Self::apply),
/// [`rule`](Self::rule)).
///
/// A variable that is part of a decided layer is of the layer's phase, and a
/// use of it is of another: what a use takes of it crosses a phase. So a
/// call takes the parameters of the function it reads by `apply`, not by a
/// bound, and two calls of one function are decided apart.
pub trait Rules<R>
where
    R: Rule,
{
    /// A variable that every one of `lowers` is below and every one of
    /// `uppers` is above (`Draw::bound_between`).
    fn bound_between<L, U>(&mut self, lowers: L, uppers: U) -> ClassId
    where
        L: IntoIterator<Item = ClassId>,
        U: IntoIterator<Item = ClassId>;

    /// Puts `rule`, given `operands`, on `of`: once `of` is decided, `rule`
    /// reads its layer, and what it makes is below `to`.
    fn rule(&mut self, rule: R, operands: BTreeMap<R::Operand, ClassId>, of: ClassId, to: ClassId);

    /// Once `lower` is decided, what it is is below `upper`.
    fn apply(&mut self, lower: ClassId, upper: ClassId);
}

/// A step from a type to a type that reads one layer: a call reads a
/// function, a dereference reads a reference.
///
/// A rule that would read many layers reads one, and puts a rule on a part
/// of it for the next: what is unbounded in depth is said of one layer, with
/// the part as a variable.
///
/// # Laws
///
/// A rule holds no variable: what a use of it is given (a call's arguments
/// and its result) are its operands, named by [`Rule::Operand`] and given
/// with the edge. So a use of a rule is taken to another use by taking its
/// operands, which the type model does without reading the rule.
///
/// 1. [`step`](Self::step) is a function of the rule, the layer and the
///    operands.
/// 2. Every chain of rules that it puts is finite.
pub trait Rule
where
    Self: Clone + Eq,
{
    type Constructor: Constructor;
    /// The names of what a use of the rule is given.
    type Operand: Clone + Ord;

    /// What the variable this rule is put to is at least, by the layer
    /// below it and the operands it is given; and what holds of the layers
    /// after it, drawn with `rules`.
    fn step<R>(
        &self,
        layer: Shape<'_, Self::Constructor>,
        operands: &BTreeMap<Self::Operand, ClassId>,
        rules: &mut R,
    ) -> Stepped<Self::Constructor>
    where
        R: Rules<Self>;
}

/// A type system: the set of its constructors, which are the values of
/// [`TypeSystem::Constructor`], and its rules.
pub trait TypeSystem {
    type Constructor: Constructor;
    type Rule: Rule<Constructor = Self::Constructor>;
}

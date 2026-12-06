//! What is joined below a variable, and what a decided variable is: a type
//! in its normal form, so that a join of any types and generics is one value
//! however it was joined, and no join is a case of its own.
//!
//! A type is two things: the generics joined, and its head (`!`, one layer,
//! a function as it is defined, an instance of a function, a generic with no
//! part, or one of several of these; and, of the parts of a function and of
//! an instance, the generics in a type and what each is in an instance). The join of two is the union of the
//! generics and the join of the heads.
//!
//! A join is an `and`: what is joined is both, and where it cannot be both
//! it is the error. A type may be one head `or` another too
//! ([`Quotient::either`]): it is joined case by case, each case as any type
//! is, and is the cases that are both. No join makes an `or`: one is what is
//! declared, as a function that is several is.
//!
//! A type is one layer deep: what is at a place of its layer is a variable,
//! a part, decided after it. A generic is so too: what it is within is a
//! variable, its part ([`Name`]), and is in no type. So a type says what it
//! is, exactly, and what is of it is said of its parts.
//!
//! Where the heads are of two constructors, what is joined is no type: the
//! error ([`Broken`]). It is not made one value. It has what met as it is,
//! each head beside the others by its constructor, and is joined on as a
//! type is.
//!
//! Each of these is a join-semilattice: a union of sets, and heads joined
//! constructor by constructor. Their product is one. So the join is
//! commutative, associative and idempotent, and two joins of the same types
//! in any order are the same value, the error as well: the normal form is
//! one.
//!
//! What is one of several is the one exception, in the error alone. A type
//! is the same in any order, and so is whether there is one; but what met in
//! the error is kept as it met, and a case that one type left is not there
//! for the next: the heads in the error are by the order joined. To have it
//! by no order, the error would keep nothing of what met.
//!
//! A join reads no variable and draws none. What it leaves that needs one
//! is made one in the layer above it, `normal`, and nowhere else: several
//! variables at a place, several generics, and a generic that is one type
//! with what it is within.

mod broken;
mod function;
mod head;
mod normal;
mod reason;
mod set;
#[cfg(test)]
mod tests;

use std::fmt;

pub use broken::Broken;
pub use function::{Forall, Instance, Name};
use function::{join_layers, meet_layers};
pub use head::Head;
pub use normal::{merged, normal};
pub use reason::Reason;
pub use set::Set;

use super::*;

/// What a decided variable is: a type in normal form is one of these, and
/// nothing else ([`Quotient::normal_form`]). What reads a type variable by
/// variable reads each by this, so a kind of type is read by all of them or
/// by none.
pub enum Normal<'q, S>
where
    S: TypeSystem,
{
    /// No type.
    Error,
    /// `!`.
    Never,
    /// A generic: what it is within is what its part is.
    Name(Name),
    /// One layer.
    Layer(&'q Layer<S>),
    /// A function as it is defined.
    Function(&'q Forall<S>),
    /// An instance of a function.
    Instance(&'q Instance<S>),
    /// A generic with no part, the generic itself: what the part of a
    /// generic is where no one type is below it, with what it is one of.
    Itself { name: Name, either: Quotient<S> },
    /// The generics in the type of a function: what the variable of
    /// [`Forall::generics`] is.
    Generics {
        bound: Vec<(Name, Quotient<S>)>,
        free: Vec<Name>,
    },
    /// What each generic of a function is in an instance: what a variable
    /// of [`Instance::mapping`] is.
    Mapping(Vec<(ClassId, ClassId)>),
}

/// The generics a function binds, each with what it is one of, and those
/// free in it.
pub type Generics<S> = (Vec<(Name, Quotient<S>)>, Vec<Name>);

/// Functions that met, each as it is, and the layer they met, where one did.
pub type Met<'q, S> = (Vec<Forall<S>>, Option<&'q Layer<S>>);

/// What is joined below a variable, and what a decided variable is.
pub enum Quotient<S>
where
    S: TypeSystem,
{
    /// Above every type: what is no type, with everything that met in it.
    Error(Broken<S>),
    Is(Form<S>),
}

/// A type that is not the error.
pub struct Form<S>
where
    S: TypeSystem,
{
    names: Set<Name>,
    head: Head<S>,
}

impl<S> Quotient<S>
where
    S: TypeSystem,
{
    /// `!`: below every type.
    pub fn never() -> Self {
        Self::of(Set::new(), Head::Bottom)
    }

    /// The generic `name`.
    pub fn of_name(name: Name) -> Self {
        Self::of(Set::one(name), Head::Bottom)
    }

    /// One layer.
    pub fn of_layer(layer: Layer<S>) -> Self {
        Self::of(Set::new(), Head::Layer(layer))
    }

    /// A function as it is defined.
    pub fn of_forall(forall: Forall<S>) -> Self {
        Self::of(Set::new(), Head::Function(forall))
    }

    /// An instance of a function.
    pub fn of_instance(instance: Instance<S>) -> Self {
        Self::of(Set::new(), Head::Instance(instance))
    }

    /// The generics in the type of a function: `bound`, those of its own
    /// lambda, each with what it is one of, and `free`, those of a lambda it
    /// is in.
    ///
    /// # Panics
    /// What a generic is one of is the error, or of a generic.
    pub fn of_generics<B, F>(bound: B, free: F) -> Self
    where
        B: IntoIterator<Item = (Name, Self)>,
        F: IntoIterator<Item = Name>,
    {
        let bound = bound.into_iter().map(|(name, either)| {
            let Self::Is(Form { names, head }) = either else {
                panic!("the error is no case");
            };
            assert!(names.is_empty(), "a generic is no case");
            (name, head)
        });
        let head = Head::Generics {
            bound: bound.collect(),
            free: free.into_iter().collect(),
        };
        Self::of(Set::new(), head)
    }

    /// The generics bound, each with what it is one of, and those free in
    /// the type of a function, where this is that.
    pub fn as_generics(&self) -> Option<Generics<S>> {
        match self.alone() {
            Some(Head::Generics { bound, free }) => Some((
                bound
                    .iter()
                    .map(|(name, either)| (*name, Self::of(Set::new(), either.clone())))
                    .collect(),
                free.iter().copied().collect(),
            )),
            _ => None,
        }
    }

    /// What each generic of a function is in an instance of it: each pair
    /// the part of a generic, and the variable the instance has for it.
    pub fn of_mapping<I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (ClassId, ClassId)>,
    {
        Self::of(Set::new(), Head::Mapping(pairs.into_iter().collect()))
    }

    /// The pairs of a mapping, where this is one.
    pub fn as_mapping(&self) -> Option<Vec<(ClassId, ClassId)>> {
        match self.alone() {
            Some(Head::Mapping(pairs)) => Some(pairs.iter().copied().collect()),
            _ => None,
        }
    }

    /// The generic `name` with no part, that is one of the cases `either`
    /// is: what the part of a generic is where no one type is below it. `!`
    /// where nothing says which it may be.
    ///
    /// # Panics
    /// `either` is the error, or of a generic: neither is a case.
    pub fn of_generic(name: Name, either: Self) -> Self {
        let Self::Is(Form { names, head }) = either else {
            panic!("the error is no case");
        };
        assert!(names.is_empty(), "a generic is no case");
        let head = Head::Generic {
            name,
            either: Box::new(head),
        };
        Self::of(Set::new(), head)
    }

    #[cfg(test)]
    /// One of `each`, `or`: the cases of all of them, none a default. The
    /// error is no case; `!` where one of them is `!`, which says nothing.
    ///
    /// # Panics
    /// One of `each` is of a generic: a generic is no case. None of `each`
    /// is a case: what is one of nothing is not said so.
    pub fn either<I>(each: I) -> Self
    where
        I: IntoIterator<Item = Self>,
    {
        Self::either_marked(each.into_iter().map(|one| (one, false)))
    }

    /// One of `each`, each with whether it is a default.
    ///
    /// # Panics
    /// As [`either`](Self::either).
    pub fn either_marked<I>(each: I) -> Self
    where
        I: IntoIterator<Item = (Self, bool)>,
    {
        let mut heads: Vec<(Head<S>, bool)> = Vec::new();
        for (one, is_default) in each {
            match one {
                Self::Error(_) => {}
                Self::Is(form) => {
                    assert!(form.names.is_empty(), "a generic is no case");
                    if matches!(form.head, Head::Bottom) {
                        return Self::never();
                    }
                    heads.push((form.head, is_default));
                }
            }
        }
        let Some(head) = Head::either(heads) else {
            panic!("what is one of no case");
        };
        Self::of(Set::new(), head)
    }

    /// The case this is by default, where it is one of several, no generic,
    /// and one of them alone is the default.
    pub fn default_case(&self) -> Option<Self> {
        let default = self.alone()?.default_case()?;
        Some(Self::of(Set::new(), default.clone()))
    }

    /// This with each case it is one of made `to` of it, a default where it
    /// was: `to` of this, where it is not one of several.
    pub fn map_cases<F>(&self, mut to: F) -> Self
    where
        F: FnMut(Self) -> Self,
    {
        if !self.is_several() {
            return to(self.clone());
        }
        let head = self.alone().and_then(|head| {
            head.map_cases(|case| match to(Self::of(Set::new(), case)) {
                Self::Is(form) => form.head,
                Self::Error(_) => Head::Bottom,
            })
        });
        head.map_or_else(Self::never, |head| Self::of(Set::new(), head))
    }

    /// The cases this is one of, each a type: itself, where it is not one
    /// of several, or a generic is joined with it.
    pub fn cases(&self) -> Vec<Self> {
        match self.alone() {
            Some(head) => head
                .cases()
                .iter()
                .map(|case| Self::of(Set::new(), case.clone()))
                .collect(),
            None => vec![self.clone()],
        }
    }

    /// The cases this is one of, each with whether it is a default: itself,
    /// and none, where it is not one of several, or a generic is joined
    /// with it.
    pub fn marked(&self) -> Vec<(Self, bool)> {
        match self.alone() {
            Some(head) => head
                .marked()
                .into_iter()
                .map(|(case, is_default)| (Self::of(Set::new(), case), is_default))
                .collect(),
            None => vec![(self.clone(), false)],
        }
    }

    /// Whether this is one of several cases, and no generic: what a generic
    /// is joined with is what the generic is within, one of several or not.
    pub fn is_several(&self) -> bool {
        matches!(self.alone(), Some(Head::Either { .. }))
    }

    /// The error, for one reason.
    pub fn error(reason: Reason) -> Self {
        Self::Error(Broken::of_reason(reason))
    }

    /// Whether this is the error.
    pub fn is_error(&self) -> bool {
        matches!(self, Self::Error(_))
    }

    /// What is no type, where this is the error.
    pub fn broken(&self) -> Option<&Broken<S>> {
        match self {
            Self::Error(broken) => Some(broken),
            Self::Is(_) => None,
        }
    }

    /// The type of these two.
    fn of(names: Set<Name>, head: Head<S>) -> Self {
        Self::Is(Form { names, head })
    }

    /// The least type above both. What is no type is above every type, and
    /// keeps what met: two types of two constructors are the error with both
    /// heads, whichever of them were joined first.
    pub fn join(self, other: &Self) -> Self {
        let (a, b) = match (self, other) {
            (Self::Error(a), Self::Error(b)) => return Self::Error(a.join(b)),
            (Self::Error(a), Self::Is(b)) => {
                return Self::Error(a.with(&b.names, &b.head));
            }
            (Self::Is(a), Self::Error(b)) => {
                return Self::Error(b.clone().with(&a.names, &a.head));
            }
            (Self::Is(a), Self::Is(b)) => (a, b),
        };
        let Some(head) = a.head.clone().join(&b.head) else {
            let broken = Broken::of(a.names, &a.head);
            return Self::Error(broken.with(&b.names, &b.head));
        };
        Self::of(a.names.union(&b.names), head)
    }

    /// Whether this is what [`meet`](Self::meet) is said of: the error, `!`,
    /// or a layer, as an instance of a function is, and no generic.
    pub fn is_met_as_layer(&self) -> bool {
        self.is_error() || self.is_never() || self.as_shape().is_some()
    }

    /// The greatest type below both, where both are the error, `!` or a
    /// layer ([`is_met_as_layer`](Self::is_met_as_layer)): the error is above
    /// every type, so it is the other; `!` is below every type; two layers of
    /// one constructor are met as the constructor says. An instance is met as
    /// its layer. Nothing where they are layers of two constructors: `!` is
    /// below both, and no type that could be is.
    ///
    /// The solver joins and nothing else: this is the model's, for a variable
    /// that what is above it says what it is, nothing being below it.
    ///
    /// # Panics
    /// Either is another type.
    pub fn meet(&self, other: &Self) -> Option<Self> {
        assert!(
            self.is_met_as_layer() && other.is_met_as_layer(),
            "what is met is the error, `!` or a layer"
        );
        match (self, other) {
            (Self::Error(_), met) | (met, Self::Error(_)) => Some(met.clone()),
            _ if self.is_never() || other.is_never() => Some(Self::never()),
            _ => {
                let (Some(layer), Some(other)) = (self.as_shape(), other.as_shape()) else {
                    unreachable!("each is a layer");
                };
                meet_layers(layer, other).map(Self::of_layer)
            }
        }
    }

    /// Whether this is `!`: no generic, and nothing known.
    pub fn is_never(&self) -> bool {
        matches!(self.alone(), Some(Head::Bottom))
    }

    /// The head, where no generic is joined with it.
    fn alone(&self) -> Option<&Head<S>> {
        match self {
            Self::Is(form) if form.names.is_empty() => Some(&form.head),
            Self::Error(_) | Self::Is(_) => None,
        }
    }

    /// The layer this is, where it is one layer and no generic.
    pub fn as_layer(&self) -> Option<&Layer<S>> {
        match self.alone() {
            Some(Head::Layer(layer)) => Some(layer),
            _ => None,
        }
    }

    /// The layer this is as a shape, where it is a layer or an instance of a
    /// function, which is one, and no generic: what is read of it place by
    /// place.
    pub fn as_shape(&self) -> Option<&Layer<S>> {
        match self.alone() {
            Some(Head::Layer(layer)) => Some(layer),
            Some(Head::Instance(instance)) => Some(&instance.layer),
            _ => None,
        }
    }

    /// The function this is, where it is one as it is defined, and no
    /// generic.
    pub fn as_forall(&self) -> Option<&Forall<S>> {
        match self.alone() {
            Some(Head::Function(forall)) => Some(forall),
            _ => None,
        }
    }

    /// The functions that met in this, and the layer they met, where it is
    /// that and no generic.
    pub fn as_met(&self) -> Option<Met<'_, S>> {
        match self.alone() {
            Some(Head::Met { schemes, used }) => {
                Some((schemes.iter().cloned().collect(), used.as_ref()))
            }
            _ => None,
        }
    }

    /// The instance this is, where it is one and no generic.
    pub fn as_instance(&self) -> Option<&Instance<S>> {
        match self.alone() {
            Some(Head::Instance(instance)) => Some(instance),
            _ => None,
        }
    }

    /// The layer of the head, whatever generics are joined with it: the
    /// layer, or that of the function. None where it is one of several.
    pub fn head_layer(&self) -> Option<&Layer<S>> {
        match self {
            Self::Is(form) => form.head.layer(),
            Self::Error(_) => None,
        }
    }

    /// This with `layer` as the layer of its head, the generics joined with
    /// it and whatever else its head has as they are.
    ///
    /// # Panics
    /// The head of this has no layer.
    pub fn with_head_layer(&self, layer: Layer<S>) -> Self {
        let Self::Is(form) = self else {
            panic!("the error has no head");
        };
        let Some(head) = form.head.with_layer(layer) else {
            panic!("the head is no layer");
        };
        Self::of(form.names.clone(), head)
    }

    /// This, and `then` where a variable is it: each pair a variable and
    /// one that is to be above it, drawn where a tie is decided as this.
    ///
    /// # Panics
    /// This is the error, `!`, or one of several: nothing holds of them.
    pub fn then<I>(self, then: I) -> Self
    where
        I: IntoIterator<Item = (ClassId, ClassId)>,
    {
        let Self::Is(Form { names, head }) = self else {
            panic!("nothing holds of the error");
        };
        assert!(
            !matches!(head, Head::Bottom | Head::Either { .. }),
            "what holds is said of one head"
        );
        Self::of(names, Head::then(head, then.into_iter().collect()))
    }

    /// What holds where a variable is this: each pair a variable and one
    /// that is to be above it. Nothing where a generic is joined with it.
    pub fn consequents(&self) -> Vec<(ClassId, ClassId)> {
        self.alone()
            .map_or(Vec::new(), |head| head.consequents().1.to_vec())
    }

    /// This without what holds where a variable is it.
    pub fn without_consequents(&self) -> Self {
        match self.alone() {
            Some(head) => Self::of(Set::new(), head.consequents().0.clone()),
            None => self.clone(),
        }
    }

    /// The generics joined in this.
    pub fn names(&self) -> impl Iterator<Item = Name> + '_ {
        let names = match self {
            Self::Is(form) => Some(form.names.iter().copied()),
            Self::Error(_) => None,
        };
        names.into_iter().flatten()
    }

    /// What is joined with the generics: this without them.
    pub fn concrete(&self) -> Self {
        match self {
            Self::Is(form) => Self::of(Set::new(), form.head.clone()),
            Self::Error(broken) => Self::Error(broken.clone()),
        }
    }

    /// The generic this is and what it is one of, where it is a generic
    /// with no part.
    pub fn as_generic(&self) -> Option<(Name, Self)> {
        match self {
            Self::Is(Form {
                head: Head::Generic { name, either },
                ..
            }) => Some((*name, Self::of(Set::new(), (**either).clone()))),
            _ => None,
        }
    }

    /// What this is, where it is what a variable is decided as.
    ///
    /// # Panics
    /// This is no type in normal form: a generic beside a type or another
    /// generic, a function beside what it met, one of several, or a type
    /// with what holds where a variable is it.
    pub fn normal_form(&self) -> Normal<'_, S> {
        let form = match self {
            Self::Error(_) => return Normal::Error,
            Self::Is(form) => form,
        };
        let alone = |either: &Head<S>| Self::of(Set::new(), either.clone());
        match (form.names.as_slice(), &form.head) {
            ([], Head::Bottom) => Normal::Never,
            ([name], Head::Bottom) => Normal::Name(*name),
            ([], Head::Layer(layer)) => Normal::Layer(layer),
            ([], Head::Function(forall)) => Normal::Function(forall),
            ([], Head::Instance(instance)) => Normal::Instance(instance),
            ([], Head::Generic { name, either }) => Normal::Itself {
                name: *name,
                either: alone(either),
            },
            ([], Head::Generics { bound, free }) => Normal::Generics {
                bound: bound
                    .iter()
                    .map(|(name, either)| (*name, alone(either)))
                    .collect(),
                free: free.iter().copied().collect(),
            },
            ([], Head::Mapping(pairs)) => Normal::Mapping(pairs.iter().copied().collect()),
            ([], Head::Met { .. } | Head::Then { .. } | Head::Either { .. }) | ([_, ..], _) => {
                panic!("what a variable is decided as is a type in normal form")
            }
        }
    }

    /// The parts of what this is: what each generic joined in it is within,
    /// and the parts of its head.
    pub fn parts(&self) -> Vec<ClassId> {
        let Self::Is(form) = self else {
            return Vec::new();
        };
        let mut parts: Vec<ClassId> = form.names.iter().map(|name| name.part).collect();
        form.head.parts(&mut parts);
        parts
    }
}

impl<S> SemiLatticeJoin<Lift<S>> for Quotient<S>
where
    S: TypeSystem,
{
    fn join(self, other: &Self, (): &()) -> Self {
        Quotient::join(self, other)
    }
}

impl<S> Clone for Quotient<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Error(broken) => Self::Error(broken.clone()),
            Self::Is(form) => Self::Is(Form {
                names: form.names.clone(),
                head: form.head.clone(),
            }),
        }
    }
}

impl<S> PartialEq for Quotient<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Error(a), Self::Error(b)) => a == b,
            (Self::Is(a), Self::Is(b)) => a.names == b.names && a.head == b.head,
            _ => false,
        }
    }
}

impl<S> fmt::Debug for Quotient<S>
where
    S: TypeSystem,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Error(broken) => broken.fmt(f),
            Self::Is(form) => f
                .debug_struct("Quotient")
                .field("names", &form.names)
                .field("head", &form.head)
                .finish(),
        }
    }
}

//! What is joined below a variable, and what a decided variable is: a type
//! in its normal form, so that a join of any types and generics is one value
//! however it was joined, and no join is a case of its own.
//!
//! A type is two things: the generics joined, and its head (`!`, one layer,
//! a function, an instance of a function, a generic with no part, or the
//! generics a function binds). The join of two is the union of the generics
//! and the join of the heads.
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
pub use head::Head;
pub use normal::{merged, normal};
pub use reason::Reason;
pub use set::Set;

use super::*;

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

    /// The functions `each`, joined into one. The error where two are of
    /// two constructors.
    pub fn of_functions<I>(each: I) -> Self
    where
        I: IntoIterator<Item = Forall<S>>,
    {
        let mut made = Self::never();
        for forall in each {
            let one = Self::of(Set::new(), Head::Function(forall));
            made = made.join(&one);
        }
        made
    }

    /// An instance of a function.
    pub fn of_instance(instance: Instance) -> Self {
        Self::of(Set::new(), Head::Instance(instance))
    }

    /// The instance this is, where it is one and no generic.
    pub fn as_instance(&self) -> Option<&Instance> {
        match self {
            Self::Is(form) if form.names.is_empty() => match &form.head {
                Head::Instance(instance) => Some(instance),
                _ => None,
            },
            Self::Error(_) | Self::Is(_) => None,
        }
    }

    /// The generics `names`, as what a function binds.
    pub fn of_binds<I>(names: I) -> Self
    where
        I: IntoIterator<Item = Name>,
    {
        Self::of(Set::new(), Head::Binds(names.into_iter().collect()))
    }

    /// The generics this is, where it is what a function binds: none
    /// otherwise.
    pub fn binds(&self) -> Vec<Name> {
        match self {
            Self::Is(Form {
                head: Head::Binds(names),
                ..
            }) => names.iter().copied().collect(),
            _ => Vec::new(),
        }
    }

    /// The generic `name` with no part, of the heads of `domain`: what the
    /// part of a generic is where nothing is below it.
    pub fn of_generic(name: Name, domain: Domain<S>) -> Self {
        Self::of(Set::new(), Head::Generic { name, domain })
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

    /// Each reason a check or a rule gave that this is the error.
    pub fn reasons(&self) -> impl Iterator<Item = &Reason> + '_ {
        self.broken().into_iter().flat_map(Broken::reasons)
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

    /// Whether this is `!`: no generic, and nothing known.
    pub fn is_never(&self) -> bool {
        matches!(self, Self::Is(form) if form.names.is_empty() && matches!(form.head, Head::Bottom))
    }

    /// Whether a generic is joined in this.
    pub fn is_generic(&self) -> bool {
        matches!(self, Self::Is(form) if !form.names.is_empty())
    }

    /// The layer this is, where it is one layer and no generic.
    pub fn as_layer(&self) -> Option<&Layer<S>> {
        match self {
            Self::Is(form) if form.names.is_empty() => match &form.head {
                Head::Layer(layer) => Some(layer),
                Head::Bottom
                | Head::Function(_)
                | Head::Instance(_)
                | Head::Generic { .. }
                | Head::Binds(_) => None,
            },
            Self::Error(_) | Self::Is(_) => None,
        }
    }

    /// The function this is, where it is one and no generic.
    pub fn as_function(&self) -> Option<&Forall<S>> {
        match self {
            Self::Is(form) if form.names.is_empty() => match &form.head {
                Head::Function(forall) => Some(forall),
                Head::Bottom
                | Head::Layer(_)
                | Head::Instance(_)
                | Head::Generic { .. }
                | Head::Binds(_) => None,
            },
            Self::Error(_) | Self::Is(_) => None,
        }
    }

    /// The layer of the head, whatever generics are joined with it: the one
    /// layer, or the layer of the function.
    pub fn head_layer(&self) -> Option<&Layer<S>> {
        match self {
            Self::Is(form) => match &form.head {
                Head::Layer(layer) => Some(layer),
                Head::Function(forall) => Some(&forall.layer),
                Head::Bottom | Head::Instance(_) | Head::Generic { .. } | Head::Binds(_) => None,
            },
            Self::Error(_) => None,
        }
    }

    /// This with `layer` as the layer of its head, the generics and what a
    /// function binds as they are.
    ///
    /// # Panics
    /// This has no layer in its head.
    pub fn with_head_layer(&self, layer: Layer<S>) -> Self {
        let Self::Is(form) = self else {
            panic!("the error has no head");
        };
        let head = match &form.head {
            Head::Layer(_) => Head::Layer(layer),
            Head::Function(forall) => Head::Function(Forall {
                binds: forall.binds.clone(),
                layer,
            }),
            Head::Bottom => panic!("`!` has no layer"),
            Head::Generic { .. } => panic!("a generic has no layer"),
            Head::Binds(_) => panic!("what a function binds has no layer"),
            Head::Instance(_) => panic!("an instance has no layer of its own"),
        };
        Self::Is(Form {
            names: form.names.clone(),
            head,
        })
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

    /// The generic this is, and its domain, where it is one with no part.
    pub fn as_generic(&self) -> Option<(Name, &Domain<S>)> {
        match self {
            Self::Is(Form {
                head: Head::Generic { name, domain },
                ..
            }) => Some((*name, domain)),
            _ => None,
        }
    }

    /// The parts of what this is: the variables at the places of its layer,
    /// what its function binds, what each generic joined in it is within,
    /// of the generics a function binds, what each is within, and, of an
    /// instance, the function and each variable of the instance.
    pub fn parts(&self) -> Vec<ClassId> {
        let of_head: Vec<ClassId> = match self {
            Self::Is(Form {
                head: Head::Function(forall),
                ..
            }) => forall.binds.iter().collect(),
            Self::Is(Form {
                head: Head::Binds(names),
                ..
            }) => names.iter().map(|name| name.part).collect(),
            Self::Is(Form {
                head: Head::Instance(instance),
                ..
            }) => instance
                .of
                .iter()
                .chain(instance.mapping.iter().map(|(_, taken)| *taken))
                .collect(),
            _ => Vec::new(),
        };
        self.head_layer()
            .into_iter()
            .flat_map(|layer| layer.places.values().flat_map(Vars::iter))
            .chain(self.names().map(|name| name.part))
            .chain(of_head)
            .collect()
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
    RangeOf<S>: fmt::Debug,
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

//! What is joined below a variable, and what a decided variable is: a type
//! in its normal form, so that a join of any types and generics, and what
//! the generics are within, is one value however it was joined, and no join
//! is a case of its own.
//!
//! A type is three things: the generics joined, its head (`!`, one layer,
//! or functions of generics beside the layer of the functions of none), and
//! its bounds (what each generic is within). The join of two is the union of
//! the generics, the join of the heads, and the bounds met generic by
//! generic.
//!
//! Where the heads are of two constructors, or a generic is within no type,
//! what is joined is no type: the error ([`Broken`]). It is not made one
//! value. It has what met as it is, each head beside the others by its
//! constructor, and is joined on as a type is.
//!
//! Each of these is a join-semilattice: a union of sets, heads joined
//! constructor by constructor, a map whose values are met key by key. Their
//! product is one. So the join is commutative, associative and idempotent,
//! and two joins of the same types in any order are the same value, the
//! error as well: the normal form is one.

mod bounds;
mod broken;
mod function;
mod head;
mod reason;
mod set;
#[cfg(test)]
mod tests;

use std::fmt;

pub use bounds::Bounds;
pub use broken::Broken;
pub use function::{Forall, Name};
pub use head::Head;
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

/// Functions of generics, as a type has them: the layer of the functions of
/// no generic joined with them, where there is one, and the functions of
/// generics.
pub type Functions<'q, S> = (Option<&'q Layer<S>>, &'q Set<Forall<S>>);

/// A type that is not the error.
pub struct Form<S>
where
    S: TypeSystem,
{
    names: Set<Name>,
    head: Head<S>,
    bounds: Bounds<S>,
}

impl<S> Quotient<S>
where
    S: TypeSystem,
{
    /// `!`: below every type.
    pub fn never() -> Self {
        Self::of(Set::new(), Head::Bottom, Bounds::none())
    }

    /// The generic `name`.
    pub fn of_name(name: Name) -> Self {
        Self::of(Set::one(name), Head::Bottom, Bounds::none())
    }

    /// One layer.
    pub fn of_layer(layer: Layer<S>) -> Self {
        Self::of(Set::new(), Head::Layer(layer), Bounds::none())
    }

    /// The functions `each`, joined: a function of no generic is its layer.
    /// The error where two are of two constructors.
    pub fn of_functions<I>(each: I) -> Self
    where
        I: IntoIterator<Item = Forall<S>>,
    {
        let mut made = Self::never();
        for forall in each {
            let one = if forall.binders.is_empty() {
                Self::of_layer(forall.layer)
            } else {
                let generic = Set::one(forall);
                let head = Head::Functions {
                    layer: None,
                    generic,
                };
                Self::of(Set::new(), head, Bounds::none())
            };
            made = made.join(&one);
        }
        made
    }

    /// That the generic `name` is within `domain`.
    pub fn of_bound(name: Name, domain: Domain<S>) -> Self {
        Self::of(Set::new(), Head::Bottom, Bounds::one(name, domain))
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

    /// The type of these three: the error where a generic is within no
    /// type.
    fn of(names: Set<Name>, head: Head<S>, bounds: Bounds<S>) -> Self {
        if bounds.is_empty_bound() {
            return Self::Error(Broken::of(names, &head, bounds));
        }
        Self::Is(Form {
            names,
            head,
            bounds,
        })
    }

    /// The least type above both. What is no type is above every type, and
    /// keeps what met: two types of two constructors are the error with both
    /// heads, whichever of them were joined first.
    pub fn join(self, other: &Self) -> Self {
        let (a, b) = match (self, other) {
            (Self::Error(a), Self::Error(b)) => return Self::Error(a.join(b)),
            (Self::Error(a), Self::Is(b)) => {
                return Self::Error(a.with(&b.names, &b.head, &b.bounds));
            }
            (Self::Is(a), Self::Error(b)) => {
                return Self::Error(b.clone().with(&a.names, &a.head, &a.bounds));
            }
            (Self::Is(a), Self::Is(b)) => (a, b),
        };
        let Some(head) = a.head.clone().join(&b.head) else {
            let broken = Broken::of(a.names, &a.head, a.bounds);
            return Self::Error(broken.with(&b.names, &b.head, &b.bounds));
        };
        Self::of(a.names.union(&b.names), head, a.bounds.join(&b.bounds))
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
                Head::Bottom | Head::Functions { .. } => None,
            },
            Self::Error(_) | Self::Is(_) => None,
        }
    }

    /// The functions of generics this is, with the layer of the functions
    /// of none joined with them, where it is that and no generic.
    pub fn as_functions(&self) -> Option<Functions<'_, S>> {
        match self {
            Self::Is(form) if form.names.is_empty() => match &form.head {
                Head::Functions { layer, generic } => Some((layer.as_ref(), generic)),
                Head::Bottom | Head::Layer(_) => None,
            },
            Self::Error(_) | Self::Is(_) => None,
        }
    }

    /// The layer of the head, whatever generics are joined with it: the one
    /// layer, or the layer of the functions of no generic.
    pub fn head_layer(&self) -> Option<&Layer<S>> {
        match self {
            Self::Is(form) => match &form.head {
                Head::Layer(layer) => Some(layer),
                Head::Functions { layer, .. } => layer.as_ref(),
                Head::Bottom => None,
            },
            Self::Error(_) => None,
        }
    }

    /// This with `layer` as the layer of its head, the generics, their
    /// bounds and the functions of generics as they are.
    ///
    /// # Panics
    /// This has no layer in its head.
    pub fn with_head_layer(&self, layer: Layer<S>) -> Self {
        let Self::Is(form) = self else {
            panic!("the error has no head");
        };
        let head = match &form.head {
            Head::Layer(_) => Head::Layer(layer),
            Head::Functions { generic, .. } => Head::Functions {
                layer: Some(layer),
                generic: generic.clone(),
            },
            Head::Bottom => panic!("`!` has no layer"),
        };
        Self::Is(Form {
            names: form.names.clone(),
            head,
            bounds: form.bounds.clone(),
        })
    }

    /// Every layer of the head: the layer, and the layer of each function
    /// of generics.
    pub fn head_layers(&self) -> Vec<&Layer<S>> {
        let generic = match self {
            Self::Is(Form {
                head: Head::Functions { generic, .. },
                ..
            }) => Some(generic),
            _ => None,
        };
        self.head_layer()
            .into_iter()
            .chain(
                generic
                    .into_iter()
                    .flat_map(|generic| generic.iter().map(|forall| &forall.layer)),
            )
            .collect()
    }

    /// The generics joined in this.
    pub fn names(&self) -> impl Iterator<Item = Name> + '_ {
        let names = match self {
            Self::Is(form) => Some(form.names.iter().copied()),
            Self::Error(_) => None,
        };
        names.into_iter().flatten()
    }

    /// What is joined with the generics: this without them and their
    /// bounds.
    pub fn concrete(&self) -> Self {
        match self {
            Self::Is(form) => Self::of(Set::new(), form.head.clone(), Bounds::none()),
            Self::Error(broken) => Self::Error(broken.clone()),
        }
    }

    /// What every generic of this is within: the meet of their bounds.
    pub fn bound(&self) -> Domain<S> {
        let mut met = Domain::Any;
        for name in self.names() {
            if let Self::Is(form) = self
                && let Some(within) = form.bounds.of(name)
            {
                met = meet_of(met, within);
            }
        }
        met
    }

    /// What `name` is said to be within in this, whether or not `name` is
    /// joined in it.
    pub fn bounds_of(&self, name: Name) -> Option<(Name, &Domain<S>)> {
        match self {
            Self::Is(form) => form.bounds.of(name).map(|domain| (name, domain)),
            Self::Error(_) => None,
        }
    }

    /// Each generic of this, with what it is within where anything is said.
    pub fn bounds(&self) -> Vec<(Name, Option<&Domain<S>>)> {
        match self {
            Self::Is(form) => form
                .names
                .iter()
                .map(|name| (*name, form.bounds.of(*name)))
                .collect(),
            Self::Error(_) => Vec::new(),
        }
    }

    /// The variables at the places of what this is: of its layer, and of
    /// each function of generics.
    pub fn parts(&self) -> Vec<ClassId> {
        self.head_layers()
            .into_iter()
            .flat_map(|layer| layer.places.values().flat_map(Vars::iter))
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
                bounds: form.bounds.clone(),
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
            (Self::Is(a), Self::Is(b)) => {
                a.names == b.names && a.head == b.head && a.bounds == b.bounds
            }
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
                .field("bounds", &form.bounds)
                .finish(),
        }
    }
}

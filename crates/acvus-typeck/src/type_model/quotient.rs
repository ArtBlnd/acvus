//! What is joined below a variable: `!`, a layer, a generic, a function
//! of generics, or the error; and how two are joined.

use std::collections::BTreeSet;
use std::fmt;

use super::*;

/// The name of a generic: what the AST gives a parameter whose type is not
/// written. `|x| ..` is `|x: T| ..`, and `T` is a type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Name(pub u32);

/// What a variable is that a generic has reached: the generics it is the
/// join of, with a type that is joined with them, and what they are bound
/// by where they are.
///
/// A group with a generic below it is not decided until it has grown to the
/// top of its line: everything the generic reaches is one group, and what is
/// said of it anywhere is in one quotient. That quotient is what a use of
/// the function reads, and what a cursor over a variable of the body shows.
pub struct Generic<S>
where
    S: TypeSystem,
{
    /// The generics joined.
    pub names: BTreeSet<Name>,
    /// The type joined with them: `!` where none is.
    pub concrete: Box<Quotient<S>>,
    /// What they are bound by: every domain met above, all of which hold.
    pub bound: Domain<S>,
    /// The where clauses met above, all of which hold. `Subject::This` is
    /// this quotient's group.
    pub wheres: Vec<Clause<S>>,
    /// Variables known to be of this group: those the where clauses were
    /// drawn above. A use of the function copies them as one.
    pub members: Vec<ClassId>,
}

impl<S> Clone for Generic<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            names: self.names.clone(),
            concrete: self.concrete.clone(),
            bound: self.bound.clone(),
            wheres: self.wheres.clone(),
            members: self.members.clone(),
        }
    }
}

impl<S> PartialEq for Generic<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.names == other.names
            && self.concrete == other.concrete
            && self.bound == other.bound
            && self.wheres == other.wheres
            && self.members == other.members
    }
}

/// A function of generics, `∀ T… . layer`: the generics it binds, each with
/// the parameter variable it is the type of, and its layer.
pub struct Forall<S>
where
    S: TypeSystem,
{
    pub binders: Vec<(Name, ClassId)>,
    pub layer: Layer<S>,
}

impl<S> Clone for Forall<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            binders: self.binders.clone(),
            layer: self.layer.clone(),
        }
    }
}

impl<S> PartialEq for Forall<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.binders == other.binders && self.layer == other.layer
    }
}

/// What is joined below a variable, and what a decided variable is.
pub enum Quotient<S>
where
    S: TypeSystem,
{
    /// `!`: below every type.
    Never,
    /// One layer of a constructor.
    Is(Layer<S>),
    /// What a generic has reached.
    Generic(Generic<S>),
    /// A function of generics.
    Forall(Forall<S>),
    /// What a use of a function of generics gathers before it copies the
    /// function's boundary.
    Boundary(Boundary<S>),
    /// A use's copy of a function's boundary: each variable of the function
    /// that is of a generic, and the variable that is it at the use.
    Copied(Vec<(ClassId, ClassId)>),
    /// Above every type: what two constructors are together.
    Error,
}

impl<S> Quotient<S>
where
    S: TypeSystem,
{
    /// The generic `name`, with nothing joined and nothing bounding it.
    pub fn generic(name: Name) -> Self {
        Self::Generic(Generic {
            names: BTreeSet::from([name]),
            concrete: Box::new(Self::Never),
            bound: Domain::Any,
            wheres: Vec::new(),
            members: Vec::new(),
        })
    }
}

impl<S> Clone for Quotient<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Never => Self::Never,
            Self::Is(layer) => Self::Is(layer.clone()),
            Self::Generic(generic) => Self::Generic(generic.clone()),
            Self::Forall(forall) => Self::Forall(forall.clone()),
            Self::Boundary(boundary) => Self::Boundary(boundary.clone()),
            Self::Copied(map) => Self::Copied(map.clone()),
            Self::Error => Self::Error,
        }
    }
}

impl<S> PartialEq for Quotient<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Never, Self::Never) | (Self::Error, Self::Error) => true,
            (Self::Is(a), Self::Is(b)) => a == b,
            (Self::Generic(a), Self::Generic(b)) => a == b,
            (Self::Forall(a), Self::Forall(b)) => a == b,
            (Self::Boundary(a), Self::Boundary(b)) => a == b,
            (Self::Copied(a), Self::Copied(b)) => a == b,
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
            Self::Never => f.write_str("Never"),
            Self::Is(layer) => f.debug_tuple("Is").field(layer).finish(),
            Self::Generic(generic) => f
                .debug_struct("Generic")
                .field("names", &generic.names)
                .field("concrete", &generic.concrete)
                .field("bound", &generic.bound)
                .field("wheres", &generic.wheres)
                .field("members", &generic.members)
                .finish(),
            Self::Forall(forall) => f
                .debug_struct("Forall")
                .field("binders", &forall.binders)
                .field("layer", &forall.layer)
                .finish(),
            Self::Boundary(boundary) => boundary.fmt(f),
            Self::Copied(map) => f.debug_tuple("Copied").field(map).finish(),
            Self::Error => f.write_str("Error"),
        }
    }
}

impl<S> SemiLatticeJoin<Lift<S>> for Quotient<S>
where
    S: TypeSystem,
{
    fn join<D>(self, other: &Self, draw: &mut D, (): &()) -> Self
    where
        D: Draw<Lift<S>>,
    {
        match (self, other) {
            (Self::Error, _) | (_, Self::Error) => Self::Error,
            (Self::Never, other) => other.clone(),
            (this, Self::Never) => this,
            // Generics joined: their names, what is joined with them, and
            // every bound of each, all of which hold.
            (Self::Generic(a), Self::Generic(b)) => {
                let concrete = (*a.concrete).join(&b.concrete, draw, &());
                let bound = a.bound.meet(&b.bound, draw, &());
                let mut wheres = a.wheres;
                wheres.extend(b.wheres.iter().cloned());
                let mut members = a.members;
                for member in &b.members {
                    if !members.contains(member) {
                        members.push(*member);
                    }
                }
                generic(
                    a.names.union(&b.names).copied().collect(),
                    concrete,
                    bound,
                    wheres,
                    members,
                )
            }
            (Self::Generic(a), Self::Is(_)) => {
                let concrete = (*a.concrete).join(other, draw, &());
                generic(a.names, concrete, a.bound, a.wheres, a.members)
            }
            (this @ Self::Is(_), Self::Generic(b)) => {
                let concrete = (*b.concrete).clone().join(&this, draw, &());
                generic(
                    b.names.clone(),
                    concrete,
                    b.bound.clone(),
                    b.wheres.clone(),
                    b.members.clone(),
                )
            }
            // One function of generics is what it is. Two are not joined yet:
            // a function joined with a function is the set of both, which is
            // not said here.
            // What a use gathers: one group once.
            (Self::Boundary(mut a), Self::Boundary(b)) => {
                for described in &b.described {
                    a.add(described);
                }
                Self::Boundary(a)
            }
            (Self::Copied(a), Self::Copied(b)) if a == *b => Self::Copied(a),
            (Self::Boundary(_) | Self::Copied(_), _) | (_, Self::Boundary(_) | Self::Copied(_)) => {
                Self::Error
            }
            (Self::Forall(a), Self::Forall(b)) if a == *b => Self::Forall(a),
            (Self::Forall(_), _) | (_, Self::Forall(_)) => Self::Error,
            (Self::Is(a), Self::Is(b)) if a.constructor == b.constructor => {
                let index = a.constructor.join(&a.index, &b.index);
                let mut places = a.places;
                for (place, vars) in &b.places {
                    places.entry(place.clone()).or_default().extend(vars);
                }
                Self::Is(Layer {
                    constructor: a.constructor,
                    index,
                    places,
                })
            }
            (Self::Is(_), Self::Is(_)) => Self::Error,
        }
    }
}

/// A generic quotient of `names` with `concrete` joined and bounded by
/// `bound`; the error where what is joined is.
pub(super) fn generic<S>(
    names: BTreeSet<Name>,
    concrete: Quotient<S>,
    bound: Domain<S>,
    wheres: Vec<Clause<S>>,
    members: Vec<ClassId>,
) -> Quotient<S>
where
    S: TypeSystem,
{
    match concrete {
        Quotient::Error => Quotient::Error,
        concrete => Quotient::Generic(Generic {
            names,
            concrete: Box::new(concrete),
            bound,
            wheres,
            members,
        }),
    }
}

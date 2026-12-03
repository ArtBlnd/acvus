//! What is joined below a variable: `!`, a layer, a generic, a function
//! of generics, or the error; and how two are joined.

use std::collections::BTreeSet;
use std::fmt;

use super::*;

/// The name of a generic: what the AST gives a parameter whose type is not
/// written. `|x| ..` is `|x: T| ..`, and `T` is a type. Its level is how
/// deep the lambda that binds it is: a variable of a shallower level may not
/// be of it (`Domain::Where`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Name {
    pub id: u32,
    pub level: u32,
}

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
    }
}

/// One function of generics, `∀ T… . layer`: the generics it binds, each
/// with the parameter variable it is the type of, and its layer. A function
/// of no generic, joined with these, is one with no binder.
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
    /// A function of generics: the set of the functions it may be, each one
    /// of them (`INITIAL_DESIGN.md` T1). Each has its own parts; they are not
    /// related to each other's, so that what one requires is not required of
    /// another at a use of it alone. All are of one constructor.
    Forall(Vec<Forall<S>>),
    /// What a use of a function of generics gathers before it copies the
    /// function's boundary.
    Boundary(Boundary<S>),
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
                .finish(),
            Self::Forall(each) => {
                let mut list = f.debug_list();
                for forall in each {
                    list.entry(&(&forall.binders, &forall.layer));
                }
                list.finish()
            }
            Self::Boundary(boundary) => boundary.fmt(f),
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
                generic(
                    a.names.union(&b.names).copied().collect(),
                    concrete,
                    bound,
                    wheres,
                )
            }
            (Self::Generic(a), Self::Is(_)) => {
                let concrete = (*a.concrete).join(other, draw, &());
                generic(a.names, concrete, a.bound, a.wheres)
            }
            (this @ Self::Is(_), Self::Generic(b)) => {
                let concrete = (*b.concrete).clone().join(&this, draw, &());
                generic(b.names.clone(), concrete, b.bound.clone(), b.wheres.clone())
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
            // A use's `k` is told of groups by `Copy` edges alone, and tells
            // nothing but by `After` edges: what it gathers never meets a
            // type (`SOLVER_GAPS.md`, G1).
            (Self::Boundary(_), _) | (_, Self::Boundary(_)) => {
                panic!("what a use gathers is joined with a type")
            }
            // Functions joined: the set of each. One function is once in it.
            // A function of no generic is one with no binder.
            (Self::Forall(mut a), Self::Forall(b)) => {
                for forall in b {
                    if !a.contains(forall) {
                        a.push(forall.clone());
                    }
                }
                functions(a)
            }
            (Self::Forall(mut a), Self::Is(layer)) => {
                let plain = Forall {
                    binders: Vec::new(),
                    layer: layer.clone(),
                };
                if !a.contains(&plain) {
                    a.push(plain);
                }
                functions(a)
            }
            (Self::Is(layer), Self::Forall(b)) => {
                let mut each = vec![Forall {
                    binders: Vec::new(),
                    layer,
                }];
                for forall in b {
                    if !each.contains(forall) {
                        each.push(forall.clone());
                    }
                }
                functions(each)
            }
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

/// The set of `each`, where all are of one constructor; the error where two
/// are not (a function of one parameter and of two).
fn functions<S>(each: Vec<Forall<S>>) -> Quotient<S>
where
    S: TypeSystem,
{
    let constructor = &each[0].layer.constructor;
    if each
        .iter()
        .all(|forall| forall.layer.constructor == *constructor)
    {
        Quotient::Forall(each)
    } else {
        Quotient::Error
    }
}

/// A generic quotient of `names` with `concrete` joined and bounded by
/// `bound`; the error where what is joined is.
pub(super) fn generic<S>(
    names: BTreeSet<Name>,
    concrete: Quotient<S>,
    bound: Domain<S>,
    wheres: Vec<Clause<S>>,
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
        }),
    }
}

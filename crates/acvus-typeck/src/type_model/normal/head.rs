//! The head of a normal form: what of a type is known, at most one
//! constructor's.

use std::fmt;

use super::*;

/// What is known of a type below its atoms: nothing (`!`), one layer of a
/// constructor that is not a function, or the set of the functions it may
/// be.
///
/// A function is never a layer here: a layer of a function's constructor is
/// the set of that one signature ([`Constructor::is_function`]). So two are
/// joined as a set whichever way they came, and a layer and a set are of two
/// kinds, the error as two constructors are. Were a function joined place by
/// place where it came as a layer and as a set where it came as a function
/// of generics, the join would depend on the order.
pub(in crate::type_model) enum Head<S>
where
    S: TypeSystem,
{
    Bottom,
    Layer(Layer<S>),
    Functions(Set<Forall<S>>),
}

impl<S> Head<S>
where
    S: TypeSystem,
{
    /// The join, or nothing where it is the error.
    pub(super) fn join(self, other: &Self) -> Option<Self> {
        match (self, other) {
            (Self::Bottom, other) => Some(other.clone()),
            (this, Self::Bottom) => Some(this),
            (Self::Layer(a), Self::Layer(b)) if a.constructor == b.constructor => {
                let index = a.constructor.join(&a.index, &b.index);
                let mut places = a.places;
                for (place, vars) in &b.places {
                    places.entry(place.clone()).or_default().extend(vars);
                }
                Some(Self::Layer(Layer {
                    constructor: a.constructor,
                    index,
                    places,
                }))
            }
            (Self::Functions(a), Self::Functions(b)) => {
                let all = a.union(b);
                let one_constructor = {
                    let mut constructors = all.iter().map(|forall| &forall.layer.constructor);
                    let first = constructors.next();
                    constructors.all(|constructor| Some(constructor) == first)
                };
                one_constructor.then_some(Self::Functions(all))
            }
            (Self::Layer(_) | Self::Functions(_), Self::Layer(_) | Self::Functions(_)) => None,
        }
    }
}

impl<S> Clone for Head<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Bottom => Self::Bottom,
            Self::Layer(layer) => Self::Layer(layer.clone()),
            Self::Functions(each) => Self::Functions(each.clone()),
        }
    }
}

impl<S> PartialEq for Head<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bottom, Self::Bottom) => true,
            (Self::Layer(a), Self::Layer(b)) => a == b,
            (Self::Functions(a), Self::Functions(b)) => a == b,
            _ => false,
        }
    }
}

impl<S> fmt::Debug for Head<S>
where
    S: TypeSystem,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bottom => f.write_str("!"),
            Self::Layer(layer) => layer.fmt(f),
            Self::Functions(each) => {
                let mut list = f.debug_list();
                for forall in each.iter() {
                    list.entry(&(&forall.binders, &forall.layer));
                }
                list.finish()
            }
        }
    }
}

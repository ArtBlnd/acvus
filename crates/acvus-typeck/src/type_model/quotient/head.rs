//! The head of a normal form: what of a type is known, at most one
//! constructor's.

use std::fmt;

use super::*;

/// What is known of a type below its atoms: nothing (`!`), one layer of a
/// constructor, or functions of generics, with the layer of the functions of
/// none joined with them.
///
/// A function of no generic is a layer, and two are joined place by place,
/// as every layer is: the places of a function are invariant, so what two
/// joined functions take and give is one type. A function of generics is
/// not joined so: its parameters are its binders, and what it is at a use is
/// not defined yet. So it is kept as it is, in a set, beside the layer of
/// the functions of no generic. Every function of no generic is in the
/// layer, however it came, so a join is one value in any order.
pub enum Head<S>
where
    S: TypeSystem,
{
    Bottom,
    Layer(Layer<S>),
    /// At least one function of generics, all of one constructor, and the
    /// layer of that constructor where a function of no generic was
    /// joined.
    Functions {
        layer: Option<Layer<S>>,
        generic: Set<Forall<S>>,
    },
}

impl<S> Head<S>
where
    S: TypeSystem,
{
    /// The join, or nothing where it is the error.
    pub(super) fn join(self, other: &Self) -> Option<Self> {
        let (layer, generic) = match (self, other.clone()) {
            (Self::Bottom, other) => return Some(other),
            (this, Self::Bottom) => return Some(this),
            (Self::Layer(a), Self::Layer(b)) => return join_layers(a, &b).map(Self::Layer),
            (Self::Layer(a), Self::Functions { layer, generic })
            | (Self::Functions { layer, generic }, Self::Layer(a)) => {
                let layer = match layer {
                    Some(b) => join_layers(a, &b)?,
                    None => a,
                };
                (Some(layer), generic)
            }
            (
                Self::Functions { layer, generic },
                Self::Functions {
                    layer: other_layer,
                    generic: other_generic,
                },
            ) => {
                let layer = match (layer, other_layer) {
                    (Some(a), Some(b)) => Some(join_layers(a, &b)?),
                    (a, None) => a,
                    (None, b) => b,
                };
                (layer, generic.union(&other_generic))
            }
        };
        let one_constructor = {
            let mut constructors = layer
                .iter()
                .map(|layer| &layer.constructor)
                .chain(generic.iter().map(|forall| &forall.layer.constructor));
            let first = constructors.next();
            constructors.all(|constructor| Some(constructor) == first)
        };
        one_constructor.then_some(Self::Functions { layer, generic })
    }
}

/// Two layers of one constructor joined: the join of the indices and the
/// places of both. Nothing where the constructors are two.
fn join_layers<S>(a: Layer<S>, b: &Layer<S>) -> Option<Layer<S>>
where
    S: TypeSystem,
{
    if a.constructor != b.constructor {
        return None;
    }
    let index = a.constructor.join(&a.index, &b.index);
    let mut places = a.places;
    for (place, vars) in &b.places {
        places.entry(place.clone()).or_default().extend(vars);
    }
    Some(Layer {
        constructor: a.constructor,
        index,
        places,
    })
}

impl<S> Clone for Head<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Bottom => Self::Bottom,
            Self::Layer(layer) => Self::Layer(layer.clone()),
            Self::Functions { layer, generic } => Self::Functions {
                layer: layer.clone(),
                generic: generic.clone(),
            },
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
            (
                Self::Functions { layer, generic },
                Self::Functions {
                    layer: other_layer,
                    generic: other_generic,
                },
            ) => layer == other_layer && generic == other_generic,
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
            Self::Functions { layer, generic } => {
                let mut list = f.debug_list();
                if let Some(layer) = layer {
                    list.entry(layer);
                }
                for forall in generic.iter() {
                    list.entry(&(&forall.binders, &forall.layer));
                }
                list.finish()
            }
        }
    }
}

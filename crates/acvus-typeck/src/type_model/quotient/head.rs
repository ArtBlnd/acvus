//! The head of a normal form: what of a type is known, at most one
//! constructor's.

use std::fmt;

use super::*;

/// What is known of a type below its atoms: nothing (`!`), one layer of a
/// constructor, or functions ([`Forall`]), with the layer that met them.
///
/// Two layers are joined place by place, as the layers of two functions
/// are: the places of a function are invariant, so what two joined
/// functions take and give is one type. A [`Forall`] is not joined so: it
/// binds its generics, and is as it is. So it is kept in a set, beside the
/// layer that met it. Where it is decided beside a layer, it is opened: an
/// instance of it is joined with the layer.
pub enum Head<S>
where
    S: TypeSystem,
{
    Bottom,
    Layer(Layer<S>),
    /// At least one [`Forall`], all of one constructor, and the layer of
    /// that constructor where one was joined.
    Functions {
        layer: Option<Layer<S>>,
        generic: Set<Forall<S>>,
    },
    /// A generic with no part: what the part of a generic is where nothing
    /// is below it, the generic `name` and nothing more, of the heads of
    /// `domain`. `name` may be another generic than the one whose part this
    /// is, where the parts of the two are one type.
    Generic {
        name: Name,
        domain: Domain<S>,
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
            // One generic with no part, of the domains of both, met; nothing
            // else is joined with one.
            (
                Self::Generic { name, domain },
                Self::Generic {
                    name: other_name,
                    domain: other_domain,
                },
            ) => {
                return (name == other_name).then(|| Self::Generic {
                    name,
                    domain: meet_of(domain, &other_domain),
                });
            }
            (Self::Generic { .. }, _) | (_, Self::Generic { .. }) => return None,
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
            Self::Generic { name, domain } => Self::Generic {
                name: *name,
                domain: domain.clone(),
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
            (
                Self::Generic { name, domain },
                Self::Generic {
                    name: other_name,
                    domain: other_domain,
                },
            ) => name == other_name && domain == other_domain,
            _ => false,
        }
    }
}

impl<S> fmt::Debug for Head<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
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
                    list.entry(&(forall.level, &forall.layer));
                }
                list.finish()
            }
            Self::Generic { name, domain } => f
                .debug_struct("Generic")
                .field("name", name)
                .field("domain", domain)
                .finish(),
        }
    }
}

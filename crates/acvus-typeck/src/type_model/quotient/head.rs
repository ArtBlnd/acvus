//! The head of a normal form: what of a type is known, at most one
//! constructor's.

use std::fmt;

use super::*;

/// What is known of a type below its atoms: nothing (`!`), one layer of a
/// constructor, a function ([`Forall`]) with the layer that met it, a
/// generic with no part, or the generics a function binds.
///
/// Two layers are joined place by place, as the layers of two functions
/// are: the places of a function are invariant, so what two joined
/// functions take and give is one type. Two [`Forall`]s are joined so too,
/// into one that binds what both do. A [`Forall`] and a layer are not: the
/// layer is what the function is used as, and is kept beside it. Where the
/// two are decided together, the function is opened: an instance of it is
/// joined with the layer.
pub enum Head<S>
where
    S: TypeSystem,
{
    Bottom,
    Layer(Layer<S>),
    /// A [`Forall`], and the layer of its constructor where one was joined.
    Functions {
        layer: Option<Layer<S>>,
        forall: Forall<S>,
    },
    /// The generics a function binds: what a variable of [`Forall::binds`]
    /// is. Each is a part of it, by its own part.
    Binds(Set<Name>),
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
        let (layer, forall) = match (self, other.clone()) {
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
            // What two functions bind is what either does; nothing else is
            // joined with that.
            (Self::Binds(names), Self::Binds(other_names)) => {
                return Some(Self::Binds(names.union(&other_names)));
            }
            (Self::Binds(_), _) | (_, Self::Binds(_)) => return None,
            (Self::Layer(a), Self::Layer(b)) => return join_layers(a, &b).map(Self::Layer),
            (Self::Layer(a), Self::Functions { layer, forall })
            | (Self::Functions { layer, forall }, Self::Layer(a)) => {
                let layer = match layer {
                    Some(b) => join_layers(a, &b)?,
                    None => a,
                };
                (Some(layer), forall)
            }
            (
                Self::Functions { layer, forall },
                Self::Functions {
                    layer: other_layer,
                    forall: other_forall,
                },
            ) => {
                let layer = match (layer, other_layer) {
                    (Some(a), Some(b)) => Some(join_layers(a, &b)?),
                    (a, None) => a,
                    (None, b) => b,
                };
                // Two functions are one: what both bind, and their layers
                // joined place by place.
                let mut binds = forall.binds;
                binds.extend(&other_forall.binds);
                let forall = Forall {
                    binds,
                    layer: join_layers(forall.layer, &other_forall.layer)?,
                };
                (layer, forall)
            }
        };
        let one_constructor = layer
            .as_ref()
            .is_none_or(|layer| layer.constructor == forall.layer.constructor);
        one_constructor.then_some(Self::Functions { layer, forall })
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
            Self::Functions { layer, forall } => Self::Functions {
                layer: layer.clone(),
                forall: forall.clone(),
            },
            Self::Binds(names) => Self::Binds(names.clone()),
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
                Self::Functions { layer, forall },
                Self::Functions {
                    layer: other_layer,
                    forall: other_forall,
                },
            ) => layer == other_layer && forall == other_forall,
            (Self::Binds(names), Self::Binds(other_names)) => names == other_names,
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
            Self::Functions { layer, forall } => {
                let mut list = f.debug_list();
                if let Some(layer) = layer {
                    list.entry(layer);
                }
                list.entry(&(&forall.binds, &forall.layer));
                list.finish()
            }
            Self::Binds(names) => f.debug_tuple("Binds").field(names).finish(),
            Self::Generic { name, domain } => f
                .debug_struct("Generic")
                .field("name", name)
                .field("domain", domain)
                .finish(),
        }
    }
}

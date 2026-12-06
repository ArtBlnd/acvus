//! The head of a normal form: what of a type is known, at most one
//! constructor's.

use std::fmt;

use super::*;

/// What is known of a type below its atoms: nothing (`!`), one layer of a
/// constructor, a function ([`Forall`]), an instance of a function
/// ([`Instance`]), a generic with no part, or the generics a function binds.
///
/// Two layers are joined place by place, as the layers of two functions
/// are: the places of a function are invariant, so what two joined
/// functions take and give is one type. Two [`Forall`]s are joined so too,
/// into one that binds what both do; and a layer of a function's
/// constructor is a function that binds nothing.
pub enum Head<S>
where
    S: TypeSystem,
{
    Bottom,
    Layer(Layer<S>),
    /// A function.
    Function(Forall<S>),
    /// An instance of a function.
    Instance(Instance),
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
        match (self, other.clone()) {
            (Self::Bottom, other) => Some(other),
            (this, Self::Bottom) => Some(this),
            // One generic with no part, of the domains of both, met; nothing
            // else is joined with one.
            (
                Self::Generic { name, domain },
                Self::Generic {
                    name: other_name,
                    domain: other_domain,
                },
            ) => (name == other_name).then(|| Self::Generic {
                name,
                domain: meet_of(domain, &other_domain),
            }),
            (Self::Generic { .. }, _) | (_, Self::Generic { .. }) => None,
            // What two functions bind is what either does; nothing else is
            // joined with that.
            (Self::Binds(names), Self::Binds(other_names)) => {
                Some(Self::Binds(names.union(&other_names)))
            }
            (Self::Binds(_), _) | (_, Self::Binds(_)) => None,
            // Two instances are one: of the functions of both, with the
            // pairs of both; nothing else is joined with one.
            (Self::Instance(instance), Self::Instance(other_instance)) => {
                let mut of = instance.of;
                of.extend(&other_instance.of);
                Some(Self::Instance(Instance {
                    of,
                    mapping: instance.mapping.union(&other_instance.mapping),
                }))
            }
            (Self::Instance(_), _) | (_, Self::Instance(_)) => None,
            (Self::Layer(a), Self::Layer(b)) => join_layers(a, &b).map(Self::Layer),
            // A layer of a function's constructor is a function that binds
            // nothing.
            (Self::Layer(a), Self::Function(forall)) | (Self::Function(forall), Self::Layer(a)) => {
                let layer = join_layers(a, &forall.layer)?;
                Some(Self::Function(Forall {
                    binds: forall.binds,
                    layer,
                }))
            }
            // Two functions are one: what both bind, and their layers
            // joined place by place.
            (Self::Function(forall), Self::Function(other_forall)) => {
                let mut binds = forall.binds;
                binds.extend(&other_forall.binds);
                let layer = join_layers(forall.layer, &other_forall.layer)?;
                Some(Self::Function(Forall { binds, layer }))
            }
        }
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
            Self::Function(forall) => Self::Function(forall.clone()),
            Self::Instance(instance) => Self::Instance(instance.clone()),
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
            (Self::Function(forall), Self::Function(other_forall)) => forall == other_forall,
            (Self::Instance(instance), Self::Instance(other_instance)) => {
                instance == other_instance
            }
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
            Self::Function(forall) => f
                .debug_struct("Function")
                .field("binds", &forall.binds)
                .field("layer", &forall.layer)
                .finish(),
            Self::Instance(instance) => instance.fmt(f),
            Self::Binds(names) => f.debug_tuple("Binds").field(names).finish(),
            Self::Generic { name, domain } => f
                .debug_struct("Generic")
                .field("name", name)
                .field("domain", domain)
                .finish(),
        }
    }
}

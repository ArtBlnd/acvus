//! The head of a normal form: what of a type is known, at most one
//! constructor's.

use std::fmt;

use super::*;

/// What is known of a type below its atoms: nothing (`!`), one layer of a
/// constructor, a function ([`Forall`]), an instance of a function
/// ([`Instance`]), a generic with no part, the generics a function binds, or
/// one of several of these.
///
/// Two layers are joined place by place, as the layers of two functions
/// are: the places of a function are invariant, so what two joined
/// functions take and give is one type. Two [`Forall`]s are joined so too,
/// into one that binds what both do; and a layer of a function's
/// constructor is a function that binds nothing.
///
/// A join is an `and`: what is joined is both. What is one head `or`
/// another is [`Either`](Self::Either), and is joined case by case: the
/// cases that are both, and none where no case is.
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
    /// A generic with no part: what the part of a generic is where no one
    /// type is below it, the generic `name` and nothing more, of the heads
    /// of `domain`, and one of the cases `either` is: `!` where nothing says
    /// which it may be. `name` may be another generic than the one whose
    /// part this is, where the parts of the two are one type.
    Generic {
        name: Name,
        domain: Domain<S>,
        either: Box<Quotient<S>>,
    },
    /// One of these, `or`: each a head that is neither `!` nor one of
    /// several itself. At least two, and none of them says all that another
    /// does: such a one is that other and more, and adds no case.
    Either(Vec<Head<S>>),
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
            // Each case of the one with each of the other: the cases that
            // are both.
            (Self::Either(cases), Self::Either(other_cases)) => Self::either(
                cases
                    .iter()
                    .flat_map(|case| other_cases.iter().map(|other| case.clone().join(other)))
                    .flatten(),
            ),
            (Self::Either(cases), one) | (one, Self::Either(cases)) => {
                Self::either(cases.into_iter().filter_map(|case| case.join(&one)))
            }
            // One generic with no part, of the domains of both, met, and
            // one of the cases both leave; nothing else is joined with one.
            (
                Self::Generic {
                    name,
                    domain,
                    either,
                },
                Self::Generic {
                    name: other_name,
                    domain: other_domain,
                    either: other_either,
                },
            ) => {
                let either = either.join(&other_either);
                (name == other_name && !either.is_error()).then(|| Self::Generic {
                    name,
                    domain: meet_of(domain, &other_domain),
                    either: Box::new(either),
                })
            }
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

    /// One of `cases`, or nothing where there is none: the one where there
    /// is one, and otherwise those of them that do not say all that another
    /// does; of two that say the same, one. A case that is one of several
    /// is each of them, and `!` is no case.
    pub(super) fn either<I>(cases: I) -> Option<Self>
    where
        I: IntoIterator<Item = Self>,
    {
        let mut each: Vec<Self> = Vec::new();
        for case in cases {
            match case {
                Self::Bottom => {}
                Self::Either(inner) => each.extend(inner),
                one => each.push(one),
            }
        }
        // A case says all that another does where the two joined are it.
        let says_all = |more: &Self, less: &Self| more.clone().join(less).as_ref() == Some(more);
        let is_kept = |at: usize| {
            each.iter().enumerate().all(|(other, case)| {
                other == at
                    || !says_all(&each[at], case)
                    // The two say the same: the first of them is kept.
                    || (says_all(case, &each[at]) && at < other)
            })
        };
        let mut kept: Vec<Self> = (0..each.len())
            .filter(|at| is_kept(*at))
            .map(|at| each[at].clone())
            .collect();
        match kept.len() {
            0 => None,
            1 => kept.pop(),
            _ => Some(Self::Either(kept)),
        }
    }

    /// The cases this is one of: itself, where it is not one of several.
    pub(super) fn cases(&self) -> &[Self] {
        match self {
            Self::Either(cases) => cases,
            one => std::slice::from_ref(one),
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
            Self::Generic {
                name,
                domain,
                either,
            } => Self::Generic {
                name: *name,
                domain: domain.clone(),
                either: either.clone(),
            },
            Self::Either(cases) => Self::Either(cases.clone()),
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
                Self::Generic {
                    name,
                    domain,
                    either,
                },
                Self::Generic {
                    name: other_name,
                    domain: other_domain,
                    either: other_either,
                },
            ) => name == other_name && domain == other_domain && either == other_either,
            // The same cases, in whatever order.
            (Self::Either(cases), Self::Either(other_cases)) => {
                cases.len() == other_cases.len()
                    && cases.iter().all(|case| other_cases.contains(case))
            }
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
            Self::Generic {
                name,
                domain,
                either,
            } => f
                .debug_struct("Generic")
                .field("name", name)
                .field("domain", domain)
                .field("either", either)
                .finish(),
            Self::Either(cases) => f.debug_tuple("Either").field(cases).finish(),
        }
    }
}

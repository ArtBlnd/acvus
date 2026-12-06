//! The head of a normal form: what of a type is known, at most one
//! constructor's.

use std::fmt;

use super::*;

/// What is known of a type below its atoms. Each kind is joined with its
/// own: two heads of two kinds are no one type.
///
/// A join is an `and`: what is joined is both. What is one head `or`
/// another is [`Either`](Self::Either), and is joined case by case: the
/// cases that are both, and none where no case is.
pub enum Head<S>
where
    S: TypeSystem,
{
    /// `!`: nothing is known.
    Bottom,
    /// One layer of a constructor, with the generics it binds: none, but
    /// where it is a function of generics ([`Forall`]).
    Layer(Forall<S>),
    /// Functions of generics and what they met: each of `schemes` as it is,
    /// and `used`, the layer that binds nothing they met, where one did.
    /// The places of a function of generics are joined with nothing, so
    /// what met is kept apart; where it is decided, each is an instance of
    /// itself, and those are joined (`normal`). All of one constructor; two
    /// functions at least, or one and the layer.
    Met {
        schemes: Set<Forall<S>>,
        used: Option<Layer<S>>,
    },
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
        either: Box<Head<S>>,
    },
    /// One of these, `or`: each a head that is neither `!` nor one of
    /// several itself. At least two, and none of them says all that another
    /// does: such a one is that other and more, and adds no case.
    Either(Set<Head<S>>),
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
            (this @ Self::Either(_), other) | (this, other @ Self::Either(_)) => {
                let both = this.cases().iter().flat_map(|case| {
                    let also = other.cases().iter();
                    also.filter_map(|also| case.clone().join(also))
                });
                Self::either(both)
            }
            (
                this @ (Self::Layer(_) | Self::Met { .. }),
                other @ (Self::Layer(_) | Self::Met { .. }),
            ) => {
                let (mut schemes, used) = this.met();
                let (other_schemes, other_used) = other.met();
                schemes = schemes.union(&other_schemes);
                let used = match (used, other_used) {
                    (Some(used), Some(other)) => Some(join_layers(used, &other)?),
                    (used, other) => used.or(other),
                };
                Self::of_met(schemes, used)
            }
            (Self::Instance(instance), Self::Instance(other)) => {
                Some(Self::Instance(instance.join(&other)))
            }
            (Self::Binds(names), Self::Binds(other)) => Some(Self::Binds(names.union(&other))),
            // One generic with no part, of the domains of both, met, and
            // one of the cases both leave.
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
            ) if name == other_name => Some(Self::Generic {
                name,
                domain: meet_of(domain, &other_domain),
                either: Box::new(either.join(&other_either)?),
            }),
            _ => None,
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
        let each: Vec<Self> = cases
            .into_iter()
            .flat_map(|case| case.cases().to_vec())
            .filter(|case| !matches!(case, Self::Bottom))
            .collect();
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
            _ => Some(Self::Either(kept.into_iter().collect())),
        }
    }

    /// The functions of generics in this and the layer that binds nothing,
    /// where this is of layers.
    fn met(self) -> (Set<Forall<S>>, Option<Layer<S>>) {
        match self {
            Self::Layer(forall) if forall.binds.is_empty() => (Set::new(), Some(forall.layer)),
            Self::Layer(forall) => (Set::one(forall), None),
            Self::Met { schemes, used } => (schemes, used),
            _ => (Set::new(), None),
        }
    }

    /// The head of `schemes` and `used`, or nothing where they are of two
    /// constructors: the layer, where there is no function of generics; the
    /// function, where it met nothing; and what met, otherwise.
    fn of_met(schemes: Set<Forall<S>>, used: Option<Layer<S>>) -> Option<Self> {
        let is_one_constructor = {
            let mut constructors = schemes
                .iter()
                .map(|forall| &forall.layer.constructor)
                .chain(used.iter().map(|used| &used.constructor));
            let first = constructors.next()?;
            constructors.all(|constructor| constructor == first)
        };
        if !is_one_constructor {
            return None;
        }
        let alone = match (schemes.as_slice(), &used) {
            ([], Some(layer)) => Some(Forall {
                binds: Vars::default(),
                level: 0,
                layer: layer.clone(),
            }),
            ([forall], None) => Some(forall.clone()),
            _ => None,
        };
        Some(match alone {
            Some(forall) => Self::Layer(forall),
            None => Self::Met { schemes, used },
        })
    }

    /// The cases this is one of: itself, where it is not one of several.
    pub(super) fn cases(&self) -> &[Self] {
        match self {
            Self::Either(cases) => cases.as_slice(),
            one => std::slice::from_ref(one),
        }
    }

    /// The layer, where this is one.
    pub(super) fn layer(&self) -> Option<&Forall<S>> {
        match self {
            Self::Layer(forall) => Some(forall),
            _ => None,
        }
    }

    /// The parts of this, onto `parts`: the variables at the places of a
    /// layer and what it binds, the function an instance is of and each
    /// variable of the instance, what each generic a function binds is
    /// within, the parts of what a generic with no part is one of, and the
    /// parts of each case.
    pub(super) fn parts(&self, parts: &mut Vec<ClassId>) {
        match self {
            Self::Bottom => {}
            Self::Layer(forall) => {
                parts.extend(forall.layer.places.values().flat_map(Vars::iter));
                parts.extend(forall.binds.iter());
            }
            Self::Met { schemes, used } => {
                for forall in schemes.iter() {
                    parts.extend(forall.layer.places.values().flat_map(Vars::iter));
                    parts.extend(forall.binds.iter());
                }
                let used = used.iter().flat_map(|used| used.places.values());
                parts.extend(used.flat_map(Vars::iter));
            }
            Self::Instance(instance) => {
                parts.extend(instance.of.iter());
                parts.extend(instance.mapping.iter().map(|(_, taken)| *taken));
            }
            Self::Binds(names) => parts.extend(names.iter().map(|name| name.part)),
            Self::Generic { either, .. } => either.parts(parts),
            Self::Either(cases) => {
                for case in cases.iter() {
                    case.parts(parts);
                }
            }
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
            Self::Layer(forall) => Self::Layer(forall.clone()),
            Self::Met { schemes, used } => Self::Met {
                schemes: schemes.clone(),
                used: used.clone(),
            },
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
            (Self::Layer(forall), Self::Layer(other)) => forall == other,
            (
                Self::Met { schemes, used },
                Self::Met {
                    schemes: other_schemes,
                    used: other_used,
                },
            ) => schemes == other_schemes && used == other_used,
            (Self::Instance(instance), Self::Instance(other)) => instance == other,
            (Self::Binds(names), Self::Binds(other)) => names == other,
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
            (Self::Either(cases), Self::Either(other)) => cases == other,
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
            Self::Layer(forall) if forall.binds.is_empty() => forall.layer.fmt(f),
            Self::Layer(forall) => f
                .debug_struct("Forall")
                .field("binds", &forall.binds)
                .field("layer", &forall.layer)
                .finish(),
            Self::Met { schemes, used } => f
                .debug_struct("Met")
                .field(
                    "schemes",
                    &schemes
                        .iter()
                        .map(|forall| (&forall.binds, &forall.layer))
                        .collect::<Vec<_>>(),
                )
                .field("used", used)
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

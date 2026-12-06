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
    /// One layer of a constructor.
    Layer(Layer<S>),
    /// A function as it is defined ([`Forall`]).
    Function(Forall<S>),
    /// Functions and what they met: each of `schemes` as it is, and `used`,
    /// the layer they met, where one did. The places of a function are
    /// joined with nothing, so what met is kept apart; where it is decided,
    /// each is an instance of itself, and those are joined (`normal`). All
    /// of one constructor; two functions at least, or one and the layer.
    Met {
        schemes: Set<Forall<S>>,
        used: Option<Layer<S>>,
    },
    /// An instance of a function: a layer, with what it is an instance of.
    Instance(Instance<S>),
    /// The generics in the type of a function: what the variable of
    /// [`Forall::generics`] is, once the type is generalized. `bound` are
    /// of the function's own lambda, each with what it is one of, its
    /// `where`: `!` where nothing says. `free` are of a lambda it is in.
    Generics {
        bound: Set<(Name, Head<S>)>,
        free: Set<Name>,
    },
    /// What each generic of a function is in an instance of it: what a
    /// variable of [`Instance::mapping`] is. Each pair is the part of a
    /// generic the function binds, and the variable the instance has for it.
    Mapping(Set<(ClassId, ClassId)>),
    /// A generic with no part: what the part of a generic is where no one
    /// type is below it, the generic `name` and nothing more, one of the
    /// cases `either` is: `!` where nothing says which it may be. `name` may
    /// be another generic than the one whose part this is, where the parts
    /// of the two are one type.
    Generic { name: Name, either: Box<Head<S>> },
    /// `head`, and what holds where a variable is it: each pair of `then` is
    /// a variable and one that is to be above it. It is what a case of a
    /// `where` says more than its head: `T: u8 then U: i32`. The pairs are
    /// drawn where a tie is decided as this (`normal`), so what they say is
    /// said once the case is the one left, and of no case that was not.
    /// `head` is neither `!`, one of several, nor this.
    Then {
        head: Box<Head<S>>,
        then: Set<(ClassId, ClassId)>,
    },
    /// One of `cases`, `or`: each a head that is neither `!` nor one of
    /// several itself. At least two, and none of them says all that another
    /// does: such a one is that other and more, and adds no case.
    ///
    /// `default` is those of the cases that are the one to be where nothing
    /// says which, as `i32` is of what an integer literal may be. A case
    /// both of two have is a default where it is one of either.
    Either {
        cases: Set<Head<S>>,
        default: Set<Head<S>>,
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
            // Each case of the one with each of the other: the cases that
            // are both.
            (this @ Self::Either { .. }, other) | (this, other @ Self::Either { .. }) => {
                let (cases, also) = (this.marked(), other.marked());
                let both = cases.iter().flat_map(|(case, is_default)| {
                    also.iter().filter_map(move |(also, is_also)| {
                        let both = case.clone().join(also)?;
                        Some((both, *is_default || *is_also))
                    })
                });
                Self::either(both)
            }
            // What holds where a variable is a head holds where it is that
            // head and more: the heads joined, and what holds of either.
            (Self::Then { head, then }, other) | (other, Self::Then { head, then }) => {
                let (other, also) = match other {
                    Self::Then { head, then } => (*head, then),
                    other => (other, Set::new()),
                };
                Some(Self::then(head.join(&other)?, then.union(&also)))
            }
            // An instance is a layer: with another or with a layer it is an
            // instance still, and with a function it meets as its layer does.
            (Self::Instance(instance), Self::Instance(other)) => {
                instance.join(&other).map(Self::Instance)
            }
            (Self::Instance(instance), Self::Layer(layer))
            | (Self::Layer(layer), Self::Instance(instance)) => {
                instance.with(&layer).map(Self::Instance)
            }
            (Self::Instance(instance), other @ (Self::Function(_) | Self::Met { .. }))
            | (other @ (Self::Function(_) | Self::Met { .. }), Self::Instance(instance)) => {
                Self::Layer(instance.layer).join(&other)
            }
            // Layers are joined; a function is joined with nothing, and is
            // kept beside what it met.
            (
                this @ (Self::Layer(_) | Self::Function(_) | Self::Met { .. }),
                other @ (Self::Layer(_) | Self::Function(_) | Self::Met { .. }),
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
            // The generics of two types are those of either, and so are the
            // pairs of two mappings.
            (
                Self::Generics { bound, free },
                Self::Generics {
                    bound: other_bound,
                    free: other_free,
                },
            ) => Some(Self::Generics {
                bound: bound.union(&other_bound),
                free: free.union(&other_free),
            }),
            (Self::Mapping(pairs), Self::Mapping(other)) => {
                Some(Self::Mapping(pairs.union(&other)))
            }
            // One generic with no part, one of the cases both leave.
            (
                Self::Generic { name, either },
                Self::Generic {
                    name: other_name,
                    either: other_either,
                },
            ) if name == other_name => Some(Self::Generic {
                name,
                either: Box::new(either.join(&other_either)?),
            }),
            _ => None,
        }
    }

    /// One of `cases`, each with whether it is a default, or nothing where
    /// there is none: the one where there is one, and otherwise those of
    /// them that do not say all that another does. Of two that say the same
    /// there is one, a default where either is. A case that is one of
    /// several is each of them, and `!` is no case.
    pub(super) fn either<I>(cases: I) -> Option<Self>
    where
        I: IntoIterator<Item = (Self, bool)>,
    {
        let mut each: Vec<(Self, bool)> = Vec::new();
        for (case, is_default) in cases {
            for (one, is_one) in case.marked() {
                if matches!(one, Self::Bottom) {
                    continue;
                }
                let is_default = is_default || is_one;
                match each.iter_mut().find(|(other, _)| *other == one) {
                    Some((_, is_other)) => *is_other |= is_default,
                    None => each.push((one, is_default)),
                }
            }
        }
        // A case says all that another does where the two joined are it, as a
        // type: what the join keeps of the index each variable came with says
        // how the two were joined, not what the type is.
        let says_all = |more: &Self, less: &Self| {
            let joined = more.clone().join(less);
            joined.is_some_and(|joined| joined.settled() == more.settled())
        };
        let is_kept = |at: usize| {
            let others = each.iter().enumerate().filter(|(other, _)| *other != at);
            others
                .into_iter()
                .all(|(_, (case, _))| !says_all(&each[at].0, case))
        };
        let mut kept: Vec<(Self, bool)> = (0..each.len())
            .filter(|at| is_kept(*at))
            .map(|at| each[at].clone())
            .collect();
        match kept.len() {
            0 => None,
            1 => kept.pop().map(|(case, _)| case),
            _ => Some(Self::Either {
                default: kept
                    .iter()
                    .filter(|(_, is_default)| *is_default)
                    .map(|(case, _)| case.clone())
                    .collect(),
                cases: kept.into_iter().map(|(case, _)| case).collect(),
            }),
        }
    }

    /// `head`, and `then` where a variable is it: `head` alone where `then`
    /// is nothing, and with what holds of `head` already where it is one
    /// that something holds of.
    pub(super) fn then(head: Self, then: Set<(ClassId, ClassId)>) -> Self {
        match head {
            head if then.is_empty() => head,
            Self::Then { head, then: also } => Self::Then {
                head,
                then: then.union(&also),
            },
            head => Self::Then {
                head: Box::new(head),
                then,
            },
        }
    }

    /// This as the type it is, each variable at a place of a layer of it as
    /// though it came with the layer's own index.
    fn settled(&self) -> Self {
        match self {
            Self::Layer(layer) => Self::Layer(layer.settled()),
            Self::Function(forall) => Self::Function(Forall {
                layer: forall.layer.settled(),
                ..forall.clone()
            }),
            Self::Instance(instance) => Self::Instance(Instance {
                layer: instance.layer.settled(),
                ..instance.clone()
            }),
            Self::Then { head, then } => Self::Then {
                head: Box::new(head.settled()),
                then: then.clone(),
            },
            other => other.clone(),
        }
    }

    /// What holds where a variable is this, and this without it.
    pub(super) fn consequents(&self) -> (&Self, &[(ClassId, ClassId)]) {
        match self {
            Self::Then { head, then } => (head, then.as_slice()),
            alone => (alone, &[]),
        }
    }

    /// This with `layer` as its layer, where it is a layer, a function, an
    /// instance, or one of these that something holds of.
    pub(super) fn with_layer(&self, layer: Layer<S>) -> Option<Self> {
        Some(match self {
            Self::Layer(_) => Self::Layer(layer),
            Self::Function(forall) => Self::Function(Forall {
                layer,
                ..forall.clone()
            }),
            Self::Instance(instance) => Self::Instance(Instance {
                layer,
                ..instance.clone()
            }),
            Self::Then { head, then } => Self::then(head.with_layer(layer)?, then.clone()),
            _ => return None,
        })
    }

    /// The cases this is one of, each with whether it is a default: itself,
    /// and no default, where it is not one of several.
    pub(super) fn marked(&self) -> Vec<(Self, bool)> {
        match self {
            Self::Either { cases, default } => cases
                .iter()
                .map(|case| (case.clone(), default.iter().any(|one| one == case)))
                .collect(),
            one => vec![(one.clone(), false)],
        }
    }

    /// The one case that is the default, where this is one of several and
    /// one of them alone is.
    pub(super) fn default_case(&self) -> Option<&Self> {
        match self {
            Self::Either { default, .. } => match default.as_slice() {
                [one] => Some(one),
                _ => None,
            },
            _ => None,
        }
    }

    /// This with each case made `to` of it, a default where it was.
    pub(super) fn map_cases<F>(&self, mut to: F) -> Option<Self>
    where
        F: FnMut(Self) -> Self,
    {
        let cases = self.marked().into_iter();
        Self::either(cases.map(|(case, is_default)| (to(case), is_default)))
    }

    /// The functions in this and the layer, where this is of layers.
    fn met(self) -> (Set<Forall<S>>, Option<Layer<S>>) {
        match self {
            Self::Layer(layer) => (Set::new(), Some(layer)),
            Self::Function(forall) => (Set::one(forall), None),
            Self::Met { schemes, used } => (schemes, used),
            _ => (Set::new(), None),
        }
    }

    /// The head of `schemes` and `used`, or nothing where they are of two
    /// constructors: the layer, where there is no function; the function,
    /// where it met nothing; and what met, otherwise.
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
            ([], Some(layer)) => Some(Self::Layer(layer.clone())),
            ([forall], None) => Some(Self::Function(forall.clone())),
            _ => None,
        };
        Some(alone.unwrap_or(Self::Met { schemes, used }))
    }

    /// The cases this is one of: itself, where it is not one of several.
    pub(super) fn cases(&self) -> &[Self] {
        match self {
            Self::Either { cases, .. } => cases.as_slice(),
            one => std::slice::from_ref(one),
        }
    }

    /// The layer, where this is one, a function, or an instance of one.
    pub(super) fn layer(&self) -> Option<&Layer<S>> {
        match self {
            Self::Layer(layer) => Some(layer),
            Self::Function(forall) => Some(&forall.layer),
            Self::Instance(instance) => Some(&instance.layer),
            Self::Then { head, .. } => head.layer(),
            _ => None,
        }
    }

    /// The parts of this, onto `parts`: the variables at the places of a
    /// layer; those of a function, and the variable that is its generics;
    /// those of an instance, and the variables that are its mapping; the
    /// variables a mapping has for the generics; the parts of
    /// what a generic with no part is one of; and the parts of each case.
    pub(super) fn parts(&self, parts: &mut Vec<ClassId>) {
        let of_layer = |layer: &Layer<S>, parts: &mut Vec<ClassId>| {
            parts.extend(layer.parts());
        };
        let of_function = |forall: &Forall<S>, parts: &mut Vec<ClassId>| {
            of_layer(&forall.layer, parts);
            parts.push(forall.generics);
        };
        match self {
            Self::Bottom | Self::Generics { .. } => {}
            Self::Layer(layer) => of_layer(layer, parts),
            Self::Function(forall) => of_function(forall, parts),
            Self::Met { schemes, used } => {
                for forall in schemes.iter() {
                    of_function(forall, parts);
                }
                if let Some(used) = used {
                    of_layer(used, parts);
                }
            }
            Self::Instance(instance) => {
                of_layer(&instance.layer, parts);
                parts.extend(instance.mapping.iter());
            }
            Self::Mapping(pairs) => parts.extend(pairs.iter().map(|(_, is)| *is)),
            Self::Generic { either, .. } => either.parts(parts),
            Self::Then { head, then } => {
                head.parts(parts);
                for (below, above) in then.iter() {
                    parts.extend([*below, *above]);
                }
            }
            Self::Either { cases, .. } => {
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
            Self::Layer(layer) => Self::Layer(layer.clone()),
            Self::Function(forall) => Self::Function(forall.clone()),
            Self::Met { schemes, used } => Self::Met {
                schemes: schemes.clone(),
                used: used.clone(),
            },
            Self::Instance(instance) => Self::Instance(instance.clone()),
            Self::Generics { bound, free } => Self::Generics {
                bound: bound.clone(),
                free: free.clone(),
            },
            Self::Mapping(pairs) => Self::Mapping(pairs.clone()),
            Self::Generic { name, either } => Self::Generic {
                name: *name,
                either: either.clone(),
            },
            Self::Then { head, then } => Self::Then {
                head: head.clone(),
                then: then.clone(),
            },
            Self::Either { cases, default } => Self::Either {
                cases: cases.clone(),
                default: default.clone(),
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
            (Self::Layer(layer), Self::Layer(other)) => layer == other,
            (Self::Function(forall), Self::Function(other)) => forall == other,
            (
                Self::Met { schemes, used },
                Self::Met {
                    schemes: other_schemes,
                    used: other_used,
                },
            ) => schemes == other_schemes && used == other_used,
            (Self::Instance(instance), Self::Instance(other)) => instance == other,
            (
                Self::Generics { bound, free },
                Self::Generics {
                    bound: other_bound,
                    free: other_free,
                },
            ) => bound == other_bound && free == other_free,
            (Self::Mapping(pairs), Self::Mapping(other)) => pairs == other,
            (
                Self::Generic { name, either },
                Self::Generic {
                    name: other_name,
                    either: other_either,
                },
            ) => name == other_name && either == other_either,
            (
                Self::Then { head, then },
                Self::Then {
                    head: other_head,
                    then: other_then,
                },
            ) => head == other_head && then == other_then,
            (
                Self::Either { cases, default },
                Self::Either {
                    cases: other_cases,
                    default: other_default,
                },
            ) => cases == other_cases && default == other_default,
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
            Self::Function(forall) => f
                .debug_struct("Function")
                .field("level", &forall.level)
                .field("layer", &forall.layer)
                .field("generics", &forall.generics)
                .finish(),
            Self::Met { schemes, used } => f
                .debug_struct("Met")
                .field(
                    "schemes",
                    &schemes
                        .iter()
                        .map(|forall| (&forall.generics, &forall.layer))
                        .collect::<Vec<_>>(),
                )
                .field("used", used)
                .finish(),
            Self::Instance(instance) => f
                .debug_struct("Instance")
                .field("mapping", &instance.mapping)
                .field("layer", &instance.layer)
                .finish(),
            Self::Generics { bound, free } => f
                .debug_struct("Generics")
                .field("bound", bound)
                .field("free", free)
                .finish(),
            Self::Mapping(pairs) => f.debug_tuple("Mapping").field(pairs).finish(),
            Self::Generic { name, either } => f
                .debug_struct("Generic")
                .field("name", name)
                .field("either", either)
                .finish(),
            Self::Then { head, then } => f
                .debug_struct("Then")
                .field("head", head)
                .field("then", then)
                .finish(),
            Self::Either { cases, default } => f
                .debug_struct("Either")
                .field("cases", cases)
                .field("default", default)
                .finish(),
        }
    }
}

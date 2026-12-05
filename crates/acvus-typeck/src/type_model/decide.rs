//! What the variables of a partition are decided as.
//!
//! The solver observes a component by layers, lower ones first, and the
//! variables observed and not decided are a partition once they are decided
//! ([`decide`]). A partition is
//! decided where each variable of it is said what it is; while one is not,
//! there is nothing to decide it by, the layer is skipped, and the partition
//! is one layer longer.
//!
//! A variable is what is joined below it, with what the variables of the
//! partition below it are, checked against what is met above it. One that
//! this says nothing of (nothing is below it, or a generic alone, which says
//! nothing of what a type is) is one type with each variable of the
//! partition it is `bound` below: `c ≥ t`, where nothing says what `t` is,
//! makes `t` what `c` is.
//!
//! A variable nothing is below is not `!`: `!` is a type, and nothing is
//! known of the variable ([`Below`]). A variable `!` alone is below is `!`.
//! Beside a variable nothing is known of, `!` says nothing: `c ≥ !` and
//! `c ≥ 1` leave `c` to be what `1` is.
//!
//! What is no type ([`Broken`]) has what met in it, and the reasons a check
//! gave ([`Reason`]). A join is of types and knows no variable, so the error
//! is said what it was made of where the variable is decided: what is bound
//! below it and, for one nothing is said of, the variables of its ties that
//! say. Where one of those is the error already, the variable is the error
//! propagated from it, and has that alone: what met is at the variable it
//! met at.
//!
//! The variables tied so are one type: what each of them says, joined, and
//! the error where that is not within what is met above one of them. Where
//! none of them says anything and no layer is left, they are the default of
//! what is met above them; or, where one of them is drawn in a lambda, a
//! generic of the lambda within that ([`fallen`]): what each use of the
//! lambda says they are. What a generic is within is said once for the
//! partition: every variable of it that is of the generic says what each of
//! them says. Nothing above the partition is read.
//!
//! The parts of a type are not decided with it. Where the types below a
//! variable have several variables at one place, the variable is decided
//! with one at that place, a hole drawn above them: what is
//! below the variable has its parts below the variable's part. At an
//! invariant place the hole is below those of them not decided too, and is
//! one class with them. The hole and what it is bound to are a component,
//! decided after this one as any is: `&1` and `&u8` joined is `&?` with
//! `? ≥ 1` and `? ≥ u8`. What is met above a variable that is of its parts
//! too, the level of the lambda it is declared in, is drawn above them.
//!
//! A function ([`Forall`]) is decided as it is. Where the types below a
//! variable are a function and a layer, the function is opened ([`opened`]):
//! the variable is decided as the layer, with an instance of the function
//! joined, whose places are taken from the function's once its generics are
//! known. A call is where that is: what a call calls is below a function
//! from what the call takes to what it gives.

use std::collections::HashMap;

use super::*;
use crate::solver::Observed;

/// The variables observed and not decided, as one partition, where each of
/// them is said what it is or no layer is left; skips otherwise.
pub(super) fn decide<'c, S, D>(prefix: &Prefix<'c, Lift<S>>, draw: &mut D) -> Step<'c, Lift<S>>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    // In the order observed: every variable below one is before it.
    let pending: Vec<Observed<'c>> = prefix.undecided().collect();
    let at: HashMap<Observed<'c>, usize> = pending
        .iter()
        .enumerate()
        .map(|(index, variable)| (*variable, index))
        .collect();
    let lowers: Vec<Vec<usize>> = pending
        .iter()
        .map(|variable| {
            prefix
                .lowers(*variable)
                .into_iter()
                .map(|lower| at[&lower])
                .collect()
        })
        .collect();
    let own: Vec<Option<&Quotient<S>>> = pending
        .iter()
        .map(|variable| prefix.joined(*variable).below.as_ref())
        .collect();
    let above: Vec<Option<&Domain<S>>> = pending
        .iter()
        .map(|variable| prefix.joined(*variable).above.as_ref())
        .collect();

    // What is below each variable, by what is placed below it and below the
    // variables of the partition below it.
    let mut said: Vec<Below<S>> = Vec::with_capacity(pending.len());
    for index in 0..pending.len() {
        let below = joined_of(
            own[index]
                .cloned()
                .map(Below::Is)
                .into_iter()
                .chain(lowers[index].iter().map(|lower| said[*lower].clone())),
        );
        said.push(below);
    }
    // One that this says nothing of is tied.
    let is_open: Vec<bool> = said
        .iter()
        .map(|said| match said {
            Below::Unknown => true,
            Below::Is(known) => is_generic_alone(known),
        })
        .collect();

    // The ties: a variable nothing is said of with each variable it is
    // bound below.
    let mut ties = Ties::new(pending.len());
    for (index, below) in lowers.iter().enumerate() {
        for &lower in below {
            if is_open[lower] {
                ties.tie(lower, index);
            }
        }
    }

    // What the variables tied are: what each of them says, joined. A
    // variable is what is below it with what it is tied to, and what it is
    // goes into what the variables above it are: until nothing is added.
    let mut tied: HashMap<usize, Below<S>> = HashMap::new();
    let mut is: Vec<Below<S>> = vec![Below::Unknown; pending.len()];
    loop {
        for index in 0..pending.len() {
            let below = joined_of(
                own[index]
                    .cloned()
                    .map(Below::Is)
                    .into_iter()
                    .chain(lowers[index].iter().map(|lower| is[*lower].clone()))
                    .chain(tied.get(&ties.of(index)).cloned()),
            );
            is[index] = value_of(&below, above[index]);
        }
        // Each says what it is once it is checked against what is met above
        // it: where the one type is not within that, it is the error, for
        // every variable tied.
        let mut next: HashMap<usize, Below<S>> = HashMap::new();
        for (index, what) in is.iter().enumerate() {
            let of = ties.of(index);
            let joined = match next.remove(&of) {
                Some(so_far) => joined(so_far, what),
                None => what.clone(),
            };
            next.insert(of, joined);
        }
        if next == tied {
            break;
        }
        tied = next;
    }

    // Each is said what it is, or a layer more is observed.
    let is_said = |index: usize| matches!(&is[index], Below::Is(what) if !is_generic_alone(what));
    if !prefix.is_last() && !(0..pending.len()).all(is_said) {
        return Step::Skip;
    }
    // No layer is left: the variables tied that nothing is said of are the
    // default of what is met above them.
    let mut met: HashMap<usize, Domain<S>> = HashMap::new();
    for index in (0..pending.len()).filter(|index| matches!(is[*index], Below::Unknown)) {
        if let Some(domain) = above[index] {
            let of = ties.of(index);
            let domain = match met.remove(&of) {
                Some(met) => meet_of(met, domain),
                None => domain.clone(),
            };
            met.insert(of, domain);
        }
    }
    let mut values: Vec<Quotient<S>> = Vec::with_capacity(pending.len());
    for index in 0..pending.len() {
        let of = ties.of(index);
        let below = joined_of(
            own[index]
                .cloned()
                .map(Below::Is)
                .into_iter()
                .chain(
                    lowers[index]
                        .iter()
                        .map(|lower| Below::Is(values[*lower].clone())),
                )
                .chain(tied.get(&of).cloned()),
        );
        let value = match value_of(&below, above[index]) {
            Below::Is(known) => known,
            Below::Unknown => fallen(met.get(&of), pending[of].id()),
        };
        // The error is said what it is by here, where the variables are at
        // hand: a join is of types. What a variable is made of is what is
        // bound below it and, where nothing is said of it, the variables of
        // its ties that say. Where one of them is the error already, the
        // error is propagated from it, and is made here otherwise.
        let value = if value.is_error() {
            let below = prefix.below(pending[index]);
            let sayers = || {
                (0..pending.len())
                    .filter(|other| *other != index && ties.of(*other) == of && !is_open[*other])
            };
            let mut broken: Vars = below
                .iter()
                .copied()
                .filter(|lower| match prefix.find(*lower) {
                    Some(lower) => values[at[&lower]].is_error(),
                    None => prefix.quotient(*lower).is_some_and(Quotient::is_error),
                })
                .collect();
            if broken.is_empty() && is_open[index] {
                broken = sayers()
                    .filter(|other| matches!(&said[*other], Below::Is(said) if said.is_error()))
                    .map(|other| pending[other].id())
                    .collect();
            }
            if broken.is_empty() {
                let mut by: Vars = below.into_iter().collect();
                if is_open[index] {
                    by.extend(&sayers().map(|other| pending[other].id()).collect());
                }
                match &value {
                    Quotient::Error(broken) => Quotient::Error(broken.made_by(&by)),
                    Quotient::Is(_) => value,
                }
            } else {
                Quotient::error(Reason::Propagated { by: broken })
            }
        } else {
            value
        };
        let value = opened(value, draw);
        let value = with_holes(value, prefix, draw);
        // What a variable of a level is has parts of that level: a generic
        // of a deeper lambda may be at no place of it either.
        if let Some(level) = above[index].and_then(Domain::level)
            && let Some(layer) = value.head_layer()
        {
            for part in layer.places.values().flat_map(Vars::iter) {
                if prefix.quotient(part).is_none() {
                    draw.above(part, Domain::at_level(level));
                }
            }
        }
        values.push(value);
    }

    // What each generic is within, said once for the partition: every
    // variable of it that is of the generic says what each of them says.
    let within = values
        .iter()
        .flat_map(Quotient::bounds)
        .filter_map(|(name, domain)| Some(Quotient::of_bound(name, domain?.clone())))
        .fold(Quotient::never(), |within, one| within.join(&one));
    let decided = values.iter().map(|value| {
        value
            .names()
            .filter_map(|name| {
                let (_, domain) = within.bounds_of(name)?;
                Some(Quotient::of_bound(name, domain.clone()))
            })
            .fold(value.clone(), |value, one| value.join(&one))
    });
    Step::Decide(pending.iter().copied().zip(decided).collect())
}

/// `value` with each function that is beside a layer opened.
///
/// A function ([`Forall`]) is as it is alone. Where it meets a function, as
/// it does at a call, which is below a function from what the call takes to
/// what it gives, it is an instance of itself: a layer of fresh variables,
/// which each place of it is taken onto once the generics it binds are
/// known, each of them a fresh variable. The instance is joined with the
/// layer it met: what is at a place of the one is with what is at that place
/// of the other.
fn opened<S, D>(value: Quotient<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let Some((Some(layer), each)) = value.as_functions() else {
        return value;
    };
    let mut met = Quotient::of_layer(layer.clone());
    for forall in each.iter() {
        let taken = Layer {
            constructor: forall.layer.constructor.clone(),
            index: forall.layer.index.clone(),
            places: forall
                .layer
                .places
                .keys()
                .map(|place| (place.clone(), Vars::one(draw.variable())))
                .collect(),
        };
        // The generics the function binds are those of its level in its
        // type: in what the variables of its layer are, and their parts.
        let generics = draw.variable();
        let parts: Vec<ClassId> = forall.layer.places.values().flat_map(Vars::iter).collect();
        draw.gather(
            Mapping::Generics {
                level: forall.level,
            },
            parts,
            [generics],
        );
        let onto: Vec<ClassId> = taken.places.values().flat_map(Vars::iter).collect();
        let instance = Mapping::Instance {
            layer: forall.layer.clone(),
            taken: taken.clone(),
        };
        draw.gather(instance, [generics], onto);
        met = met.join(&Quotient::of_layer(taken));
    }
    met
}

/// `value` with one variable at each place of its layer: where a place has
/// several, a hole above them, which at an invariant place is below those
/// of them not decided too.
fn with_holes<S, D>(value: Quotient<S>, prefix: &Prefix<'_, Lift<S>>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let Some(layer) = value.head_layer() else {
        return value;
    };
    if layer.places.values().all(|vars| vars.len() <= 1) {
        return value;
    }
    let places = layer.places.iter().map(|(place, vars)| {
        if vars.len() <= 1 {
            return (place.clone(), vars.clone());
        }
        let uppers: Vec<ClassId> = match layer.constructor.variance(&layer.index, place) {
            Variance::Invariant => vars
                .iter()
                .filter(|part| prefix.quotient(*part).is_none())
                .collect(),
            Variance::Covariant => Vec::new(),
        };
        (
            place.clone(),
            Vars::one(draw.bound_between(vars.iter(), uppers)),
        )
    });
    let closed = Layer {
        constructor: layer.constructor.clone(),
        index: layer.index.clone(),
        places: places.collect(),
    };
    value.with_head_layer(closed)
}

/// Which variables of a partition are tied: one type.
struct Ties {
    /// The one each is tied to, itself where it is the one its ties are
    /// named by.
    to: Vec<usize>,
}

impl Ties {
    fn new(variables: usize) -> Self {
        Self {
            to: (0..variables).collect(),
        }
    }

    /// The one the ties of `index` are named by.
    fn of(&self, mut index: usize) -> usize {
        while self.to[index] != index {
            index = self.to[index];
        }
        index
    }

    fn tie(&mut self, a: usize, b: usize) {
        let (a, b) = (self.of(a), self.of(b));
        self.to[a] = b;
    }
}

/// What is below a variable, as far as it is known. Nothing is known of a
/// variable that nothing is below: it is not `!`, which is a type, and
/// beside `!` it is still not known.
enum Below<S>
where
    S: TypeSystem,
{
    Unknown,
    Is(Quotient<S>),
}

impl<S> Clone for Below<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Unknown => Self::Unknown,
            Self::Is(known) => Self::Is(known.clone()),
        }
    }
}

impl<S> PartialEq for Below<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Unknown, Self::Unknown) => true,
            (Self::Is(a), Self::Is(b)) => a == b,
            _ => false,
        }
    }
}

/// Both: what is not known is so beside `!`, and is what a type that is
/// not `!` says.
fn joined<S>(a: Below<S>, b: &Below<S>) -> Below<S>
where
    S: TypeSystem,
{
    match (a, b) {
        (Below::Unknown, Below::Unknown) => Below::Unknown,
        (Below::Unknown, Below::Is(known)) if known.is_never() => Below::Unknown,
        (Below::Unknown, Below::Is(known)) => Below::Is(known.clone()),
        (Below::Is(known), Below::Unknown) if known.is_never() => Below::Unknown,
        (Below::Is(known), Below::Unknown) => Below::Is(known),
        (Below::Is(a), Below::Is(b)) => Below::Is(a.join(b)),
    }
}

/// Every one of `each`, joined: not known where there is none.
fn joined_of<S, I>(each: I) -> Below<S>
where
    S: TypeSystem,
    I: IntoIterator<Item = Below<S>>,
{
    each.into_iter()
        .reduce(|so_far, one| joined(so_far, &one))
        .unwrap_or(Below::Unknown)
}

/// Whether `quotient` is generics and nothing joined with them.
fn is_generic_alone<S>(quotient: &Quotient<S>) -> bool
where
    S: TypeSystem,
{
    quotient.is_generic() && quotient.concrete().is_never()
}

/// What a variable is, by what is below it and what is met above it: not
/// known where what is below it is not. Draws nothing.
fn value_of<S>(below: &Below<S>, above: Option<&Domain<S>>) -> Below<S>
where
    S: TypeSystem,
{
    let inner = above.map_or(&Domain::Any, Domain::inner);
    let level = above.and_then(Domain::level);
    if let Below::Is(error @ Quotient::Error(_)) = below {
        return Below::Is(error.clone());
    }
    if *inner == Domain::Empty {
        return Below::Is(Quotient::error(Reason::EmptyDomain {
            by: Vars::default(),
        }));
    }
    let Below::Is(below) = below else {
        return Below::Unknown;
    };
    if below.is_generic() {
        // A generic of a lambda deeper than the variable has left its lambda.
        if let Some(level) = level {
            let escaped: Vec<Reason> = below
                .names()
                .filter(|name| name.level > level)
                .map(|name| Reason::GenericEscapesLevel {
                    name,
                    by: Vars::default(),
                })
                .collect();
            if !escaped.is_empty() {
                return Below::Is(
                    escaped
                        .into_iter()
                        .map(Quotient::error)
                        .reduce(|joined, one| joined.join(&one))
                        .expect("a generic has escaped"),
                );
            }
        }
        // What is joined with the generics is within what is above, and so
        // is each generic.
        if !is_within(&below.concrete(), inner) {
            return Below::Is(Quotient::error(Reason::OutOfDomain {
                by: Vars::default(),
            }));
        }
        let mut value = below.clone();
        for name in below.names().collect::<Vec<_>>() {
            value = value.join(&Quotient::of_bound(name, inner.clone()));
        }
        return Below::Is(value);
    }
    Below::Is(if is_within(below, inner) {
        below.clone()
    } else {
        Quotient::error(Reason::OutOfDomain {
            by: Vars::default(),
        })
    })
}

/// What the variables tied are where nothing says what they are and no layer
/// is left, by what is met above them; `named_by` is one of them.
///
/// Where one of them is drawn in a lambda, they are a generic of the lambda:
/// of the shallowest that one of them is of, within what is met above them.
/// They are what each use of the lambda says. Where one of them is in no
/// lambda, no lambda has that generic, and it is the error. Where none of
/// them is drawn in a lambda, they are the default.
fn fallen<S>(above: Option<&Domain<S>>, named_by: ClassId) -> Quotient<S>
where
    S: TypeSystem,
{
    let Some((above, depth)) = above
        .and_then(|above| Some((above, above.depth()?)))
        .filter(|(_, depth)| depth.drawn > 0)
    else {
        return default_of(above);
    };
    let id = u32::try_from(named_by.index()).expect("an id names a generic");
    if depth.limit == 0 {
        let name = Name {
            id,
            level: depth.drawn,
        };
        return Quotient::error(Reason::GenericEscapesLevel {
            name,
            by: Vars::default(),
        });
    }
    let name = Name {
        id,
        level: depth.limit,
    };
    Quotient::of_name(name).join(&Quotient::of_bound(name, above.inner().clone()))
}

/// What a variable with nothing below it and nothing above it that says is,
/// once nothing more is to be seen: the default of its range, the error
/// where the range has none, and `!` where nothing bounds it.
pub(super) fn default_of<S>(above: Option<&Domain<S>>) -> Quotient<S>
where
    S: TypeSystem,
{
    let inner = above.map_or(&Domain::Any, Domain::inner);
    match inner {
        Domain::Range(range) => match range.default() {
            Some((constructor, index)) => Quotient::of_layer(Layer::new(constructor, index, [])),
            None => Quotient::error(Reason::NoDefault {
                by: Vars::default(),
            }),
        },
        Domain::Empty => Quotient::error(Reason::EmptyDomain {
            by: Vars::default(),
        }),
        _ => Quotient::never(),
    }
}

//! What the variables of a partition are decided as.
//!
//! The solver observes a component by layers, lower ones first and each part
//! before what it is a part of, and the variables observed and not decided
//! are a partition once they are decided ([`decide`]). A partition is
//! decided where each variable of it is said what it is; while one is not,
//! there is nothing to decide it by, the layer is skipped, and the partition
//! is one layer longer.
//!
//! A variable is what is joined below it, with what the variables of the
//! partition below it are, checked against what is met above it. One that
//! this says nothing of (nothing is below it, or a generic alone, which says
//! nothing of what a type is) is one type with what it is tied to:
//!
//! - each variable of the partition it is `bound` below: `c ≥ t`, where
//!   nothing says what `t` is, makes `t` what `c` is;
//! - what is at a place of a type with it: where `&t` and `&u8` are joined,
//!   `t` is what is joined at the referent, `u8`.
//!
//! The variables tied so are one type: what each of them says, joined. Where
//! none of them says anything and no layer is left, they are the default of
//! what is met above them. What a generic is within is said once for the
//! partition: every variable of it that is of the generic says what each of
//! them says. Nothing above the partition is read, and nothing is drawn
//! while it is decided.

use std::collections::HashMap;

use super::*;
use crate::solver::Observed;

/// The variables observed and not decided, as one partition, where each of
/// them is said what it is or no layer is left; skips otherwise.
pub(super) fn decide<'c, S>(prefix: &Prefix<'c, Lift<S>>) -> Step<'c, Lift<S>>
where
    S: TypeSystem,
{
    // In the order observed: every variable below one, and every part of
    // what is below it, is before it.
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
    let mut said: Vec<Option<Quotient<S>>> = Vec::with_capacity(pending.len());
    for index in 0..pending.len() {
        let below = lowers[index]
            .iter()
            .filter_map(|lower| said[*lower].as_ref())
            .fold(own[index].cloned(), joined_with);
        said.push(below);
    }
    // One that this says nothing of is tied.
    let is_open: Vec<bool> = (0..pending.len())
        .map(|index| {
            said[index].as_ref().is_none_or(is_generic_alone)
                || value_of(said[index].as_ref(), above[index]).is_none()
        })
        .collect();

    // The ties: a variable nothing is said of with each variable it is
    // bound below, and with each place of a type it is at.
    let mut ties = Ties::new(pending.len());
    for (index, below) in lowers.iter().enumerate() {
        for &lower in below {
            if is_open[lower] {
                ties.tie(lower, index);
            }
        }
    }
    // What is said at each place: by the variables there that are decided,
    // and by those of the partition that something is said of.
    let mut places: Vec<(usize, Vec<At<'c, S>>)> = Vec::new();
    for below in said.iter().flatten() {
        for layer in below.head_layers() {
            for vars in layer.places.values().filter(|vars| vars.len() > 1) {
                let place = ties.place();
                let mut there = Vec::new();
                for id in vars.iter() {
                    match prefix.find(id) {
                        Some(variable) if is_open[at[&variable]] => ties.tie(at[&variable], place),
                        Some(variable) => there.push(At::Pending(at[&variable])),
                        None => there.extend(prefix.quotient(id).map(At::Decided)),
                    }
                }
                places.push((place, there));
            }
        }
    }

    // What the variables tied are: what each of them says, joined. A
    // variable is what is below it with what it is tied to, and what it is
    // goes into what the variables above it are: until nothing is added.
    let mut tied: HashMap<usize, Quotient<S>> = HashMap::new();
    let mut is: Vec<Option<Quotient<S>>> = vec![None; pending.len()];
    loop {
        let mut given: Vec<Option<Quotient<S>>> = Vec::with_capacity(pending.len());
        for index in 0..pending.len() {
            let below = lowers[index]
                .iter()
                .filter_map(|lower| is[*lower].as_ref())
                .chain(tied.get(&ties.of(index)))
                .fold(own[index].cloned(), joined_with);
            is[index] = value_of(below.as_ref(), above[index]);
            given.push(below);
        }
        let mut next: HashMap<usize, Quotient<S>> = HashMap::new();
        let mut say = |of: usize, what: &Quotient<S>| {
            let joined = joined_with(next.remove(&of), what);
            next.extend(joined.map(|joined| (of, joined)));
        };
        for (index, below) in given.iter().enumerate() {
            if let Some(below) = below {
                say(ties.of(index), below);
            }
        }
        for (place, there) in &places {
            for at in there {
                match at {
                    At::Pending(index) => {
                        if let Some(what) = &is[*index] {
                            say(ties.of(*place), what);
                        }
                    }
                    At::Decided(what) => say(ties.of(*place), what),
                }
            }
        }
        if next == tied {
            break;
        }
        tied = next;
    }

    // Each is said what it is, or a layer more is observed.
    let is_said = |index: usize| {
        is[index]
            .as_ref()
            .is_some_and(|what| !is_generic_alone(what))
    };
    if !prefix.is_last() && !(0..pending.len()).all(is_said) {
        return Step::Skip;
    }
    // No layer is left: the variables tied that nothing is said of are the
    // default of what is met above them.
    let mut met: HashMap<usize, Domain<S>> = HashMap::new();
    for index in (0..pending.len()).filter(|index| is[*index].is_none()) {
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
        let below = lowers[index]
            .iter()
            .map(|lower| &values[*lower])
            .chain(tied.get(&of))
            .fold(own[index].cloned(), joined_with);
        let value =
            value_of(below.as_ref(), above[index]).unwrap_or_else(|| default_of(met.get(&of)));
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

/// What is at a place of a type, beside the variables nothing is said of.
enum At<'c, S>
where
    S: TypeSystem,
{
    /// A variable of the partition, by where it is in it.
    Pending(usize),
    Decided(&'c Quotient<S>),
}

/// Which variables of a partition, and places of types, are tied: one type.
struct Ties {
    /// The one each is tied to, itself where it is the one its ties are
    /// named by. The variables of the partition first, then the places.
    to: Vec<usize>,
}

impl Ties {
    fn new(variables: usize) -> Self {
        Self {
            to: (0..variables).collect(),
        }
    }

    /// A place, tied to nothing.
    fn place(&mut self) -> usize {
        self.to.push(self.to.len());
        self.to.len() - 1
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

/// `below` with `other` joined.
fn joined_with<S>(below: Option<Quotient<S>>, other: &Quotient<S>) -> Option<Quotient<S>>
where
    S: TypeSystem,
{
    Some(match below {
        None => other.clone(),
        Some(below) => below.join(other),
    })
}

/// Whether `quotient` is generics and nothing joined with them.
fn is_generic_alone<S>(quotient: &Quotient<S>) -> bool
where
    S: TypeSystem,
{
    quotient.is_generic() && quotient.concrete().is_never()
}

/// What a variable is, by what is joined below it and what is met above
/// it; nothing where neither says. Draws nothing.
pub(super) fn value_of<S>(
    below: Option<&Quotient<S>>,
    above: Option<&Domain<S>>,
) -> Option<Quotient<S>>
where
    S: TypeSystem,
{
    let inner = above.map_or(&Domain::Any, Domain::inner);
    let level = above.and_then(Domain::level);
    if matches!(below, Some(Quotient::Error)) || *inner == Domain::Empty {
        return Some(Quotient::Error);
    }
    // Nothing below: `!` alone is `!`; anything else says nothing yet.
    let Some(below) = below.filter(|below| !below.is_never()) else {
        return match inner {
            Domain::Bottom => Some(Quotient::never()),
            _ => None,
        };
    };
    if below.is_generic() {
        // A generic of a lambda deeper than the variable has left its lambda.
        if let Some(level) = level
            && below.names().any(|name| name.level > level)
        {
            return Some(Quotient::Error);
        }
        // What is joined with the generics is within what is above, and so
        // is each generic.
        if !is_within(&below.concrete(), inner) {
            return Some(Quotient::Error);
        }
        let mut value = below.clone();
        for name in below.names().collect::<Vec<_>>() {
            value = value.join(&Quotient::of_bound(name, inner.clone()));
        }
        return Some(value);
    }
    Some(if is_within(below, inner) {
        below.clone()
    } else {
        Quotient::Error
    })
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
            None => Quotient::Error,
        },
        Domain::Empty => Quotient::Error,
        _ => Quotient::never(),
    }
}

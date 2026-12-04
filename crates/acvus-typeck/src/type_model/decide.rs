//! What the variables of a partition are decided as, and how the parts of
//! each are connected as it is.
//!
//! The solver observes a component by layers, lower ones first, and the
//! variables observed and not decided are a partition once they are decided
//! ([`decide`]). They are decided at the first layer where a quotient is
//! below one of them, and before that there is nothing to decide by: the
//! layer is skipped. Each variable of the partition is what is joined below
//! it, with what the variables of the partition below it are, checked
//! against what is met above it; one that nothing below says anything of is
//! what is joined below the partition, and where that says nothing either,
//! the default of what is met above it. Nothing above a variable is read.
//! Nothing is drawn while a partition is decided; the parts of each variable
//! are connected as it is committed ([`connect`]).

use std::collections::{BTreeMap, HashMap};

use super::*;
use crate::solver::Observed;

/// The variables observed and not decided, as one partition, where a
/// quotient is below one of them or no layer is left; skips otherwise.
pub(super) fn decide<'c, S>(prefix: &Prefix<'c, Lift<S>>) -> Step<'c, Lift<S>>
where
    S: TypeSystem,
{
    // In the order observed: every variable below one is before it.
    let pending: Vec<Observed<'c>> = prefix.undecided().collect();
    // What is joined below the partition.
    let below_partition = pending
        .iter()
        .filter_map(|variable| prefix.joined(*variable).below.as_ref())
        .fold(None, |below: Option<Quotient<S>>, other| {
            Some(match below {
                None => other.clone(),
                Some(below) => below.join(other),
            })
        });
    if below_partition.is_none() && !prefix.is_last() {
        return Step::Skip;
    }
    // What is met above the variables that nothing is placed below: where
    // nothing is below the partition, they are the default of this.
    let above_unplaced = pending
        .iter()
        .map(|variable| prefix.joined(*variable))
        .filter(|joined| joined.below.is_none())
        .filter_map(|joined| joined.above.clone())
        .reduce(|met, above| meet_of(met, &above));

    let mut values: HashMap<Observed<'c>, Quotient<S>> = HashMap::new();
    for &variable in &pending {
        let joined = prefix.joined(variable);
        let below = prefix
            .lowers(variable)
            .into_iter()
            .map(|lower| &values[&lower])
            .fold(joined.below.clone(), |below, lower| {
                Some(match below {
                    None => lower.clone(),
                    Some(below) => below.join(lower),
                })
            });
        let value = value_of(below.as_ref(), joined.above.as_ref())
            // Nothing below it says anything: it is what is joined below the
            // partition.
            .or_else(|| value_of(below_partition.as_ref(), joined.above.as_ref()))
            // The partition says nothing either: its default.
            .unwrap_or_else(|| default_of(above_unplaced.as_ref()));
        values.insert(variable, value);
    }
    let decided: Vec<Quotient<S>> = pending
        .iter()
        .map(|variable| values[variable].clone())
        .collect();
    Step::Decide(pending.into_iter().zip(decided).collect())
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

/// The parts of a variable decided as `quotient`, connected: at each place
/// one variable above the parts joined below now, the decided variables of
/// the component below it with them. It is the layer of the head that is
/// connected, whatever generics are joined with it; a function of generics is
/// kept as it is. What a type of a level has as its parts is of that level
/// too.
pub(super) fn connect<S, D>(
    quotient: Quotient<S>,
    joined: &Joined<Lift<S>>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let Some(layer) = quotient.head_layer() else {
        return quotient;
    };
    let below = joined.below.as_ref().and_then(Quotient::head_layer);
    let connected = connect_layer(layer, below, joined, draw);
    quotient.with_head_layer(connected)
}

/// The layer of a variable decided as `layer`, its parts connected, with
/// `below` the layer of what is joined below it.
fn connect_layer<S, D>(
    layer: &Layer<S>,
    below: Option<&Layer<S>>,
    joined: &Joined<Lift<S>>,
    draw: &mut D,
) -> Layer<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    // The parts below: of what is joined below, where it is of the layer's
    // constructor; none where the layer is a default or was taken from the
    // variables above, with nothing below.
    let places = match below {
        Some(below) if below.constructor == layer.constructor => below.places.clone(),
        _ => layer
            .places
            .keys()
            .map(|place| (place.clone(), Vars::default()))
            .collect(),
    };
    let lower = Layer {
        constructor: layer.constructor.clone(),
        index: layer.index.clone(),
        places,
    };
    let connected = wire(&lower, draw);
    if let Some(level) = joined.above.as_ref().and_then(Domain::level) {
        for part in connected.places.values().flat_map(Vars::iter) {
            draw.above(part, Domain::at_level(level));
        }
    }
    connected
}

/// The layer of a decided variable: the constructor and index of `lower`,
/// and at each place of it the variable above the parts below. Where the
/// place is invariant, the parts below are above it too.
fn wire<S, D>(lower: &Layer<S>, draw: &mut D) -> Layer<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mut places = BTreeMap::new();
    for (place, below) in &lower.places {
        let own = lower.constructor.variance(&lower.index, place);
        let uppers = match own {
            Variance::Invariant => below.clone(),
            Variance::Covariant => Vars::default(),
        };
        let between = draw.bound_between(below.iter(), uppers.iter());
        places.insert(place.clone(), Vars::one(between));
    }
    Layer {
        constructor: lower.constructor.clone(),
        index: lower.index.clone(),
        places,
    }
}

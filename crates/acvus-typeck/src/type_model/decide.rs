//! What the variables of a component are decided as, and how the parts of
//! each are connected as it is.
//!
//! A component is decided at its last layer, all its variables at once
//! ([`decide`]): each is what is joined below it, with what the variables of
//! it below are, checked against what is met above it. A variable that
//! nothing below says anything of (a hole) is what is met above it, with the
//! way down of each variable of the component above it that has a value
//! ([`TypeModel::within`]); where that says no layer, a hole is of the
//! generics of the variables above it that have a value, joined; and where
//! they are of none, a hole with no hole above it is given the default of
//! what is met above it and above the holes below it, which take it.
//! Nothing is drawn while a component is
//! decided; the parts of each are connected as it is committed
//! ([`connect`]).

use std::collections::{BTreeMap, HashMap};

use super::*;
use crate::solver::Observed;

/// Every variable of the component, at its last layer: skips before it.
pub(super) fn decide<'c, S>(prefix: &Prefix<'c, Lift<S>>) -> Step<'c, Lift<S>>
where
    S: TypeSystem,
{
    if !prefix.is_last() {
        return Step::Skip;
    }
    let pending: Vec<Observed<'c>> = prefix.undecided().collect();
    // What a hole was given: by what is above it, or its default.
    let mut given: HashMap<Observed<'c>, Quotient<S>> = HashMap::new();
    loop {
        let values = upward(prefix, &pending, &given);
        let holes: Vec<Observed<'c>> = pending
            .iter()
            .copied()
            .filter(|variable| values[variable].is_none())
            .collect();
        if holes.is_empty() {
            // A generic is one type: what it is within at any variable of
            // the component, it is within at every variable that is of it.
            let within = within_of_each_generic(&pending, &values);
            let decided = pending
                .into_iter()
                .map(|variable| {
                    let value = values[&variable].clone().expect("no hole is left");
                    let tied = value
                        .names()
                        .filter_map(|name| {
                            let (_, domain) = within.iter().find(|(of, _)| *of == name)?;
                            Some(Quotient::of_bound(name, domain.clone()))
                        })
                        .fold(value.clone(), |tied, bound| tied.join(&bound));
                    (variable, tied)
                })
                .collect();
            return Step::Decide(decided);
        }
        // What is met above a hole: what was gathered above it, and the way
        // down of each variable of the component above it that has a value.
        let above_of = |hole: Observed<'c>| -> Option<Domain<S>> {
            let mut met = prefix.joined(hole).above.clone();
            for upper in prefix.uppers(hole) {
                if let Some(value) = &values[&upper] {
                    let down = <Lift<S> as TypeModel>::within(value, &());
                    met = Some(match met {
                        None => down,
                        Some(met) => meet_of(met, &down),
                    });
                }
            }
            met
        };
        // A hole is what is met above it, where that says what it is.
        let mut took = false;
        for &hole in &holes {
            if let Some(value) = value_of(None, above_of(hole).as_ref()) {
                given.insert(hole, value);
                took = true;
            }
        }
        if took {
            continue;
        }
        // No layer is met above any hole: a hole is of the generics of the
        // variables above it that have a value, joined, each within what is
        // met above the hole. The holes above it are what is joined below
        // them, and so of the same generics.
        for &hole in &holes {
            let generics = prefix
                .uppers(hole)
                .into_iter()
                .filter_map(|upper| values[&upper].as_ref())
                .flat_map(|value| value.names())
                .fold(Quotient::never(), |joined, name| {
                    joined.join(&Quotient::of_name(name))
                });
            if generics.is_generic() {
                let value = value_of(Some(&generics), above_of(hole).as_ref())
                    .expect("a variable with a generic below it is said");
                given.insert(hole, value);
                took = true;
            }
        }
        if took {
            continue;
        }
        // Nothing above says: a hole with no hole above it is the default of
        // what is met above it and above every hole below it, which take
        // what it is. The bounds among the holes have no cycle (S1), so one
        // has no hole above it.
        let is_top = |hole: Observed<'c>| {
            prefix
                .uppers(hole)
                .into_iter()
                .all(|upper| values[&upper].is_some())
        };
        let tops: Vec<Observed<'c>> = holes.iter().copied().filter(|hole| is_top(*hole)).collect();
        assert!(
            !tops.is_empty(),
            "holes are left, and each of them has a hole above it"
        );
        for top in tops {
            let mut met = above_of(top);
            for hole in holes_below(prefix, top, &holes) {
                if let Some(above) = above_of(hole) {
                    met = Some(match met {
                        None => above,
                        Some(met) => meet_of(met, &above),
                    });
                }
            }
            given.insert(top, default_of(met.as_ref()));
        }
    }
}

/// What each generic is within in the component: the meet of what it is
/// within at each variable that is of it.
fn within_of_each_generic<'c, S>(
    pending: &[Observed<'c>],
    values: &HashMap<Observed<'c>, Option<Quotient<S>>>,
) -> Vec<(Name, Domain<S>)>
where
    S: TypeSystem,
{
    let mut within: Vec<(Name, Domain<S>)> = Vec::new();
    for variable in pending {
        let Some(value) = &values[variable] else {
            continue;
        };
        for (name, domain) in value.bounds() {
            let Some(domain) = domain else {
                continue;
            };
            match within.iter_mut().find(|(of, _)| *of == name) {
                Some((_, met)) => {
                    let taken = std::mem::replace(met, Domain::Any);
                    *met = meet_of(taken, domain);
                }
                None => within.push((name, domain.clone())),
            }
        }
    }
    within
}

/// The holes below `top`, by way of holes.
fn holes_below<'c, S>(
    prefix: &Prefix<'c, Lift<S>>,
    top: Observed<'c>,
    holes: &[Observed<'c>],
) -> Vec<Observed<'c>>
where
    S: TypeSystem,
{
    let mut found: Vec<Observed<'c>> = Vec::new();
    let mut next = vec![top];
    while let Some(at) = next.pop() {
        for lower in prefix.lowers(at) {
            if holes.contains(&lower) && !found.contains(&lower) {
                found.push(lower);
                next.push(lower);
            }
        }
    }
    found
}

/// What each variable is, lower ones first: what is joined below it, with
/// what the variables of the component below it are; or, where that says
/// nothing, what it was given. `None` for a hole.
fn upward<'c, S>(
    prefix: &Prefix<'c, Lift<S>>,
    pending: &[Observed<'c>],
    given: &HashMap<Observed<'c>, Quotient<S>>,
) -> HashMap<Observed<'c>, Option<Quotient<S>>>
where
    S: TypeSystem,
{
    let mut values: HashMap<Observed<'c>, Option<Quotient<S>>> = HashMap::new();
    for &variable in pending {
        let joined = prefix.joined(variable);
        let mut below = joined.below.clone();
        for lower in prefix.lowers(variable) {
            if let Some(Some(of_lower)) = values.get(&lower) {
                below = Some(match below {
                    None => of_lower.clone(),
                    Some(below) => below.join(of_lower),
                });
            }
        }
        let says_nothing = below.as_ref().is_none_or(Quotient::is_never);
        let value = match given.get(&variable) {
            Some(given) if says_nothing => Some(given.clone()),
            _ => value_of(below.as_ref(), joined.above.as_ref()),
        };
        values.insert(variable, value);
    }
    values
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
    // Nothing below: a layer is taken from above, its places what is above;
    // `!` alone is `!`; anything else says nothing yet.
    let Some(below) = below.filter(|below| !below.is_never()) else {
        return match inner {
            Domain::Within(upper) => Some(Quotient::of_layer(upper.clone())),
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
/// one variable between the parts below and the parts above. A layer that
/// came from below is connected to what is joined below now, the decided
/// variables of the component below it with it; one taken from above, with
/// nothing below, is below the parts it was taken with. It is the layer of
/// the head that is connected, whatever generics are joined with it; a
/// function of generics is kept as it is. What a type of a level has as its
/// parts is of that level too.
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
    let above = joined.above.as_ref().map(Domain::inner);
    let upper = match above {
        Some(Domain::Within(upper)) => Some(upper),
        _ => None,
    };
    let connected = match below {
        Some(below) if below.constructor == layer.constructor => {
            let lower = Layer {
                constructor: layer.constructor.clone(),
                index: layer.index.clone(),
                places: below.places.clone(),
            };
            wire(&lower, upper, draw)
        }
        _ => {
            let taken = Layer {
                constructor: layer.constructor.clone(),
                index: layer.index.clone(),
                places: layer
                    .places
                    .keys()
                    .map(|place| (place.clone(), Vars::default()))
                    .collect(),
            };
            wire(&taken, Some(layer), draw)
        }
    };
    if let Some(level) = joined.above.as_ref().and_then(Domain::level) {
        for part in connected.places.values().flat_map(Vars::iter) {
            draw.above(part, Domain::at_level(level));
        }
    }
    connected
}

/// The layer of a decided variable: the constructor and index of `lower`,
/// and at each place of it the variable between the parts below and the
/// parts above.
///
/// Where the variable's own place is invariant, the parts below are above
/// it too; where the upper layer's place is invariant, the parts above are
/// below it too.
fn wire<S, D>(lower: &Layer<S>, upper: Option<&Layer<S>>, draw: &mut D) -> Layer<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mut places = BTreeMap::new();
    for (place, below) in &lower.places {
        let own = lower.constructor.variance(&lower.index, place);
        let (above, outer) = match upper.and_then(|upper| {
            let above = upper.places.get(place)?;
            Some((above, upper.constructor.variance(&upper.index, place)))
        }) {
            Some((above, outer)) => (above.clone(), outer),
            None => (Vars::default(), Variance::Covariant),
        };
        let mut lowers = below.clone();
        let mut uppers = above.clone();
        if outer == Variance::Invariant {
            lowers.extend(&above);
        }
        if own == Variance::Invariant {
            uppers.extend(below);
        }
        let between = draw.bound_between(lowers.iter(), uppers.iter());
        places.insert(place.clone(), Vars::one(between));
    }
    Layer {
        constructor: lower.constructor.clone(),
        index: lower.index.clone(),
        places,
    }
}

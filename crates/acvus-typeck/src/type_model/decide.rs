//! What a group is decided as, one layer at a time.

use std::collections::BTreeMap;

use super::*;

/// What a group is, by what is below it and what is above it, or nothing
/// where neither says.
pub(super) fn settle<S, D>(joined: &Joined<Lift<S>>, draw: &mut D) -> Option<Quotient<S>>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    // Where clauses say nothing here: a group of no generic has its type by
    // what is below and above it, and its clauses are chosen by reading.
    let above = joined.above.as_ref().map(|above| above.split().0);
    let level = joined.above.as_ref().and_then(Domain::level);
    let decided = settle_layer(joined, above, draw);
    // What a type of a level has as its parts is of that level too.
    if let (Some(level), Some(Quotient::Is(layer))) = (level, &decided) {
        for part in layer.places.values().flat_map(Vars::iter) {
            draw.above(part, Domain::at_level(level));
        }
    }
    decided
}

fn settle_layer<S, D>(
    joined: &Joined<Lift<S>>,
    above: Option<&Domain<S>>,
    draw: &mut D,
) -> Option<Quotient<S>>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    match (&joined.below, above) {
        (Some(Quotient::Error), _) | (_, Some(Domain::Empty)) => Some(Quotient::Error),
        // A generic's group grows to the top of its line before it is
        // decided, so that what it reaches is in one quotient.
        (Some(Quotient::Generic(_)), _) => None,
        (Some(Quotient::Forall(each)), _) => Some(Quotient::Forall(each.clone())),
        // A use's `k`, once every group it is told of is: the copy.
        (Some(Quotient::Boundary(boundary)), _) => Some(copy(boundary, draw)),
        (Some(Quotient::Is(lower)), above) => Some(match above {
            None | Some(Domain::Any) => Quotient::Is(wire(lower, None, draw)),
            Some(Domain::Range(range)) if range.contains(&lower.constructor) => {
                Quotient::Is(wire(lower, None, draw))
            }
            Some(Domain::Within(upper)) if lower.is_below(upper) => {
                Quotient::Is(wire(lower, Some(upper), draw))
            }
            // A layer is below no other constructor's layer, and not below
            // `!`.
            Some(
                Domain::Range(_)
                | Domain::Within(_)
                | Domain::Bottom
                | Domain::Empty
                | Domain::Where(..),
            ) => Quotient::Error,
        }),
        // Nothing below: the layer is taken from above, with nothing below
        // any of its parts.
        (None | Some(Quotient::Never), Some(Domain::Within(upper))) => {
            let taken = Layer {
                constructor: upper.constructor.clone(),
                index: upper.index.clone(),
                places: upper
                    .places
                    .keys()
                    .map(|place| (place.clone(), Vars::default()))
                    .collect(),
            };
            Some(Quotient::Is(wire(&taken, Some(upper), draw)))
        }
        (None | Some(Quotient::Never), Some(Domain::Bottom)) => Some(Quotient::Never),
        // Nothing below and nothing that says which type: what is above the
        // group, or its default once nothing is.
        (
            None | Some(Quotient::Never),
            None | Some(Domain::Any | Domain::Range(_) | Domain::Where(..)),
        ) => None,
    }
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

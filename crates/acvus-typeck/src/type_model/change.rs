//! What a value is changed by where it passes into a type that is written:
//! nothing where it passes as it is, and otherwise the one of its
//! candidates, conversions, that goes from the value's node to the written
//! one.
//!
//! A change acts on the value's outermost layer alone: it changes the node
//! and the members, the constructor and the index, and each part is one type
//! with the part it passes into. So a candidate is chosen by outermost layers
//! alone: what the value is below what the candidate takes, and what it
//! gives below what is written. A generic of a candidate that is a scheme is
//! of any layer. What is within is not read: the use of the candidate,
//! drawn as a call is, ties each part, and what does not fit there is the
//! error there.
//!
//! A `settle` finds the candidate ([`settled`]); the `gather` it is settled
//! at draws its use ([`drawn`]).

use super::*;

/// What a `settle` of `of`, which passes into `written`, with the candidates
/// `candidates` is settled at, once the outermost layers it reads are
/// decided: `of` itself where its outermost layer is below what is written,
/// as it is or by a coercion of that layer, which is closer than any
/// conversion ([`Mapping::Below`]); otherwise the candidate that goes from
/// what `of` is to what `written` is, where exactly one does
/// ([`Mapping::Change`]); and the error that there is no candidate where
/// none does, by them all, or several do, by those
/// ([`Mapping::NoCandidate`]).
pub(super) fn settled<S>(
    candidates: &[ClassId],
    parameter: &PlaceOf<S>,
    result: &PlaceOf<S>,
    (of, written): (ClassId, ClassId),
    decided: &Decided<'_, Lift<S>>,
) -> Settled<Lift<S>>
where
    S: TypeSystem,
{
    let (Some(value), Some(is_written)) = (decided.quotient(of), decided.quotient(written)) else {
        return Settled::Pending;
    };
    if let Fits::Yes = is_below(value, is_written) {
        return Settled::Ready {
            mapping: Mapping::Below,
            from: vec![of],
        };
    }
    let mut fitting: Vec<ClassId> = Vec::new();
    for candidate in candidates {
        match goes(*candidate, (parameter, result), (of, written), decided) {
            Fits::Pending => return Settled::Pending,
            Fits::Yes => fitting.push(*candidate),
            Fits::No => {}
        }
    }
    match fitting.as_slice() {
        [one] => Settled::Ready {
            mapping: Mapping::Change {
                parameter: parameter.clone(),
                result: result.clone(),
            },
            from: vec![of, *one],
        },
        [] => Settled::Ready {
            mapping: Mapping::NoCandidate,
            from: candidates.to_vec(),
        },
        several => Settled::Ready {
            mapping: Mapping::NoCandidate,
            from: several.to_vec(),
        },
    }
}

/// What a `gather` of [`Mapping::Change`] draws onto `to`: the use of
/// `function`, as a call is drawn. A variable of the use is above
/// `function`, and below it the layer of `function` at variables of the
/// use's own, `to` at `result`; `of` is below the one at `parameter`.
pub(super) fn drawn<S, D>(
    (parameter, result): (&PlaceOf<S>, &PlaceOf<S>),
    of: ClassId,
    function: (ClassId, &Quotient<S>),
    to: ClassId,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let (candidate, function) = function;
    let layer = layer_of(function)
        .expect("a candidate that goes is a function")
        .0;
    let places: Vec<(PlaceOf<S>, ClassId)> = (layer.places.keys())
        .map(|place| {
            let at = if place == result { to } else { draw.variable() };
            (place.clone(), at)
        })
        .collect();
    let (_, taken) = (places.iter())
        .find(|(place, _)| place == parameter)
        .expect("a candidate that goes takes at the parameter");
    draw.bound(of, *taken);
    let used = draw.variable();
    draw.bound(candidate, used);
    let use_layer = Layer::new(layer.constructor.clone(), layer.index.clone(), places);
    draw.below(used, Quotient::of_layer(use_layer));
}

/// Whether a candidate goes, as far as is decided.
enum Fits {
    Yes,
    No,
    /// What is to be read is not decided yet.
    Pending,
}

impl Fits {
    /// Both, where each is decided.
    fn and(self, other: impl FnOnce() -> Fits) -> Fits {
        match self {
            Fits::Yes => other(),
            settled => settled,
        }
    }
}

/// The layer of a function, as it is defined or used, and the lambda level
/// its generics are of where it is defined.
fn layer_of<S>(function: &Quotient<S>) -> Option<(&Layer<S>, Option<u32>)>
where
    S: TypeSystem,
{
    match function.normal_form() {
        Normal::Function(forall) => Some((&forall.layer, Some(forall.level))),
        Normal::Layer(layer) | Normal::Instance(quotient::Instance { layer, .. }) => {
            Some((layer, None))
        }
        _ => None,
    }
}

/// Whether `candidate`, a function, goes from what `of` is to what
/// `written` is: `of` is below what it takes at `parameter`, and what it
/// gives at `result` is below `written`, by their outermost layers.
fn goes<S>(
    candidate: ClassId,
    (parameter, result): (&PlaceOf<S>, &PlaceOf<S>),
    (of, written): (ClassId, ClassId),
    decided: &Decided<'_, Lift<S>>,
) -> Fits
where
    S: TypeSystem,
{
    let Some(function) = decided.quotient(candidate) else {
        return Fits::Pending;
    };
    let Some((layer, level)) = layer_of(function) else {
        return Fits::No;
    };
    let (Some(takes), Some(gives)) = (layer.at(parameter), layer.at(result)) else {
        return Fits::No;
    };
    let own = |pattern| (pattern, level);
    outermost_below(of, own(takes), decided)
        .and(|| outermost_below_pattern(own(gives), written, decided))
}

/// Whether what `value` is is below what `pattern` is, by their outermost
/// layers: a generic of the candidate's own, of `level` or deeper, is above
/// any.
fn outermost_below<S>(
    value: ClassId,
    (pattern, level): (ClassId, Option<u32>),
    decided: &Decided<'_, Lift<S>>,
) -> Fits
where
    S: TypeSystem,
{
    let (Some(lower), Some(upper)) = (decided.quotient(value), decided.quotient(pattern)) else {
        return Fits::Pending;
    };
    if is_own(upper, level) {
        return Fits::Yes;
    }
    is_below(lower, upper)
}

/// Whether what `pattern`, of a candidate, is is below what `upper` is, by
/// their outermost layers: a generic of the candidate's own, of `level` or
/// deeper, is below any.
fn outermost_below_pattern<S>(
    (pattern, level): (ClassId, Option<u32>),
    upper: ClassId,
    decided: &Decided<'_, Lift<S>>,
) -> Fits
where
    S: TypeSystem,
{
    let (Some(lower), Some(upper)) = (decided.quotient(pattern), decided.quotient(upper)) else {
        return Fits::Pending;
    };
    if is_own(lower, level) {
        return Fits::Yes;
    }
    is_below(lower, upper)
}

/// Whether `quotient` is a generic of a scheme defined at `level` or deeper.
fn is_own<S>(quotient: &Quotient<S>, level: Option<u32>) -> bool
where
    S: TypeSystem,
{
    let is_own = |name: &Name| level.is_some_and(|level| name.level >= level);
    matches!(
        quotient.normal_form(),
        Normal::Name(name) | Normal::Itself { name, .. } if is_own(&name)
    )
}

/// Whether `lower`'s outermost layer is below `upper`'s: `!` is below any;
/// a layer is below a layer of its constructor whose index is above its own;
/// anything else is below what is the same.
fn is_below<S>(lower: &Quotient<S>, upper: &Quotient<S>) -> Fits
where
    S: TypeSystem,
{
    if lower.is_never() {
        return Fits::Yes;
    }
    let (Some(lower), Some(upper)) = (lower.as_shape(), upper.as_shape()) else {
        return if lower == upper { Fits::Yes } else { Fits::No };
    };
    let constructor = &upper.constructor;
    let below = *constructor == lower.constructor
        && constructor.join(&lower.index, &upper.index) == upper.index;
    if below { Fits::Yes } else { Fits::No }
}

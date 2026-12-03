//! What is taken across a phase: a layer with parts of its own, and what
//! is below a use of a function of generics.

use std::collections::BTreeMap;

use super::*;

/// What is below a use of a function of generics, where it is `lower` in
/// the function: a layer is taken across, each part as what it is at the
/// use. A group of a generic is not: it is copied by the use's `k`, and
/// taken from there.
pub(super) fn instantiate_below<S, D>(
    instance: &Instance,
    lower: &Quotient<S>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    match lower {
        Quotient::Generic(_) => Quotient::Never,
        Quotient::Is(layer) => Quotient::Is(across(layer, draw, |draw, part, copy| {
            draw.apply(Mapping::Instance(instance.to(copy)), part, copy);
        })),
        Quotient::Never
        | Quotient::Error
        | Quotient::Forall(_)
        | Quotient::Boundary(_)
        | Quotient::Copied(_) => lower.clone(),
    }
}

/// `layer` taken across a phase: the same constructor and index, and at each
/// place a fresh variable, which `relate` relates to the part it stands for
/// by an edge, so that it is what the part is once the part is decided.
///
/// A part of a decided layer is of the layer's phase. Were the layer taken
/// with its parts as they are, they would be parts of what it is taken to as
/// well, and wait for that, a later phase; and a bound drawn to them from
/// there would make them wait for it. So the parts are not taken: what they
/// are is, one layer at a time. A variable at two places of the layer stands
/// for one fresh variable.
pub(super) fn across<S, D, F>(layer: &Layer<S>, draw: &mut D, mut relate: F) -> Layer<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
    F: FnMut(&mut D, ClassId, ClassId),
{
    let mut copies: Vec<(ClassId, ClassId)> = Vec::new();
    let mut places = BTreeMap::new();
    for (place, parts) in &layer.places {
        let mut copied = Vars::default();
        for part in parts.iter() {
            let copy = match copies.iter().find(|(of, _)| *of == part) {
                Some((_, copy)) => *copy,
                None => {
                    let copy = draw.variable();
                    relate(draw, part, copy);
                    copies.push((part, copy));
                    copy
                }
            };
            copied.extend(&Vars::one(copy));
        }
        places.insert(place.clone(), copied);
    }
    Layer {
        constructor: layer.constructor.clone(),
        index: layer.index.clone(),
        places,
    }
}

//! What is taken across a phase: a layer with parts of its own.

use std::collections::BTreeMap;

use super::*;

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
        let mut copied = Holes::default();
        for hole in parts.each() {
            let copy = match copies.iter().find(|(of, _)| *of == hole.part) {
                Some((_, copy)) => *copy,
                None => {
                    let copy = draw.variable();
                    relate(draw, hole.part, copy);
                    copies.push((hole.part, copy));
                    copy
                }
            };
            copied.extend(&Holes::one(copy, hole.index.clone()));
        }
        places.insert(place.clone(), copied);
    }
    Layer {
        constructor: layer.constructor.clone(),
        index: layer.index.clone(),
        places,
    }
}

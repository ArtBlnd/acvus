//! A tie that is decided as a type: the type in its normal form, and what
//! is above the tie drawn above its parts.
//!
//! The normal form is the quotient's ([`quotient::normal`]): one variable at
//! each place, one generic at most. What is above a tie is of its parts too
//! ([`of_parts`]): the level of the lambda it is declared in, above each
//! part; and, a generic having no head to check, all that is above it, above
//! what it is within.

use super::*;

/// `value`, what a tie is, in its normal form; `above` is what is above the
/// tie, which is drawn above its parts.
pub(super) fn normal<S, D>(
    value: Quotient<S>,
    above: Option<&Domain>,
    prefix: &Prefix<'_, Lift<S>>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mut read = |id| prefix.quotient(id).cloned();
    let drawn = above.map(|above| above.depth().drawn);
    let value = quotient::normal(value, drawn, &mut read, draw);
    of_parts(&value, above, prefix, draw);
    value
}

/// Draws what is above a tie that is of its parts too above the parts of
/// `value`, what the tie is. What is of a level has parts of that level,
/// and a generic of a deeper lambda may be at no place of it either. A
/// generic has no head to check, so what is above it is above its part,
/// which is decided after every variable the generic is below.
///
/// What is in the type of a function has each part in it too: the part of a
/// generic, a place of a layer, of a function or of a case, and what a case
/// says something of. The parts are those the solver decides after the tie
/// (`Quotient::parts`), so none is left out.
///
/// # Panics
/// A generic of `value` has a part that is decided: the generic was given
/// here after what it is within was said.
fn of_parts<S, D>(
    value: &Quotient<S>,
    above: Option<&Domain>,
    prefix: &Prefix<'_, Lift<S>>,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    for name in value.names() {
        assert!(
            prefix.quotient(name.part).is_none(),
            "a generic is met after its part is decided"
        );
        draw.above(name.part, Domain::part_of(name));
    }
    let Some(above) = above else {
        return;
    };
    if let Some(of) = above.depth().in_type {
        for part in value.parts() {
            if prefix.quotient(part).is_none() {
                draw.above(part, Domain::in_type(of));
            }
        }
    }
    // The places of a function are of its own lambda, deeper than the
    // function is: its level is not theirs. What is one of several has the
    // places of each case.
    let level = above.level();
    for case in value.cases() {
        let Some(layer) = case.as_shape() else {
            continue;
        };
        for part in layer.places.values().flat_map(Vars::iter) {
            if prefix.quotient(part).is_none() {
                draw.above(part, Domain::at_level(level));
            }
        }
    }
}

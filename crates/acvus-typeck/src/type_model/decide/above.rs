//! What a tie that nothing below says one type of is: what is above it.
//!
//! A variable that what is below it says one type of is the least type
//! above that: the join. One that nothing below says one type of, nothing
//! being below it or what is below it being one of several, is the greatest
//! type below what is above it: the meet. The variables of the partition
//! that are so and are `bound` to one another are one tie, and what is above
//! the tie is each variable above a variable of it that is said from below,
//! and each decided variable above one ([`from_above`]).

use super::*;

/// What the tie is, by `above`, what is above it: each variable above a
/// variable of it that is said from below, and each decided variable above
/// one, by its id, with what it is. `cases` is what is below the tie, where
/// that is one of several: the tie is one of them. `drawn` is how deep the
/// lambda the tie is drawn in is, where that is said.
///
/// - One type above it is what it is.
/// - Layers, `!` and the error are met ([`Quotient::meet`]); where no type
///   is below them all, the tie is the error: no candidate.
/// - A function as it is defined is met as an instance of it.
/// - Where a generic is above it, the tie is a generic of a part made here,
///   below the part of each generic above it and below a variable that each
///   other type above it is below: what is above a generic is said of what
///   it is within.
///
/// Of `cases`, the tie is the one below what is above it, or, of several,
/// the default; the error where none is. Below a generic it is the generic,
/// within the cases.
///
/// # Panics
/// `above` is empty.
pub(super) fn from_above<S, D>(
    cases: Option<&Quotient<S>>,
    above: &[(ClassId, Quotient<S>)],
    drawn: Option<u32>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    assert!(
        !above.is_empty(),
        "a tie said from above has something above it"
    );
    let by: Vars = above.iter().map(|(id, _)| *id).collect();
    let mut distinct: Vec<Quotient<S>> = Vec::new();
    for (_, value) in above {
        if !distinct.contains(value) {
            distinct.push(value.clone());
        }
    }
    let met = match distinct.as_slice() {
        [one] => one.clone(),
        _ => match met_of(distinct, drawn, draw) {
            Some(met) => met,
            None => return Quotient::error(Reason::NoCandidate { by }),
        },
    };
    if met.is_error() {
        return Quotient::error(Reason::Propagated { by });
    }
    let Some(cases) = cases else {
        return met;
    };
    if met.names().next().is_some() {
        return cases.clone().join(&met);
    }
    let kept: Vec<(Quotient<S>, bool)> = (cases.marked().into_iter())
        .filter(|(case, _)| is_below(case, &met))
        .collect();
    match kept.as_slice() {
        [] => Quotient::error(Reason::NoCandidate { by }),
        [(one, _)] => one.clone(),
        _ => {
            let several = Quotient::either_marked(kept);
            several.default_case().unwrap_or_else(|| {
                Quotient::error(Reason::NoDefault {
                    by: Vars::default(),
                })
            })
        }
    }
}

/// The meet of `each`, two or more types: of layers, `!` and the error, as
/// [`Quotient::meet`] says, a function as it is defined being an instance of
/// it; where a generic is of them, a generic below each. Nothing where no
/// type is below them all.
fn met_of<S, D>(each: Vec<Quotient<S>>, drawn: Option<u32>, draw: &mut D) -> Option<Quotient<S>>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let opened: Vec<Quotient<S>> = (each.into_iter())
        .map(|value| match value.as_forall() {
            Some(forall) => instance_of(forall, drawn, draw),
            None => value,
        })
        .collect();
    if opened.iter().all(Quotient::is_met_as_layer) {
        let mut each = opened.iter();
        let first = each.next().expect("two types at least").clone();
        return each.try_fold(first, |met, one| met.meet(one));
    }
    let level = (opened.iter())
        .flat_map(|value| match value.normal_form() {
            Normal::Name(name) | Normal::Itself { name, .. } => Some(name.level),
            _ => None,
        })
        .max()
        .expect("what is met as no layer is a generic");
    let part = draw.variable();
    for value in &opened {
        match value.normal_form() {
            Normal::Name(name) | Normal::Itself { name, .. } => draw.bound(part, name.part),
            _ => {
                let holding = draw.variable();
                draw.below(holding, value.clone());
                draw.bound(part, holding);
            }
        }
    }
    Some(Quotient::of_name(Name { part, level }))
}

/// Whether `case` is below `upper`, as a layer: `!` is below any type, and
/// a layer is below one of its constructor whose index is above its own.
/// What holds where a variable is the case is no part of what it is.
fn is_below<S>(case: &Quotient<S>, upper: &Quotient<S>) -> bool
where
    S: TypeSystem,
{
    let case = case.without_consequents();
    if case.is_never() {
        return true;
    }
    let (Some(case), Some(upper)) = (case.as_shape(), upper.as_shape()) else {
        return false;
    };
    case.constructor == upper.constructor
        && case.constructor.join(&case.index, &upper.index) == upper.index
}

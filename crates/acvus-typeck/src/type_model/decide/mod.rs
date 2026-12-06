//! What the variables of a partition are decided as.
//!
//! The solver observes a component by layers, lower ones first, and the
//! variables observed and not decided are a partition once they are decided
//! ([`decide`](fn@decide)). The solver has made each cycle of bounds one class, so the
//! variables of a partition and the bounds between them are acyclic.
//!
//! One rule decides each variable, by its side: a variable that what is
//! below it says one type of is the least type above that, the join; one
//! that nothing below says one type of is the greatest type below what is
//! above it, the meet. What is said from below of each variable alone is
//! read first; the variables said from above that are `bound` to one another
//! are one tie, one type, and what is above the tie is the variables said
//! from below above it and the decided variables above it. A tie with nothing
//! above it is what nothing says of: a generic of its lambda, its default, or
//! `!`.
//!
//! | along | what there is | where |
//! |---|---|---|
//! | from below | what is below, joined, and below what is decided above | [`Partition::values`], [`order::below`] |
//! | from above | what is above, met; and of what is below, the case below it | [`order::met`], [`order::below`] |
//! | nothing | of what is above as a domain: a generic, the default, `!` | [`sides::fallen`] |
//! | how deep | the head is decided here; a place of it is a variable, decided after | [`normal`](fn@normal) |
//!
//! A partition is decided in this order, nothing being drawn onto a variable
//! before the last:
//!
//! 1. it is read from the solver ([`Partition::read`]);
//! 2. each variable alone is what is below it ([`Partition::values`]), and is
//!    said from below where that is one type;
//! 3. one said from above waits while a variable above it is not observed
//!    yet;
//! 4. each variable said from below is that type, or the error where it
//!    exceeds what is decided above it ([`Reasons`]), and is given one
//!    variable at each place ([`normal`](fn@normal));
//! 5. each tie said from above is what is above it says, now decided, and is
//!    given one variable at each place.
//!
//! Nothing above the partition is read but what is decided.

mod normal;
mod order;
mod partition;
mod reasons;
mod sides;
mod ties;

use super::*;
use crate::solver::Observed;
use normal::normal;
use order::{Broken, Upper};
use partition::Partition;
use reasons::Reasons;
use sides::Below;
use ties::Ties;

/// What is decided above `variable`, each by its id, with what it is, and
/// whether it is below the variable too: what each is with each generic of
/// it that is one type with what it is within merged with that, as it is
/// read wherever a type is ([`quotient::merged`]).
fn decided_above<'c, S>(
    variable: Observed<'c>,
    prefix: &Prefix<'c, Lift<S>>,
) -> Vec<(ClassId, Quotient<S>, bool)>
where
    S: TypeSystem,
{
    let mut read = |id| prefix.quotient(id).cloned();
    (prefix.decided_above(variable).into_iter())
        .map(|(upper, decided, is_one)| {
            (upper, quotient::merged(decided.clone(), &mut read), is_one)
        })
        .collect()
}

/// The error that `broken` says, by `by`.
fn broken_by<S>(broken: Broken, by: Vars) -> Quotient<S>
where
    S: TypeSystem,
{
    Quotient::error(match broken {
        Broken::Exceeds => Reason::Exceeds { by },
        Broken::Differs => Reason::Differs { by },
        Broken::NoCandidate => Reason::NoCandidate { by },
    })
}

/// `value`, what `variable` is said from below, below each variable decided
/// above it ([`order::below`]): what it is, or the error, by the decided
/// variable it is not below.
fn under_decided<'c, S, D>(
    value: Quotient<S>,
    variable: Observed<'c>,
    prefix: &Prefix<'c, Lift<S>>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mut read = |id| prefix.quotient(id).cloned();
    let mut value = value;
    for (id, decided, is_one) in decided_above(variable, prefix) {
        let upper = Upper {
            is: &decided,
            id: Some(id),
            is_one,
        };
        value = match order::below(value, upper, &mut read, draw) {
            Ok(value) => value,
            Err(broken) => return broken_by(broken, Vars::one(id)),
        };
    }
    value
}

/// `value`, what the tie of `members` is decided as, where no part of it
/// reaches a variable of the tie: a type that has itself as a part is no
/// type, and is the error, by the part of it the way back is by.
///
/// What is decided is gone down through, each variable once: what it is
/// decided as has the parts that are gone down to next. Where a variable is
/// not decided, the way stops there: it is checked where it is decided, and
/// one that waits for itself as a part is not decided at all (S8).
fn acyclic<'c, S>(
    value: Quotient<S>,
    members: &[usize],
    partition: &Partition<'c, S>,
    prefix: &Prefix<'c, Lift<S>>,
) -> Quotient<S>
where
    S: TypeSystem,
{
    let is_member = |id: ClassId| {
        let observed = prefix.find(id);
        observed.is_some_and(|observed| members.contains(&partition.at[&observed]))
    };
    let mut visited: Vec<ClassId> = Vec::new();
    for first in value.parts() {
        let mut ahead = vec![first];
        while let Some(id) = ahead.pop() {
            if is_member(id) {
                return Quotient::error(Reason::Cyclic {
                    by: Vars::one(first),
                });
            }
            if visited.contains(&id) {
                continue;
            }
            visited.push(id);
            if let Some(decided) = prefix.quotient(id) {
                ahead.extend(decided.parts());
            }
        }
    }
    value
}

/// What a tie said from above is, `above` being what is above it, each by
/// its id with what it is: their meet, and of `cases`, what is below the
/// tie where it is one of several, the case below that, or of several the
/// default. The error that there is no candidate where no type is below
/// them all, or no case is; propagated where each is the error.
fn from_above<'c, S, D>(
    cases: Option<Quotient<S>>,
    above: &[(ClassId, Quotient<S>)],
    drawn: Option<u32>,
    prefix: &Prefix<'c, Lift<S>>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let by: Vars = above.iter().map(|(id, _)| *id).collect();
    let values: Vec<Quotient<S>> = above.iter().map(|(_, value)| value.clone()).collect();
    let Some(met) = order::met(&values, drawn, draw) else {
        return broken_by(Broken::NoCandidate, by);
    };
    if met.is_error() {
        return Quotient::error(Reason::Propagated { by });
    }
    let Some(cases) = cases else {
        return met;
    };
    let mut read = |id| prefix.quotient(id).cloned();
    let upper = Upper {
        is: &met,
        id: None,
        is_one: false,
    };
    match order::below(cases, upper, &mut read, draw) {
        Ok(value) if value.is_several() => value.default_case().unwrap_or_else(|| {
            Quotient::error(Reason::NoDefault {
                by: Vars::default(),
            })
        }),
        Ok(value) => value,
        Err(broken) => broken_by(broken, by),
    }
}

/// The variables observed and not decided, as one partition, each by its
/// side; skips where what is above a variable said from above is not
/// observed, which is of a step of some classes of a component only: a
/// variable above it waits.
pub(super) fn decide<'c, S, D>(prefix: &Prefix<'c, Lift<S>>, draw: &mut D) -> Step<'c, Lift<S>>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let partition = Partition::read(prefix);
    let alone = partition.values();
    // Said from below: what is below it is one type. Nothing below, or one
    // of several, is said from above.
    let from_below: Vec<bool> = (alone.iter())
        .map(|alone| matches!(alone, Below::Is(known) if !known.is_several()))
        .collect();
    let is_waiting = (partition.pending.iter().zip(&from_below))
        .any(|(variable, below)| !*below && prefix.is_unobserved_above(*variable));
    if is_waiting {
        return Step::Skip;
    }
    let ties = Ties::of_bounds(&partition.lowers, |lower, upper| {
        !from_below[lower] && !from_below[upper]
    });
    // Each variable said from below: what is below it, below what is decided
    // above it.
    let mut values: Vec<Quotient<S>> = Vec::with_capacity(partition.len());
    for index in 0..partition.len() {
        let value = match &alone[index] {
            Below::Is(known) if from_below[index] => {
                let variable = partition.pending[index];
                under_decided(known.clone(), variable, prefix, draw)
            }
            _ => Quotient::never(),
        };
        values.push(value);
    }
    let reasons = Reasons {
        partition: &partition,
        ties: &ties,
        from_below: &from_below,
        values: &values,
    };
    let mut decided: Vec<Option<Quotient<S>>> = vec![None; partition.len()];
    for index in (0..partition.len()).filter(|index| from_below[*index]) {
        decided[index] = Some(if values[index].is_error() {
            reasons.explained(index, &[index], prefix)
        } else {
            let above = partition.above(&[index]);
            let value = normal(values[index].clone(), above.as_ref(), prefix, draw);
            acyclic(value, &[index], &partition, prefix)
        });
    }
    // Each tie said from above: what is above it, decided now.
    for members in ties.each().iter().filter(|members| !from_below[members[0]]) {
        let value = said_from_above(
            members,
            &partition,
            &alone,
            &from_below,
            &decided,
            prefix,
            draw,
        );
        for &member in members {
            decided[member] = Some(value.clone());
        }
    }
    let decided = decided
        .into_iter()
        .map(|decided| decided.expect("each variable is of one tie"));
    let decided = partition.pending.iter().copied().zip(decided).collect();
    // A step of some classes of a component only is of what is said
    // whatever is above it: the partition is committed, and the parts of
    // what it is are scheduled. The rest of the component may wait for one.
    if prefix.is_cut() {
        Step::Commit(decided)
    } else {
        Step::Decide(decided)
    }
}

/// What the tie of `members`, said from above, is decided as: what is above
/// it met ([`order::met`]), of the variables said from below, as `decided`
/// has them, and the decided variables; and where nothing is, of what is
/// above it as a domain ([`sides::fallen`]). What is below it, one of
/// several, is what it may be: the case below what is above it
/// ([`order::below`]), or of several the default.
fn said_from_above<'c, S, D>(
    members: &[usize],
    partition: &Partition<'c, S>,
    alone: &[Below<S>],
    from_below: &[bool],
    decided: &[Option<Quotient<S>>],
    prefix: &Prefix<'c, Lift<S>>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let cases = (members.iter())
        .map(|member| alone[*member].clone())
        .reduce(|so_far, one| sides::joined(so_far, &one));
    let cases = match cases {
        Some(Below::Is(cases)) => Some(cases),
        _ => None,
    };
    let mut above: Vec<(ClassId, Quotient<S>)> = Vec::new();
    for (upper, lowers) in partition.lowers.iter().enumerate() {
        let is_above = members.iter().any(|member| lowers.contains(member));
        if is_above && from_below[upper] {
            let Some(value) = &decided[upper] else {
                panic!("a variable said from below is decided before what is below it");
            };
            above.push((partition.pending[upper].id(), value.clone()));
        }
    }
    for member in members {
        for (upper, quotient, _) in decided_above(partition.pending[*member], prefix) {
            if above.iter().all(|(at, _)| *at != upper) {
                above.push((upper, quotient));
            }
        }
    }
    let domain = partition.above(members);
    let value = if above.is_empty() {
        let named_by = partition.pending[members[0]].id();
        sides::fallen(domain.as_ref(), cases.as_ref(), named_by, draw)
    } else {
        let drawn = domain.map(|domain| domain.depth().drawn);
        from_above(cases, &above, drawn, prefix, draw)
    };
    if value.is_error() {
        return value;
    }
    match sides::within(&Below::Is(value), domain.as_ref()) {
        Below::Is(value) if value.is_error() => value,
        Below::Is(value) => {
            let value = normal(value, domain.as_ref(), prefix, draw);
            acyclic(value, members, partition, prefix)
        }
        Below::Unknown => unreachable!("what is known is known within"),
    }
}

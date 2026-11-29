//! Deciding a class: what the domains it was made in, the known types it
//! holds and the classes below it amount to.
//!
//! Of a class below it a class says one thing: once nothing more can be
//! inferred, one that nothing decides is the type of the class above it.

mod parts;

use std::collections::HashSet;

use parts::Places;

use super::{Context, Decided, Domain, Failure, FailureId, TypeError};
use crate::solver::{Class, ClassId, Known, KnownId, Outcome, Parts, Stage, Value, View};

/// A known type that a class holds or is above, with its id.
type Source<'a> = (KnownId, &'a Known<Decided>);

/// What the classes below a class are, taken together.
#[derive(Clone, Copy)]
enum Below {
    /// Every one of them has its type.
    Known,
    /// One of them is still to be decided, and the class waits for it.
    Waiting,
}

impl Value for Domain {
    type Decided = Decided;
    type Context = Context;

    fn decide(
        class: ClassId,
        view: &mut View<'_, Domain>,
        stage: Stage,
        context: &mut Context,
    ) -> Outcome<Domain> {
        let Class::Set {
            below: lower,
            known,
            values,
        } = view.class(class)
        else {
            unreachable!("the solver asks about classes that hold bounds");
        };
        let me = view.find(class);

        let merged: Vec<Source<'_>> = known
            .iter()
            .map(|known| (*known, view.known(*known)))
            .collect();
        let mut below: Vec<Source<'_>> = Vec::new();
        let mut classes_below = Below::Known;
        for lower in lower {
            // A class that is named as its own bound is bounded by nothing.
            if view.find(*lower) == me {
                continue;
            }
            match view.class(*lower) {
                Class::Quotient(known) => below.push((*known, view.known(*known))),
                Class::Set { .. } => classes_below = Below::Waiting,
            }
        }

        // What the class says goes by two things: whether every class below
        // it has its type, and whether the graph is a fixpoint of inferring.
        match classes_below {
            // A class below that is not known yet may raise the value, and
            // how the parts stand to the parts below goes with the value:
            // what a `&mut` refers to is one type with what is below, and
            // what a `&` refers to is only above it. It may turn out a
            // failure too, and this class is then that failure, whatever
            // else is known of it. So nothing is said of the class while it
            // waits, and no failure of it either.
            Below::Waiting => match stage {
                Stage::Infer => Outcome::Unknown,
                Stage::Fixpoint => {
                    // Where what is known of the class fails it already, it
                    // takes no class below for its own type.
                    let fails = !matches!(carried_failure(&merged, &below), Ok(None))
                        || held(values, &merged)
                            .and_then(|(domain, merged_type)| {
                                with_below(domain, merged_type, &below, context)
                            })
                            .is_err();
                    if fails {
                        return Outcome::Unknown;
                    }
                    // A class below that nothing decides is the type of this
                    // class. Left to itself it would fall back to what its
                    // domain says, whatever this class is.
                    let pairs: Vec<(ClassId, ClassId)> = lower
                        .iter()
                        .filter(|lower| is_decided_by_nothing(view, **lower))
                        .map(|lower| (*lower, me))
                        .collect();
                    if pairs.is_empty() {
                        Outcome::Unknown
                    } else {
                        Outcome::Transfer(pairs)
                    }
                }
            },
            Below::Known => {
                let fail = |context: &mut Context, error: TypeError| {
                    let failure =
                        Failure::new(error, lower.clone(), known.to_vec(), values.to_vec());
                    Outcome::Decided {
                        value: Decided::Failed(context.fail(failure)),
                        parts: Parts::Invariant(Vec::new()),
                    }
                };
                // A failure that the class holds or that is below it is what
                // the class is, whatever else it holds.
                match carried_failure(&merged, &below) {
                    Ok(None) => {}
                    Ok(Some(failed)) => return Outcome::DecidedAs(failed),
                    Err(error) => return fail(context, error),
                }
                let (domain, merged_type) = match held(values, &merged) {
                    Ok(held) => held,
                    Err(error) => return fail(context, error),
                };
                let value = with_below(domain, merged_type, &below, context);
                let said = from_known_types(view, value, &merged, &below, context, fail);
                match (said, stage) {
                    (Some(outcome), _) => outcome,
                    (None, Stage::Infer) => Outcome::Unknown,
                    // Nothing says what the class is: it falls back to what
                    // its domain says. A class above it that takes it for
                    // its own type says so in the same round, and that is
                    // applied first.
                    (None, Stage::Fixpoint) => Outcome::Decided {
                        value: domain.default(),
                        parts: Parts::Invariant(Vec::new()),
                    },
                }
            }
        }
    }
}

/// The failure that a class is when it holds one or one is below it.
///
/// # Errors
/// The class holds or is above failures that are not one failure.
fn carried_failure(
    merged: &[Source<'_>],
    below: &[Source<'_>],
) -> Result<Option<KnownId>, TypeError> {
    let mut carried: Option<(FailureId, KnownId)> = None;
    for (id, known) in merged.iter().chain(below) {
        let Decided::Failed(failure) = known.value else {
            continue;
        };
        match carried {
            None => carried = Some((failure, *id)),
            Some((other, _)) if other == failure => {}
            Some(_) => return Err(TypeError::SeveralFailures),
        }
    }
    Ok(carried.map(|(_, failed)| failed))
}

/// What the types a class holds and the types below it make the class, when
/// every class below has its type; `None` when they do not say what it is.
///
/// `value` is what `with_below` says of those types, and `fail` makes the
/// failure of the class.
fn from_known_types<F>(
    view: &mut View<'_, Domain>,
    value: Result<Option<Decided>, TypeError>,
    merged: &[Source<'_>],
    below: &[Source<'_>],
    context: &mut Context,
    fail: F,
) -> Option<Outcome<Domain>>
where
    F: Fn(&mut Context, TypeError) -> Outcome<Domain>,
{
    let value = match value {
        Ok(Some(value)) => value,
        Ok(None) => return None,
        Err(error) => return Some(fail(context, error)),
    };

    let places = Places::gather(
        merged.iter().map(|(_, known)| *known),
        below.iter().map(|(_, known)| *known),
        context,
    );

    if parts::is_covariant(value) {
        // The known types the class holds are one type, so what they
        // have at a place is one class.
        let pairs = match still_two(view, places.pairs_of_held()) {
            Ok(pairs) => pairs,
            Err(error) => return Some(fail(context, error)),
        };
        if !pairs.is_empty() {
            return Some(Outcome::Transfer(pairs));
        }
        // The class is above the types below it and is none of them, and
        // so is each of its parts: a part is above what the types below
        // have at its place, and they keep the parts they have.
        //
        // A type below that the solver decided has such parts already, so
        // the parts may come out as the parts of a type below of this
        // value.
        let like = below
            .iter()
            .filter(|(_, known)| known.value == value)
            .map(|(id, _)| *id)
            .collect();
        return Some(Outcome::Decided {
            value,
            parts: Parts::Covariant {
                below: places.into_below(),
                like,
            },
        });
    }

    // The part of a type whose parts are the same type as the parts
    // below, as what a `&mut` refers to is, is one class with everything
    // at its place: what the class holds and what is below it alike.
    let pairs = match still_two(view, places.pairs()) {
        Ok(pairs) => pairs,
        Err(error) => return Some(fail(context, error)),
    };
    if !pairs.is_empty() {
        return Some(Outcome::Transfer(pairs));
    }
    // A known type the class holds is its type. Without one, a known
    // type of this value below it is: it has the same places, and the
    // part at each has just been found to be one class. Where there are
    // several, they are one type, and the class is any of them.
    let same = merged.first().map(|(id, _)| *id).or_else(|| {
        below
            .iter()
            .find(|(_, known)| known.value == value)
            .map(|(id, _)| *id)
    });
    Some(match same {
        Some(known) => Outcome::DecidedAs(known),
        None => Outcome::Decided {
            value,
            parts: Parts::Invariant(places.first()),
        },
    })
}

/// The pairs of `pairs`, which are to be one type each, that the solver is
/// still to make so.
///
/// Two classes that have their types are one type when their values are the
/// same and their parts are one type, pair by pair: the solver makes
/// nothing of them, and they are looked into here. A class that is still to
/// be decided and already holds the type of the other is that type once it
/// is decided, and is left out.
///
/// # Errors
/// Two classes that have their types are not one type.
fn still_two(
    view: &mut View<'_, Domain>,
    mut pairs: Vec<(ClassId, ClassId)>,
) -> Result<Vec<(ClassId, ClassId)>, TypeError> {
    let mut still_two = Vec::new();
    let mut seen = HashSet::new();
    while let Some((a, b)) = pairs.pop() {
        let (a, b) = (view.find(a), view.find(b));
        if a == b || seen.contains(&(b, a)) || !seen.insert((a, b)) {
            continue;
        }
        match (view.class(a), view.class(b)) {
            (Class::Quotient(a), Class::Quotient(b)) => {
                if a == b {
                    continue;
                }
                let (a, b) = (view.known(*a), view.known(*b));
                if a.value != b.value || a.parts.len() != b.parts.len() {
                    return Err(TypeError::NotOneType);
                }
                pairs.extend(a.parts.iter().copied().zip(b.parts.iter().copied()));
            }
            (Class::Set { known, .. }, Class::Quotient(held))
            | (Class::Quotient(held), Class::Set { known, .. })
                if known.contains(held) => {}
            (Class::Set { .. }, _) | (_, Class::Set { .. }) => still_two.push((a, b)),
        }
    }
    Ok(still_two)
}

/// Whether `class` is still to be decided and has nothing to be decided
/// from: it has been merged with no known type, and no class is below it.
fn is_decided_by_nothing(view: &mut View<'_, Domain>, class: ClassId) -> bool {
    let Class::Set { below, known, .. } = view.class(class) else {
        return false;
    };
    let me = view.find(class);
    known.is_empty() && below.iter().all(|lower| view.find(*lower) == me)
}

/// What a class holds by itself: the domain it is in, and the type it
/// holds, when it holds one.
///
/// # Errors
/// The domains have nothing in common; the known types are not one type;
/// the type is not in the domain.
fn held(domains: &[Domain], merged: &[Source<'_>]) -> Result<(Domain, Option<Decided>), TypeError> {
    let domain = domains
        .iter()
        .try_fold(Domain::Any, |domain, other| domain.join(*other))?;
    let merged = match merged {
        [] => None,
        [(_, first), rest @ ..] => {
            if rest.iter().any(|(_, known)| known.value != first.value) {
                return Err(TypeError::NotOneType);
            }
            Some(first.value)
        }
    };
    if let Some(merged) = merged
        && !domain.admits(merged)
    {
        return Err(TypeError::OutsideDomain);
    }
    Ok((domain, merged))
}

/// The type of a class that is in `domain`, holds `merged` and is above
/// `below`; `None` when those do not say.
///
/// # Errors
/// The types below have no type above them all, or have one that is not
/// below the type the class holds, or have one that is not in the domain.
fn with_below(
    domain: Domain,
    merged: Option<Decided>,
    below: &[Source<'_>],
    context: &mut Context,
) -> Result<Option<Decided>, TypeError> {
    let joined = Decided::join_all(below.iter().map(|(_, known)| known.value), context)?;
    if let Some(merged) = merged {
        return if joined.join(merged, context) == Ok(merged) {
            Ok(Some(merged))
        } else {
            Err(TypeError::NotBelowKnown)
        };
    }
    match joined {
        // The bottom type below a class decides it only when the class could
        // be any type: in a narrower domain the class is still to be one of
        // the types of the domain.
        Decided::Never if below.is_empty() || domain != Domain::Any => Ok(None),
        joined if domain.admits(joined) => Ok(Some(joined)),
        _ => Err(TypeError::OutsideDomain),
    }
}

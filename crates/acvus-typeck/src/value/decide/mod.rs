//! Deciding a class: what the domains it was made in, the known types it
//! has been merged with and the classes below it amount to.
//!
//! The classes above a class are not looked at here. A class that has one
//! is answered [`Outcome::Unknown`] once its parts are paired, unless what
//! it holds and what is below it already fail.

mod bounds;
mod parts;

use bounds::Bounds;

use super::{Context, Decided, Domain, Failure, TypeError};
use crate::solver::{Class, ClassId, Known, KnownId, Outcome, Stage, Value, View};

/// A known type that a class is merged with or is above, with its id.
type Source<'a> = (KnownId, &'a Known<Decided>);

impl Value for Domain {
    type Decided = Decided;
    type Context = Context;

    fn decide(
        class: ClassId,
        view: &mut View<'_, Domain>,
        stage: Stage,
        context: &mut Context,
    ) -> Outcome<Domain> {
        let Class::Set { set, known, values } = view.class(class) else {
            unreachable!("the solver asks about classes that are sets");
        };
        let me = view.find(class);
        let bounds = Bounds::read(view, set, me);

        let merged: Vec<Source<'_>> = known
            .iter()
            .map(|known| (*known, view.known(*known)))
            .collect();
        let mut below: Vec<Source<'_>> = Vec::new();
        let mut waiting = false;
        for lower in &bounds.lower {
            match view.class(*lower) {
                Class::Quotient(known) => below.push((*known, view.known(*known))),
                Class::Set { .. } => waiting = true,
            }
        }

        // A failure that is merged into the class or below it is what the
        // class is, whatever else it holds. Of several, it is the one that
        // was entered first.
        let carried = merged
            .iter()
            .chain(&below)
            .filter_map(|(id, known)| match known.value {
                Decided::Failed(failure) => Some((failure, *id)),
                Decided::Never | Decided::Exact(_) | Decided::Indexed(_) => None,
            })
            .min();
        if let Some((_, failed)) = carried {
            return Outcome::DecidedAs(failed);
        }

        let fail = |context: &mut Context, error: TypeError| {
            let failure = Failure::new(error, set.clone(), known.clone(), values.clone());
            Outcome::Decided(Known {
                value: Decided::Failed(context.fail(failure)),
                parts: Vec::new(),
            })
        };
        let (domain, merged_type) = match held(values, &merged) {
            Ok(held) => held,
            Err(error) => return fail(context, error),
        };
        let value = match with_below(domain, merged_type, &below, context) {
            Ok(value) => value,
            // A class below that is not known yet may turn out a failure,
            // and this class is then that failure and not one of its own.
            Err(_) if waiting => return Outcome::Unknown,
            Err(error) => return fail(context, error),
        };

        // What is merged into the class and what is below it have a type
        // above them all, so the parts they have at one place are one type.
        let sources = merged.iter().chain(&below).map(|(_, known)| *known);
        let (parts, mut pairs) = parts::unite(sources, context);
        pairs.retain(|(a, b)| view.find(*a) != view.find(*b));
        if !pairs.is_empty() {
            return Outcome::Transfer(pairs);
        }

        if waiting || !bounds.upper.is_empty() {
            return Outcome::Unknown;
        }
        match (value, stage) {
            (Some(value), Stage::Infer | Stage::Choose) => {
                // A known type of this value that is merged into the class
                // or below it is the class's type: it has the same places,
                // and the part at each has just been found to be one class.
                let same = merged
                    .iter()
                    .chain(&below)
                    .filter(|(_, known)| known.value == value)
                    .map(|(id, _)| *id)
                    .min();
                match same {
                    Some(known) => Outcome::DecidedAs(known),
                    None => Outcome::Decided(Known { value, parts }),
                }
            }
            // Nothing says what the class is: it falls back to what its
            // domain says, once nothing more can be inferred.
            (None, Stage::Choose) => Outcome::Decided(Known {
                value: domain.default(),
                parts: Vec::new(),
            }),
            (None, Stage::Infer) => Outcome::Unknown,
        }
    }
}

/// What a class holds by itself: the domain it is in, and the type it has
/// been merged with, when it has been merged with one.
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

/// The type of a class that is in `domain`, has been merged with `merged`
/// and is above `below`; `None` when those do not say.
///
/// # Errors
/// The types below have no type above them all, or have one that is not
/// below the type the class is merged with, or have one that is not in the
/// domain.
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

//! The quotient of one class.

use super::{
    Axiom, Constructor, Context, Exact, Indexed, IntRange, Mutability, Quotient, Refusal, Scalar,
    TypeDomain, Types, Where,
};
use crate::{ClassId, Decided, Held, Node, Read, Same, Stage};

/// What is in the class as one type, or as the failure to be one.
///
/// - Where what is above said what the class is, it is that, and its
///   values are to be that.
/// - Where a join was said of the class, its values are references and
///   it is the reference they meet at, to what the axiom names.
/// - Where its values were said to meet, objects are the object of the
///   fields of all and enums of one name the enum of the variants of all,
///   what is under one name one class.
/// - Otherwise its values are one constructor and it is that, their
///   parts one class place by place.
///
/// Never is the empty type: it adds nothing to a class. A class it is of is
/// what anything else in the class makes it, as though never were not
/// there; and a class nothing else is in is never.
///
/// A class without a value is none yet, and stays as it is, but for two
/// rules. A literal that nothing has given a type takes its default: it
/// does where a use that waits for it says so, and at the last fixpoint. And
/// a class that nothing but never is in is never: that nothing else is in
/// it, is known at the last fixpoint. A class that is nothing but holes is
/// passed over, however often it is asked about.
///
/// What does not hold is not left out and stops nothing: the class is
/// refused, with each thing that did not hold of it. Its parts are then
/// left as they are, so that one refusal is not many.
pub(super) fn decide<'g, N, B, R>(
    nodes: N,
    below: B,
    said: Option<Vec<Axiom>>,
    read: &mut R,
    stage: Stage,
    context: &mut Context,
) -> Option<Decided<Quotient>>
where
    N: Iterator<Item = Held<'g, Types>>,
    B: Iterator<Item = ClassId>,
    R: Read<'g, Types>,
{
    let said = said.unwrap_or_default();
    // What has come into the class: the types, and what was refused of
    // it before.
    let mut types: Vec<(Constructor, &[ClassId])> = Vec::new();
    let mut domains: Vec<TypeDomain> = Vec::new();
    let mut met: Vec<Constructor> = Vec::new();
    let mut by: Vec<Axiom> = Vec::new();
    let mut refusals: Vec<Refusal> = Vec::new();
    let mut was_refused = false;
    // What the types of the class require: types that meet keep what each of
    // them requires.
    let mut requires = Where::default();
    let mut has_never = false;
    // Whether the class was found to be never before: it has been through a
    // last fixpoint.
    let mut was_never = false;
    for held in nodes {
        match held.node {
            Node::Domain(TypeDomain::Never) => has_never = true,
            Node::Domain(domain) => domains.push(*domain),
            Node::Value(Quotient::Type {
                constructor: Constructor::Never,
                by: said_before,
                ..
            }) => {
                has_never = true;
                was_never = true;
                by.extend(said_before.iter().cloned());
            }
            Node::Value(Quotient::Type {
                constructor,
                by: said_before,
                requires: required_before,
            }) => {
                types.push((*constructor, held.parts));
                by.extend(said_before.iter().cloned());
                requires.holes.extend(required_before.holes.iter().copied());
                requires
                    .constraints
                    .extend(required_before.constraints.iter().cloned());
            }
            Node::Value(Quotient::Refused {
                refusals: before,
                met: met_before,
                by: said_before,
            }) => {
                was_refused = true;
                refusals.extend(before.iter().cloned());
                met.extend(met_before.iter().copied());
                by.extend(said_before.iter().cloned());
            }
        }
    }
    // What is below the class is a lower bound of it: the type each of those
    // is, where it is one yet, is of the class as its own values are. What
    // was said of a class below, and what was refused of it, is that class's.
    for lower in below {
        let Some((
            Quotient::Type {
                constructor,
                requires: required_below,
                ..
            },
            parts,
        )) = read.quotient(lower)
        else {
            continue;
        };
        if *constructor == Constructor::Never {
            has_never = true;
            continue;
        }
        types.push((*constructor, parts));
        requires.holes.extend(required_below.holes.iter().copied());
        requires
            .constraints
            .extend(required_below.constraints.iter().cloned());
    }
    met.extend(types.iter().map(|(constructor, _)| *constructor));
    if has_never {
        met.push(Constructor::Never);
    }
    let mut by_upper = None;
    let mut met_at = None;
    let mut is_meeting = false;
    let mut is_asked_to_default = false;
    for step in &said {
        match step {
            Axiom::Refuse(refusal) => refusals.push(refusal.clone()),
            Axiom::DecideByUpper { constructor, parts } => {
                by_upper = Some((*constructor, parts.clone()));
            }
            // A function is `Fn` of its parameters and its result, with
            // what it requires.
            Axiom::Function {
                parameters,
                result,
                requires: required,
            } => {
                let mut parts = parameters.clone();
                parts.push(*result);
                by_upper = Some((Constructor::Exact(Exact::Fn(parameters.len())), parts));
                requires.holes.extend(required.holes.iter().copied());
                requires
                    .constraints
                    .extend(required.constraints.iter().cloned());
            }
            Axiom::Join(refers_to) => met_at = Some(*refers_to),
            Axiom::Meet => is_meeting = true,
            Axiom::Default => is_asked_to_default = true,
            Axiom::Deref(_) | Axiom::Autoref(_) | Axiom::Adjustment | Axiom::Applied { .. } => {}
        }
    }
    for step in said.iter().filter(|step| is_kept(step)) {
        // An application is said once, however often its instance is asked.
        if matches!(step, Axiom::Applied { .. }) && by.contains(step) {
            continue;
        }
        by.push(step.clone());
    }

    // The type the class is by that, and its parts, if it is one.
    let found = || once(types.iter().map(|(constructor, _)| *constructor).collect());
    let is_refused = was_refused || !refusals.is_empty();
    let decided: Option<(Constructor, Vec<Same>)> = if let Some((wanted, parts)) = by_upper {
        let is_that = types
            .iter()
            .all(|(constructor, own)| *constructor == wanted && own.len() == parts.len());
        if is_that {
            let parts = parts
                .iter()
                .enumerate()
                .map(|(place, part)| Same {
                    first: *part,
                    rest: types.iter().map(|(_, own)| own[place]).collect(),
                })
                .collect();
            Some((wanted, parts))
        } else {
            refusals.push(Refusal::NotWanted {
                wanted,
                found: found(),
            });
            None
        }
    } else if let Some((first, first_parts)) = types.first().copied() {
        if let Some(refers_to) = met_at {
            let mutabilities: Option<Vec<Mutability>> = types
                .iter()
                .map(|(constructor, _)| constructor.as_reference())
                .collect();
            match mutabilities.and_then(|all| all.into_iter().reduce(Mutability::join)) {
                Some(mutability) => Some((
                    Constructor::Indexed(Indexed::Ref(mutability)),
                    vec![refers_to.into()],
                )),
                None => {
                    let others = found()
                        .into_iter()
                        .filter(|constructor| constructor.as_reference().is_none())
                        .collect();
                    refusals.push(Refusal::NotAReference(others));
                    None
                }
            }
        } else if let Some(met) = is_meeting.then(|| meeting(&types, context)).flatten() {
            Some(met)
        } else if types
            .iter()
            .all(|(constructor, parts)| *constructor == first && parts.len() == first_parts.len())
        {
            let parts = (0..first_parts.len())
                .map(|place| Same {
                    first: first_parts[place],
                    rest: types[1..].iter().map(|(_, parts)| parts[place]).collect(),
                })
                .collect();
            Some((first, parts))
        } else {
            refusals.push(Refusal::Mismatch(found()));
            None
        }
    } else if is_refused {
        None
    } else {
        // Nothing but never, if that, is in the class. A literal that is of
        // it is what the class is, and takes its default once a use that
        // waits for it says so, or once nothing at all is left to say what
        // it is: a use that is not asked yet may still be what says it. And
        // only then is it known that nothing but never is in the class.
        //
        // A class that was found to be never has been there once: what
        // comes into it after is decided as it comes.
        let is_last = stage == Stage::AtLastFixpoint || was_never;
        let is_defaulting = is_asked_to_default || is_last;
        match default(&domains) {
            Ok(Some(_)) | Err(_) if !is_defaulting => return None,
            Ok(Some(scalar)) => Some((Constructor::Exact(Exact::Scalar(scalar)), Vec::new())),
            Ok(None) if has_never && is_last => Some((Constructor::Never, Vec::new())),
            Ok(None) => return None,
            Err(refusal) => {
                refusals.push(refusal);
                None
            }
        }
    };
    if let Some((constructor, _)) = &decided {
        refusals.extend(unaccepted(&domains, *constructor));
    }

    let decided = decided.filter(|_| !was_refused && refusals.is_empty());
    let Some((constructor, parts)) = decided else {
        return Some(Decided {
            quotient: Quotient::Refused {
                refusals: once(refusals),
                met: once(met),
                by,
            },
            parts: Vec::new(),
        });
    };
    Some(Decided {
        quotient: Quotient::Type {
            constructor,
            by,
            requires: Where {
                holes: once(requires.holes),
                constraints: once(requires.constraints),
            },
        },
        parts,
    })
}

/// `items`, each once, in an order that is theirs alone: what met in a class
/// is a set, whatever order it came in.
fn once<T>(mut items: Vec<T>) -> Vec<T>
where
    T: std::fmt::Debug + PartialEq,
{
    items.sort_by_cached_key(|item| format!("{item:?}"));
    items.dedup();
    items
}

/// The scalar a class without a value is by default, from what is known of
/// it: that of a literal. A hole that is of the class does not keep it from
/// that: a hole that has come to be one class with a literal is the type the
/// literal is.
fn default(domains: &[TypeDomain]) -> Result<Option<Scalar>, Refusal> {
    let mut integers: Option<IntRange> = None;
    let mut is_float = false;
    for domain in domains {
        match *domain {
            TypeDomain::Integer(range) => {
                integers = Some(integers.map_or(range, |all| all.intersect(range)));
            }
            TypeDomain::Float => is_float = true,
            TypeDomain::Any | TypeDomain::Hole | TypeDomain::Never => {}
        }
    }
    match (integers, is_float) {
        (Some(_), true) => Err(Refusal::Literals),
        (Some(range), false) => Ok(range.default_scalar()),
        (None, true) => Ok(Some(Scalar::F64)),
        (None, false) => Ok(None),
    }
}

/// Whether a step is kept in the quotient of the class it is said of: it is
/// where it says what was done to an id for it to be of the class.
fn is_kept(step: &Axiom) -> bool {
    match step {
        Axiom::Deref(_)
        | Axiom::Autoref(_)
        | Axiom::Join(_)
        | Axiom::Meet
        | Axiom::Applied { .. } => true,
        Axiom::Adjustment
        | Axiom::DecideByUpper { .. }
        | Axiom::Function { .. }
        | Axiom::Default
        | Axiom::Refuse(_) => false,
    }
}

/// What values that were said to meet are together, with their parts: the
/// object of the fields of all, or the enum or the error of the variants of
/// all, what is under one name one class. Nothing, where they are not all of
/// one such kind: then they are one constructor or none, as without it.
fn meeting(
    types: &[(Constructor, &[ClassId])],
    context: &mut Context,
) -> Option<(Constructor, Vec<Same>)> {
    let mut joined: Option<Indexed> = None;
    for (constructor, _) in types {
        let Constructor::Indexed(indexed) = *constructor else {
            return None;
        };
        joined = Some(match joined {
            None => indexed,
            Some(so_far) => so_far.join(indexed, context).ok()?,
        });
    }
    let joined = joined?;
    let names = context.names(joined.name_set()?);
    let mut parts = Vec::with_capacity(names.len());
    for name in names {
        let mut under_the_name = Vec::with_capacity(types.len());
        for (constructor, own) in types {
            let Constructor::Indexed(indexed) = constructor else {
                continue;
            };
            let own_names = context.names(indexed.name_set()?);
            if own_names.len() != own.len() {
                return None;
            }
            under_the_name.extend(own_names.binary_search(name).ok().map(|place| own[place]));
        }
        parts.push(Same::of(under_the_name)?);
    }
    Some((Constructor::Indexed(joined), parts))
}

/// The literals among `domains` that cannot be `constructor`.
fn unaccepted(domains: &[TypeDomain], constructor: Constructor) -> impl Iterator<Item = Refusal> {
    domains
        .iter()
        .filter(move |domain| match (**domain, constructor) {
            (TypeDomain::Integer(range), Constructor::Exact(Exact::Scalar(scalar))) => {
                !range.contains(scalar)
            }
            (TypeDomain::Float, Constructor::Exact(Exact::Scalar(scalar))) => !scalar.is_float(),
            (TypeDomain::Integer(_) | TypeDomain::Float, Constructor::Never) => false,
            (TypeDomain::Integer(_) | TypeDomain::Float, _) => true,
            (TypeDomain::Any | TypeDomain::Hole | TypeDomain::Never, _) => false,
        })
        .map(move |literal| Refusal::Literal {
            literal: *literal,
            constructor,
        })
}

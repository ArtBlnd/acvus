//! Deciding a class: what the domains it was made in, the known types it
//! holds and the classes below it amount to.
//!
//! A class is decided in three steps, each asked for only once the one
//! before it is settled:
//!
//! 1. **Whether it waits.** While a class below it is still to be decided,
//!    the class says nothing of itself.
//! 2. **Its value**, from the domains, the types it holds and the types
//!    below it: [`solve_value`].
//! 3. **Its parts**, by how a part of a type of that value stands to what is
//!    at its place in those types: [`decide_parts`].
//!
//! To that the type system adds two rules of its own, for when nothing more
//! can be inferred. A class that waits takes a class below that nothing
//! decides for its own type, and a class whose value nothing says is what
//! its domain falls back to.
//!
//! A class that waits is answered without anything being made. A class
//! that does not is answered with one list of the types below it and the
//! answer itself.

mod parts;

use std::collections::HashSet;

use super::{Context, Decided, Domain, Failure, FailureId, TypeError};
use crate::solver::{Class, ClassId, Known, KnownId, NotOneType, Outcome, Stage, Value, View};

/// What a class is decided from.
struct Given<'a> {
    /// The class, by its representative.
    class: ClassId,
    /// The domains the class and the classes merged into it were made in.
    domains: &'a [Domain],
    /// The known types the class holds.
    held: &'a [KnownId],
    /// The classes below the class.
    lower: &'a HashSet<ClassId>,
}

impl Given<'_> {
    /// The failure of the class for `error`, which holds everything the
    /// class was decided from.
    fn fail(&self, error: TypeError, context: &mut Context) -> Outcome<Domain> {
        let failure = Failure::new(
            error,
            self.lower.iter().copied().collect(),
            self.held.to_vec(),
            self.domains.to_vec(),
        );
        Outcome::Decided {
            value: Decided::Failed(context.fail(failure)),
            parts: Vec::new(),
        }
    }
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
        let Class::Set { known, values } = view.class(class) else {
            unreachable!("the solver asks about classes that hold bounds");
        };
        let given = Given {
            class: view.find(class),
            domains: values,
            held: known,
            lower: view.below(class),
        };

        // A class below that is not known yet may raise the value, and how
        // the parts stand to the parts below goes with the value: what a
        // `&mut` refers to is one type with what is below, and what a `&`
        // refers to is only above it. It may turn out a failure too, and
        // this class is then that failure, whatever else is known of it. So
        // nothing is said of the class while it waits, and no failure of it
        // either.
        let is_undecided = |lower: &ClassId| matches!(view.class(*lower), Class::Set { .. });
        if given.lower.iter().any(is_undecided) {
            return match stage {
                Stage::Infer => Outcome::Unknown,
                Stage::Fixpoint => take_in_what_nothing_decides(view, &given, context),
            };
        }

        let below: Vec<&Known<Decided>> = types_below(view, given.lower).collect();
        match solve_value(view, &given, &below, context) {
            Solved::Carried(failure) => Outcome::Decided {
                value: Decided::Failed(failure),
                parts: Vec::new(),
            },
            Solved::Failed(error) => given.fail(error, context),
            Solved::Open(domain) => match stage {
                Stage::Infer => Outcome::Unknown,
                // Nothing says what the class is: it falls back to what its
                // domain says. A class above it that takes it for its own
                // type says so in the same round, and that is applied first.
                Stage::Fixpoint => Outcome::Decided {
                    value: domain.default(),
                    parts: Vec::new(),
                },
            },
            Solved::Value(value) => decide_parts(view, value, &given, &below, context),
        }
    }
}

/// The types of the classes of `lower` that have theirs.
fn types_below<'v, 'a>(
    view: &'v mut View<'a, Domain>,
    lower: &'a HashSet<ClassId>,
) -> impl Iterator<Item = &'a Known<Decided>> + 'v
where
    'a: 'v,
{
    lower.iter().filter_map(|lower| match view.class(*lower) {
        Class::Quotient(known) => Some(view.known(*known)),
        Class::Set { .. } => None,
    })
}

/// What a class that waits answers once nothing more can be inferred: each
/// class below it that nothing decides is the type of this class. Left to
/// itself such a class would fall back to what its domain says, whatever
/// this class is.
///
/// Where what is known of the class fails it already, it takes none in.
fn take_in_what_nothing_decides<'a>(
    view: &mut View<'a, Domain>,
    given: &Given<'a>,
    context: &mut Context,
) -> Outcome<Domain> {
    let below: Vec<&Known<Decided>> = types_below(view, given.lower).collect();
    if matches!(
        solve_value(view, given, &below, context),
        Solved::Carried(_) | Solved::Failed(_)
    ) {
        return Outcome::Unknown;
    }
    let pairs: Vec<(ClassId, ClassId)> = given
        .lower
        .iter()
        .filter(|lower| is_decided_by_nothing(view, **lower))
        .map(|lower| (*lower, given.class))
        .collect();
    if pairs.is_empty() {
        Outcome::Unknown
    } else {
        Outcome::Transfer(pairs)
    }
}

/// Whether `class` is still to be decided and has nothing to be decided
/// from: it holds no known type, and no class is below it.
fn is_decided_by_nothing(view: &mut View<'_, Domain>, class: ClassId) -> bool {
    matches!(view.class(class), Class::Set { known, .. } if known.is_empty())
        && view.below(class).is_empty()
}

/// What is known of a class says of its value.
enum Solved {
    /// The class holds or is above the failure of another class, and is
    /// that failure.
    Carried(FailureId),
    /// What is known of the class does not agree: it fails.
    Failed(TypeError),
    /// Nothing, but that the class is of this domain.
    Open(Domain),
    /// The class is of this value.
    Value(Decided),
}

/// The value of a class, from what is known of it: the domains it was made
/// in, the types it holds, and `below`, the types of the classes below it
/// that have theirs.
///
/// It goes twice through the types the class holds and twice through the
/// types below.
fn solve_value(
    view: &View<'_, Domain>,
    given: &Given<'_>,
    below: &[&Known<Decided>],
    context: &mut Context,
) -> Solved {
    let held = || given.held.iter().map(|known| view.known(*known).value);
    let below = || below.iter().map(|known| known.value);
    value_of(given.domains, held, below, context).unwrap_or_else(Solved::Failed)
}

/// What [`solve_value`] answers, with the ways the class fails as errors.
/// The ways are looked for in this order, and the first that is found is
/// what the class fails for.
fn value_of<H, B, HI, BI>(
    domains: &[Domain],
    held: H,
    below: B,
    context: &mut Context,
) -> Result<Solved, TypeError>
where
    H: Fn() -> HI,
    B: Fn() -> BI,
    HI: Iterator<Item = Decided>,
    BI: Iterator<Item = Decided>,
{
    // A failure that the class holds or that is below it is what the class
    // is, whatever else is known of it.
    if let Some(failure) = carried_failure(held().chain(below()))? {
        return Ok(Solved::Carried(failure));
    }
    // The class is of every domain it was made in.
    let mut domain = Domain::Any;
    for other in domains {
        domain = domain.join(*other)?;
    }
    // The types it holds are one value, and of that domain.
    let held = one_value(held())?;
    if held.is_some_and(|held| !domain.admits(held)) {
        return Err(TypeError::OutsideDomain);
    }
    // The types below have a type above them all.
    let is_nothing_below = below().next().is_none();
    let joined = Decided::join_all(below(), context)?;
    match held {
        // A class that holds a type is that type, and what is below it is
        // to be below that type.
        Some(held) if joined.join(held, context) == Ok(held) => Ok(Solved::Value(held)),
        Some(_) => Err(TypeError::NotBelowKnown),
        // The bottom type below a class decides it only when the class could
        // be any type: in a narrower domain the class is still to be one of
        // the types of the domain.
        None if joined == Decided::Never && (is_nothing_below || domain != Domain::Any) => {
            Ok(Solved::Open(domain))
        }
        None if domain.admits(joined) => Ok(Solved::Value(joined)),
        None => Err(TypeError::OutsideDomain),
    }
}

/// The failure among `values`, when there is one.
///
/// # Errors
/// There are failures among them that are not one failure.
fn carried_failure<I>(values: I) -> Result<Option<FailureId>, TypeError>
where
    I: Iterator<Item = Decided>,
{
    let mut carried = None;
    for value in values {
        let Decided::Failed(failure) = value else {
            continue;
        };
        if carried.is_some_and(|carried| carried != failure) {
            return Err(TypeError::SeveralFailures);
        }
        carried = Some(failure);
    }
    Ok(carried)
}

/// The value that `values` all are, when there are any.
///
/// # Errors
/// They are not one value.
fn one_value<I>(mut values: I) -> Result<Option<Decided>, TypeError>
where
    I: Iterator<Item = Decided>,
{
    let Some(value) = values.next() else {
        return Ok(None);
    };
    if values.any(|other| other != value) {
        return Err(TypeError::NotOneType);
    }
    Ok(Some(value))
}

/// The type of a class of value `value`: what its parts are, as
/// [`parts::parts_of`] says.
///
/// Until what a part is one type with is one type, the answer is the pairs
/// that are still to be made so, and the class is asked about again after
/// that. Where two of them have their types and those are not one type, the
/// class fails.
fn decide_parts(
    view: &mut View<'_, Domain>,
    value: Decided,
    given: &Given<'_>,
    below: &[&Known<Decided>],
    context: &mut Context,
) -> Outcome<Domain> {
    let held = given.held.iter().map(|known| view.known(*known));
    let parts = parts::parts_of(value, held, below.iter().copied(), context);
    let one_type = parts.iter().map(|part| part.one_type.as_slice());
    match view.still_to_make_one(one_type) {
        Err(NotOneType) => given.fail(TypeError::NotOneType, context),
        Ok(pairs) if !pairs.is_empty() => Outcome::Transfer(pairs),
        Ok(_) => Outcome::Decided { value, parts },
    }
}

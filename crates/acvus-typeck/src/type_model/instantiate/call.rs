//! A call: one of its candidates applied to arguments.

use super::wait::{Depth, Lowered, lower};
use super::{Made, Mapped, Said};
use crate::type_model::{Axiom, Constructor, Exact, Quotient, Refusal, TypeDomain, Types};
use crate::{ClassId, Node, Read, Same};

/// Applies the first of `candidates` that takes `arguments`, giving `result`.
///
/// The candidates are in the order of their priority, and are gone through
/// in it. One that cannot take the arguments is passed over. The first that
/// nothing speaks against is applied, once everything of the arguments is
/// known: until then the call waits, and does not go on to the next. Where
/// every candidate is passed over, the call is refused at the result.
///
/// To apply a candidate, each argument is said to be what the parameter in
/// its place is, and the result what the function gives. They are not made
/// one class with the function's: the function is as it was, whoever
/// applies it.
///
/// A call of which an argument is a hole is not made here: which candidate
/// takes it is for whoever instantiates the hole to find.
pub(super) fn call<'g, R>(
    candidates: &[ClassId],
    arguments: &[ClassId],
    result: ClassId,
    read: &mut R,
    depth: Depth,
    said: &mut Said,
) -> Made
where
    R: Read<'g, Types>,
{
    for candidate in candidates {
        let (parameters, given, unknown, has_hole) = match judge(*candidate, arguments, read) {
            Verdict::Unread => return Made::Waiting,
            Verdict::Refuted => continue,
            Verdict::Takes {
                parameters,
                given,
                unknown,
                has_hole,
            } => (parameters, given, unknown, has_hole),
        };
        if has_hole || lower(read, &unknown, depth, said) == Lowered::Wait {
            return Made::Waiting;
        }
        for (argument, parameter) in arguments.iter().zip(parameters) {
            said.push((Same::from(*argument), vec![Axiom::Eq(*parameter)]));
        }
        said.push((Same::from(result), vec![Axiom::Eq(given)]));
        return Made::Done(Mapped {
            below: result,
            above: vec![*candidate],
            axiom: Vec::new(),
        });
    }

    let refused = vec![Axiom::Refuse(Refusal::NoCandidate)];
    said.push((Same::from(result), refused.clone()));
    Made::Done(Mapped {
        below: result,
        above: Vec::new(),
        axiom: refused,
    })
}

/// What one candidate is to the arguments of a call.
enum Verdict<'g> {
    /// The candidate, or a part of it, has no type yet.
    Unread,
    /// It is no function of that many arguments, or an argument cannot be
    /// what the parameter in its place is.
    Refuted,
    /// Nothing that is known speaks against it.
    Takes {
        parameters: &'g [ClassId],
        given: ClassId,
        /// The arguments of which nothing is known yet.
        unknown: Vec<ClassId>,
        /// Whether an argument is a hole.
        has_hole: bool,
    },
}

/// Holds `candidate` against `arguments`, place by place.
fn judge<'g, R>(candidate: ClassId, arguments: &[ClassId], read: &mut R) -> Verdict<'g>
where
    R: Read<'g, Types>,
{
    let Some((function, parts)) = read.quotient(candidate) else {
        return Verdict::Unread;
    };
    let is_function_of_them = function.constructor()
        == Some(Constructor::Exact(Exact::Fn(arguments.len())))
        && parts.len() == arguments.len() + 1;
    if !is_function_of_them {
        return Verdict::Refuted;
    }
    let (parameters, given) = parts.split_at(arguments.len());
    if read.quotient(given[0]).is_none() {
        return Verdict::Unread;
    }

    let mut unknown = Vec::new();
    let mut has_hole = false;
    for (argument, parameter) in arguments.iter().zip(parameters) {
        let Some((wanted, _)) = read.quotient(*parameter) else {
            return Verdict::Unread;
        };
        // A parameter that is no one type speaks against no argument.
        let Some(wanted) = wanted.constructor() else {
            continue;
        };
        match Argument::of(read, *argument) {
            Argument::Type(found) if found == wanted => {}
            Argument::Type(_) => return Verdict::Refuted,
            Argument::Literal(literal) if literal.contains(wanted) => {}
            Argument::Literal(_) => return Verdict::Refuted,
            Argument::Hole => has_hole = true,
            Argument::Unknown => unknown.push(*argument),
            Argument::Anything => {}
        }
    }
    Verdict::Takes {
        parameters,
        given: given[0],
        unknown,
        has_hole,
    }
}

/// What is known of an argument.
enum Argument {
    /// It is this type.
    Type(Constructor),
    /// It has no type, and is a literal of this domain: it may be any type
    /// of the domain, and no other.
    Literal(TypeDomain),
    /// It is a hole, or a generic that a hole was decided as.
    Hole,
    /// It has no type, and nothing is known of it.
    Unknown,
    /// It is never, or is refused: it speaks against no parameter.
    Anything,
}

impl Argument {
    fn of<'g, R>(read: &mut R, id: ClassId) -> Self
    where
        R: Read<'g, Types>,
    {
        if let Some((quotient, _)) = read.quotient(id) {
            return match quotient {
                Quotient::Generic { .. } => Argument::Hole,
                Quotient::Refused { .. } => Argument::Anything,
                Quotient::Type { .. } if quotient.is_never() => Argument::Anything,
                Quotient::Type { constructor, .. } => Argument::Type(*constructor),
            };
        }
        let mut domains: Vec<TypeDomain> = Vec::new();
        for held in read.nodes(id) {
            if let Node::Domain(domain) = held.node {
                domains.push(*domain);
            }
        }
        if domains.contains(&TypeDomain::Hole) {
            return Argument::Hole;
        }
        let mut literal: Option<TypeDomain> = None;
        for domain in domains.into_iter().filter(|domain| domain.is_literal()) {
            literal = match literal {
                None => Some(domain),
                Some(so_far) => match so_far.join(domain) {
                    Some(both) => Some(both),
                    // Literals that are nothing together: the class is
                    // refused when it is decided.
                    None => return Argument::Anything,
                },
            };
        }
        match literal {
            Some(literal) => Argument::Literal(literal),
            None if read
                .nodes(id)
                .any(|held| matches!(held.node, Node::Domain(TypeDomain::Never))) =>
            {
                Argument::Anything
            }
            None => Argument::Unknown,
        }
    }
}

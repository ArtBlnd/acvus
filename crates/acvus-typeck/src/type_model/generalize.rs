//! What a class is generalized to: first what it asks of the classes above it,
//! then what that came to.

use std::collections::HashSet;

use super::{Constructor, Instantiate, Quotient, TypeDomain};
use crate::{ClassId, Node, Read, Stage, TypeModel};

/// The signature of a class.
///
/// It is made as a [`Generalize::Query`] when the graph is built, and that
/// says how far the class waits for what is above it: a signature that is
/// ready is never asked again, so this cannot be found out later. Once every
/// demand is met it is a [`Generalize::Result`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Generalize {
    /// What is asked of the classes above, and not all of it met yet.
    Query { demands: Vec<Demand> },
    /// What each demand came to, in the order of the demands.
    Result { results: Vec<Answer> },
}

/// One thing a signature waits for.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Demand {
    /// The class, followed part by part until its structure ends.
    UntilStructuralEnds(ClassId),
    /// What the instance of this class came to: the signature of a use. What
    /// the use is written in is above it, and is given this.
    Use,
}

/// What one [`Demand`] came to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    /// The ids the structure went through, each class once: the id that was
    /// asked of first, then each part after what it is a part of, the parts of
    /// one value in their order. It may end at a literal or at never, which
    /// have no value yet; and where the structure was followed to the last
    /// fixpoint, at anything that has none.
    StructuralEnd(Vec<ClassId>),
    /// What a use came to: what it left, or nothing where it is done.
    Use { left: Vec<Constraint> },
}

/// What a use makes hold of the classes it names: a `where` clause.
///
/// A use is this from where it is written to where it holds. Where it is
/// written it is made hold, or it is left, for want of what a variable is.
/// What a function requires is one that is left from the start. A function
/// keeps the ones that were left in it, and whoever applies the function
/// makes each hold of its own copies, by what makes it hold anywhere.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Constraint {
    /// `below` is one type with each of `above`, as it is.
    Identity { below: ClassId, above: Vec<ClassId> },
    /// `below` is what `above` meet at.
    Join { below: ClassId, above: Vec<ClassId> },
    /// `below` is brought to the type of `above`, by references taken off it
    /// or put on it.
    Adjustment { below: ClassId, above: Vec<ClassId> },
    /// One of `callees` takes `arguments` and gives `result`: `T(..) -> ..`.
    ///
    /// A callee is a class, and what it is, is read when the constraint is
    /// made hold: so this holds of what is not known to be a function yet,
    /// and of a variable. More than one callee is an overloaded name.
    Call {
        callees: Vec<ClassId>,
        arguments: Vec<ClassId>,
        result: ClassId,
    },
}

impl Constraint {
    /// The classes it names: what it holds of.
    pub fn names(&self) -> Vec<ClassId> {
        match self {
            Constraint::Identity { below, above }
            | Constraint::Join { below, above }
            | Constraint::Adjustment { below, above } => {
                let mut names = vec![*below];
                names.extend(above.iter().copied());
                names
            }
            Constraint::Call {
                callees,
                arguments,
                result,
            } => {
                let mut names = callees.clone();
                names.extend(arguments.iter().copied());
                names.push(*result);
                names
            }
        }
    }

    /// The same, of other classes: each class it names as `to` gives it.
    pub fn of<F>(&self, mut to: F) -> Self
    where
        F: FnMut(ClassId) -> ClassId,
    {
        let mut each = |ids: &[ClassId]| -> Vec<ClassId> { ids.iter().map(|id| to(*id)).collect() };
        match self {
            Constraint::Identity { below, above } => {
                let above = each(above);
                Constraint::Identity {
                    below: each(&[*below])[0],
                    above,
                }
            }
            Constraint::Join { below, above } => {
                let above = each(above);
                Constraint::Join {
                    below: each(&[*below])[0],
                    above,
                }
            }
            Constraint::Adjustment { below, above } => {
                let above = each(above);
                Constraint::Adjustment {
                    below: each(&[*below])[0],
                    above,
                }
            }
            Constraint::Call {
                callees,
                arguments,
                result,
            } => {
                let callees = each(callees);
                let arguments = each(arguments);
                Constraint::Call {
                    callees,
                    arguments,
                    result: each(&[*result])[0],
                }
            }
        }
    }
}

impl Generalize {
    /// Brings a query as far as the values that are there let it: the result,
    /// if every demand is met, and the query as it was if one is not.
    ///
    /// A class that has no value is waited for, but for a literal and for
    /// never: which type a literal is, is still to come, and its structure
    /// is not; and nothing is to come of never. At the last
    /// fixpoint nothing is left that may give a class a value, and the
    /// structure ends there. Every
    /// demand is followed, also once one was found unmet: what was read on the
    /// way is what this is asked again for.
    ///
    /// `instances` are those of the class the signature is of: what they
    /// left is what the signature of a use says.
    pub fn advance<'g, M, I, R>(self, instances: I, read: &mut R, stage: Stage) -> Self
    where
        M: TypeModel<Quotient = Quotient, Domain = TypeDomain> + 'g,
        I: Iterator<Item = &'g Instantiate>,
        R: Read<'g, M>,
    {
        let Generalize::Query { demands } = self else {
            return self;
        };
        let left: Vec<Constraint> = instances
            .filter_map(|instance| match instance {
                Instantiate::Open { open, .. } => Some(open.iter().cloned()),
                Instantiate::Query { .. } | Instantiate::Result { .. } => None,
            })
            .flatten()
            .collect();
        let is_last = stage == Stage::AtLastFixpoint;
        let mut results = Vec::with_capacity(demands.len());
        for demand in &demands {
            results.push(match demand {
                Demand::UntilStructuralEnds(start) => {
                    structure(read, *start, is_last).map(Answer::StructuralEnd)
                }
                Demand::Use => Some(Answer::Use { left: left.clone() }),
            });
        }
        match results.into_iter().collect::<Option<Vec<Answer>>>() {
            Some(results) => Generalize::Result { results },
            None => Generalize::Query { demands },
        }
    }
}

/// The ids the structure that begins at `start` goes through, if every value
/// on the way is there, or if `is_last`.
fn structure<'g, M, R>(read: &mut R, start: ClassId, is_last: bool) -> Option<Vec<ClassId>>
where
    M: TypeModel<Quotient = Quotient, Domain = TypeDomain> + 'g,
    R: Read<'g, M>,
{
    let mut through = Vec::new();
    // A class is gone through once: a part two values share, or a type that
    // is a part of itself, is not followed again.
    let mut seen = HashSet::new();
    let mut next = vec![start];
    let mut is_all_there = true;
    while let Some(id) = next.pop() {
        if !seen.insert(read.find(id)) {
            continue;
        }
        through.push(id);
        let Some((value, parts)) = read.quotient(id) else {
            // A literal is a scalar, whichever, and never is nothing: the
            // structure ends at either.
            is_all_there &= read
                .nodes(id)
                .any(|held| matches!(held.node, Node::Domain(domain) if domain.is_structureless()));
            continue;
        };
        if value.constructor().is_some_and(Constructor::is_structural) {
            next.extend(parts.iter().rev().copied());
        }
    }
    (is_all_there || is_last).then_some(through)
}

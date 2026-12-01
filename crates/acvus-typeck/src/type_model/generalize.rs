//! What a class is generalized to: first what it asks of the classes above it,
//! then what that came to.

use std::collections::HashSet;

use super::{Constructor, Quotient, TypeDomain};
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
    pub fn advance<'g, M, R>(self, read: &mut R, stage: Stage) -> Self
    where
        M: TypeModel<Quotient = Quotient, Domain = TypeDomain> + 'g,
        R: Read<'g, M>,
    {
        let Generalize::Query { demands } = self else {
            return self;
        };
        let is_last = stage == Stage::AtLastFixpoint;
        let mut results = Vec::with_capacity(demands.len());
        for demand in &demands {
            results.push(match demand {
                Demand::UntilStructuralEnds(start) => {
                    structure(read, *start, is_last).map(Answer::StructuralEnd)
                }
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

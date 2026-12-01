//! What a class is generalized to: first what it asks of the classes above it,
//! then what that came to.

use std::collections::HashSet;

use super::{Constructor, Instantiate, Quotient};
use crate::{ClassId, Read, Stage, TypeModel};

/// The signature of a class.
///
/// It is made as a [`Generalize::Query`] when the graph is built, and that
/// says how far the class waits for what is above it: a signature that is
/// ready is never asked again, so this cannot be found out later. Once every
/// demand is met it is a [`Generalize::Result`].
///
/// What waits for nothing is made as a [`Generalize::Result`] at once: a
/// candidate that is declared.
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
    /// A candidate whose types are still being found out: each of them,
    /// followed until its structure ends.
    Candidate {
        parameters: Vec<ClassId>,
        result: ClassId,
    },
}

/// What one [`Demand`] came to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Answer {
    /// The ids the structure went through, each class once: the id that was
    /// asked of first, then each part after what it is a part of, the parts of
    /// one value in their order. Where the structure was followed to the last
    /// fixpoint, it may end at what has no value.
    StructuralEnd(Vec<ClassId>),
    /// Something that may be applied.
    Candidate(Candidate),
}

/// Something that may be applied: the classes its parameters and its result
/// are. A class among them that has no value is a variable of the candidate,
/// and each instance has its own copy of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    /// The class whose signature the candidate is: what it is known by to
    /// whoever reads which candidate was applied.
    pub signature: ClassId,
    pub parameters: Vec<ClassId>,
    pub result: ClassId,
    /// What could not be chosen where the candidate was written, for want of
    /// what its variables are. Whoever applies the candidate chooses it, of
    /// its own copies: once these hold there, all that the candidate asks of
    /// its variables holds.
    pub open: Vec<OpenCall>,
}

/// A call that was left open, with what it may choose among.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenCall {
    pub arguments: Vec<ClassId>,
    pub result: ClassId,
    pub candidates: Vec<Candidate>,
    /// Where it is chosen. It is what it was where the call was written,
    /// however far the call is brought.
    pub chosen: Chosen,
}

/// Where a call is chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Chosen {
    /// Where it is written, as soon as it can be told: a candidate that is
    /// the only one is the one, whatever is known of the arguments.
    Here,
    /// By whoever applies the candidate it is written in, while it waits for
    /// a variable of that candidate: it is what the candidate requires of
    /// its variables, and says nothing of what they are. A `where` clause
    /// is this.
    ByApplication,
}

impl Generalize {
    /// Brings a query as far as the values that are there let it: the result,
    /// if every demand is met, and the query as it was if one is not.
    ///
    /// A class that has no value is waited for. At the last fixpoint nothing
    /// is left that may give it one, and the structure ends there. Every
    /// demand is followed, also once one was found unmet: what was read on the
    /// way is what this is asked again for.
    ///
    /// `instances` are those of the class the signature is of. What they
    /// left open goes with a candidate the signature is of.
    pub fn advance<'g, M, I, R>(self, instances: I, read: &mut R, stage: Stage) -> Self
    where
        M: TypeModel<Quotient = Quotient> + 'g,
        I: Iterator<Item = &'g Instantiate>,
        R: Read<'g, M>,
    {
        let Generalize::Query { demands } = self else {
            return self;
        };
        let open: Vec<OpenCall> = instances
            .filter_map(|instance| match instance {
                Instantiate::Open { open, .. } => Some(open.iter().cloned()),
                Instantiate::Query { .. } | Instantiate::Result { .. } => None,
            })
            .flatten()
            .collect();
        let is_last = stage == Stage::AtLastFixpoint;
        let mut results = Vec::with_capacity(demands.len());
        for demand in &demands {
            results.push(demand.follow(read, is_last, &open));
        }
        match results.into_iter().collect::<Option<Vec<Answer>>>() {
            Some(results) => Generalize::Result { results },
            None => Generalize::Query { demands },
        }
    }
}

impl Demand {
    /// What the demand has come to, if every value it goes through is there,
    /// or if `is_last` and so none is waited for.
    fn follow<'g, M, R>(&self, read: &mut R, is_last: bool, open: &[OpenCall]) -> Option<Answer>
    where
        M: TypeModel<Quotient = Quotient> + 'g,
        R: Read<'g, M>,
    {
        match self {
            Demand::UntilStructuralEnds(start) => {
                structure(read, *start, is_last).map(Answer::StructuralEnd)
            }
            Demand::Candidate { parameters, result } => {
                let mut is_all_there = true;
                for start in parameters.iter().chain([result]) {
                    is_all_there &= structure(read, *start, is_last).is_some();
                }
                is_all_there.then(|| {
                    Answer::Candidate(Candidate {
                        signature: read.class(),
                        parameters: parameters.clone(),
                        result: *result,
                        open: open.to_vec(),
                    })
                })
            }
        }
    }
}

/// The ids the structure that begins at `start` goes through, if every value
/// on the way is there, or if `is_last`.
fn structure<'g, M, R>(read: &mut R, start: ClassId, is_last: bool) -> Option<Vec<ClassId>>
where
    M: TypeModel<Quotient = Quotient> + 'g,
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
            is_all_there = false;
            continue;
        };
        if value.constructor().is_some_and(Constructor::is_structural) {
            next.extend(parts.iter().rev().copied());
        }
    }
    (is_all_there || is_last).then_some(through)
}

//! What a class is generalized to: first what it asks of the classes above it,
//! then what that came to.

use std::collections::HashSet;

use super::{Constructor, Instantiate, Mapping, Quotient, TypeDomain};
use crate::{ClassId, Node, Read, Stage, TypeModel};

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
    /// followed until its structure ends. A variable among them is not
    /// waited for: what is written in the candidate is an instance of its
    /// class, and the signature is not asked for while one of those is to
    /// say what a variable is.
    Candidate {
        parameters: Vec<ClassId>,
        result: ClassId,
    },
    /// What the instance of this class came to: the signature of a use. What
    /// the use is written in is above it, and is given this.
    Use,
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
    /// What a use came to: what it left open, or nothing where it is done.
    Use { open: Vec<Open> },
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
    /// The variables of the candidate: every class of it that had no value
    /// and was nothing but holes when the signature was made. Each
    /// application has a copy of each, and of nothing else: what else has no
    /// value is written outside the candidate, and is one for every
    /// application. It is said here once, and not found out again by whoever
    /// applies the candidate.
    pub variables: Vec<ClassId>,
    /// What could not be chosen where the candidate was written, for want of
    /// what its variables are. Whoever applies the candidate chooses it, of
    /// its own copies: once these hold there, all that the candidate asks of
    /// its variables holds.
    pub open: Vec<Open>,
}

/// A use that was left open where it was written, for want of what a variable
/// is: what it was to make, as whoever applies the candidate is to make it of
/// its own copies. Any use is left open in the same way.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Open {
    /// A call, with what it may choose among.
    Call(OpenCall),
    /// An identity, a join or an adjustment: `mapping` names its lower end,
    /// and `above` are its upper ends.
    Ends {
        mapping: Mapping,
        above: Vec<ClassId>,
    },
}

impl Open {
    /// The classes the use names: what it is of.
    pub fn names(&self) -> Vec<ClassId> {
        match self {
            Open::Call(call) => {
                let mut names = call.arguments.clone();
                names.push(call.result);
                names
            }
            Open::Ends { mapping, above } => {
                let mut names: Vec<ClassId> = mapping.lower_end().into_iter().collect();
                names.extend(above.iter().copied());
                names
            }
        }
    }
}

/// A call that was left open, with what it may choose among.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OpenCall {
    pub arguments: Vec<ClassId>,
    pub result: ClassId,
    pub candidates: Vec<Candidate>,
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
        M: TypeModel<Quotient = Quotient, Domain = TypeDomain> + 'g,
        I: Iterator<Item = &'g Instantiate>,
        R: Read<'g, M>,
    {
        let Generalize::Query { demands } = self else {
            return self;
        };
        let open: Vec<Open> = instances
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
    fn follow<'g, M, R>(&self, read: &mut R, is_last: bool, open: &[Open]) -> Option<Answer>
    where
        M: TypeModel<Quotient = Quotient, Domain = TypeDomain> + 'g,
        R: Read<'g, M>,
    {
        match self {
            Demand::UntilStructuralEnds(start) => {
                structure(read, *start, is_last, false).map(Answer::StructuralEnd)
            }
            Demand::Candidate { parameters, result } => {
                let mut is_all_there = true;
                for start in parameters.iter().chain([result]) {
                    is_all_there &= structure(read, *start, is_last, true).is_some();
                }
                if !is_all_there {
                    return None;
                }
                let mut of_it: Vec<ClassId> = parameters.clone();
                of_it.push(*result);
                for left in open {
                    of_it.extend(left.names());
                }
                Some(Answer::Candidate(Candidate {
                    signature: read.class(),
                    parameters: parameters.clone(),
                    result: *result,
                    variables: variables(read, &of_it),
                    open: open.to_vec(),
                }))
            }
            Demand::Use => Some(Answer::Use {
                open: open.to_vec(),
            }),
        }
    }
}

/// The classes among and within `of_it` that have no value and are nothing
/// but holes, each once, in the order they are come to.
fn variables<'g, M, R>(read: &mut R, of_it: &[ClassId]) -> Vec<ClassId>
where
    M: TypeModel<Quotient = Quotient, Domain = TypeDomain> + 'g,
    R: Read<'g, M>,
{
    let mut found = Vec::new();
    let mut seen = HashSet::new();
    let mut next: Vec<ClassId> = of_it.iter().rev().copied().collect();
    while let Some(id) = next.pop() {
        let class = read.find(id);
        if !seen.insert(class) {
            continue;
        }
        let Some((_, parts)) = read.quotient(id) else {
            let is_nothing_but_holes = read
                .nodes(id)
                .all(|held| matches!(held.node, Node::Domain(TypeDomain::Hole)));
            if is_nothing_but_holes {
                found.push(class);
            }
            continue;
        };
        next.extend(parts.iter().rev().copied());
    }
    found
}

/// The ids the structure that begins at `start` goes through, if every value
/// on the way is there, or if `is_last`.
///
/// A class that is nothing but holes is there too, where `is_open_at_variables`:
/// it is a variable, and nothing is to come of it.
fn structure<'g, M, R>(
    read: &mut R,
    start: ClassId,
    is_last: bool,
    is_open_at_variables: bool,
) -> Option<Vec<ClassId>>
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
            let is_variable = is_open_at_variables
                && read
                    .nodes(id)
                    .all(|held| matches!(held.node, Node::Domain(TypeDomain::Hole)));
            is_all_there &= is_variable;
            continue;
        };
        if value.constructor().is_some_and(Constructor::is_structural) {
            next.extend(parts.iter().rev().copied());
        }
    }
    (is_all_there || is_last).then_some(through)
}

//! What a class is instantiated to: first what it is to make of the classes
//! below it, then what it made. The other side of [`Generalize`].
//!
//! What it makes is one of a few mappings, each in a module of its own: what
//! two ends are as they are is here, and [`join`], [`adjustment`] and
//! [`scope`] are what the others say.

mod adjustment;
mod call;
mod join;
mod scope;
mod stack;
mod wait;

use self::adjustment::adjustment;
use self::call::call;
use self::join::join;
use self::scope::within;
use self::stack::Stack;
use self::wait::{Depth, Lowered, lower, unstructured_among};
use super::{Answer, Axiom, Context, Generalize, ScopeId, Types};
use crate::{ClassId, Read, Same, Stage};

/// The instance of a class.
///
/// It is made as an [`Instantiate::Query`] when the graph is built, which
/// says what the class is to make of what is below it; once that is made it
/// is an [`Instantiate::Result`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Instantiate {
    /// What is to be made, and is not made yet.
    Query { demands: Vec<Mapping> },
    /// What each demand was made into, in the order of the demands.
    Result { results: Vec<Mapped> },
}

/// One thing an instance is to make.
///
/// A use is a class of its own: what is below it is what this one use is
/// instantiated from, and nothing of another use. It names its lower end.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Mapping {
    /// The lower end is one type with the upper ends, as it is. Nothing of
    /// it is waited for.
    Identity(ClassId),
    /// The lower end is what the upper ends meet at. Nothing of it is waited
    /// for.
    Join(ClassId),
    /// The lower end is brought to the type of the upper end, by taking
    /// references off it or putting references on it. The lower end is
    /// waited for, until its references are all there.
    Adjustment(ClassId),
    /// One of the upper ends, each a function, takes `arguments` and gives
    /// `result`. The upper ends are its candidates, in the order of their
    /// priority.
    Call {
        arguments: Vec<ClassId>,
        result: ClassId,
    },
    /// The place is of this scope, and holds no brand that is made in a
    /// scope the place is not within. The place is watched for as long as
    /// something of its type is still to come.
    Scope { place: ClassId, scope: ScopeId },
}

/// What one [`Mapping`] was made into: `below` is what `above` come to by
/// `axiom`. By the empty axiom they are one type as they are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mapped {
    pub below: ClassId,
    pub above: Vec<ClassId>,
    pub axiom: Vec<Axiom>,
}

/// What an instance has come to when it was asked.
pub struct Advanced {
    pub so_far: Instantiate,
    pub said: Vec<(Same, Vec<Axiom>)>,
}

/// What one demand has come to.
pub(super) enum Made {
    Done(Mapped),
    /// It waits for what is not there yet.
    Waiting,
}

pub(super) type Said = Vec<(Same, Vec<Axiom>)>;

impl Instantiate {
    /// Makes what the query asks for from the signatures of the classes
    /// below: the result and the where clauses that say it. While a demand
    /// waits, it is the query as it was, with what could be said already.
    ///
    /// A lower end that is waited for is the twin of what a signature waits
    /// for above: at the last fixpoint nothing is left that may give it a
    /// value, and it is taken as it is.
    pub fn advance<'g, S, R>(
        self,
        signatures: S,
        read: &mut R,
        stage: Stage,
        context: &Context,
    ) -> Advanced
    where
        S: Iterator<Item = (ClassId, &'g Generalize)>,
        R: Read<'g, Types>,
    {
        let Instantiate::Query { demands } = self else {
            return Advanced {
                so_far: self,
                said: Vec::new(),
            };
        };
        // The upper ends each signature below waited for. The signatures are
        // a set, so they are put in an order of their own; the answers of
        // one are in theirs.
        let mut answered: Vec<(ClassId, &[Answer])> = signatures
            .filter_map(|(class, signature)| match signature {
                Generalize::Result { results } => Some((class, results.as_slice())),
                Generalize::Query { .. } => None,
            })
            .collect();
        answered.sort_by_key(|(class, _)| class.index());
        let mut above: Vec<ClassId> = Vec::new();
        for answer in answered.iter().flat_map(|(_, results)| results.iter()) {
            let Answer::StructuralEnd(through) = answer;
            above.extend(through.first());
        }

        let depth = Depth::of(stage);
        let mut results = Vec::with_capacity(demands.len());
        let mut is_waiting = false;
        let mut said = Said::new();
        for demand in &demands {
            let made = match demand {
                Mapping::Scope { place, scope } => within(*place, *scope, read, context, &mut said),
                // The signature below has not waited for the upper ends yet.
                Mapping::Identity(_)
                | Mapping::Join(_)
                | Mapping::Adjustment(_)
                | Mapping::Call { .. }
                    if above.is_empty() =>
                {
                    Made::Waiting
                }
                Mapping::Call { arguments, result } => {
                    call(&above, arguments, *result, read, depth, &mut said)
                }
                Mapping::Identity(below) => done(identity(*below, &above), &mut said),
                Mapping::Join(below) => done(join(*below, &above, read, context), &mut said),
                Mapping::Adjustment(below) => {
                    // The references of the lower end are waited for too.
                    let end = Stack::of(read, *below).end;
                    let unknown = unstructured_among(read, &[end]);
                    match lower(read, &unknown, depth, &mut said) {
                        Lowered::Wait => Made::Waiting,
                        Lowered::AsItIs => done(adjustment(*below, &above, read), &mut said),
                    }
                }
            };
            match made {
                Made::Done(mapped) => results.push(mapped),
                Made::Waiting => is_waiting = true,
            }
        }
        let so_far = if is_waiting {
            Instantiate::Query { demands }
        } else {
            Instantiate::Result { results }
        };
        Advanced { so_far, said }
    }
}

fn done((mapped, clauses): (Mapped, Said), said: &mut Said) -> Made {
    said.extend(clauses);
    Made::Done(mapped)
}

fn identity(below: ClassId, above: &[ClassId]) -> (Mapped, Said) {
    let mapped = Mapped {
        below,
        above: above.to_vec(),
        axiom: Vec::new(),
    };
    let same = Same {
        first: below,
        rest: above.to_vec(),
    };
    (mapped, vec![(same, Vec::new())])
}

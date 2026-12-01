//! What a class is instantiated to: first what it is to make of the classes
//! below it, then what it made. The other side of [`Generalize`].
//!
//! What it makes is one of a few mappings, each in a module of its own: what
//! two ends are as they are is here, and [`join`], [`adjustment`], [`call`]
//! and [`scope`] are what the others say.

mod adjustment;
mod call;
mod join;
mod scope;
mod stack;

use self::adjustment::adjustment;
use self::call::{Copies, call};
use self::join::join;
use self::scope::within;
use super::{
    Answer, Axiom, Candidate, Chosen, Context, Generalize, OpenCall, ScopeId, TypeDomain, Types,
};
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
    /// What is to be made, of which a part cannot be made here and never
    /// will be: calls that wait for a hole. They are left to whoever is
    /// instantiated from the signature of this class.
    Open {
        demands: Vec<Mapping>,
        open: Vec<OpenCall>,
    },
}

/// One thing an instance is to make. Each names the lower end; the upper ends
/// are what the signatures below asked of.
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
    /// One of the candidates below is applied to the arguments, and the
    /// arguments and the result are what that candidate says. The arguments
    /// are waited for while more than one candidate may still be the one.
    ///
    /// `copies` is what the classes it asks for are made as: holes where the
    /// call is written in what is itself a candidate, and so they are of
    /// that candidate.
    Call {
        /// The classes whose signatures it may choose among: one of them is
        /// applied. They are below the class of this instance, where what
        /// other calls of the class choose among is too; each call is of its
        /// own.
        among: Vec<ClassId>,
        arguments: Vec<ClassId>,
        result: ClassId,
        copies: TypeDomain,
        /// Where it is chosen: here, or by whoever applies the candidate it
        /// is written in.
        chosen: Chosen,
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
    /// The classes it asks for, each as what is known of it. It is asked
    /// again once it has them.
    pub holes: Vec<TypeDomain>,
    pub said: Vec<(Same, Vec<Axiom>)>,
}

/// What one demand has come to.
pub(super) enum Made {
    Done(Mapped),
    /// It waits for what is not there yet.
    Waiting,
    /// It waits for what will never be there: these are left open.
    Open(Vec<OpenCall>),
}

impl Instantiate {
    /// Makes what the query asks for from the signatures of the classes
    /// below: the result and the where clauses that say it. While a demand
    /// waits, it is the query as it was, with what could be said already.
    ///
    /// `holes` are the classes this was given for having asked. A lower end
    /// that is waited for is the twin of what a signature waits for above:
    /// at the last fixpoint nothing is left that may give it a value, and it
    /// is taken as it is.
    pub fn advance<'g, S, R>(
        self,
        signatures: S,
        holes: &[ClassId],
        read: &mut R,
        stage: Stage,
        context: &Context,
    ) -> Advanced
    where
        S: Iterator<Item = (ClassId, &'g Generalize)>,
        R: Read<'g, Types>,
    {
        let demands = match self {
            Instantiate::Query { demands } | Instantiate::Open { demands, .. } => demands,
            Instantiate::Result { .. } => {
                return Advanced {
                    so_far: self,
                    holes: Vec::new(),
                    said: Vec::new(),
                };
            }
        };
        // What each signature below answered. The signatures are a set, so
        // they are put in an order of their own; the answers of one are in
        // theirs.
        let mut answered: Vec<(ClassId, &[Answer])> = signatures
            .filter_map(|(class, signature)| match signature {
                Generalize::Result { results } => Some((class, results.as_slice())),
                Generalize::Query { .. } => None,
            })
            .collect();
        answered.sort_by_key(|(class, _)| class.index());
        let mut above: Vec<ClassId> = Vec::new();
        let mut candidates: Vec<(ClassId, &Candidate)> = Vec::new();
        for (class, results) in &answered {
            for answer in *results {
                match answer {
                    Answer::StructuralEnd(through) => above.extend(through.first()),
                    Answer::Candidate(candidate) => candidates.push((*class, candidate)),
                }
            }
        }

        let is_last = stage == Stage::AtLastFixpoint;
        let mut copies = Copies::new(holes);
        let mut results = Vec::with_capacity(demands.len());
        let mut open = Vec::new();
        let mut is_waiting = false;
        let mut said = Said::new();
        for demand in &demands {
            let made = match demand {
                Mapping::Identity(_) | Mapping::Join(_) | Mapping::Adjustment(_)
                    if above.is_empty() =>
                {
                    Made::Waiting
                }
                Mapping::Identity(below) => done(Some(identity(*below, &above)), &mut said),
                Mapping::Join(below) => done(Some(join(*below, &above, read, context)), &mut said),
                Mapping::Adjustment(below) => {
                    done(adjustment(*below, &above, read, is_last), &mut said)
                }
                Mapping::Scope { place, scope } => within(*place, *scope, read, context, &mut said),
                Mapping::Call {
                    among,
                    arguments,
                    result,
                    copies: made_as,
                    chosen,
                } => {
                    copies.made_as = *made_as;
                    // What this call may choose among, of all that is below
                    // the class: every call of the class has its own.
                    let mut own = Vec::with_capacity(among.len());
                    for id in among {
                        own.push(read.find(*id));
                    }
                    let own: Vec<&Candidate> = candidates
                        .iter()
                        .filter(|(class, _)| own.contains(class))
                        .map(|(_, candidate)| *candidate)
                        .collect();
                    call(
                        arguments,
                        *result,
                        &own,
                        *chosen,
                        &mut copies,
                        read,
                        is_last,
                        &mut said,
                    )
                }
            };
            match made {
                Made::Done(mapped) => results.push(mapped),
                Made::Waiting => is_waiting = true,
                Made::Open(calls) => open.extend(calls),
            }
        }
        // What was said names classes this has not been given yet: it asks
        // for them, and says it when it is asked again.
        let lacking = copies.lacking();
        if !lacking.is_empty() {
            return Advanced {
                so_far: Instantiate::Query { demands },
                holes: lacking,
                said: Vec::new(),
            };
        }
        let so_far = if is_waiting {
            Instantiate::Query { demands }
        } else if open.is_empty() {
            Instantiate::Result { results }
        } else {
            Instantiate::Open { demands, open }
        };
        Advanced {
            so_far,
            holes: Vec::new(),
            said,
        }
    }
}

fn done(made: Option<(Mapped, Said)>, said: &mut Said) -> Made {
    let Some((mapped, clauses)) = made else {
        return Made::Waiting;
    };
    said.extend(clauses);
    Made::Done(mapped)
}

pub(super) type Said = Vec<(Same, Vec<Axiom>)>;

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

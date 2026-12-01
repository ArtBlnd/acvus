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
mod wait;

use self::adjustment::adjustment;
use self::call::{Copies, call};
use self::join::join;
use self::scope::within;
use self::stack::Stack;
use self::wait::{
    Depth, Lowered, is_never, is_variable, lower, unknown_within, unstructured_among,
    variables_within,
};
use super::{
    Answer, Axiom, Constraint, Context, Generalize, Refusal, ScopeId, TypeDomain, Types, Where,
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
    /// will be: uses that wait for a variable. They are left to whoever is
    /// instantiated from the signature of this class.
    Open {
        demands: Vec<Mapping>,
        open: Vec<Constraint>,
    },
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
    /// One of `callees` is applied to the arguments, and the arguments and
    /// the result are what that function says. What the callees are is
    /// waited for, and so are the arguments while more than one of the
    /// callees may still be the one.
    ///
    /// `copies` is what the classes it asks for are made as: holes where the
    /// call is written in a function, and so they are of that function.
    Call {
        callees: Vec<ClassId>,
        arguments: Vec<ClassId>,
        result: ClassId,
        copies: TypeDomain,
    },
    /// The place is of this scope, and holds no brand that is made in a
    /// scope the place is not within. The place is watched for as long as
    /// something of its type is still to come.
    Scope { place: ClassId, scope: ScopeId },
    /// The class is a function: `Fn` of `parameters` giving `result`, which
    /// requires what the uses written in it left. Those uses are below the
    /// class, so this is asked once each of them has answered.
    ///
    /// A function that is declared and a lambda are both this. It is said
    /// once the types of its parameters and of its result are there, as far
    /// as they are no variables.
    Function {
        parameters: Vec<ClassId>,
        result: ClassId,
    },
    /// What the function this is written in requires of its variables: that
    /// one of `callees` takes `arguments` and gives `result`. A `where`
    /// clause is this.
    ///
    /// It is not a call that is made where it is written: it says nothing of
    /// what the variables are. It is left from the start, and each
    /// application of the function it is written in makes it hold as it
    /// makes any call.
    Require {
        callees: Vec<ClassId>,
        arguments: Vec<ClassId>,
        result: ClassId,
    },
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
    Open(Vec<Constraint>),
    /// It does not hold. Whoever asked for it says so of what it gives: a
    /// constraint that a function brought is wrong of the use that applied
    /// the function.
    Refused(Refusal),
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
        let mut left_below: Vec<Constraint> = Vec::new();
        for answer in answered.iter().flat_map(|(_, results)| results.iter()) {
            match answer {
                Answer::StructuralEnd(through) => above.extend(through.first()),
                Answer::Use { left } => left_below.extend(left.iter().cloned()),
            }
        }

        let depth = Depth::of(stage);
        let mut copies = Copies::new(holes);
        let mut results = Vec::with_capacity(demands.len());
        let mut open = Vec::new();
        let mut is_waiting = false;
        let mut said = Said::new();
        for demand in &demands {
            let made = match demand {
                Mapping::Scope { place, scope } => within(*place, *scope, read, context, &mut said),
                Mapping::Function { parameters, result } => {
                    function(parameters, *result, &left_below, depth, read, &mut said)
                }
                Mapping::Identity(_) | Mapping::Join(_) | Mapping::Adjustment(_)
                    if above.is_empty() =>
                {
                    Made::Waiting
                }
                // It is left from the start: it says nothing of what the
                // variables are.
                Mapping::Require { .. } => Made::Open(vec![demand.constraint(&above)]),
                // The signature below waited for the upper ends: nothing
                // more is to come of them.
                Mapping::Identity(_) | Mapping::Join(_) | Mapping::Adjustment(_) => {
                    let constraint = demand.constraint(&above);
                    discharge(
                        &constraint,
                        Depth::Last,
                        depth,
                        &mut copies,
                        read,
                        context,
                        &mut said,
                    )
                }
                Mapping::Call {
                    copies: made_as, ..
                } => {
                    copies.made_as = *made_as;
                    let constraint = demand.constraint(&above);
                    discharge(
                        &constraint,
                        depth,
                        depth,
                        &mut copies,
                        read,
                        context,
                        &mut said,
                    )
                }
            };
            match made {
                Made::Done(mapped) => results.push(mapped),
                Made::Waiting => is_waiting = true,
                Made::Open(calls) => open.extend(calls),
                Made::Refused(refusal) => {
                    let Mapping::Call { result, .. } = demand else {
                        unreachable!("only a call is refused");
                    };
                    let refused = Axiom::Refuse(refusal);
                    said.push((Same::from(*result), vec![refused.clone()]));
                    results.push(Mapped {
                        below: *result,
                        above: Vec::new(),
                        axiom: vec![refused],
                    });
                }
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

impl Mapping {
    /// What the use makes hold, of `above`, the upper ends the signature
    /// below it waited for.
    ///
    /// # Panics
    /// Of what makes nothing hold between classes: a scope, or a function.
    fn constraint(&self, above: &[ClassId]) -> Constraint {
        let above = above.to_vec();
        match self {
            Mapping::Identity(below) => Constraint::Identity {
                below: *below,
                above,
            },
            Mapping::Join(below) => Constraint::Join {
                below: *below,
                above,
            },
            Mapping::Adjustment(below) => Constraint::Adjustment {
                below: *below,
                above,
            },
            Mapping::Call {
                callees,
                arguments,
                result,
                ..
            }
            | Mapping::Require {
                callees,
                arguments,
                result,
            } => Constraint::Call {
                callees: callees.clone(),
                arguments: arguments.clone(),
                result: *result,
            },
            Mapping::Scope { .. } | Mapping::Function { .. } => {
                unreachable!("it makes nothing hold between classes")
            }
        }
    }
}

/// Says that the class asked about is the function of `parameters` giving
/// `result`, which requires `left`: what the uses written in it left.
///
/// What its parameters and its result are is waited for, as far as it is no
/// variable. A variable is not waited for: the uses that could say what one
/// is have answered. Nor is what is never: nothing is to come of it. The variables of the function are said here, once: every
/// class of it that has no value and is nothing but holes.
fn function<'g, R>(
    parameters: &[ClassId],
    result: ClassId,
    left: &[Constraint],
    depth: Depth,
    read: &mut R,
    said: &mut Said,
) -> Made
where
    R: Read<'g, Types>,
{
    let mut of_it = parameters.to_vec();
    of_it.push(result);
    let mut unknown = Vec::new();
    for id in unknown_within(read, &of_it) {
        if !is_variable(read, id) && !is_never(read, id) {
            unknown.push(id);
        }
    }
    if lower(read, &unknown, depth, said) == Lowered::Wait {
        return Made::Waiting;
    }
    for constraint in left {
        of_it.extend(constraint.names());
    }
    let requires = Where {
        variables: variables_within(read, &of_it),
        constraints: left.to_vec(),
    };
    let function = Axiom::Function {
        parameters: parameters.to_vec(),
        result,
        requires,
    };
    let class = read.class();
    said.push((Same::from(class), vec![function.clone()]));
    Made::Done(Mapped {
        below: class,
        above: Vec::new(),
        axiom: vec![function],
    })
}

/// Makes `constraint` hold, if what it waits for is there; leaves it, if what
/// it waits for is a variable of which nothing more is to come.
///
/// This is the one way a constraint is made hold: where its use is written,
/// and where a function that carries it is applied.
///
/// The upper ends of an identity, a join or an adjustment are waited for as
/// far down as `above_depth`: where a signature has waited for them already,
/// nothing more is to come of them. Everything else is waited for as far
/// down as `depth`.
///
/// What those three wait for is structure: the references of an end. A
/// literal has none whichever type it takes, and never is nothing: neither
/// is waited for. Each is made one class with what it is used with, and what
/// that class is, is for `decide` to say.
#[allow(clippy::too_many_arguments)]
fn discharge<'g, R>(
    constraint: &Constraint,
    above_depth: Depth,
    depth: Depth,
    copies: &mut Copies<'_>,
    read: &mut R,
    context: &Context,
    said: &mut Said,
) -> Made
where
    R: Read<'g, Types>,
{
    let (below, above) = match constraint {
        Constraint::Call {
            callees,
            arguments,
            result,
        } => {
            return call(
                arguments, *result, callees, copies, read, depth, context, said,
            );
        }
        Constraint::Identity { below, above }
        | Constraint::Join { below, above }
        | Constraint::Adjustment { below, above } => (*below, above.as_slice()),
    };
    let left = || Made::Open(vec![constraint.clone()]);
    let unknown = unstructured_among(read, above);
    match lower(read, &unknown, above_depth, said) {
        Lowered::Wait => return Made::Waiting,
        Lowered::Open => return left(),
        Lowered::AsItIs => {}
    }
    match constraint {
        Constraint::Identity { .. } => done(Some(identity(below, above)), said),
        Constraint::Join { .. } => done(Some(join(below, above, read, context)), said),
        Constraint::Adjustment { .. } => {
            // The references of the lower end are waited for too.
            let end = Stack::of(read, below).end;
            let unknown = unstructured_among(read, &[end]);
            match lower(read, &unknown, depth, said) {
                Lowered::Wait => Made::Waiting,
                Lowered::Open => left(),
                Lowered::AsItIs => done(Some(adjustment(below, above, read)), said),
            }
        }
        Constraint::Call { .. } => unreachable!("a call is made above"),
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

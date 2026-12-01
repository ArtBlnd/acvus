//! The type system of Acvus, as the solver is given it.

use super::{
    Advanced, Axiom, BrandId, Context, Exact, Generalize, Indexed, Instantiate, IntRange,
    Mutability, Scalar, ScopeId, TypeDomain,
};
use crate::{
    ClassId, Decided, Generalized, Held, Instantiated, Node, Read, Same, Stage, TypeModel,
};

/// The Acvus type system.
pub struct Types;

/// What a type is made with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Constructor {
    Exact(Exact),
    Indexed(Indexed),
    /// `!`, the type of what never comes to be a value. It is below every
    /// type: in a class with anything else, the class is that.
    Never,
}

impl Constructor {
    /// Whether the structure of a type goes on through this constructor.
    pub fn is_structural(self) -> bool {
        match self {
            Constructor::Exact(exact) => exact.is_structural(),
            Constructor::Indexed(indexed) => indexed.is_structural(),
            Constructor::Never => false,
        }
    }

    /// The mutability of the reference this is, if it is one.
    pub fn as_reference(self) -> Option<Mutability> {
        match self {
            Constructor::Indexed(Indexed::Ref(mutability)) => Some(mutability),
            Constructor::Exact(_) | Constructor::Indexed(_) | Constructor::Never => None,
        }
    }
}

/// What a class is: one type, or the failure of what is in it to be one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Quotient {
    /// The one type the class is, and what made its ids that type: the
    /// axioms that were said of the class, in the order they were said. With
    /// none, every id of the class is that type as it is.
    Type {
        constructor: Constructor,
        by: Vec<Axiom>,
    },
    /// The class is not one type. Nothing that came into it is left out:
    /// every constructor that met in it, every axiom said of it, and each
    /// thing that did not hold of it, once. What is refused stays refused,
    /// and what comes into the class after is added.
    Refused {
        refusals: Vec<Refusal>,
        met: Vec<Constructor>,
        by: Vec<Axiom>,
    },
}

impl Quotient {
    /// The constructor of the type the class is, where it is one.
    pub fn constructor(&self) -> Option<Constructor> {
        match self {
            Quotient::Type { constructor, .. } => Some(*constructor),
            Quotient::Refused { .. } => None,
        }
    }

    /// Every constructor that came into the class: the one it is, or all
    /// that met in it where it is refused.
    pub fn met(&self) -> &[Constructor] {
        match self {
            Quotient::Type { constructor, .. } => std::slice::from_ref(constructor),
            Quotient::Refused { met, .. } => met,
        }
    }

    /// The axioms that were said of the class.
    pub fn by(&self) -> &[Axiom] {
        match self {
            Quotient::Type { by, .. } | Quotient::Refused { by, .. } => by,
        }
    }

    /// What did not hold of the class: nothing, where it is one type.
    pub fn refusals(&self) -> &[Refusal] {
        match self {
            Quotient::Type { .. } => &[],
            Quotient::Refused { refusals, .. } => refusals,
        }
    }
}

/// One thing that did not hold of a class. Each is of one decision, and says
/// what that decision found: none says what the program did wrong.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Refusal {
    /// These constructors met as they are, and are not one.
    Mismatch(Vec<Constructor>),
    /// A join was said of the class, and these among it are no references.
    NotAReference(Vec<Constructor>),
    /// What is above said the class is `wanted`, and these were in it.
    NotWanted {
        wanted: Constructor,
        found: Vec<Constructor>,
    },
    /// A literal is in the class, and cannot be `constructor`.
    Literal {
        literal: TypeDomain,
        constructor: Constructor,
    },
    /// An integer literal and a float literal are in the class.
    Literals,
    /// Everything known of the arguments speaks against every candidate.
    NoCandidate,
    /// Everything of the arguments is known, and more than one candidate
    /// takes them.
    Ambiguous,
    /// A place of `scope` has come to hold `brand`, which is made in a scope
    /// that `scope` is not within.
    Escapes { brand: BrandId, scope: ScopeId },
}

impl From<Constructor> for Quotient {
    fn from(constructor: Constructor) -> Self {
        Quotient::Type {
            constructor,
            by: Vec::new(),
        }
    }
}

impl From<Exact> for Quotient {
    fn from(exact: Exact) -> Self {
        Constructor::Exact(exact).into()
    }
}

impl From<Indexed> for Quotient {
    fn from(indexed: Indexed) -> Self {
        Constructor::Indexed(indexed).into()
    }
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
            TypeDomain::Any | TypeDomain::Hole => {}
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
        Axiom::Deref(_) | Axiom::Autoref(_) | Axiom::Join(_) | Axiom::Meet => true,
        Axiom::Adjustment | Axiom::DecideByUpper { .. } | Axiom::Refuse(_) => false,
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
            (TypeDomain::Any | TypeDomain::Hole, _) => false,
        })
        .map(move |literal| Refusal::Literal {
            literal: *literal,
            constructor,
        })
}

impl TypeModel for Types {
    type Domain = TypeDomain;
    type Quotient = Quotient;
    type Signature = Generalize;
    type Instance = Instantiate;
    type WhereClause = Vec<Axiom>;
    type Context = Context;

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
    /// Never is whatever else is in the class, and the class is never where
    /// nothing else is.
    ///
    /// A class without a value is none yet, and stays as it is, but for one
    /// rule: once nothing is left to infer, a literal that nothing has given
    /// a type takes its default. A class that is nothing but holes is passed
    /// over, however often it is asked about.
    ///
    /// What does not hold is not left out and stops nothing: the class is
    /// refused, with each thing that did not hold of it. Its parts are then
    /// left as they are, so that one refusal is not many.
    fn decide<'g, N>(
        nodes: N,
        said: Option<Vec<Axiom>>,
        stage: Stage,
        context: &mut Context,
    ) -> Option<Decided<Quotient>>
    where
        N: Iterator<Item = Held<'g, Types>>,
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
        let mut has_never = false;
        for held in nodes {
            match held.node {
                Node::Domain(domain) => domains.push(*domain),
                Node::Value(Quotient::Type {
                    constructor: Constructor::Never,
                    by: said_before,
                }) => {
                    has_never = true;
                    by.extend(said_before.iter().cloned());
                }
                Node::Value(Quotient::Type {
                    constructor,
                    by: said_before,
                }) => {
                    types.push((*constructor, held.parts));
                    by.extend(said_before.iter().cloned());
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
        met.extend(types.iter().map(|(constructor, _)| *constructor));
        if has_never {
            met.push(Constructor::Never);
        }
        let mut by_upper = None;
        let mut met_at = None;
        let mut is_meeting = false;
        for step in &said {
            match step {
                Axiom::Refuse(refusal) => refusals.push(refusal.clone()),
                Axiom::DecideByUpper { constructor, parts } => {
                    by_upper = Some((*constructor, parts));
                }
                Axiom::Join(refers_to) => met_at = Some(*refers_to),
                Axiom::Meet => is_meeting = true,
                Axiom::Deref(_) | Axiom::Autoref(_) | Axiom::Adjustment => {}
            }
        }
        by.extend(said.iter().filter(|step| is_kept(step)).cloned());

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
            } else if types.iter().all(|(constructor, parts)| {
                *constructor == first && parts.len() == first_parts.len()
            }) {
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
            // Nothing but never, if that, is in the class. A literal that
            // is of it is waited for, and is what the class is.
            match default(&domains) {
                Ok(Some(_)) | Err(_) if stage == Stage::Infer => return None,
                Ok(Some(scalar)) => Some((Constructor::Exact(Exact::Scalar(scalar)), Vec::new())),
                Ok(None) if has_never => Some((Constructor::Never, Vec::new())),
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
            quotient: Quotient::Type { constructor, by },
            parts,
        })
    }

    fn instantiate<'g, S, R>(
        so_far: Instantiate,
        signatures: S,
        holes: &[ClassId],
        read: &mut R,
        stage: Stage,
        context: &mut Context,
    ) -> Instantiated<Types>
    where
        S: Iterator<Item = (ClassId, &'g Generalize)>,
        R: Read<'g, Types>,
    {
        let Advanced {
            so_far,
            holes,
            said,
        } = so_far.advance(signatures, holes, read, stage, context);
        match so_far {
            Instantiate::Result { .. } | Instantiate::Open { .. } => Instantiated::Ready {
                so_far,
                where_clauses: said,
            },
            Instantiate::Query { .. } => Instantiated::Pending {
                so_far,
                holes,
                where_clauses: said,
            },
        }
    }

    fn generalize<'g, I, A, R>(
        so_far: Generalize,
        instances: I,
        _: A,
        read: &mut R,
        stage: Stage,
        _: &mut Context,
    ) -> Generalized<Generalize>
    where
        I: Iterator<Item = &'g Instantiate>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Types>,
    {
        match so_far.advance(instances, read, stage) {
            result @ Generalize::Result { .. } => Generalized::Ready(result),
            query @ Generalize::Query { .. } => Generalized::Pending(query),
        }
    }
}

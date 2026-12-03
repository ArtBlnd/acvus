//! The type model: the homomorphism from a [`TypeSystem`] to a
//! [`TypeModel`], [`Lift`].
//!
//! A type system says the order within each constructor. `Lift` makes of it
//! what the solver asks:
//!
//! - **Quotient** ([`Quotient`]): `!`, one layer of a constructor ([`Layer`]),
//!   or the error. Joined, a layer is the join of the indices and the union
//!   of the places; two constructors have the error above them.
//! - **Domain** ([`Domain`]): the heads a variable may be. No bound, a range
//!   of the type system, the types below a layer, `!` alone, or none. Met, a
//!   layer is the meet of the indices and the places that both have, and a
//!   range keeps a layer of a constructor it has. `!` is in no layer's or
//!   range's domain: a
//!   variable that is to be below two constructors may be no type, and is
//!   the error, as the group is that it is decided with.
//! - **Deciding**: a group is decided from what is below it and what is
//!   above it, one layer. The parts of the layer are not decided here: at
//!   each place a variable is drawn between the parts below and the parts
//!   above ([`Draw::bound_between`]), as the variance of the place says, and
//!   it is decided later, as a part.
//! - **Reverse**: what a decided variable is, said downward, is the same
//!   layer as a bound ([`TypeModel::within`]). A layer is built from below by
//!   join and from above by meet; the two meet at a variable, where the
//!   lower join is to be below the upper meet.
//!
//! - **Generics**: `|x| ..` is `|x: T| ..`, and the generic `T` is a quotient
//!   ([`Generic`]) below `x`. A group with a generic below it grows to the
//!   top of its line before it is decided, so that everything the generic
//!   reaches, and every bound it meets there, is in one quotient. A function
//!   of generics ([`Forall`]) binds them; a rule that reads it takes what it
//!   takes across a phase at that use ([`Instance`]), each generic standing
//!   for what is given where its parameter is taken.
//!
//! The order of the separated sum (`INITIAL_DESIGN.md` T2) is here and in no
//! type system: within a constructor what the constructor says, between two
//! constructors nothing but `!` below and the error above.
//!
//! | File | What it has |
//! |---|---|
//! | `quotient.rs` | [`Quotient`], [`Generic`], [`Forall`], [`Name`], and join |
//! | `domain.rs` | [`Domain`], and meet |
//! | `layer.rs`, `vars.rs` | [`Layer`], [`Vars`] |
//! | `edge.rs` | [`Mapping`], [`Demand`], [`Instance`] |
//! | `constraint.rs` | where clauses: [`Constraint`] |
//! | `choose.rs` | which alternative of a where clause holds: [`Choice`], drawing nothing |
//! | `evaluate.rs` | choosing on the graph: the edges that read, and drawing what is chosen |
//! | `decide.rs` | what a group is decided as, and how its parts are drawn |
//! | `across.rs` | what is taken across a phase |
//! | `rules.rs` | what a rule of the type system draws |
//! | `mod.rs` | [`Lift`] and its [`TypeModel`] |

mod across;
mod choose;
mod constraint;
mod copy;
mod decide;
mod domain;
mod edge;
mod evaluate;
mod layer;
mod quotient;
mod rules;
#[cfg(test)]
mod scripts;
#[cfg(test)]
mod tests;
mod vars;

use std::collections::BTreeMap;
use std::marker::PhantomData;

use across::across;
use choose::holds;
pub use choose::{Adjustment, Choice, Chosen, Outcome};
pub use constraint::{Atom, Clause, Constraint, Subject};
pub use copy::{Boundary, CopyOf, Described};
use copy::{copy, describe};
use decide::settle;
pub use domain::Domain;
use domain::{is_within, meet_of};
pub use edge::{Demand, Instance, Mapping};
pub use evaluate::Evaluation;
use evaluate::{evaluate, start};
pub use layer::Layer;
use quotient::generic;
pub use quotient::{Forall, Generic, Name, Quotient};
use rules::DrawRules;
pub use vars::Vars;

use crate::graph::ClassId;
use crate::model::{Draw, Joined, Step, TypeModel};
use crate::solver::{SemiLatticeJoin, SemiLatticeMeet};
use crate::system::{Constructor, Range, Rule, Rules, Shape, Stepped, TypeSystem, Variance};

type ConstructorOf<S> = <S as TypeSystem>::Constructor;
type RangeOf<S> = <S as TypeSystem>::Range;
type RuleOf<S> = <S as TypeSystem>::Rule;
type OperandOf<S> = <RuleOf<S> as Rule>::Operand;
type IndexOf<S> = <ConstructorOf<S> as Constructor>::Index;
type PlaceOf<S> = <ConstructorOf<S> as Constructor>::Place;

/// The [`TypeModel`] made of a [`TypeSystem`] `S`.
pub struct Lift<S>
where
    S: TypeSystem,
{
    _system: PhantomData<fn() -> S>,
}

impl<S> TypeModel for Lift<S>
where
    S: TypeSystem,
{
    type Quotient = Quotient<S>;
    type Domain = Domain<S>;
    type Mapping = Mapping<S>;
    type Demand = Demand;
    type Context = ();

    fn apply<D>(mapping: &Mapping<S>, lower: &Quotient<S>, draw: &mut D, (): &()) -> Quotient<S>
    where
        D: Draw<Self>,
    {
        let (rule, operands) = match mapping {
            Mapping::Identity => {
                return match lower {
                    Quotient::Is(layer) => Quotient::Is(across(layer, draw, |draw, part, copy| {
                        draw.apply(Mapping::Identity, part, copy);
                    })),
                    Quotient::Never
                    | Quotient::Error
                    | Quotient::Generic(_)
                    | Quotient::Forall(_)
                    | Quotient::Boundary(_) => lower.clone(),
                };
            }
            Mapping::Copy(copy) => return describe(copy, lower, draw),
            // Nothing crosses: the variable it is to waits for it.
            Mapping::After => return Quotient::Never,
            Mapping::ErrorOnly => {
                return match lower {
                    Quotient::Error => Quotient::Error,
                    _ => Quotient::Never,
                };
            }
            Mapping::Evaluate(evaluation) => return evaluate(evaluation, lower, draw),
            Mapping::Rule { rule, operands } => (rule, operands),
        };
        let each: Vec<Read<'_, S>> = match lower {
            // What is never there is read as nothing: the step never happens.
            Quotient::Never => return Quotient::Never,
            Quotient::Error => return Quotient::Error,
            Quotient::Is(layer) => vec![(layer, None)],
            // A set of functions: the rule reads each, and what it makes of
            // the set is the join of what it makes of each.
            Quotient::Forall(each) => each
                .iter()
                .map(|forall| (&forall.layer, Some(forall.binders.as_slice())))
                .collect(),
            // A rule is put on what is read as a function or a layer: a call
            // the drawing knows the function of, or a call of a value, drawn
            // as a where clause and put once the value is read as a
            // function. A generic is never one, nor what a use gathers.
            Quotient::Generic(_) | Quotient::Boundary(_) => {
                panic!("a rule is put on what is not read as a function or a layer")
            }
        };
        let mut made = Quotient::Never;
        for (layer, binders) in each {
            let one = step_one(rule, operands, layer, binders, draw);
            made = made.join(&one, draw, &());
        }
        made
    }

    fn expect<D>(demand: &Demand, upper: &Quotient<S>, draw: &mut D, (): &()) -> Domain<S>
    where
        D: Draw<Self>,
    {
        match (demand, upper) {
            (Demand::Identity, Quotient::Is(layer)) => {
                Domain::Within(across(layer, draw, |draw, part, copy| {
                    draw.expect(Demand::Identity, copy, part);
                }))
            }
            // What is taken where a generic is: what it is bound by.
            (Demand::Instance(_), Quotient::Generic(generic)) => generic.bound.clone(),
            _ => Self::within(upper, &()),
        }
    }

    fn within(upper: &Quotient<S>, (): &()) -> Domain<S> {
        match upper {
            Quotient::Never => Domain::Bottom,
            Quotient::Is(layer) => Domain::Within(layer.clone()),
            // Every type is below the error: it bounds nothing. What a
            // generic or a function of generics is below bounds nothing that
            // is said here.
            Quotient::Error
            | Quotient::Generic(_)
            | Quotient::Forall(_)
            | Quotient::Boundary(_) => Domain::Any,
        }
    }

    fn decide<D>(joined: &Joined<Self>, draw: &mut D, (): &()) -> Step<Quotient<S>>
    where
        D: Draw<Self>,
    {
        match settle(joined, draw) {
            Some(quotient) => Step::Decide(quotient),
            None => Step::Next,
        }
    }

    /// What [`decide`](Self::decide) would be. Where it would have nothing to
    /// say, nothing is below the group: it is the default of its range, or
    /// the error where the range has none, and `!` where nothing bounds it.
    fn fallback<D>(joined: &Joined<Self>, draw: &mut D, (): &()) -> Quotient<S>
    where
        D: Draw<Self>,
    {
        if let Some(quotient) = settle(joined, draw) {
            return quotient;
        }
        let (above, clauses) = match &joined.above {
            Some(above) => above.split(),
            None => (&Domain::Any, &[][..]),
        };
        // What the clauses say of a variable of this group is said of the
        // group.
        let foci: Vec<ClassId> = clauses.iter().map(|clause| clause.focus).collect();
        let mut wheres: Vec<Clause<S>> = clauses
            .iter()
            .map(|clause| Clause {
                constraint: clause
                    .constraint
                    .map_subjects(&mut |subject| match subject {
                        Subject::Var(var) if foci.contains(&var) => Subject::This,
                        other => other,
                    }),
                focus: clause.focus,
                held: clause.held.clone(),
            })
            .collect();
        // A generic's group at the top of its line: what reached it is
        // joined with it, what is above it bounds it, and its where clauses
        // are what it is to be at each use.
        if let Some(Quotient::Generic(below)) = &joined.below {
            // A generic reached a variable of a shallower level than the
            // lambda that binds it: it left its lambda.
            let level = joined.above.as_ref().and_then(Domain::level);
            if let Some(level) = level
                && below.names.iter().any(|name| name.level > level)
            {
                return Quotient::Error;
            }
            let bound = below.bound.clone().meet(above, draw, &());
            if !is_within(&below.concrete, &bound) {
                return Quotient::Error;
            }
            let mut all = below.wheres.clone();
            all.append(&mut wheres);
            let Some(all) = narrow(all, &bound) else {
                return Quotient::Error;
            };
            return generic(below.names.clone(), (*below.concrete).clone(), bound, all);
        }
        // A group that a where clause is of and that nothing else has said:
        // what it is depends on which alternative the clause comes to.
        if !wheres.is_empty() {
            let Some(wheres) = narrow(wheres, above) else {
                return Quotient::Error;
            };
            return generic(Default::default(), Quotient::Never, above.clone(), wheres);
        }
        let Domain::Range(range) = above else {
            return Quotient::Never;
        };
        match range.default() {
            Some((constructor, index)) => Quotient::Is(Layer::new(constructor, index, [])),
            None => Quotient::Error,
        }
    }

    fn parts(quotient: &Quotient<S>) -> impl Iterator<Item = ClassId> {
        let parts: Vec<ClassId> = match quotient {
            Quotient::Is(layer) => layer.places.values().flat_map(Vars::iter).collect(),
            Quotient::Forall(each) => each
                .iter()
                .flat_map(|forall| forall.layer.places.values().flat_map(Vars::iter))
                .collect(),
            Quotient::Generic(generic) => Self::parts(&generic.concrete).collect(),
            Quotient::Never | Quotient::Error | Quotient::Boundary(_) => Vec::new(),
        };
        parts.into_iter()
    }
}

/// The where clauses, with every alternative struck out that what a group
/// is bounded by already breaks: none, where one has no alternative left.
fn narrow<S>(wheres: Vec<Clause<S>>, bound: &Domain<S>) -> Option<Vec<Clause<S>>>
where
    S: TypeSystem,
{
    let this = Quotient::Generic(Generic {
        names: Default::default(),
        concrete: Box::new(Quotient::Never),
        bound: bound.clone(),
        wheres: Vec::new(),
    });
    let mut narrowed = Vec::with_capacity(wheres.len());
    for clause in wheres {
        let alternatives: Vec<Vec<Atom<S>>> = clause
            .constraint
            .alternatives()
            .into_iter()
            .filter(|atoms| {
                atoms.iter().all(|atom| {
                    atom.subject() != Subject::This || holds(atom, &this) != Some(false)
                })
            })
            .collect();
        if alternatives.is_empty() {
            return None;
        }
        narrowed.push(Clause {
            constraint: Constraint::of_alternatives(alternatives),
            ..clause
        });
    }
    Some(narrowed)
}

/// One function a rule reads: its layer, and the generics it binds where it
/// binds any.
type Read<'a, S> = (&'a Layer<S>, Option<&'a [(Name, ClassId)]>);

/// What `rule`, given `operands`, makes of one function: `layer`, of the
/// generics `binders` where it is of any.
fn step_one<S, D>(
    rule: &RuleOf<S>,
    operands: &BTreeMap<OperandOf<S>, ClassId>,
    layer: &Layer<S>,
    binders: Option<&[(Name, ClassId)]>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let places: BTreeMap<PlaceOf<S>, ClassId> = layer
        .places
        .iter()
        .map(|(place, vars)| {
            let id = layer.at(place).unwrap_or_else(|| {
                panic!("a decided layer has one variable at each place, and has {vars:?}")
            });
            (place.clone(), id)
        })
        .collect();
    let shape = Shape {
        constructor: &layer.constructor,
        index: &layer.index,
        places: &places,
    };
    let mut rules = DrawRules {
        draw,
        binders: binders.filter(|binders| !binders.is_empty()),
        held: Vec::new(),
        _system: PhantomData,
    };
    let stepped = rule.step(shape, operands, &mut rules);
    rules.finish();
    match stepped {
        Stepped::Is {
            constructor,
            index,
            places,
        } => Quotient::Is(Layer::new(constructor, index, places)),
        Stepped::Error => Quotient::Error,
    }
}

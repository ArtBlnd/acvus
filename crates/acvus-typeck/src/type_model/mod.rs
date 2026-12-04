//! The type model: the homomorphism from a [`TypeSystem`] to a
//! [`TypeModel`], [`Lift`].
//!
//! A type system says the order within each constructor. `Lift` makes of it
//! what the solver asks:
//!
//! - **Quotient** ([`Quotient`]): a type in its normal form: the generics
//!   joined, a head (`!`, one layer of a constructor, or the set of the
//!   functions it may be), and what each generic is within; or the error.
//!   Joined, the generics are united, the heads joined, and the bounds met
//!   generic by generic; two constructors have the error above them.
//! - **Domain** ([`Domain`]): the heads a variable may be. No bound, a range
//!   of the type system, the types below a layer, `!` alone, or none. Met, a
//!   layer is the meet of the indices and the places that both have, and a
//!   range keeps a layer of a constructor it has. `!` is in no layer's or
//!   range's domain: a variable that is to be below two constructors may be
//!   no type, and is the error.
//! - **Deciding**: a component is decided at its last layer, each variable
//!   by what is below it and what is above it, one layer; a variable that
//!   nothing below says anything of takes what is above it, or its default.
//!   The parts of a layer are not decided here: as the variable is
//!   committed, at each place a variable is drawn between the parts below
//!   and the parts above ([`Draw::bound_between`]), as the variance of the
//!   place says, and it is decided later, as a part.
//! - **Reverse**: what a decided variable is, said downward, is the same
//!   layer as a bound ([`within`]). A layer is built from below by
//!   join and from above by meet; the two meet at a variable, where the
//!   lower join is to be below the upper meet.
//! - **Generics**: `|x| ..` is `|x: T| ..`, and the generic `T` is below
//!   `x`. What is met above a variable a generic reached is what the generic
//!   is within there. A function of generics ([`Forall`]) binds them; it is
//!   not yet instantiated where it is used.
//!
//! The order of the separated sum (`INITIAL_DESIGN.md` T2) is here and in no
//! type system: within a constructor what the constructor says, between two
//! constructors nothing but `!` below and the error above.
//!
//! | File | What it has |
//! |---|---|
//! | `quotient/` | [`Quotient`] in its normal form, [`Forall`], [`Name`], and join |
//! | `domain.rs` | [`Domain`], and meet |
//! | `layer.rs`, `vars.rs` | [`Layer`], [`Vars`] |
//! | `edge.rs` | [`Mapping`], [`Demand`] |
//! | `constraint.rs` | where clauses: [`Constraint`] |
//! | `choose.rs` | which alternative of a where clause holds: [`Choice`], drawing nothing |
//! | `evaluate.rs` | choosing on the graph: the edges that read, and drawing what is chosen |
//! | `decide.rs` | what a component is decided as, and how the parts of each are connected |
//! | `across.rs` | what is taken across a phase |
//! | `rules.rs` | what a rule of the type system draws |
//! | `mod.rs` | [`Lift`] and its [`TypeModel`] |

mod across;
mod choose;
mod constraint;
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
pub use choose::{Adjustment, Choice, Chosen, Outcome};
pub use constraint::{Atom, Constraint};
pub use domain::Domain;
use domain::{is_within, meet_of};
pub use edge::{Demand, Mapping};
pub use evaluate::Evaluation;
use evaluate::evaluate;
#[cfg(test)]
use evaluate::start;
pub use layer::Layer;
pub use quotient::{Forall, Name, Quotient};
use rules::DrawRules;
pub use vars::Vars;

use crate::graph::ClassId;
use crate::model::{Draw, Joined, Step, TypeModel};
use crate::solver::{Prefix, SemiLatticeJoin, SemiLatticeMeet};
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
            // The layer of the head crosses with parts of its own, whatever
            // generics are joined with it; a function of generics is what it
            // is, its binders its parameters.
            Mapping::Identity => {
                let Some(layer) = lower.head_layer() else {
                    return lower.clone();
                };
                let crossed = across(layer, draw, |draw, part, copy| {
                    draw.apply(Mapping::Identity, part, copy);
                });
                return lower.with_head_layer(crossed);
            }
            // Nothing crosses: the variable it is to waits for it.
            Mapping::After => return Quotient::never(),
            Mapping::Evaluate(evaluation) => return evaluate(evaluation, lower, draw),
            Mapping::Rule { rule, operands } => (rule, operands),
        };
        // What is never there is read as nothing: the step never happens.
        if lower.is_never() {
            return Quotient::never();
        }
        if *lower == Quotient::Error {
            return Quotient::Error;
        }
        // A rule is put on what is read as a function or a layer: a call the
        // drawing knows the function of, or a call of a value, drawn as a
        // where clause and put once the value is read as a function. A
        // generic is never one, and a function of generics is read where it
        // is instantiated, which is not defined yet.
        assert!(
            !lower.is_generic(),
            "a rule is put on what is not read as a function or a layer"
        );
        let Some(layer) = lower.as_layer() else {
            panic!("a rule reads a function of generics: instantiation is not defined yet");
        };
        step_one(rule, operands, layer, draw)
    }

    fn expect<D>(demand: &Demand, upper: &Quotient<S>, draw: &mut D, (): &()) -> Domain<S>
    where
        D: Draw<Self>,
    {
        match (demand, upper.as_layer()) {
            (Demand::Identity, Some(layer)) => {
                Domain::Within(across(layer, draw, |draw, part, copy| {
                    draw.expect(Demand::Identity, copy, part);
                }))
            }
            (Demand::Identity, None) => within(upper),
        }
    }

    fn decide<'c>(prefix: &Prefix<'c, Self>, (): &()) -> Step<'c, Self> {
        decide::decide(prefix)
    }

    fn connect<D>(
        quotient: Quotient<S>,
        joined: &Joined<Self>,
        draw: &mut D,
        (): &(),
    ) -> Quotient<S>
    where
        D: Draw<Self>,
    {
        decide::connect(quotient, joined, draw)
    }

    fn parts(quotient: &Quotient<S>) -> impl Iterator<Item = ClassId> {
        quotient.parts().into_iter()
    }
}

/// What `rule`, given `operands`, makes of one function: `layer`.
fn step_one<S, D>(
    rule: &RuleOf<S>,
    operands: &BTreeMap<OperandOf<S>, ClassId>,
    layer: &Layer<S>,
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
        _system: PhantomData,
    };
    let stepped = rule.step(shape, operands, &mut rules);
    match stepped {
        Stepped::Is {
            constructor,
            index,
            places,
        } => Quotient::of_layer(Layer::new(constructor, index, places)),
        Stepped::Error => Quotient::Error,
    }
}

/// What a variable that is `upper` says of a variable below it: the layer it
/// is. Every type is below the error, which bounds nothing, and what a
/// generic or a function of generics is below bounds nothing said here.
pub(super) fn within<S>(upper: &Quotient<S>) -> Domain<S>
where
    S: TypeSystem,
{
    if upper.is_never() {
        return Domain::Bottom;
    }
    match upper.as_layer() {
        Some(layer) => Domain::Within(layer.clone()),
        None => Domain::Any,
    }
}

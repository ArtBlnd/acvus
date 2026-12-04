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
//!   of the type system, `!` alone, or none. `!` is in no range's domain.
//! - **Deciding**: a component is decided at its last layer, each variable
//!   by what is below it and what is above it, one layer; a variable that
//!   nothing below says anything of is of the generics above it, or its
//!   default. The parts of a layer are not decided here: as the variable is
//!   committed, at each place a variable is drawn above the parts below
//!   ([`Draw::bound_between`]), as the variance of the place says, and it
//!   is decided later, as a part.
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
//! | `decide.rs` | what a component is decided as, and how the parts of each are connected |
//! | `across.rs` | what is taken across a phase |
//! | `rules.rs` | what a rule of the type system draws |
//! | `mod.rs` | [`Lift`] and its [`TypeModel`] |

mod across;
mod decide;
mod domain;
mod edge;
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
pub use domain::Domain;
use domain::{is_within, meet_of};
pub use edge::{Demand, Mapping};
pub use layer::Layer;
pub use quotient::{Forall, Name, Quotient};
use rules::DrawRules;
pub use vars::Vars;

use crate::graph::ClassId;
use crate::model::{Draw, Joined, Settled, Step, TypeModel};
use crate::solver::{Decided, Prefix, SemiLatticeJoin, SemiLatticeMeet};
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

    fn gather<D>(
        mapping: &Mapping<S>,
        from: &[&Quotient<S>],
        onto: &[ClassId],
        draw: &mut D,
        (): &(),
    ) where
        D: Draw<Self>,
    {
        if let Mapping::Signature {
            binders,
            layer,
            gives: (given, result),
        } = mapping
        {
            // What a generic is where it ends: what every variable of the
            // body that is of it is, joined.
            for (name, of) in binders {
                let ended = from
                    .iter()
                    .filter(|quotient| quotient.names().any(|other| other == *name))
                    .fold(Quotient::never(), |joined, quotient| joined.join(quotient));
                draw.below(*of, ended);
            }
            draw.below(*result, from[*given].clone());
            let Some(function) = onto.first() else {
                panic!("a signature is onto no variable");
            };
            let forall = Forall {
                binders: binders.clone(),
                layer: layer.clone(),
            };
            draw.below(*function, Quotient::of_functions([forall]));
            return;
        }
        // Each other mapping reads one variable, and what it makes is below
        // the first variable it is onto; the rest of them are what it draws
        // onto, which wait for it.
        let [lower] = from else {
            panic!("a mapping reads one variable, and is given {}", from.len());
        };
        let Some(to) = onto.first() else {
            panic!("a mapping is onto no variable");
        };
        let made = made_of(mapping, lower, draw);
        draw.below(*to, made);
    }

    fn settle(demand: &Demand, of: ClassId, decided: &Decided<'_, Self>, (): &()) -> Settled {
        match demand {
            Demand::BelowStack => {
                let mut at = of;
                loop {
                    let Some(quotient) = decided.quotient(at) else {
                        return Settled::Pending;
                    };
                    // A layer of a stack goes on below at a covariant place;
                    // at an invariant one it is what is below the stack.
                    let below = quotient.as_layer().and_then(|layer| {
                        let place = layer.constructor.stacked(&layer.index)?;
                        let covariant =
                            layer.constructor.variance(&layer.index, &place) == Variance::Covariant;
                        covariant.then(|| layer.at(&place)).flatten()
                    });
                    match below {
                        Some(part) => at = part,
                        None => return Settled::Ready(at),
                    }
                }
            }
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

/// What `mapping` makes of one variable, which is `lower`.
fn made_of<S, D>(mapping: &Mapping<S>, lower: &Quotient<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let (rule, operands) = match mapping {
        // The layer of the head crosses with parts of its own, whatever
        // generics are joined with it; a function of generics is what it is,
        // its binders its parameters.
        Mapping::Identity => {
            let Some(layer) = lower.head_layer() else {
                return lower.clone();
            };
            let crossed = across(layer, draw, |draw, part, copy| {
                draw.gather(Mapping::Identity, [part], [copy]);
            });
            return lower.with_head_layer(crossed);
        }
        Mapping::Rule { rule, operands } => (rule, operands),
        Mapping::Signature { .. } => panic!("a signature is made of every variable it reads"),
    };
    // What is never there is read as nothing: the step never happens.
    if lower.is_never() {
        return Quotient::never();
    }
    if *lower == Quotient::Error {
        return Quotient::Error;
    }
    // A rule is put on what is read as a function or a layer. A generic is
    // never one, and a function of generics is read where it is
    // instantiated, which is not defined yet.
    assert!(
        !lower.is_generic(),
        "a rule is put on what is not read as a function or a layer"
    );
    let Some(layer) = lower.as_layer() else {
        panic!("a rule reads a function of generics: instantiation is not defined yet");
    };
    step_one(rule, operands, layer, draw)
}

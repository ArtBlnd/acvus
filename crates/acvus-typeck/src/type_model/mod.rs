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
//!   of the type system, or none.
//! - **Deciding**: a component is decided at its last layer, each variable
//!   by what is below it and what is above it, one layer; a variable that
//!   nothing below says anything of is of the generics above it, or its
//!   default. The parts of a layer are not decided here.
//! - **Generics**: a variable drawn in a lambda that nothing says anything
//!   of is a generic of the lambda: `|x| x` is `fn(T) -> T`, and `|x| x + 1u8`
//!   is `fn(u8) -> u8`. What is met above the variables it is one type with
//!   is what the generic is within. A function is not yet instantiated where
//!   it is used.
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
//! | `decide.rs` | what a component is decided as |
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
pub use domain::{Depth, Domain};
use domain::{is_within, meet_of};
pub use edge::{Demand, Mapping};
pub use layer::Layer;
pub use quotient::{Broken, Forall, Head, Name, Quotient, Reason};
use rules::DrawRules;
pub use vars::Vars;

use crate::graph::ClassId;
use crate::model::{Draw, Settled, Step, TypeModel};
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
        from: &[(ClassId, &Quotient<S>)],
        onto: &[ClassId],
        draw: &mut D,
        (): &(),
    ) where
        D: Draw<Self>,
    {
        // Each mapping reads one variable, and what it makes is below
        // the first variable it is onto; the rest of them are what it draws
        // onto, which wait for it.
        let [(read, lower)] = from else {
            panic!("a mapping reads one variable, and is given {}", from.len());
        };
        let Some(to) = onto.first() else {
            panic!("a mapping is onto no variable");
        };
        let made = made_of(mapping, *read, lower, draw);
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
                    let below = quotient.as_layer().and_then(|layer| {
                        let place = layer.constructor.stacked(&layer.index)?;
                        layer.at(&place)
                    });
                    match below {
                        Some(part) => at = part,
                        None => return Settled::Ready(at),
                    }
                }
            }
        }
    }

    fn decide<'c, D>(prefix: &Prefix<'c, Self>, draw: &mut D, (): &()) -> Step<'c, Self>
    where
        D: Draw<Self>,
    {
        decide::decide(prefix, draw)
    }

    fn parts(quotient: &Quotient<S>) -> impl Iterator<Item = ClassId> {
        quotient.parts().into_iter()
    }
}

/// What `rule`, given `operands`, makes of `layer`, which `read` is: the
/// error by `read` where the rule does not hold of it.
fn step_one<S, D>(
    rule: &RuleOf<S>,
    operands: &BTreeMap<OperandOf<S>, ClassId>,
    read: ClassId,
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
        Stepped::Error => Quotient::error(Reason::RuleDoesNotHold {
            by: Vars::one(read),
        }),
    }
}

/// What `mapping` makes of one variable, `read`, which is `lower`.
fn made_of<S, D>(
    mapping: &Mapping<S>,
    read: ClassId,
    lower: &Quotient<S>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    // What is read is the error already: what is made of it is the error
    // propagated from it.
    if lower.is_error() {
        return Quotient::error(Reason::Propagated {
            by: Vars::one(read),
        });
    }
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
    };
    // What is never there is read as nothing: the step never happens.
    if lower.is_never() {
        return Quotient::never();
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
    step_one(rule, operands, read, layer, draw)
}

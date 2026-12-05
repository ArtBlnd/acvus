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
//!   is what the generic is within. A function ([`Forall`]) binds those of
//!   its level in its type, and is as it is until it meets a function, as
//!   it does at a call: there it is opened, an instance of it joined with
//!   what it met.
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
        let Some(to) = onto.first() else {
            panic!("a mapping is onto no variable");
        };
        // The generics in a type are in what several variables are.
        if let Mapping::Generics { level } = mapping {
            generics(*level, from, *to, draw);
            return;
        }
        // Each other mapping reads one variable, and what it makes is below
        // the first variable it is onto; the rest of them are what it draws
        // onto, which wait for it.
        let [(read, lower)] = from else {
            panic!("a mapping reads one variable, and is given {}", from.len());
        };
        let made = match mapping {
            Mapping::Generics { .. } => unreachable!("the generics are read above"),
            Mapping::Identity => Some(crossed(*read, lower, draw)),
            Mapping::Rule { rule, operands } => Some(stepped(rule, operands, *read, lower, draw)),
            Mapping::Substituted { names } => substituted(names, *read, lower, *to, draw),
            Mapping::Instance { layer, taken } => {
                instance(layer, taken, *read, lower, draw);
                None
            }
        };
        if let Some(made) = made {
            draw.below(*to, made);
        }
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

/// What is made of `read`, which is the error already: the error propagated
/// from it.
fn propagated<S>(read: ClassId) -> Quotient<S>
where
    S: TypeSystem,
{
    Quotient::error(Reason::Propagated {
        by: Vars::one(read),
    })
}

/// `lower`, what `read` is, taken across a phase as it is: the layer of its
/// head with parts of its own, whatever generics are joined with it. A
/// function is as it is.
fn crossed<S, D>(read: ClassId, lower: &Quotient<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    if lower.is_error() {
        return propagated(read);
    }
    let Some(layer) = lower.head_layer() else {
        return lower.clone();
    };
    let crossed = across(layer, draw, |draw, part, copy| {
        draw.gather(Mapping::Identity, [part], [copy]);
    });
    lower.with_head_layer(crossed)
}

/// What `rule`, given `operands`, makes of `lower`, what `read` is.
fn stepped<S, D>(
    rule: &RuleOf<S>,
    operands: &BTreeMap<OperandOf<S>, ClassId>,
    read: ClassId,
    lower: &Quotient<S>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    if lower.is_error() {
        return propagated(read);
    }
    // What is never there is read as nothing: the step never happens.
    if lower.is_never() {
        return Quotient::never();
    }
    // A rule is put on what is read as a layer. A generic is never one.
    assert!(
        !lower.is_generic(),
        "a rule is put on what is not read as a layer"
    );
    // Nor is a function, which is opened where it meets a function and not
    // where a rule is put on it: the rule does not hold of it.
    let Some(layer) = lower.as_layer() else {
        return Quotient::error(Reason::RuleDoesNotHold {
            by: Vars::one(read),
        });
    };
    step_one(rule, operands, read, layer, draw)
}

/// The generics of `level` in what each of `from` is, placed below `to`;
/// and those in what their parts are, by an edge more onto `to`, which
/// waits for it. So `to` is the generics of `level` in a type, once the type
/// is all decided.
///
/// A function inside is gone into where it is of a deeper level, whose type
/// may be of these generics: one of this level or a shallower binds its own.
fn generics<S, D>(level: u32, from: &[(ClassId, &Quotient<S>)], to: ClassId, draw: &mut D)
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mut found = Quotient::never();
    let mut parts: Vec<ClassId> = Vec::new();
    for (_, quotient) in from {
        for name in quotient.names().filter(|name| name.level == level) {
            found = found.join(&Quotient::of_name(name));
            if let Some((_, domain)) = quotient.bounds_of(name) {
                found = found.join(&Quotient::of_bound(name, domain.clone()));
            }
        }
        let deeper = quotient
            .as_functions()
            .into_iter()
            .flat_map(|(_, each)| each.iter())
            .filter(|forall| forall.level > level)
            .map(|forall| &forall.layer);
        for layer in quotient.head_layer().into_iter().chain(deeper) {
            parts.extend(layer.places.values().flat_map(Vars::iter));
        }
    }
    if !parts.is_empty() {
        draw.gather(Mapping::Generics { level }, parts, [to]);
    }
    draw.below(to, found);
}

/// The function `layer` opened onto `taken`, its instance: `generics`, what
/// `read` is, are the generics the function binds. Each is a fresh variable
/// within what the generic is within, and each place of the function is
/// taken with them onto the variable at that place of the instance.
fn instance<S, D>(
    layer: &Layer<S>,
    taken: &Layer<S>,
    read: ClassId,
    generics: &Quotient<S>,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    // What the function binds could not be said: neither can what an
    // instance of it is.
    if generics.is_error() {
        for copy in taken.places.values().flat_map(Vars::iter) {
            draw.below(copy, propagated(read));
        }
        return;
    }
    let bound: Vec<Name> = generics.names().collect();
    let names: Vec<(Name, ClassId)> = bound
        .into_iter()
        .map(|name| (name, draw.variable()))
        .collect();
    for (name, variable) in &names {
        if let Some((_, domain)) = generics.bounds_of(*name) {
            draw.above(*variable, domain.clone());
        }
    }
    for (place, parts) in &layer.places {
        let Some(copy) = taken.at(place) else {
            panic!("an instance has one variable at each place of the function");
        };
        for part in parts.iter() {
            take(&names, part, copy, draw);
        }
    }
}

/// Takes what `part` is onto `copy` with `names`, once `part` is decided.
/// The variables of `names` wait with `copy`: nothing is said of one until
/// every place it is at is taken.
fn take<S, D>(names: &[(Name, ClassId)], part: ClassId, copy: ClassId, draw: &mut D)
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let onto: Vec<ClassId> = [copy]
        .into_iter()
        .chain(names.iter().map(|(_, variable)| *variable))
        .collect();
    let names = names.to_vec();
    draw.gather(Mapping::Substituted { names }, [part], onto);
}

/// `lower`, what `read` is, taken across onto `to` with `names`: each
/// generic of `names` in it is the variable beside it, which is bound below
/// `to`; the rest of it crosses as it is, its parts taken with `names` too.
/// Nothing is made where it was a generic of `names` alone.
fn substituted<S, D>(
    names: &[(Name, ClassId)],
    read: ClassId,
    lower: &Quotient<S>,
    to: ClassId,
    draw: &mut D,
) -> Option<Quotient<S>>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    if lower.is_error() {
        return Some(propagated(read));
    }
    // A function is one still, of its own generics: what its type has of
    // these is the variable beside each.
    if let Some((None, each)) = lower.as_functions() {
        let taken: Vec<Forall<S>> = each
            .iter()
            .map(|forall| Forall {
                level: forall.level,
                layer: across(&forall.layer, draw, |draw, part, copy| {
                    take(names, part, copy, draw);
                }),
            })
            .collect();
        return Some(Quotient::of_functions(taken));
    }
    let mut made = lower.concrete();
    if let Some(layer) = made.head_layer().cloned() {
        let crossed = across(&layer, draw, |draw, part, copy| {
            take(names, part, copy, draw);
        });
        made = made.with_head_layer(crossed);
    }
    let mut is_of_names = false;
    for name in lower.names().collect::<Vec<_>>() {
        match names.iter().find(|(of, _)| *of == name) {
            Some((_, variable)) => {
                is_of_names = true;
                draw.bound(*variable, to);
            }
            None => {
                made = made.join(&Quotient::of_name(name));
                if let Some((_, domain)) = lower.bounds_of(name) {
                    made = made.join(&Quotient::of_bound(name, domain.clone()));
                }
            }
        }
    }
    (!(is_of_names && made.is_never())).then_some(made)
}

//! The type model: the homomorphism from a [`TypeSystem`] to a
//! [`TypeModel`], [`Lift`].
//!
//! A type system says the order within each constructor. `Lift` makes of it
//! what the solver asks:
//!
//! - **Quotient** ([`Quotient`]): a type in its normal form: the generics
//!   joined and a head (`!`, one layer of a constructor, a function as it
//!   is defined, an instance of a function, or one of several of these); or
//!   the error. Joined, the generics are united and the heads joined; two
//!   constructors have the error above them.
//! - **Domain** ([`Domain`]): what is met above a variable: how deep in
//!   lambdas it is. What a variable may be, as a literal may, is a type that
//!   is one of several, with the one it is by default.
//! - **Deciding**: a component is decided at its last layer, each variable
//!   by what is below it and what is above it, one layer; a variable that
//!   nothing below says anything of is of the generics above it, or its
//!   default. The parts of a layer are not decided here.
//! - **Generics**: a variable drawn in a lambda that nothing says anything
//!   of is a generic of the lambda: `|x| x` is `fn(T) -> T`, and `|x| x + 1u8`
//!   is `fn(u8) -> u8`. A generic is a type of one part ([`Name`]), what it
//!   is within, as `&mut ?` is of what it is to: the part is decided after
//!   every variable the generic is below, so what the generic meets, when
//!   it meets it, is said of the part. What it
//!   meets, a type or another generic, is joined, the two a generic of a
//!   new part that the parts of both and the type are below. A part nothing
//!   is below is the generic with no part. A function ([`Forall`]) is a type where
//!   its lambda ends: its layer, whose places are parts of it, decided
//!   after it, and a variable that is the generics in its type once that is
//!   read: those of its lambda, which it binds, and those of a lambda it is
//!   in, which are free in it. The places of a function are joined with
//!   nothing: what meets it,
//!   as a call does, a layer from what the call takes to what it gives, is
//!   kept beside it, and where the two are decided an instance of the
//!   function is made, its layer with a fresh variable at each place and
//!   for each generic it binds, and that is joined with what it met. The
//!   function is as it was.
//!
//! The order of the separated sum (`INITIAL_DESIGN.md` T2) is here and in no
//! type system: within a constructor what the constructor says, between two
//! constructors nothing but `!` below and the error above.
//!
//! | File | What it has |
//! |---|---|
//! | `quotient/` | [`Quotient`], [`Forall`], [`quotient::Instance`], [`Name`], the join, and above it the normal form among the variables |
//! | `domain.rs` | [`Domain`], and meet |
//! | `layer.rs`, `vars.rs` | [`Layer`], [`Vars`] |
//! | `edge.rs` | [`Mapping`], [`Demand`] |
//! | `decide/` | what a component is decided as, in that normal form |
//! | `across.rs` | what is taken across a phase |
//! | `rules.rs` | what a rule of the type system draws |
//! | `mod.rs` | [`Lift`] and its [`TypeModel`] |
//!
//! What a lowerer draws with and reads from is above this, in `typing.rs`.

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
use domain::meet_of;
pub use domain::{Depth, Domain};
pub use edge::{Demand, Mapping};
pub use layer::Layer;
pub(crate) use quotient::merged;
pub use quotient::{Broken, Forall, Head, Name, Quotient, Reason};
use rules::DrawRules;
pub use vars::Vars;

use crate::graph::ClassId;
use crate::model::{Draw, Settled, Step, TypeModel};
use crate::solver::{Decided, Prefix, SemiLatticeJoin, SemiLatticeMeet};
use crate::system::{Constructor, Rule, Rules, Shape, Stepped, TypeSystem, Variance};

type ConstructorOf<S> = <S as TypeSystem>::Constructor;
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
    type Domain = Domain;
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
        // What is made is below the first variable the edge is onto; the
        // rest of them are what it draws onto, which wait for it.
        match (mapping, from) {
            // The type of a function is in what several variables are.
            (Mapping::Generics { level, bound, free }, _) => {
                generics(*level, bound, free, from, *to, draw);
            }
            (Mapping::Names { level }, [(read, generics)]) => {
                names(*level, *read, generics, *to, draw);
            }
            (Mapping::Within { level, mapping }, [(read, part), (_, pairs)]) => {
                within(*level, *mapping, *read, part, pairs, *to, draw);
            }
            (Mapping::Take { level, mapping }, [(read, lower)]) => {
                let made = taken(*level, *mapping, *read, lower, *to, draw);
                draw.below(*to, made);
            }
            (Mapping::Substitute { level, mapping }, [(read, part), (_, pairs)]) => {
                substitute(*level, *mapping, *read, part, pairs, *to, draw);
            }
            (Mapping::Inside { level, .. }, [(read, function), (_, generics), (_, pairs)]) => {
                inside(*level, *read, function, generics, pairs, *to, draw);
            }
            (Mapping::Identity, [(read, lower)]) => {
                let made = crossed(*read, lower, draw);
                draw.below(*to, made);
            }
            (Mapping::Rule { rule, operands }, [(read, lower)]) => {
                let made = stepped(rule, operands, *read, lower, draw);
                draw.below(*to, made);
            }
            _ => panic!(
                "{} variables are read by a mapping that reads another number",
                from.len()
            ),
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
    // A function is as it is: its places are its own.
    if lower.as_forall().is_some() {
        return lower.clone();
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
    // Nor is a function as it is defined, which what it is used as meets an
    // instance of, and no rule reads: the rule does not hold of it.
    let Some(layer) = lower.as_shape() else {
        return Quotient::error(Reason::RuleDoesNotHold {
            by: Vars::one(read),
        });
    };
    step_one(rule, operands, read, layer, draw)
}

/// The function `layer` of the lambda `level` deep, as it is defined, below
/// `function`: a type where its lambda ends, whose places and whose generics
/// are parts of it, decided after it. The generics are read once the places
/// are decided ([`Mapping::Generics`]).
pub fn define<S, D>(level: u32, layer: Layer<S>, function: ClassId, draw: &mut D)
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let places: Vec<ClassId> = layer.places.values().flat_map(Vars::iter).collect();
    let generics = draw.variable();
    let forall = Forall {
        level,
        layer,
        generics,
    };
    draw.below(function, Quotient::of_forall(forall));
    let read = Mapping::Generics {
        level,
        bound: Vec::new(),
        free: Vec::new(),
    };
    draw.gather(read, places, [generics]);
}

/// The generics in the type of a function of the lambda `level` deep,
/// placed below `to` once the type is all read: `from` is what is read now,
/// and `bound` and `free` the generics found before. Where the parts of
/// `from` are to be read yet, they are by an edge more onto `to`, which is
/// nothing until then.
///
/// A generic is read through its part, as a layer is through its places: of
/// `level` or deeper, it is the function's where its part is the generic
/// itself, and where its part is a type, the generics in that are read. A
/// shallower one is of a lambda the function is in: it is free in it, and
/// its part is not read, being decided after the function is.
///
/// A function inside is not gone into: the generics free in it, which its
/// own generics say, are in this one's type, and those it binds are its own.
fn generics<S, D>(
    level: u32,
    bound: &[Name],
    free: &[Name],
    from: &[(ClassId, &Quotient<S>)],
    to: ClassId,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let (mut bound, mut free) = (bound.to_vec(), free.to_vec());
    let mut parts: Vec<ClassId> = Vec::new();
    for (_, quotient) in from {
        if let Some(inside) = quotient.as_forall() {
            parts.push(inside.generics);
        }
        let of_inside = quotient.as_generics().map_or(Vec::new(), |(_, free)| free);
        for name in quotient.names().chain(of_inside) {
            if name.level >= level {
                parts.push(name.part);
            } else if !free.contains(&name) {
                free.push(name);
            }
        }
        if let Some((name, either)) = quotient.as_generic() {
            let of = if name.level >= level {
                &mut bound
            } else {
                &mut free
            };
            if !of.contains(&name) {
                of.push(name);
            }
            parts.extend(either.parts());
        }
        // What is one of several is read case by case.
        for case in quotient.cases() {
            if let Some(layer) = case.as_shape() {
                parts.extend(layer.places.values().flat_map(Vars::iter));
            }
        }
    }
    if parts.is_empty() {
        draw.below(to, Quotient::of_generics(bound, free));
    } else {
        draw.gather(Mapping::Generics { level, bound, free }, parts, [to]);
    }
}

/// An instance of the function `forall`: its layer with a fresh variable at
/// each place, which the place of the function is taken onto once it is
/// decided, and a variable that is its mapping, read of the function's
/// generics once they are. The function is as it was.
///
/// The places of the function are parts of it, decided after the variable
/// that met it is: so the edges that take them are drawn before they are
/// decided, and what each comes to be is taken as it is decided.
pub(super) fn instance_of<S, D>(forall: &Forall<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let level = forall.level;
    let mapping = draw.variable();
    draw.gather(Mapping::Names { level }, [forall.generics], [mapping]);
    let take = Mapping::Take { level, mapping };
    let layer = across(&forall.layer, draw, |draw, part, copy| {
        draw.gather(take.clone(), [part], [copy]);
    });
    let of = forall.layer.places.values().flat_map(Vars::iter);
    Quotient::of_instance(quotient::Instance {
        of: of.collect(),
        mapping: Vars::one(mapping),
        layer,
    })
}

/// The mapping of an instance of a function of `level`, below `to`:
/// `generics`, which `read` is, is the generics of the function, and each it
/// binds is a fresh variable, which what the generic is within is placed on
/// once its part and the mapping are read.
fn names<S, D>(level: u32, read: ClassId, generics: &Quotient<S>, to: ClassId, draw: &mut D)
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let Some((bound, _)) = generics.as_generics() else {
        draw.below(to, propagated(read));
        return;
    };
    let pairs = anew(level, &bound, &[], to, draw);
    draw.below(to, Quotient::of_mapping(pairs));
}

/// `pairs` with a fresh variable for each generic of `bound`, by the part
/// of the generic: what the generic is within is placed on the variable
/// once its part and `mapping`, the variable these pairs are placed below,
/// are read.
fn anew<S, D>(
    level: u32,
    bound: &[Name],
    pairs: &[(ClassId, ClassId)],
    mapping: ClassId,
    draw: &mut D,
) -> Vec<(ClassId, ClassId)>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mut pairs = pairs.to_vec();
    for name in bound {
        let variable = draw.variable();
        draw.gather(
            Mapping::Within { level, mapping },
            [name.part, mapping],
            [variable],
        );
        pairs.push((name.part, variable));
    }
    pairs
}

/// What a generic is within, `part`, which `read` is, placed on `to`, the
/// variable an instance has for the generic: what it is one of, below, each
/// case taken as a place of the function is, with places of the instance's
/// own. `pairs` is what `mapping` is.
#[allow(clippy::too_many_arguments)]
fn within<S, D>(
    level: u32,
    mapping: ClassId,
    read: ClassId,
    part: &Quotient<S>,
    pairs: &Quotient<S>,
    to: ClassId,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let (Some((_, either)), Some(pairs)) = (part.as_generic(), pairs.as_mapping()) else {
        // The part or the mapping could not be said.
        draw.below(to, propagated(read));
        return;
    };
    if either.is_never() {
        return;
    }
    let take = Mapping::Take { level, mapping };
    let taken = either.map_cases(|case| {
        // What holds where the generic is this case is of the instance too:
        // the variable below taken as a place is, and the one above the
        // instance's for a generic it has anew, or taken so too.
        let then: Vec<(ClassId, ClassId)> = case.consequents();
        let then: Vec<(ClassId, ClassId)> = then
            .into_iter()
            .map(|(below, above)| {
                let mut copy = |of: ClassId| {
                    let copy = draw.variable();
                    draw.gather(take.clone(), [of], [copy]);
                    copy
                };
                let anew = pairs.iter().find(|(generic, _)| *generic == above);
                let above = anew.map_or_else(|| copy(above), |(_, variable)| *variable);
                (copy(below), above)
            })
            .collect();
        let case = case.without_consequents();
        let case = match case.as_layer() {
            Some(layer) => Quotient::of_layer(across(layer, draw, |draw, part, copy| {
                draw.gather(take.clone(), [part], [copy]);
            })),
            None => case,
        };
        if then.is_empty() {
            case
        } else {
            case.then(then)
        }
    });
    draw.below(to, taken);
}

/// `lower`, what `read` is, taken onto `to`, a place of an instance of a
/// function of `level`: what is to be placed below `to`. `mapping` is the
/// variable that is the mapping of the instance.
///
/// A layer is taken with parts of its own, each taken so. A generic of a
/// lambda shallower than `level` is not the function's: it is as it is. One
/// of `level` or deeper is taken by what its part is, once that and the
/// mapping are decided. A function is taken by what is in its type, once its
/// generics are read ([`inside`]).
fn taken<S, D>(
    level: u32,
    mapping: ClassId,
    read: ClassId,
    lower: &Quotient<S>,
    to: ClassId,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    if lower.is_error() {
        return propagated(read);
    }
    let met = lower.concrete();
    let mut made = if let Some(layer) = met.as_shape() {
        let take = Mapping::Take { level, mapping };
        Quotient::of_layer(across(layer, draw, |draw, part, copy| {
            draw.gather(take.clone(), [part], [copy]);
        }))
    } else if let Some(function) = met.as_forall() {
        let inside = Mapping::Inside { level, mapping };
        draw.gather(inside, [read, function.generics, mapping], [to]);
        Quotient::never()
    } else {
        met
    };
    for name in lower.names() {
        if name.level < level {
            made = made.join(&Quotient::of_name(name));
        } else {
            let substitute = Mapping::Substitute { level, mapping };
            draw.gather(substitute, [name.part, mapping], [to]);
        }
    }
    made
}

/// `part`, the part `read` of a generic of a function of `level`, taken
/// onto `to`: where it is the generic itself, the variable the mapping has
/// for it is bound below `to`; where it is a type, the generic is that type,
/// which is taken as any is. `pairs` is what `mapping` is.
#[allow(clippy::too_many_arguments)]
fn substitute<S, D>(
    level: u32,
    mapping: ClassId,
    read: ClassId,
    part: &Quotient<S>,
    pairs: &Quotient<S>,
    to: ClassId,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let Some(pairs) = pairs.as_mapping() else {
        draw.below(to, propagated(mapping));
        return;
    };
    let Some((name, ..)) = part.as_generic() else {
        let made = taken(level, mapping, read, part, to, draw);
        draw.below(to, made);
        return;
    };
    let variable = pairs
        .iter()
        .find(|(generic, _)| *generic == name.part)
        .map(|(_, variable)| *variable);
    match variable {
        Some(variable) => draw.bound(variable, to),
        // A generic the instance has not anew: one of a lambda the function
        // is in.
        None => draw.below(to, Quotient::of_name(name)),
    }
}

/// `function`, which `read` is, a function at a place of a function of
/// `level` that is opened, taken onto `to`. `generics` is the generics in
/// its type, and `pairs` what `mapping` is.
///
/// It is taken whole or not at all. Where a generic of the function that is
/// opened is free in it, it is opened with it: its layer is taken, and each
/// generic it binds is anew too, in a mapping of both, so that what is taken
/// is a layer and no function half opened. Where none is, it is as it is, a
/// function still.
fn inside<S, D>(
    level: u32,
    read: ClassId,
    function: &Quotient<S>,
    generics: &Quotient<S>,
    pairs: &Quotient<S>,
    to: ClassId,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let (Some(forall), Some((bound, free)), Some(pairs)) = (
        function.as_forall(),
        generics.as_generics(),
        pairs.as_mapping(),
    ) else {
        draw.below(to, propagated(read));
        return;
    };
    if free.iter().all(|name| name.level < level) {
        draw.below(to, function.clone());
        return;
    }
    let with = draw.variable();
    let pairs = anew(level, &bound, &pairs, with, draw);
    draw.below(with, Quotient::of_mapping(pairs));
    let take = Mapping::Take {
        level,
        mapping: with,
    };
    let layer = across(&forall.layer, draw, |draw, part, copy| {
        draw.gather(take.clone(), [part], [copy]);
    });
    draw.below(to, Quotient::of_layer(layer));
}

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
//!   is below is the generic with no part. A function ([`Forall`]) is a type once
//!   its type is all read: its layer, the generics of its lambda in its
//!   type, which it binds, and those of a lambda it is in, which are free in
//!   it. The places of a function are joined with nothing: what meets it,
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
        // The generics in a type are in what several variables are.
        // The type of a function is in what several variables are.
        if let Mapping::Function {
            level,
            layer,
            bound,
            free,
        } = mapping
        {
            function(*level, layer, bound, free, from, *to, draw);
            return;
        }
        // Each other mapping reads one variable, and what it makes is below
        // the first variable it is onto; the rest of them are what it draws
        // onto, which wait for it.
        let [(read, lower)] = from else {
            panic!("a mapping reads one variable, and is given {}", from.len());
        };
        let made = match mapping {
            Mapping::Function { .. } => unreachable!("read above"),
            Mapping::Substitute { level, mapping } => {
                substitute(*level, mapping, *read, lower, *to, draw);
                None
            }
            Mapping::Within { level, mapping } => {
                within(*level, mapping, *read, lower, *to, draw);
                None
            }
            Mapping::Take { level, mapping } => {
                Some(taken(*level, mapping, *read, lower, *to, draw))
            }
            Mapping::Identity => Some(crossed(*read, lower, draw)),
            Mapping::Rule { rule, operands } => Some(stepped(rule, operands, *read, lower, draw)),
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

/// The function `layer` of the lambda `level` deep, placed below `to` once
/// its type is all read: `from` is what is read now, and `bound` and `free`
/// the generics found before. Where the parts of `from` are to be read yet,
/// they are by an edge more onto `to`, which is nothing until then.
///
/// A generic is read through its part, as a layer is through its places: of
/// `level` or deeper, it is the function's where its part is the generic
/// itself, and where its part is a type, the generics in that are read. A
/// shallower one is of a lambda the function is in: it is free in it, and
/// its part is not read, being decided after the function is.
///
/// A function inside is not gone into: the generics free in it are in this
/// one's type, and those it binds are its own.
fn function<S, D>(
    level: u32,
    layer: &Layer<S>,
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
        let inside = quotient.as_forall().into_iter();
        let names = quotient
            .names()
            .chain(inside.flat_map(|inner| inner.free.iter().copied()));
        for name in names {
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
        let forall = Forall {
            bound: bound.into_iter().collect(),
            free: free.into_iter().collect(),
            level,
            layer: layer.clone(),
        };
        draw.below(to, Quotient::of_forall(forall));
    } else {
        let read_on = Mapping::Function {
            level,
            layer: layer.clone(),
            bound,
            free,
        };
        draw.gather(read_on, parts, [to]);
    }
}

/// An instance of the function `forall`: its layer with a fresh variable at
/// each place, which the place of the function is taken onto, and a fresh
/// variable for each generic it binds, which what the generic is within is
/// placed on. The function is as it was.
pub(super) fn instance_of<S, D>(forall: &Forall<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mapping = anew(forall, forall.level, &[], draw);
    let take = Mapping::Take {
        level: forall.level,
        mapping: mapping.clone(),
    };
    let layer = across(&forall.layer, draw, |draw, part, copy| {
        draw.gather(take.clone(), [part], [copy]);
    });
    let of = forall.layer.places.values().flat_map(Vars::iter);
    Quotient::of_instance(quotient::Instance {
        of: of.collect(),
        mapping: mapping.into_iter().collect(),
        layer,
    })
}

/// `mapping` with a fresh variable for each generic `forall` binds, by the
/// part of the generic: what the generic is within is placed on it once
/// that is read, taken with all of them and `level`.
fn anew<S, D>(
    forall: &Forall<S>,
    level: u32,
    mapping: &[(ClassId, ClassId)],
    draw: &mut D,
) -> Vec<(ClassId, ClassId)>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let fresh: Vec<(ClassId, ClassId)> = forall
        .bound
        .iter()
        .map(|name| (name.part, draw.variable()))
        .collect();
    let mapping: Vec<(ClassId, ClassId)> = mapping.iter().copied().chain(fresh.clone()).collect();
    for (part, variable) in fresh {
        let within = Mapping::Within {
            level,
            mapping: mapping.clone(),
        };
        draw.gather(within, [part], [variable]);
    }
    mapping
}

/// What a generic is within, `lower`, which its part `read` is, placed on
/// `to`, the variable an instance has for the generic: what it is one of,
/// below, each case taken as a place of the function is, with places of the
/// instance's own.
fn within<S, D>(
    level: u32,
    mapping: &[(ClassId, ClassId)],
    read: ClassId,
    lower: &Quotient<S>,
    to: ClassId,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    if lower.is_error() {
        draw.below(to, propagated(read));
        return;
    }
    let Some((_, either)) = lower.as_generic() else {
        panic!("a generic a function binds is one with no part");
    };
    if either.is_never() {
        return;
    }
    let take = Mapping::Take {
        level,
        mapping: mapping.to_vec(),
    };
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
                let anew = mapping.iter().find(|(generic, _)| *generic == above);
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
/// variable the instance has for each generic it has anew.
///
/// A layer is taken with parts of its own, each taken so. A generic of a
/// lambda shallower than `level` is not the function's: it is as it is. One
/// of `level` or deeper is taken by what its part is, once that is decided.
///
/// A function inside, as it is defined, is taken whole or not at all: where
/// a generic of the function that is opened is free in it, it is opened
/// with it, its layer taken and each generic it binds anew too, so that what
/// is taken is a layer and no function half opened; where none is, it is as
/// it is, a function still.
fn taken<S, D>(
    level: u32,
    mapping: &[(ClassId, ClassId)],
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
        let take = Mapping::Take {
            level,
            mapping: mapping.to_vec(),
        };
        Quotient::of_layer(across(layer, draw, |draw, part, copy| {
            draw.gather(take.clone(), [part], [copy]);
        }))
    } else if let Some(inside) = met
        .as_forall()
        .filter(|inside| inside.free.iter().any(|name| name.level >= level))
    {
        let take = Mapping::Take {
            level,
            mapping: anew(inside, level, mapping, draw),
        };
        Quotient::of_layer(across(&inside.layer, draw, |draw, part, copy| {
            draw.gather(take.clone(), [part], [copy]);
        }))
    } else {
        met
    };
    for name in lower.names() {
        if name.level < level {
            made = made.join(&Quotient::of_name(name));
        } else {
            let substitute = Mapping::Substitute {
                level,
                mapping: mapping.to_vec(),
            };
            draw.gather(substitute, [name.part], [to]);
        }
    }
    made
}

/// `lower`, the part `read` of a generic of a function of `level`, taken
/// onto `to`: where it is the generic itself, the variable `mapping` has for
/// it is bound below `to`; where it is a type, the generic is that type,
/// which is taken as any is.
fn substitute<S, D>(
    level: u32,
    mapping: &[(ClassId, ClassId)],
    read: ClassId,
    lower: &Quotient<S>,
    to: ClassId,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let Some((name, ..)) = lower.as_generic() else {
        let made = taken(level, mapping, read, lower, to, draw);
        draw.below(to, made);
        return;
    };
    let variable = mapping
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

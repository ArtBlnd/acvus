//! The type model: the homomorphism from a [`TypeSystem`] to a
//! [`TypeModel`], [`Lift`].
//!
//! A type system says the order within each constructor. `Lift` makes of it
//! what the solver asks:
//!
//! - **Quotient** ([`Quotient`]): a type in its normal form: the generics
//!   joined and a head (`!`, one layer of a constructor with the generics
//!   it binds, an instance of a function, or one of several of these); or
//!   the error. Joined, the generics are united and the heads joined; two
//!   constructors have the error above them.
//! - **Domain** ([`Domain`]): the heads a variable may be. No bound, a range
//!   of the type system, or none.
//! - **Deciding**: a component is decided at its last layer, each variable
//!   by what is below it and what is above it, one layer; a variable that
//!   nothing below says anything of is of the generics above it, or its
//!   default. The parts of a layer are not decided here.
//! - **Generics**: a variable drawn in a lambda that nothing says anything
//!   of is a generic of the lambda: `|x| x` is `fn(T) -> T`, and `|x| x + 1u8`
//!   is `fn(u8) -> u8`. A generic is a type of one part ([`Name`]), what it
//!   is within, as `&mut ?` is of what it is to: the part is decided after
//!   every variable the generic is below, so what the generic meets, when
//!   it meets it, is said of the part. A range it meets is above the part;
//!   a type or another generic it meets is joined, the two a generic of a
//!   new part that the parts of both and the type are below. A part nothing
//!   is below is the generic with no part. A function ([`Forall`]) binds the
//!   generics of its lambda in its type: they are read once, as its type is
//!   decided, and are a part of the function. Two functions are joined into
//!   one that binds what both do. The places of a function of generics are joined
//!   with nothing: what meets it, as a call does, a function from what the
//!   call takes to what it gives, is kept beside it, and where the two are
//!   decided an instance of the function is made, its layer with a fresh
//!   variable at each place and for each generic it binds, and that is
//!   joined with what it met. The function is as it was.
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
        match mapping {
            Mapping::Generics { level, found } => {
                generics(*level, found, from, *to, draw);
                return;
            }
            // What a function binds is in what several variables are.
            Mapping::Names => {
                names(from, *to, draw);
                return;
            }
            // The part of a generic is read with the instance.
            Mapping::Substitute { level, instance } => {
                substitute(*level, *instance, from, *to, draw);
                return;
            }
            _ => {}
        }
        // Each other mapping reads one variable, and what it makes is below
        // the first variable it is onto; the rest of them are what it draws
        // onto, which wait for it.
        let [(read, lower)] = from else {
            panic!("a mapping reads one variable, and is given {}", from.len());
        };
        let made = match mapping {
            Mapping::Generics { .. } | Mapping::Names | Mapping::Substitute { .. } => {
                unreachable!("read above")
            }
            Mapping::Within => {
                within(*read, lower, *to, draw);
                None
            }
            Mapping::Take { level, instance } => {
                Some(taken(*level, *instance, *read, lower, *to, draw))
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
    // What binds generics is as it is: they are of its own parts.
    if lower
        .as_forall()
        .is_some_and(|forall| !forall.binds.is_empty())
    {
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
    // Nor is what binds generics, which is joined with what it is used as
    // and not read by a rule: the rule does not hold of it.
    let Some(layer) = lower.as_layer() else {
        return Quotient::error(Reason::RuleDoesNotHold {
            by: Vars::one(read),
        });
    };
    step_one(rule, operands, read, layer, draw)
}

/// The generics of `level` in what each of `from` is, with `so_far`, those
/// read before: placed below `to` as what a function binds where nothing is
/// left to read, and read on, in what the parts of `from` are, by an edge
/// more onto `to`, where there is. So `to` is the generics of `level` in a
/// type, once the type is all decided, and is nothing before.
///
/// A generic is read through its part, as a layer is through its places: it
/// is bound where its part is the generic itself, and where its part is a
/// type, the generics in that are.
///
/// A function inside is gone into: its type may be of these generics.
fn generics<S, D>(
    level: u32,
    so_far: &[Name],
    from: &[(ClassId, &Quotient<S>)],
    to: ClassId,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mut found: Vec<Name> = so_far.to_vec();
    let mut parts: Vec<ClassId> = Vec::new();
    for (_, quotient) in from {
        // A generic of the level is one type with what it is within: its
        // part is read, and it is bound where that is the generic itself.
        parts.extend(
            quotient
                .names()
                .filter(|name| name.level == level)
                .map(|name| name.part),
        );
        if let Some((name, ..)) = quotient.as_generic()
            && name.level == level
            && !found.contains(&name)
        {
            found.push(name);
        }
        // What is one of several is read case by case, and a generic with
        // no part in what it is one of.
        for case in quotient.cases() {
            if let Some(layer) = case.head_layer() {
                parts.extend(layer.places.values().flat_map(Vars::iter));
            }
        }
        if let Some((.., either)) = quotient.as_generic() {
            parts.extend(either.parts());
        }
    }
    if parts.is_empty() {
        draw.below(to, Quotient::of_binds(found));
    } else {
        draw.gather(Mapping::Generics { level, found }, parts, [to]);
    }
}

/// An instance of `forall`, a function of generics: its layer with a fresh
/// variable at each place, which the place of the function is taken onto
/// once it is decided. A variable is made that is the instance, which what
/// the function binds is read onto. The function is as it was.
pub(super) fn instance_of<S, D>(forall: &Forall<S>, draw: &mut D) -> Layer<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let instance = draw.variable();
    let take = Mapping::Take {
        level: forall.level,
        instance,
    };
    let taken = across(&forall.layer, draw, |draw, part, copy| {
        draw.gather(take.clone(), [part], [copy]);
    });
    draw.gather(Mapping::Names, forall.binds.iter(), [instance]);
    taken
}

/// The instance of a function, below `to`: `from` is what the function
/// binds, and each generic of it is a fresh variable, which what the generic
/// is within is placed on once its part is read.
fn names<S, D>(from: &[(ClassId, &Quotient<S>)], to: ClassId, draw: &mut D)
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    if let Some((read, _)) = from.iter().find(|(_, bound)| bound.is_error()) {
        draw.below(to, propagated(*read));
        return;
    }
    let mut mapping: Vec<(ClassId, ClassId)> = Vec::new();
    for name in from.iter().flat_map(|(_, bound)| bound.binds()) {
        if mapping.iter().all(|(of, _)| *of != name.part) {
            let variable = draw.variable();
            draw.gather(Mapping::Within, [name.part], [variable]);
            mapping.push((name.part, variable));
        }
    }
    let instance = quotient::Instance {
        of: from.iter().map(|(binds, _)| *binds).collect(),
        mapping: mapping.into_iter().collect(),
    };
    draw.below(to, Quotient::of_instance(instance));
}

/// What a generic is within, `lower`, which its part `read` is, placed on
/// `to`, the variable an instance has for the generic: its domain above, and
/// what it is one of below.
fn within<S, D>(read: ClassId, lower: &Quotient<S>, to: ClassId, draw: &mut D)
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    if lower.is_error() {
        draw.below(to, propagated(read));
        return;
    }
    let Some((_, domain, either)) = lower.as_generic() else {
        panic!("what a function binds is a generic with no part");
    };
    draw.above(to, domain.inner().clone());
    if !either.is_never() {
        draw.below(to, either);
    }
}

/// `lower`, what `read` is, taken onto `to`, a place of an instance of a
/// function of `level`: what is to be placed below `to`.
///
/// A layer is taken with parts of its own, each taken so. A generic of a
/// lambda shallower than `level` is not the function's: it is as it is. One
/// of `level` or deeper is the function's, and is taken by what its part is,
/// once that and the instance are decided. What binds generics of its own is
/// as it is.
fn taken<S, D>(
    level: u32,
    instance: ClassId,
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
    let mut made = match lower.concrete().as_layer() {
        Some(layer) => {
            let take = Mapping::Take { level, instance };
            Quotient::of_layer(across(layer, draw, |draw, part, copy| {
                draw.gather(take.clone(), [part], [copy]);
            }))
        }
        None => lower.concrete(),
    };
    for name in lower.names() {
        if name.level < level {
            made = made.join(&Quotient::of_name(name));
        } else {
            let substitute = Mapping::Substitute { level, instance };
            draw.gather(substitute, [name.part, instance], [to]);
        }
    }
    made
}

/// The part of a generic of a function of `level` and the instance, `from`,
/// taken onto `to`: where the part is the generic itself, the variable the
/// instance has for it is bound below `to`; where it is a type, the generic
/// is that type, which is taken as any is.
fn substitute<S, D>(
    level: u32,
    instance: ClassId,
    from: &[(ClassId, &Quotient<S>)],
    to: ClassId,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let [(part, lower), (_, of)] = from else {
        panic!("the part of a generic is read with the instance");
    };
    let Some((name, ..)) = lower.as_generic() else {
        let made = taken(level, instance, *part, lower, to, draw);
        draw.below(to, made);
        return;
    };
    let variable = of.as_instance().and_then(|of| {
        let mut pairs = of.mapping.iter();
        pairs
            .find(|(generic, _)| *generic == name.part)
            .map(|(_, variable)| *variable)
    });
    match variable {
        Some(variable) => draw.bound(variable, to),
        // A generic the function does not bind: one its part is one type
        // with, of a lambda it is in.
        None => draw.below(to, Quotient::of_name(name)),
    }
}

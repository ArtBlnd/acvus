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
//!   is below is the generic with no part, where the generic is in the type
//!   of a function of its lambda; one that is not is said by no use, and is
//!   what it is outside every lambda. A function ([`Forall`]) is a type where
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
mod change;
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
use domain::meet_of;
pub use edge::{Demand, Mapping};
pub use layer::{Holes, Layer};
use quotient::Normal;
pub(crate) use quotient::merged;
pub use quotient::{Forall, Name, Quotient, Reason};
use rules::DrawRules;
pub use vars::Vars;

use crate::graph::ClassId;
use crate::model::{Draw, Settled, Step, TypeModel};
use crate::solver::{Decided, Prefix, SemiLatticeJoin, SemiLatticeMeet};
use crate::system::{Constructor, Rule, Rules, Shape, Stepped, TypeSystem};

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
    type Demand = Demand<S>;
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
            (Mapping::Generalize { level, bound, free }, _) => {
                generalize(*level, bound, free, from, *to, draw);
            }
            (
                Mapping::Instantiate {
                    level,
                    mapping,
                    drawn,
                },
                _,
            ) => {
                let instantiate = Instantiate {
                    level: *level,
                    mapping: *mapping,
                    drawn: *drawn,
                };
                instantiate.read(from, *to, draw);
            }
            (Mapping::Identity, [(read, lower)]) => {
                let made = crossed(*read, lower, draw);
                draw.below(*to, made);
            }
            // A copy of a place of what crosses, of the phase it is taken
            // to: below it what the place is with places of its own, and
            // above it the place, decided, so that the two are one type.
            (Mapping::Copy, [(read, lower)]) => {
                let made = crossed(*read, lower, draw);
                draw.below(*to, made);
                draw.bound(*to, *read);
            }
            (Mapping::Unify, [(read, _)]) => draw.unify(*read, *to),
            (Mapping::Below, [(read, _)]) => draw.bound(*read, *to),
            (Mapping::Change { parameter, result }, [(of, _), (candidate, function)]) => {
                change::drawn((parameter, result), *of, (*candidate, function), *to, draw);
            }
            (Mapping::NoCandidate, _) => {
                let by: Vars = from.iter().map(|(id, _)| *id).collect();
                draw.below(*to, Quotient::error(Reason::NoCandidate { by }));
            }
            (Mapping::Rule { rule, operands }, [(read, lower)]) => {
                stepped(rule, operands, *read, lower, *to, draw);
            }
            _ => panic!(
                "{} variables are read by a mapping that reads another number",
                from.len()
            ),
        }
    }

    fn settle(
        demand: &Demand<S>,
        from: &[ClassId],
        decided: &Decided<'_, Self>,
        (): &(),
    ) -> Settled<Self> {
        let (&of, candidates) = from
            .split_first()
            .expect("a settle is from the variable it settles");
        match demand {
            Demand::BelowStack => {
                assert!(
                    candidates.is_empty(),
                    "a settle of what is below a stack is of one variable"
                );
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
                        None => {
                            return Settled::Ready {
                                mapping: Mapping::Unify,
                                from: vec![at],
                            };
                        }
                    }
                }
            }
            Demand::Change { parameter, result } => {
                let (&written, candidates) = candidates
                    .split_first()
                    .expect("a change is from what the value passes into");
                change::settled(candidates, parameter, result, (of, written), decided)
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
                let vars: Vec<ClassId> = vars.iter().collect();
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
/// head with parts of its own, whatever generics are joined with it, each a
/// copy of the part it stands for ([`Mapping::Copy`]). A function is as it
/// is.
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
        draw.gather(Mapping::Copy, [part], [copy]);
    });
    lower.with_head_layer(crossed)
}

/// What `rule`, given `operands`, makes of `lower`, what `read` is, placed
/// below `to`.
///
/// A rule reads a layer. A generic is read through what it is within, as it
/// is wherever a type is read variable by variable: the rule is put on its
/// part, which is decided after every variable the generic is below. Where
/// that is a type, the generic is that type, and the rule reads it; where it
/// is the generic itself, the rule does not hold of it. Nor does it of a
/// function as it is defined, which what it is used as meets an instance of.
fn stepped<S, D>(
    rule: &RuleOf<S>,
    operands: &BTreeMap<OperandOf<S>, ClassId>,
    read: ClassId,
    lower: &Quotient<S>,
    to: ClassId,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let made = match lower.normal_form() {
        Normal::Error => propagated(read),
        // What is never there is read as nothing: the step never happens.
        Normal::Never => return,
        Normal::Name(name) => {
            let on_part = Mapping::Rule {
                rule: rule.clone(),
                operands: operands.clone(),
            };
            draw.gather(on_part, [name.part], [to]);
            return;
        }
        Normal::Layer(layer) | Normal::Instance(quotient::Instance { layer, .. }) => {
            step_one(rule, operands, read, layer, draw)
        }
        Normal::Function(_)
        | Normal::Itself { .. }
        | Normal::Generics { .. }
        | Normal::Mapping(_) => Quotient::error(Reason::RuleDoesNotHold {
            by: Vars::one(read),
        }),
    };
    draw.below(to, made);
}

/// The function `layer` of the lambda `level` deep, as it is defined, below
/// `function`: a type where its lambda ends, whose places and whose generics
/// are parts of it, decided after it. The type is generalized once the
/// places are decided ([`Mapping::Generalize`]).
pub fn define<S, D>(level: u32, layer: Layer<S>, function: ClassId, draw: &mut D)
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let places: Vec<ClassId> = layer.parts().collect();
    // What is at a place is in the type of the function, and so is each
    // part of what is: a generic of the lambda that is not is no generic.
    for place in &places {
        draw.above(*place, Domain::in_type(level));
    }
    let generics = draw.variable();
    let forall = Forall {
        level,
        layer,
        generics,
    };
    draw.below(function, Quotient::of_forall(forall));
    let generalize = Mapping::Generalize {
        level,
        bound: Vec::new(),
        free: Vec::new(),
    };
    draw.gather(generalize, places, [generics]);
}

/// The generics in the type of a function of the lambda `level` deep,
/// placed below `to` once the type is all read: `from` is what is read now,
/// and `bound` and `free` the generics found before. Where the parts of
/// `from` are to be read yet, they are by an edge more onto `to`, which is
/// nothing until then.
///
/// A generic is read through its part, as a layer is through its places: of
/// `level` or deeper, it is the function's where its part is the generic
/// itself, with what that says the generic is one of; and where its part is
/// a type, the generics in that are read. A shallower one is of a lambda the
/// function is in: it is free in it, and its part is not read, being decided
/// after the function is.
///
/// A function inside is not gone into: the generics free in it, which its
/// own generics say, are in this one's type, and those it binds are its own.
fn generalize<S, D>(
    level: u32,
    bound: &[(Name, Quotient<S>)],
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
    // A generic of this lambda or a deeper one is read through its part; a
    // shallower one is free.
    let mut named = |name: Name, parts: &mut Vec<ClassId>| {
        if name.level >= level {
            parts.push(name.part);
        } else if !free.contains(&name) {
            free.push(name);
        }
    };
    for (_, quotient) in from {
        match quotient.normal_form() {
            // Nothing of the type is in these.
            Normal::Error | Normal::Never | Normal::Mapping(_) => {}
            Normal::Name(name) => named(name, &mut parts),
            Normal::Layer(layer) | Normal::Instance(quotient::Instance { layer, .. }) => {
                parts.extend(layer.parts());
            }
            Normal::Function(inside) => parts.push(inside.generics),
            Normal::Generics { free: inside, .. } => {
                for name in inside {
                    named(name, &mut parts);
                }
            }
            // The generic itself: bound, with what it is one of, each case
            // of which is read; a shallower one is free.
            Normal::Itself { name, either } => {
                parts.extend(either.parts());
                if name.level < level {
                    named(name, &mut parts);
                } else if bound.iter().all(|(of, _)| *of != name) {
                    bound.push((name, either));
                }
            }
        }
    }
    if parts.is_empty() {
        draw.below(to, Quotient::of_generics(bound, free));
    } else {
        draw.gather(Mapping::Generalize { level, bound, free }, parts, [to]);
    }
}

/// An instance of the function `forall`: its layer with a fresh variable at
/// each place, which the place of the function is instantiated onto once it
/// is decided, and a variable that is its mapping, instantiated of the
/// function's generics once they are. The function is as it was.
///
/// The places of the function are parts of it, decided after the variable
/// that met it is: so the edges that instantiate them are drawn before they
/// are decided, and what each comes to be is in the instance as it is
/// decided.
///
/// `drawn` is how deep the lambda the use is drawn in is, where that is
/// said: the variables of the instance are of that lambda.
pub(super) fn instance_of<S, D>(forall: &Forall<S>, drawn: Option<u32>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mapping = draw.variable();
    let instantiate = Instantiate {
        level: forall.level,
        mapping,
        drawn,
    };
    draw.gather(instantiate.edge(), [forall.generics], [mapping]);
    Quotient::of_instance(quotient::Instance {
        mapping: Vars::one(mapping),
        layer: instantiate.layer(&forall.layer, draw),
    })
}

/// A use of a function of the lambda `level` deep, drawn in the lambda
/// `drawn` deep, whose instance has `mapping` as the variable that is its
/// mapping ([`Mapping::Instantiate`]).
#[derive(Clone, Copy)]
struct Instantiate {
    level: u32,
    mapping: ClassId,
    drawn: Option<u32>,
}

impl Instantiate {
    fn edge<S>(self) -> Mapping<S>
    where
        S: TypeSystem,
    {
        Mapping::Instantiate {
            level: self.level,
            mapping: self.mapping,
            drawn: self.drawn,
        }
    }

    /// A variable the instance makes: of the lambda the use is drawn in, as
    /// one a lowerer draws there is. So one that nothing says anything of is
    /// a generic of that lambda.
    fn fresh<S, D>(self, draw: &mut D) -> ClassId
    where
        S: TypeSystem,
        D: Draw<Lift<S>>,
    {
        let variable = draw.variable();
        self.own(variable, draw);
        variable
    }

    /// `variable`, which the instance made, is of the lambda the use is
    /// drawn in.
    fn own<S, D>(self, variable: ClassId, draw: &mut D)
    where
        S: TypeSystem,
        D: Draw<Lift<S>>,
    {
        if let Some(drawn) = self.drawn {
            draw.above(variable, Domain::in_lambda(drawn));
        }
    }

    /// What `from` is, in the instance, below `to`.
    ///
    /// A variable of the type is read alone first. What of it needs the
    /// mapping is read again with the mapping, and a function with its own
    /// generics too.
    fn read<S, D>(self, from: &[(ClassId, &Quotient<S>)], to: ClassId, draw: &mut D)
    where
        S: TypeSystem,
        D: Draw<Lift<S>>,
    {
        if let Some((read, _)) = from.iter().find(|(_, value)| value.is_error()) {
            draw.below(to, propagated(*read));
            return;
        }
        let pairs = |mapping: &Quotient<S>| match mapping.normal_form() {
            Normal::Mapping(pairs) => pairs,
            _ => panic!("what an instance reads a variable with is its mapping"),
        };
        match from {
            [(read, value)] => self.alone(*read, value, to, draw),
            [(_, value), (_, mapping)] => self.mapped(value, &pairs(mapping), to, draw),
            [(_, function), (_, generics), (_, mapping)] => {
                self.function(function, generics, &pairs(mapping), to, draw);
            }
            _ => panic!("an instance reads {} variables at once", from.len()),
        }
    }

    /// `value`, which `read` is, read with nothing else: a layer is a layer
    /// with places of the instance's own; a generic of a lambda the function
    /// is in is itself; and the generics of the function are the mapping.
    /// What is of a generic of the function's lambda, and what is a
    /// function, is read again with what says what it is in the instance.
    fn alone<S, D>(self, read: ClassId, value: &Quotient<S>, to: ClassId, draw: &mut D)
    where
        S: TypeSystem,
        D: Draw<Lift<S>>,
    {
        let is_own = |name: &Name| name.level >= self.level;
        match value.normal_form() {
            Normal::Error => draw.below(to, propagated(read)),
            Normal::Never => {}
            // What the function has at a place is one type with what the
            // instance has there: the instance has it with places of its
            // own, and is below what the function has, which is decided.
            Normal::Layer(layer) | Normal::Instance(quotient::Instance { layer, .. }) => {
                let layer = self.layer(layer, draw);
                draw.below(to, Quotient::of_layer(layer));
                draw.bound(to, read);
            }
            Normal::Function(function) => {
                draw.gather(self.edge(), [read, function.generics, self.mapping], [to]);
            }
            Normal::Name(name) | Normal::Itself { name, .. } if is_own(&name) => {
                draw.gather(self.edge(), [read, self.mapping], [to]);
            }
            // A generic of a lambda the function is in is itself in the
            // instance: the place is it, below and above.
            Normal::Name(name) | Normal::Itself { name, .. } => {
                draw.below(to, Quotient::of_name(name));
                draw.bound(to, read);
            }
            Normal::Generics { bound, .. } => {
                let pairs = self.anew(&bound, &[], draw);
                draw.below(to, Quotient::of_mapping(pairs));
            }
            Normal::Mapping(_) => panic!("a mapping is no variable of the type of a function"),
        }
    }

    /// `value`, a generic of the function's lambda, read with `pairs`, the
    /// mapping: it is the variable the mapping has for it, one type with
    /// `to`, as a place of a function is with that of an instance of it.
    /// A generic the mapping has not is one type with what it is within,
    /// which is instantiated as any variable of the type is; and the generic
    /// itself that it has not is of a lambda the function is in.
    fn mapped<S, D>(
        self,
        value: &Quotient<S>,
        pairs: &[(ClassId, ClassId)],
        to: ClassId,
        draw: &mut D,
    ) where
        S: TypeSystem,
        D: Draw<Lift<S>>,
    {
        let has = |name: &Name| {
            let mut pairs = pairs.iter();
            pairs
                .find(|(generic, _)| *generic == name.part)
                .map(|(_, is)| *is)
        };
        match value.normal_form() {
            Normal::Name(name) => match has(&name) {
                Some(is) => draw.unify(is, to),
                None => draw.gather(self.edge(), [name.part], [to]),
            },
            Normal::Itself { name, .. } => match has(&name) {
                Some(is) => draw.unify(is, to),
                None => draw.below(to, Quotient::of_name(name)),
            },
            _ => panic!("what is read with the mapping is a generic"),
        }
    }

    /// `function`, a function at a place of the type, read with `generics`,
    /// the generics in its own type, and `pairs`, the mapping.
    ///
    /// It is in the instance whole or not at all. Where a generic the
    /// instance has anew is free in it, it is opened with the function that
    /// is used: its layer is instantiated, and each generic it binds is anew
    /// too, in a mapping of both, so that what is in the instance is a layer
    /// and no function half opened. Where none is, it is itself, a function
    /// still.
    fn function<S, D>(
        self,
        function: &Quotient<S>,
        generics: &Quotient<S>,
        pairs: &[(ClassId, ClassId)],
        to: ClassId,
        draw: &mut D,
    ) where
        S: TypeSystem,
        D: Draw<Lift<S>>,
    {
        let (Normal::Function(forall), Normal::Generics { bound, free }) =
            (function.normal_form(), generics.normal_form())
        else {
            panic!("a function of the type is read with its generics");
        };
        if free.iter().all(|name| name.level < self.level) {
            draw.below(to, function.clone());
            return;
        }
        let with = Self {
            mapping: draw.variable(),
            ..self
        };
        let pairs = with.anew(&bound, pairs, draw);
        draw.below(with.mapping, Quotient::of_mapping(pairs));
        let layer = with.layer(&forall.layer, draw);
        draw.below(to, Quotient::of_layer(layer));
    }

    /// `pairs` with what the instance has anew of `bound`, the generics a
    /// function binds, each with what it is one of: a fresh variable for
    /// each generic, by its part, and a variable of the instance's own for
    /// each variable a case says something of that is no generic of these,
    /// instantiated of it. What each generic is one of is placed below its
    /// variable, each case with places of the instance's own.
    ///
    /// So what a case says holds between variables the mapping has, and
    /// where it does not hold, the instance says so: a variable of its
    /// mapping is the error.
    fn anew<S, D>(
        self,
        bound: &[(Name, Quotient<S>)],
        pairs: &[(ClassId, ClassId)],
        draw: &mut D,
    ) -> Vec<(ClassId, ClassId)>
    where
        S: TypeSystem,
        D: Draw<Lift<S>>,
    {
        let fresh: Vec<(ClassId, ClassId)> = bound
            .iter()
            .map(|(name, _)| (name.part, self.fresh(draw)))
            .collect();
        let mut pairs: Vec<(ClassId, ClassId)> =
            pairs.iter().copied().chain(fresh.clone()).collect();
        let said = bound.iter().flat_map(|(_, either)| either.cases());
        for (_, above) in said.flat_map(|case| case.consequents()) {
            if pairs.iter().all(|(of, _)| *of != above) {
                pairs.push((above, self.variable(above, draw)));
            }
        }
        for ((_, either), (_, is)) in bound.iter().zip(fresh) {
            if !either.is_never() {
                let cases = self.cases(either, &pairs, draw);
                draw.below(is, cases);
            }
        }
        pairs
    }

    /// `either`, what a generic is one of, in the instance: each case with
    /// places of the instance's own, and what holds where it is the case
    /// between variables of the instance: the one that flows instantiated,
    /// and the one it flows to the variable `pairs` has for it.
    fn cases<S, D>(
        self,
        either: &Quotient<S>,
        pairs: &[(ClassId, ClassId)],
        draw: &mut D,
    ) -> Quotient<S>
    where
        S: TypeSystem,
        D: Draw<Lift<S>>,
    {
        either.map_cases(|case| {
            let then: Vec<(ClassId, ClassId)> = case
                .consequents()
                .into_iter()
                .map(|(below, above)| {
                    let Some((_, above)) = pairs.iter().find(|(of, _)| *of == above) else {
                        panic!("the mapping has each variable a case says something of");
                    };
                    (self.variable(below, draw), *above)
                })
                .collect();
            let case = case.without_consequents();
            let case = match case.as_layer() {
                Some(layer) => Quotient::of_layer(self.layer(layer, draw)),
                None => case,
            };
            if then.is_empty() {
                case
            } else {
                case.then(then)
            }
        })
    }

    /// `layer` with places of the instance's own, each instantiated of the
    /// place it stands for.
    fn layer<S, D>(self, layer: &Layer<S>, draw: &mut D) -> Layer<S>
    where
        S: TypeSystem,
        D: Draw<Lift<S>>,
    {
        across(layer, draw, |draw, part, copy| {
            self.own(copy, draw);
            draw.gather(self.edge(), [part], [copy]);
        })
    }

    /// A variable of the instance's own for `of`, instantiated of it.
    fn variable<S, D>(self, of: ClassId, draw: &mut D) -> ClassId
    where
        S: TypeSystem,
        D: Draw<Lift<S>>,
    {
        let copy = self.fresh(draw);
        draw.gather(self.edge(), [of], [copy]);
        copy
    }
}

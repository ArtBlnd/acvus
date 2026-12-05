//! A type that is decided, with one variable at each place of it.
//!
//! A join draws nothing: it is a function of the two types alone. So what a
//! join needs a variable for, it leaves as it is, and it is made here, where
//! the tie is decided and a variable can be drawn.
//!
//! | what a join leaves | what is drawn for it |
//! |---|---|
//! | several generics, or a generic and a type | one generic, named by a variable that what each was within is below, and the type too ([`named`]) |
//! | a function beside a layer | an instance of the function, joined with the layer ([`opened`]) |
//! | several variables at one place | one variable above them, a hole ([`placed`]) |
//!
//! The parts of a type are not decided with it. The hole and what it is
//! bound to are a component, decided after this one as any is: `&1` and
//! `&u8` joined is `&?` with `? ≥ 1` and `? ≥ u8`. A generic is so too:
//! `T` and `u8` joined is a generic within `?`, with `? ≥ u8` and what `T`
//! is within below `?`.
//!
//! What is above a tie is of its parts too ([`of_parts`]): the level of the
//! lambda it is declared in, above each part; and, a generic having no head
//! to check, all that is above it, above what it is within.

use super::*;

/// `value`, what a tie is, with one variable at each place of its layer;
/// `above` is what is above the tie.
pub(super) fn normal<S, D>(
    value: Quotient<S>,
    above: Option<&Domain<S>>,
    prefix: &Prefix<'_, Lift<S>>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let value = named(value, prefix, draw);
    let value = opened(value, draw);
    let value = placed(value, prefix, draw);
    of_parts(&value, above, prefix, draw);
    value
}

/// `value` with one generic at most, and no type beside it.
///
/// Generics are joined as layers are, what each is within being at one
/// place: where several met, or a generic and a type, there is one generic,
/// of the deepest lambda of them, named by a variable made here. What each
/// was within is below it, and the type is. So a generic nothing else is
/// said of is within what it met, as a variable nothing is below is what it
/// is bound below.
///
/// # Panics
/// A generic that met has a part that is decided.
fn named<S, D>(value: Quotient<S>, prefix: &Prefix<'_, Lift<S>>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let names: Vec<Name> = value.names().collect();
    let met = value.concrete();
    let Some(level) = names.iter().map(|name| name.level).max() else {
        return value;
    };
    if names.len() == 1 && met.is_never() {
        return value;
    }
    let part = draw.variable();
    for name in &names {
        assert!(
            prefix.quotient(name.part).is_none(),
            "a generic is met after its part is decided"
        );
        draw.bound(name.part, part);
    }
    if !met.is_never() {
        draw.below(part, met);
    }
    Quotient::of_name(Name { part, level })
}

/// `value` with each function that is beside a layer opened.
///
/// A function ([`Forall`]) is as it is alone. Where it meets a function, as
/// it does at a call, which is below a function from what the call takes to
/// what it gives, it is an instance of itself: a layer of fresh variables,
/// which each place of it is taken onto once the generics it binds are
/// known, each of them a fresh variable. The instance is joined with the
/// layer it met: what is at a place of the one is with what is at that place
/// of the other.
fn opened<S, D>(value: Quotient<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let Some((Some(layer), each)) = value.as_functions() else {
        return value;
    };
    let mut met = Quotient::of_layer(layer.clone());
    for forall in each.iter() {
        let taken = Layer {
            constructor: forall.layer.constructor.clone(),
            index: forall.layer.index.clone(),
            places: forall
                .layer
                .places
                .keys()
                .map(|place| (place.clone(), Vars::one(draw.variable())))
                .collect(),
        };
        // The generics the function binds are those of its level in its
        // type: in what the variables of its layer are, and their parts.
        let generics = draw.variable();
        let parts: Vec<ClassId> = forall.layer.places.values().flat_map(Vars::iter).collect();
        draw.gather(
            Mapping::Generics {
                level: forall.level,
            },
            parts,
            [generics],
        );
        let onto: Vec<ClassId> = taken.places.values().flat_map(Vars::iter).collect();
        let instance = Mapping::Instance {
            layer: forall.layer.clone(),
            taken: taken.clone(),
        };
        draw.gather(instance, [generics], onto);
        met = met.join(&Quotient::of_layer(taken));
    }
    met
}

/// `value` with one variable at each place of its layer: where a place has
/// several, a hole above them, which at an invariant place is below those
/// of them not decided too, and is one class with them.
fn placed<S, D>(value: Quotient<S>, prefix: &Prefix<'_, Lift<S>>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let Some(layer) = value.head_layer() else {
        return value;
    };
    if layer.places.values().all(|vars| vars.len() <= 1) {
        return value;
    }
    let places = layer.places.iter().map(|(place, vars)| {
        if vars.len() <= 1 {
            return (place.clone(), vars.clone());
        }
        let uppers: Vec<ClassId> = match layer.constructor.variance(&layer.index, place) {
            Variance::Invariant => vars
                .iter()
                .filter(|part| prefix.quotient(*part).is_none())
                .collect(),
            Variance::Covariant => Vec::new(),
        };
        (
            place.clone(),
            Vars::one(draw.bound_between(vars.iter(), uppers)),
        )
    });
    let closed = Layer {
        constructor: layer.constructor.clone(),
        index: layer.index.clone(),
        places: places.collect(),
    };
    value.with_head_layer(closed)
}

/// Draws what is above a tie that is of its parts too above the parts of
/// `value`, what the tie is. What is of a level has parts of that level,
/// and a generic of a deeper lambda may be at no place of it either. A
/// generic has no head to check, so what is above it is above its part,
/// which is decided after every variable the generic is below.
///
/// # Panics
/// A generic of `value` has a part that is decided: the generic was given
/// here after what it is within was said.
fn of_parts<S, D>(
    value: &Quotient<S>,
    above: Option<&Domain<S>>,
    prefix: &Prefix<'_, Lift<S>>,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let inner = above.map_or(Domain::Any, |above| above.inner().clone());
    for name in value.names() {
        assert!(
            prefix.quotient(name.part).is_none(),
            "a generic is met after its part is decided"
        );
        draw.above(name.part, Domain::part_of(name, inner.clone()));
    }
    let Some(level) = above.and_then(Domain::level) else {
        return;
    };
    let Some(layer) = value.head_layer() else {
        return;
    };
    for part in layer.places.values().flat_map(Vars::iter) {
        if prefix.quotient(part).is_none() {
            draw.above(part, Domain::at_level(level));
        }
    }
}

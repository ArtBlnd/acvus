//! The normal form of a type among the variables: what a join leaves, made
//! one.
//!
//! A join draws nothing and reads nothing: it is a function of the two
//! types alone. So what needs a variable to be one, it leaves as it is:
//! several variables at one place, several generics, a generic beside a
//! type, a function of generics beside what it met; and a generic and what
//! it is within, two values that are one type.
//! A normal form has none of these:
//!
//! 1. a generic is in it only where what it is within is the generic
//!    itself: any other is one type with what it is within, and is that
//!    ([`merged`]);
//! 2. it is one generic at most, and no type is beside a generic
//!    ([`named`]);
//! 3. nothing more holds of it than it says: what a case of a `where` says
//!    where it is the one left is drawn ([`held`]), whatever the case is, a
//!    function beside what it met too;
//! 4. no function of generics is beside what it met: each is an instance of
//!    itself, and those are joined ([`opened`]);
//! 5. each place of its layer has one variable ([`placed`]).
//!
//! A generic and what it is within are both types of the semilattice, so
//! the two being one, either stands for the other in any join, and the join
//! is the same value: they are merged wherever they are read.
//!
//! It is made here and nowhere else, of what is read of the variables and
//! what is drawn onto them: this is the one layer above the join.

use super::*;

/// `value` in its normal form. `read` is what a decided variable is, and
/// nothing of one that is not decided; what the form needs a variable for is
/// drawn.
///
/// The parts of a type are not decided with it. A hole and what it is bound
/// to are a component, decided after as any is: `&1` and `&u8` joined is
/// `&?` with `? ≥ 1` and `? ≥ u8`. A generic is so too: `T` and `u8` joined
/// is a generic within `?`, with `? ≥ u8` and what `T` is within below `?`.
///
/// `drawn` is how deep the lambda the variable is drawn in is, where that is
/// said: an instance that is made here is of that lambda.
pub fn normal<S, R, D>(
    value: Quotient<S>,
    drawn: Option<u32>,
    read: &mut R,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    R: FnMut(ClassId) -> Option<Quotient<S>>,
    D: Draw<Lift<S>>,
{
    let value = merged(value, read);
    let value = named(value, read, draw);
    let value = held(value, draw);
    let value = opened(value, drawn, draw);
    placed(value, draw)
}

/// `value` with what holds where a variable is it drawn: each pair, the one
/// variable bound below the other. A case of a `where` that is the one left
/// says so what it says more than its head, and a case that was not left
/// says nothing. What the pairs are of is a part of the value, decided after
/// it.
fn held<S, D>(value: Quotient<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let then = value.consequents();
    if then.is_empty() {
        return value;
    }
    for (below, above) in then {
        draw.bound(below, above);
    }
    value.without_consequents()
}

/// `value` with each function of generics that met something an instance of
/// itself, joined with what it met.
///
/// The places of a function are its own. What meets it, a layer it is used
/// as or another function, is joined with an instance of it: its layer with
/// fresh variables, which each place of it is instantiated onto. So the function is
/// as it was wherever it is met, and what is one type with what met it is an
/// instance: a layer, that says what it is an instance of and what each
/// generic of that is in it.
fn opened<S, D>(value: Quotient<S>, drawn: Option<u32>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let Some((schemes, used)) = value.as_met() else {
        return value;
    };
    let used = used
        .cloned()
        .map_or_else(Quotient::never, Quotient::of_layer);
    schemes.iter().fold(used, |met, forall| {
        met.join(&instance_of(forall, drawn, draw))
    })
}

/// `value` with each generic that is one type with what it is within merged
/// with that: a generic is in it only where its part is not decided, or is
/// the generic itself. Nothing is drawn.
///
/// What a generic is within is its part, a type as the generic is. Where the
/// part is a type, or another generic itself, the generic is that; where it
/// is this generic itself, with no part, nothing more is said of the generic
/// than its name.
pub fn merged<S, R>(value: Quotient<S>, read: &mut R) -> Quotient<S>
where
    S: TypeSystem,
    R: FnMut(ClassId) -> Option<Quotient<S>>,
{
    let names: Vec<Name> = value.names().collect();
    if names.is_empty() {
        return value;
    }
    names.into_iter().fold(value.concrete(), |merged, name| {
        merged.join(&of_name(name, read))
    })
}

/// What the generic `name` is: the generic, where its part is not decided
/// or is the generic itself; another generic, where its part is that one
/// itself; and what its part is otherwise, merged.
fn of_name<S, R>(name: Name, read: &mut R) -> Quotient<S>
where
    S: TypeSystem,
    R: FnMut(ClassId) -> Option<Quotient<S>>,
{
    let Some(part) = read(name.part) else {
        return Quotient::of_name(name);
    };
    match part.as_generic() {
        Some((itself, ..)) if itself == name => Quotient::of_name(name),
        Some((other, ..)) => of_name(other, read),
        None => merged(part, read),
    }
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
fn named<S, R, D>(value: Quotient<S>, read: &mut R, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    R: FnMut(ClassId) -> Option<Quotient<S>>,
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
            read(name.part).is_none(),
            "a generic is met after its part is decided"
        );
        draw.bound(name.part, part);
    }
    if !met.is_never() {
        draw.below(part, met);
    }
    Quotient::of_name(Name { part, level })
}

/// `value` with one variable at each place of its layer, a hole, bound to
/// each variable there as the layer it came with is to this one: above one
/// that came from below, as a join is above what it joins, and below one
/// that came from above, as a meet is below what it meets; and the other way
/// too where the constructor says the two are one type, by the index of the
/// lower layer and of the upper. A decided one is bound so too, and the hole
/// is decided against it. Where a place has one variable, that one is the
/// hole.
fn placed<S, D>(value: Quotient<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    // What is one of several has one variable at each place of each case.
    if value.is_several() {
        return value.map_cases(|case| placed(case, draw));
    }
    let Some(layer) = value.head_layer() else {
        return value;
    };
    let mut places = BTreeMap::new();
    for (place, holes) in &layer.places {
        let (mut lowers, mut uppers): (Vec<ClassId>, Vec<ClassId>) = (Vec::new(), Vec::new());
        for hole in holes.each() {
            let (lower, upper) = match hole.is_above {
                true => (&layer.index, &hole.index),
                false => (&hole.index, &layer.index),
            };
            let is_one = layer.constructor.is_invariant(lower, upper, place);
            if hole.is_above || is_one {
                uppers.push(hole.part);
            }
            if !hole.is_above || is_one {
                lowers.push(hole.part);
            }
        }
        let hole = draw.bound_between(lowers, uppers);
        places.insert(place.clone(), Holes::one(hole, layer.index.clone()));
    }
    let closed = Layer {
        constructor: layer.constructor.clone(),
        index: layer.index.clone(),
        places,
    };
    value.with_head_layer(closed)
}

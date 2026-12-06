//! The meet of types and their order below what is fixed: of every kind of
//! type.
//!
//! The join is a type's own ([`Quotient::join`]): a variable that what is
//! below it says one type of is the join of that. The two others are said
//! here, of each kind a type may be, so that what decides a variable reads
//! no kind of its own:
//!
//! | kind | `a ⊓ b` ([`met`]) | `a ≤ u`, `u` fixed ([`below`]) |
//! |---|---|---|
//! | `!` | `!` | holds |
//! | the error | the other | not checked |
//! | a layer | of one constructor, the index met, and at each place all have a variable made here below each, and above it too where the place is invariant | of one constructor and an index below `u`'s |
//! | a function as it is defined | an instance of it, as a layer | an instance of it, as a layer |
//! | a generic | a generic of a part made here, below the part of each generic and below a variable each other type is below | below a generic whose part is not decided, what is said of `a` goes below the part, and `a` is the generic; below the generic itself, `a` is it alone |
//! | one of several | each case met, those that are | each case below, those that are: one, several, or no candidate |
//!
//! What is fixed is decided, or is what a variable said from above is met
//! as. A generic below a layer is below it by its part, where the layer is
//! a decided variable the part can be bound below.

use std::collections::BTreeMap;

use super::*;

/// Why a type is not below what is fixed above it.
pub(super) enum Broken {
    /// It is more than it.
    Exceeds,
    /// The two are one type, and it is another.
    Differs,
    /// It is one of several, and none is below it.
    NoCandidate,
}

/// What is fixed above a type: what it is, the decided variable that is it
/// where it is one, and whether the two are one type, which names why the
/// type is not below it.
pub(super) struct Upper<'u, S>
where
    S: TypeSystem,
{
    pub(super) is: &'u Quotient<S>,
    pub(super) id: Option<ClassId>,
    pub(super) is_one: bool,
}

/// The greatest type below each of `each`, one at least, as the table says;
/// nothing where no type but `!` is. `drawn` is how deep the lambda drawn in
/// is, where an instance of a function is made.
pub(super) fn met<S, D>(
    each: &[Quotient<S>],
    drawn: Option<u32>,
    draw: &mut D,
) -> Option<Quotient<S>>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    // The error is above every type: it says nothing of what is below it.
    let mut kept: Vec<Quotient<S>> = Vec::new();
    for value in each.iter().filter(|value| !value.is_error()) {
        let value = match value.as_forall() {
            Some(forall) => instance_of(forall, drawn, draw),
            None => value.clone(),
        };
        if !kept.contains(&value) {
            kept.push(value);
        }
    }
    if kept.is_empty() {
        return each.first().cloned();
    }
    if kept.iter().any(Quotient::is_never) {
        return Some(Quotient::never());
    }
    if let [one] = kept.as_slice() {
        return Some(one.clone());
    }
    if kept.iter().any(is_generic) {
        return Some(generic_below(&kept, draw));
    }
    if let Some(at) = kept.iter().position(Quotient::is_several) {
        let several = kept.remove(at);
        let cases: Vec<(Quotient<S>, bool)> = (several.marked().into_iter())
            .filter_map(|(case, is_default)| {
                let with: Vec<Quotient<S>> =
                    [case].into_iter().chain(kept.iter().cloned()).collect();
                Some((met(&with, drawn, draw)?, is_default))
            })
            .collect();
        return (!cases.is_empty()).then(|| Quotient::either_marked(cases));
    }
    layers_met(&kept, draw)
}

/// The meet of `each`, two layers at least: of one constructor, the index
/// met, and at each place all of them have, a variable made here below what
/// each has there, and above it too where the constructor says the two are
/// one type, by the index met, the lower, and that one's, the upper. A place
/// that one of them has alone is no place of the meet. Nothing where two are
/// of two constructors, or one is no layer.
fn layers_met<S, D>(each: &[Quotient<S>], draw: &mut D) -> Option<Quotient<S>>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let layers: Vec<&Layer<S>> = each.iter().map(Quotient::as_shape).collect::<Option<_>>()?;
    let (first, rest) = layers.split_first()?;
    let constructor = &first.constructor;
    if rest.iter().any(|layer| layer.constructor != *constructor) {
        return None;
    }
    let index = (rest.iter()).fold(first.index.clone(), |met, layer| {
        constructor.meet(&met, &layer.index)
    });
    let mut places = BTreeMap::new();
    for place in first.places.keys() {
        let at: Option<Vec<(ClassId, &IndexOf<S>)>> = (layers.iter())
            .map(|layer| Some((layer.at(place)?, &layer.index)))
            .collect();
        let Some(at) = at else {
            continue;
        };
        let uppers: Vec<ClassId> = at.iter().map(|(part, _)| *part).collect();
        let lowers: Vec<ClassId> = (at.iter())
            .filter(|(_, upper)| constructor.is_invariant(&index, upper, place))
            .map(|(part, _)| *part)
            .collect();
        let hole = draw.bound_between(lowers, uppers);
        places.insert(place.clone(), Holes::one(hole, index.clone()));
    }
    let layer = Layer {
        constructor: constructor.clone(),
        index,
        places,
    };
    Some(Quotient::of_layer(layer))
}

/// The layer of `value` as its head is read: a layer, an instance, a
/// function as it is defined, functions beside what they met, and any of
/// these that something holds of. Nothing where it is no layer.
fn layer_of<S>(value: &Quotient<S>) -> Option<Layer<S>>
where
    S: TypeSystem,
{
    if value.names().next().is_some() {
        return None;
    }
    if let Some((schemes, used)) = value.as_met() {
        return used
            .cloned()
            .or_else(|| schemes.first().map(|forall| forall.layer.clone()));
    }
    value.head_layer().cloned()
}

/// Whether `value` is a generic: of a part not decided, or itself.
fn is_generic<S>(value: &Quotient<S>) -> bool
where
    S: TypeSystem,
{
    value.names().next().is_some() || value.as_generic().is_some()
}

/// A generic of a part made here, below what each of `each` is within: the
/// part of each generic, and a variable each other type is below. Of the
/// deepest lambda of them.
fn generic_below<S, D>(each: &[Quotient<S>], draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let part = draw.variable();
    let mut level = 0;
    for value in each {
        match value.normal_form() {
            Normal::Name(name) | Normal::Itself { name, .. } => {
                level = level.max(name.level);
                draw.bound(part, name.part);
            }
            _ => {
                let holding = draw.variable();
                draw.below(holding, value.clone());
                draw.bound(part, holding);
            }
        }
    }
    Quotient::of_name(Name { part, level })
}

/// What a variable `value` is said of is, below `upper`, as the table says;
/// why it is not where it is not. `read` is what a decided variable is.
pub(super) fn below<S, R, D>(
    value: Quotient<S>,
    upper: Upper<'_, S>,
    read: &mut R,
    draw: &mut D,
) -> Result<Quotient<S>, Broken>
where
    S: TypeSystem,
    R: FnMut(ClassId) -> Option<Quotient<S>>,
    D: Draw<Lift<S>>,
{
    if value.is_error() || upper.is.is_error() || value.is_never() {
        return Ok(value);
    }
    let broken = if upper.is_one {
        Broken::Differs
    } else {
        Broken::Exceeds
    };
    let fixed = upper.is.clone();
    // Below a generic: what is said of the variable is said of what the
    // generic is within, where that is not decided; the generic itself is
    // above itself alone.
    if let Normal::Name(generic) | Normal::Itself { name: generic, .. } = fixed.normal_form() {
        if read(generic.part).is_none() {
            let concrete = value.concrete();
            if !concrete.is_never() {
                draw.below(generic.part, concrete);
            }
            for other in value.names().filter(|other| *other != generic) {
                draw.bound(other.part, generic.part);
            }
            return Ok(fixed);
        }
        return if value == fixed {
            Ok(value)
        } else {
            Err(broken)
        };
    }
    if fixed.is_never() {
        return Err(broken);
    }
    if value.is_several() {
        let kept: Vec<(Quotient<S>, bool)> = (value.marked().into_iter())
            .filter(|(case, _)| is_layer_below(&case.without_consequents(), &fixed))
            .collect();
        return match kept.as_slice() {
            [] => Err(Broken::NoCandidate),
            [(one, _)] => Ok(one.clone()),
            _ => Ok(Quotient::either_marked(kept)),
        };
    }
    // Each generic of it below a layer: below it by what it is within, where
    // the layer is a decided variable. What is joined with the generics is
    // below the layer as a layer is.
    if let Some(id) = upper.id {
        for generic in value.names() {
            if read(generic.part).is_none() {
                draw.bound(generic.part, id);
            }
        }
    }
    if is_layer_below(&value.concrete(), &fixed) {
        Ok(value)
    } else {
        Err(broken)
    }
}

/// Whether `value` is below `upper` as a layer: of one constructor, its
/// index below `upper`'s. What is no layer is not. Where the two are one
/// type, `upper` is below the variable too, in what it is joined of, so
/// this says they are the same.
///
/// Of a function as it is defined, the layer is its own, and of functions
/// beside what they met, what they met or the first of them: an instance of
/// one is of its constructor and index, and its places are not read here.
fn is_layer_below<S>(value: &Quotient<S>, upper: &Quotient<S>) -> bool
where
    S: TypeSystem,
{
    if value.is_never() {
        return true;
    }
    let (Some(layer), Some(upper)) = (layer_of(value), layer_of(upper)) else {
        return false;
    };
    layer.constructor == upper.constructor
        && layer.constructor.join(&layer.index, &upper.index) == upper.index
}

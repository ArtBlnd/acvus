//! Generics, and the functions of them.

use std::collections::BTreeMap;

use super::*;

/// A generic: what the variables of a lambda are that nothing says anything
/// of, one for the variables that are one type.
///
/// It is a type of one part, as `&mut ?` is: the part is a variable, what
/// the generic is within, and the generic is named by it. The part is
/// decided after every variable the generic is below, as any part is after
/// what it is a part of: what the generic meets there is placed on the part,
/// which is what the generic is within once it is decided.
///
/// Its level is how deep the lambda is: a variable of a shallower level may
/// not be of it (`Domain`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Name {
    /// The part of the generic: what the generic is within.
    pub part: ClassId,
    pub level: u32,
}

/// A function as it is defined: its layer, and the generics in its type.
///
/// A function is a layer as any is: a constructor with places. It is a type
/// where its lambda ends, with nothing of its type decided: what is at its
/// places are parts of it, decided after every variable that has the
/// function, as any part is. So what a use of the function draws to take its
/// places is drawn before they are decided, and what they come to be goes to
/// the use as it is decided.
///
/// `generics` is a part too: a variable that is the generics in the type of
/// the function, once the type is generalized (`Head::Generics`): those of
/// its own lambda, which it binds and each use of it has anew, each with the
/// cases it is one of; and those of a lambda it is in, which are free in it
/// and the same in every use.
///
/// The places of a function are its own, and are joined with nothing: what
/// meets it meets an instance of it, its layer with variables of the
/// instance's own (`Head::Met`).
pub struct Forall<S>
where
    S: TypeSystem,
{
    /// How deep the lambda it is of is: the generics of this level or deeper
    /// in its type are its own, and a shallower one is of a lambda it is in.
    pub level: u32,
    pub layer: Layer<S>,
    /// The variable that is the generics in its type.
    pub generics: ClassId,
}

/// Two layers joined: of one constructor, the join of the indices and the
/// places of both. Nothing where the constructors are two.
pub(super) fn join_layers<S>(mut layer: Layer<S>, other: &Layer<S>) -> Option<Layer<S>>
where
    S: TypeSystem,
{
    if layer.constructor != other.constructor {
        return None;
    }
    layer.index = layer.constructor.join(&layer.index, &other.index);
    for (place, vars) in &other.places {
        layer.places.entry(place.clone()).or_default().extend(vars);
    }
    Some(layer)
}

/// Two layers met: of one constructor, the meet of the indices and the
/// places both have, each variable there as having come from above. Nothing
/// where the constructors are two.
pub(super) fn meet_layers<S>(layer: &Layer<S>, other: &Layer<S>) -> Option<Layer<S>>
where
    S: TypeSystem,
{
    if layer.constructor != other.constructor {
        return None;
    }
    let from_above = |of: &Layer<S>, place: &PlaceOf<S>| {
        let holes = of.places.get(place)?;
        Some(holes.iter().fold(Holes::default(), |mut met, part| {
            met.extend(&Holes::above(part, of.index.clone()));
            met
        }))
    };
    let mut places = BTreeMap::new();
    for place in layer.places.keys() {
        let (Some(mut met), Some(also)) = (from_above(layer, place), from_above(other, place))
        else {
            continue;
        };
        met.extend(&also);
        places.insert(place.clone(), met);
    }
    Some(Layer {
        constructor: layer.constructor.clone(),
        index: layer.constructor.meet(&layer.index, &other.index),
        places,
    })
}

impl<S> Clone for Forall<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            level: self.level,
            layer: self.layer.clone(),
            generics: self.generics,
        }
    }
}

impl<S> PartialEq for Forall<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.level == other.level && self.layer == other.layer && self.generics == other.generics
    }
}

/// An instance of a function: the layer it is, and which variable each
/// generic of the function is in it.
///
/// It is a layer as any is, the function's with variables of its own.
/// `mapping` is a part: a variable that is, once the generics of the function
/// are read, pairs of the part of a generic the function binds and the
/// variable the instance has for it (`Head::Mapping`). So an instance is read
/// both ways: what a generic is in it, and which generic a variable of it
/// is.
///
/// It is joined as a layer is. With another instance it has the mappings of
/// both; with a layer it is the instance still, the layers joined.
pub struct Instance<S>
where
    S: TypeSystem,
{
    /// The variables that are what each generic of the function is in it.
    pub mapping: Vars,
    /// The layer it is: the function's, with variables of its own.
    pub layer: Layer<S>,
}

impl<S> Instance<S>
where
    S: TypeSystem,
{
    /// Both, or nothing where their layers are of two constructors.
    pub(super) fn join(mut self, other: &Self) -> Option<Self> {
        self.mapping.extend(&other.mapping);
        self.with(&other.layer)
    }

    /// This with `layer` joined with its own, or nothing where the two are
    /// of two constructors.
    pub(super) fn with(mut self, layer: &Layer<S>) -> Option<Self> {
        self.layer = join_layers(self.layer, layer)?;
        Some(self)
    }
}

impl<S> Clone for Instance<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            mapping: self.mapping.clone(),
            layer: self.layer.clone(),
        }
    }
}

impl<S> PartialEq for Instance<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.mapping == other.mapping && self.layer == other.layer
    }
}

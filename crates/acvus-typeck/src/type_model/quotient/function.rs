//! Generics, and the functions of them.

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
/// not be of it (`Domain::AtLevel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Name {
    /// The part of the generic: what the generic is within.
    pub part: ClassId,
    pub level: u32,
}

/// A function as it is defined, `∀ bound . layer`: its layer, and the
/// generics in its type.
///
/// A function is a layer as any is: a constructor with places. What it is a
/// function of is said beside the layer, once its type is all read: `bound`,
/// the generics of its own lambda, which each use of it has anew; and
/// `free`, those of a lambda it is in, which are the same in every use. What
/// each of them is within is a part of the function: so the part of a free
/// one is decided after every variable that has the function, and the
/// generic may yet meet what a use of the function does.
///
/// The places of a function are its own, and are joined with nothing: what
/// meets it meets an instance of it, its layer with variables of the
/// instance's own (`Head::Met`).
pub struct Forall<S>
where
    S: TypeSystem,
{
    /// The generics it binds: of its own lambda.
    pub bound: Set<Name>,
    /// The generics in its type that it does not bind: of a lambda it is
    /// in.
    pub free: Set<Name>,
    /// How deep the lambda it is of is: the generics of this level or deeper
    /// in its type are its own, and a shallower one is of a lambda it is in.
    pub level: u32,
    pub layer: Layer<S>,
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

impl<S> Clone for Forall<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            bound: self.bound.clone(),
            free: self.free.clone(),
            level: self.level,
            layer: self.layer.clone(),
        }
    }
}

impl<S> PartialEq for Forall<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.bound == other.bound
            && self.free == other.free
            && self.level == other.level
            && self.layer == other.layer
    }
}

/// An instance of a function: the layer it is, the function it is of, and
/// which variable each generic of the function is in it.
///
/// It is a layer as any is, the function's with variables of its own, and it
/// says beside that what it was made of. `of` is the variables at the places
/// of the function, which the function is named by, as they are. `mapping`
/// is a relation of pairs: the part of a generic of the function, and the
/// variable the instance has for it. So an instance is read both ways: what
/// a generic is in it, and which generic a variable of it is.
///
/// It is joined as a layer is. With another instance it is of the functions
/// of both, with the pairs of both; with a layer it is the instance still,
/// the layers joined.
pub struct Instance<S>
where
    S: TypeSystem,
{
    /// The variables at the places of the function it is an instance of.
    pub of: Vars,
    /// Each pair is the part of a generic of the function, and the variable
    /// of the instance that it is.
    pub mapping: Set<(ClassId, ClassId)>,
    /// The layer it is: the function's, with variables of its own.
    pub layer: Layer<S>,
}

impl<S> Instance<S>
where
    S: TypeSystem,
{
    /// Both, or nothing where their layers are of two constructors.
    pub(super) fn join(mut self, other: &Self) -> Option<Self> {
        self.of.extend(&other.of);
        self.mapping = self.mapping.union(&other.mapping);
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
            of: self.of.clone(),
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
        self.of == other.of && self.mapping == other.mapping && self.layer == other.layer
    }
}

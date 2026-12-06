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

/// One layer with the generics it binds, `∀ T… . layer`.
///
/// A function is a layer as any is: a constructor with places. That it is of
/// generics is said beside the layer: each of `binds` is a variable that is
/// the generics one lambda binds (`Head::Binds`), a part of it, decided
/// after it as any part is, once the type of the lambda is. What binds
/// nothing is the layer alone, which every type that is no function of
/// generics is.
///
/// The places of what binds generics are its own, and are joined with
/// nothing: what meets it meets an instance of it, its layer with variables
/// of the instance's own (`Head::Met`).
pub struct Forall<S>
where
    S: TypeSystem,
{
    /// The variables that are the generics it binds.
    pub binds: Vars,
    /// How deep the lambda it is of is: the generics of this level or deeper
    /// in its type are its own, and a shallower one is of a lambda it is in.
    /// 0 where it binds nothing.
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
            binds: self.binds.clone(),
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
        self.binds == other.binds && self.level == other.level && self.layer == other.layer
    }
}

/// An instance of a function: the function, and which variable each
/// variable of the function is in this instance.
///
/// The function is a part of it: `of` is the variables that are what the
/// function binds, which the function is named by, as it is. The mapping is
/// its value, a
/// relation of pairs: a variable of the function, and the variable of the
/// instance it is. So an instance says of itself all that it is: of which
/// function, with what for what; and nothing of it is in another instance.
///
/// Two instances are joined as layers are: of the functions of both, with
/// the pairs of both. An instance is joined with nothing else.
#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
    /// The variables that are what the function it is an instance of binds.
    pub of: Vars,
    /// Each pair is a variable of the function, and the variable of the
    /// instance that it is.
    pub mapping: Set<(ClassId, ClassId)>,
}

impl Instance {
    /// Both: of the functions of both, with the pairs of both.
    pub(super) fn join(mut self, other: &Self) -> Self {
        self.of.extend(&other.of);
        self.mapping = self.mapping.union(&other.mapping);
        self
    }
}

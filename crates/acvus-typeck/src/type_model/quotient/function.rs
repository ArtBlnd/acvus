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
/// Two are joined as layers are: of one constructor, the join of the
/// indices and the places of both, and what both bind. So a use of a
/// function, which binds nothing, is joined with the function it is a use
/// of into one.
pub struct Forall<S>
where
    S: TypeSystem,
{
    /// The variables that are the generics it binds.
    pub binds: Vars,
    pub layer: Layer<S>,
}

impl<S> Forall<S>
where
    S: TypeSystem,
{
    /// Both, or nothing where they are of two constructors.
    pub(super) fn join(mut self, other: &Self) -> Option<Self> {
        if self.layer.constructor != other.layer.constructor {
            return None;
        }
        self.binds.extend(&other.binds);
        self.layer.index = self
            .layer
            .constructor
            .join(&self.layer.index, &other.layer.index);
        for (place, vars) in &other.layer.places {
            self.layer
                .places
                .entry(place.clone())
                .or_default()
                .extend(vars);
        }
        Some(self)
    }
}

impl<S> Clone for Forall<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            binds: self.binds.clone(),
            layer: self.layer.clone(),
        }
    }
}

impl<S> PartialEq for Forall<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.binds == other.binds && self.layer == other.layer
    }
}

/// An instance of a function: the function, and which variable each
/// variable of the function is in this instance.
///
/// The function is a part of it: `of` is the variables that are the
/// function, the original type, as it is. The mapping is its value, a
/// relation of pairs: a variable of the function, and the variable of the
/// instance it is. So an instance says of itself all that it is: of which
/// function, with what for what; and nothing of it is in another instance.
///
/// Two instances are joined as layers are: of the functions of both, with
/// the pairs of both. An instance is joined with nothing else.
#[derive(Debug, Clone, PartialEq)]
pub struct Instance {
    /// The variables that are the function it is an instance of.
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

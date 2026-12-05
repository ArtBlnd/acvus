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

/// One function, `∀ T… . layer`: the generics it binds, and its layer.
///
/// What it binds is a part of it: each of `binds` is a variable that is the
/// generics one lambda binds (`Head::Binds`), decided after the function, as
/// any part is, once the type of the lambda is. So a function is a value of
/// one layer, as every type is, and what it binds is said of its parts.
///
/// Two functions are joined as layers are: what both bind, and their layers
/// joined place by place.
///
/// It is as it is wherever it goes. Where it meets a function, it is an
/// instance of itself: its layer with each of its generics a fresh variable.
pub struct Forall<S>
where
    S: TypeSystem,
{
    /// The variables that are the generics it binds.
    pub binds: Vars,
    pub layer: Layer<S>,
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

//! Generics, and the functions of them.

use super::*;

/// The name of a generic: what the AST gives a parameter whose type is not
/// written. `|x| ..` is `|x: T| ..`, and `T` is a type. Its level is how
/// deep the lambda that binds it is: a variable of a shallower level may not
/// be of it (`Domain::AtLevel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Name {
    pub id: u32,
    pub level: u32,
}

/// One function, `∀ T… . layer`: the generics it binds, each with the
/// parameter variable it is the type of, and its layer. A function of no
/// generic is one with no binder.
pub struct Forall<S>
where
    S: TypeSystem,
{
    pub binders: Vec<(Name, ClassId)>,
    pub layer: Layer<S>,
}

impl<S> Clone for Forall<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            binders: self.binders.clone(),
            layer: self.layer.clone(),
        }
    }
}

impl<S> PartialEq for Forall<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.binders == other.binders && self.layer == other.layer
    }
}

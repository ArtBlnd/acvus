//! Generics, and the functions of them.

use super::*;

/// The name of a generic: what the variables of a lambda are that nothing
/// says anything of, one name for the variables that are one type. It is
/// named by the id of one of them. Its level is how deep the lambda is: a
/// variable of a shallower level may not be of it (`Domain::AtLevel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Name {
    pub id: u32,
    pub level: u32,
}

/// One function, `∀ T… . layer`: its layer, and the level of the generics
/// it binds, which are those of that level in its type: in what the
/// variables of its layer are, and in what their parts are. A function of
/// another level inside is gone into where it is of a deeper one, whose
/// type may be of these generics; one of this level or a shallower binds its
/// own.
///
/// It is as it is wherever it goes. Where it meets a function, it is an
/// instance of itself: its layer with each of its generics a fresh variable.
pub struct Forall<S>
where
    S: TypeSystem,
{
    /// How deep the lambda is: 0 for a function that is of no lambda, which
    /// binds no generic.
    pub level: u32,
    pub layer: Layer<S>,
}

impl<S> Clone for Forall<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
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
        self.level == other.level && self.layer == other.layer
    }
}

//! The domain primitives of type checking: types, what is recorded of a class
//! and what one is decided as, domains, scopes, adjustments and the causes of a
//! refusal. None of them names a class: the classes, what lies between them,
//! and solving over them live outside this module.

pub mod adjustment;
pub mod class;
pub mod domain;
pub mod id;
pub mod refusal;
pub mod scope;
pub mod ty;

pub use id::{BrandId, ClosureId, ItemId, ScopeId};

/// The name of a field, a variant, an enum, a module, an extern declaration,
/// a hole, or a place in the text.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Name(pub String);

impl Name {
    pub fn new<S>(name: S) -> Self
    where
        S: Into<String>,
    {
        Self(name.into())
    }
}

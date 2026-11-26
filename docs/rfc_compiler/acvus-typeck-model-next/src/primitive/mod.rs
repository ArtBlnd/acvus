//! Dimension 1 primitives (`T1`–`T6`) and refusal attribution taxonomy (`R1`).

pub mod domain;
pub mod refusal;
pub mod scope;
pub mod ty;

use std::fmt;

use crate::store::id::define_id;

define_id! {
    /// Provenance identifier of a syntactic site, declaration, expression, or
    /// relation recorded in the constraint graph.
    pub OriginId,
    /// Lexical scope identifier (`T6`).
    pub ScopeId,
    /// Existential brand type identifier (`T6`).
    pub BrandId,
    /// Closure identifier `(lambda body, capture map)` (`T1`, `P2`).
    pub ClosureId,
    /// Syntactic lambda body scheme identifier (`P2`).
    pub LambdaId,
    /// Rigid (skolem) type parameter identifier for body-only solving (`P7-1`).
    pub RigidId,
}

/// Canonical identifier string for types, fields, variants, functions, and bindings.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Name(pub String);

impl Name {
    pub fn new<S>(text: S) -> Self
    where
        S: Into<String>,
    {
        Self(text.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

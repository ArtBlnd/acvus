//! The algebra of the Acvus type system: its constructors and their order,
//! the domains of what has no value yet, and what those name (sets of names,
//! lexical scopes, brands).
//!
//! Nothing here says what a class of the solver is or how one is solved: that
//! is a [`crate::TypeModel`], and it is built on this.

mod context;
mod domain;
mod exact;
mod indexed;

pub use context::{BrandId, Context, NameSetId, ScopeId};
pub use domain::{IntRange, TypeDomain};
pub use exact::{Exact, Scalar};
pub use indexed::{Indexed, Mutability};

/// Why two constructors have no least upper bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinError {
    /// They are different constructors, and no constructor is above both.
    DifferentConstructors,
}

//! The type system of Acvus, as the solver is given it: [`Types`].
//!
//! The solver knows classes, the bounds between them and their parts, and
//! asks three things. This says the first of them, and nothing of it is a
//! construct of the language:
//!
//! - **A quotient is what is in a class as one type** ([`Quotient`]). What
//!   does not hold stops nothing: the class is refused, with every
//!   constructor that met in it and each thing that did not hold.
//!
//! Nothing is instantiated and nothing is generalized: no class is given an
//! instance or a signature, and no where clause is said.
//!
//! A brand is a constructor; and never is the empty type, which adds nothing
//! to the class it is of.
//!
//! [`Typing`] is what whoever lowers a program draws with and reads from:
//! one operation for each of those, at no higher a level.
//!
//! Under it is the algebra: the constructors and their order ([`Exact`],
//! [`Indexed`]), what is known of a class that has no value yet
//! ([`TypeDomain`]), and what those name ([`Context`]).

mod context;
mod decide;
mod domain;
mod exact;
mod indexed;
mod quotient;
mod types;
mod typing;

pub use context::{BrandId, Context, NameSetId, ScopeId};
pub use domain::{IntRange, TypeDomain};
pub use exact::{Exact, Scalar};
pub use indexed::{Indexed, Mutability};
pub use quotient::{Bound, Constructor, Quotient, Refusal};
pub use types::Types;
pub use typing::Typing;

/// Why two constructors have no least upper bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinError {
    /// They are different constructors, and no constructor is above both.
    DifferentConstructors,
}

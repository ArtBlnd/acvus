//! The type system of Acvus, as the solver is given it: [`Types`].
//!
//! The solver knows classes, the bounds between them and their parts, and
//! asks three things. This says each of them, and nothing of it is a
//! construct of the language:
//!
//! - **A quotient is what is in a class as one type** ([`Quotient`]), by what
//!   was said of it. What does not hold stops nothing: the class is refused,
//!   with every constructor that met in it and each thing that did not hold.
//! - **A use is an identity, a join or an adjustment** ([`Mapping`]). A use is
//!   a class of its own. Its instance ([`Instantiate`]) makes it once what it
//!   waits for is there.
//! - **A signature is a query and then its result** ([`Generalize`]). It is
//!   of what is above its class: it is how a use waits for the structure of
//!   what it is of.
//!
//! What an instance waits for goes down by one ladder, to what has its
//! value, to the default of a literal, to what is there as it is; how far
//! down is the one thing it reads of the stage the solver asks in.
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

mod axiom;
mod clause;
mod context;
mod decide;
mod domain;
mod exact;
mod generalize;
mod indexed;
mod instantiate;
mod quotient;
mod types;
mod typing;

pub use axiom::Axiom;
pub use clause::{Asks, Clause, Holds};
pub use context::{BrandId, Context, NameSetId, ScopeId};
pub use domain::{IntRange, TypeDomain};
pub use exact::{Exact, Scalar};
pub use generalize::{Answer, Demand, Generalize};
pub use indexed::{Indexed, Mutability};
pub use instantiate::{Advanced, Instantiate, Mapped, Mapping};
pub use quotient::{Bound, Constructor, Quotient, Refusal};
pub use types::Types;
pub use typing::Typing;

/// Why two constructors have no least upper bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinError {
    /// They are different constructors, and no constructor is above both.
    DifferentConstructors,
}

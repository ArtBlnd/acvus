//! The type system of Acvus, as the solver is given it: [`Types`].
//!
//! The solver knows classes, the bounds between them and their parts, and
//! asks three things. This says each of them, and nothing of it is a
//! construct of the language:
//!
//! - **A signature is a query and then its result** ([`Generalize`]). It is
//!   of what is above its class: it says what it waits for there, and what
//!   that came to once it is there. A candidate that is declared waits for
//!   nothing and is a result from the start.
//! - **An instance is a query and then its result** ([`Instantiate`]). It is
//!   given the results below it and says what holds, as a stack of
//!   [`Axiom`]s on the classes it makes one.
//! - **A quotient is what is in a class as one type** ([`Quotient`]), by what
//!   was said of it. What does not hold is not left out and stops nothing:
//!   the class is refused, with every constructor that met in it and each
//!   thing that did not hold.
//!
//! Whoever builds the graph draws a use as
//!
//! ```text
//! instance  <<  signature  <  what the use is of
//! ```
//!
//! and the instance names what the use gives. An identity, a join, an
//! adjustment, a call and a place held to its scope are each a
//! [`Mapping`]; a lambda is a candidate that waits; a coercion and a casting
//! are a candidate applied where they are written; a brand and never are
//! constructors.
//!
//! [`Typing`] is what whoever lowers a program draws with and reads from:
//! one operation for each of those, at no higher a level. One graph is one
//! unit that is solved by itself; what one unit lets another apply goes from
//! graph to graph as an [`Exported`] candidate, which names no class.
//!
//! Under it is the algebra: the constructors and their order ([`Exact`],
//! [`Indexed`]), what is known of a class that has no value yet
//! ([`TypeDomain`]), and what those name ([`Context`]).

mod axiom;
mod context;
mod decide;
mod domain;
mod exact;
mod exported;
mod generalize;
mod indexed;
mod instantiate;
mod quotient;
mod types;
mod typing;

pub use axiom::Axiom;
pub use context::{BrandId, Context, NameSetId, ScopeId};
pub use domain::{IntRange, TypeDomain};
pub use exact::{Exact, Scalar};
pub use exported::{Exported, Imported, NotExported, Required, Shape};
pub use generalize::{Answer, Candidate, Chosen, Demand, Generalize, OpenCall};
pub use indexed::{Indexed, Mutability};
pub use instantiate::{Advanced, Instantiate, Mapped, Mapping};
pub use quotient::{Constructor, Quotient, Refusal};
pub use types::Types;
pub use typing::{Applied, Typing};

/// Why two constructors have no least upper bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinError {
    /// They are different constructors, and no constructor is above both.
    DifferentConstructors,
}

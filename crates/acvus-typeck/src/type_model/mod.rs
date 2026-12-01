//! The type system of Acvus, as the solver is given it: [`Types`].
//!
//! The solver knows classes, the bounds between them and their parts, and
//! asks three things. This says each of them, and nothing of it is a
//! construct of the language:
//!
//! - **A quotient is what is in a class as one type** ([`Quotient`]), by what
//!   was said of it. A function is a type like any other: `Fn` of its
//!   parameters and its result, with what it requires ([`Where`]). What does
//!   not hold stops nothing: the class is refused, with every constructor
//!   that met in it and each thing that did not hold.
//! - **A use makes a constraint hold** ([`Constraint`]): an identity, a join,
//!   an adjustment, or a call, which names the classes it may call. A use is
//!   a class of its own. Its instance ([`Instantiate`]) makes the constraint
//!   hold once what it waits for is there, and leaves it where what it waits
//!   for is a variable: what was left in a function is what the function
//!   requires, and whoever applies the function makes each hold of its own
//!   copies. A function is instantiated only where it is used.
//! - **A signature is a query and then its result** ([`Generalize`]). It is
//!   of what is above its class, or of what the use of its class left: it is
//!   how a use waits for the structure of what it is of, and how what is
//!   written in a function reaches the function.
//!
//! What an instance waits for goes down by one ladder, to what has its
//! value, to the default of a literal, to what is there as it is; how far
//! down is the one thing it reads of the stage the solver asks in.
//!
//! A lambda and a declared function are the same; a coercion and a casting
//! are a function applied where they are written; functions that meet are
//! met as any two types are, and keep what each requires; a `where` clause
//! is a constraint that is left from the start; a brand is a constructor;
//! and never is the empty type, which adds nothing to the class it is of.
//!
//! [`Typing`] is what whoever lowers a program draws with and reads from:
//! one operation for each of those, at no higher a level. One graph is one
//! unit that is solved by itself; what one unit lets another apply goes from
//! graph to graph as an [`Exported`] function, which names no class.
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
pub use exported::{Callee, Exported, Imported, NotExported, Required, Shape};
pub use generalize::{Answer, Constraint, Demand, Generalize};
pub use indexed::{Indexed, Mutability};
pub use instantiate::{Advanced, Instantiate, Mapped, Mapping};
pub use quotient::{Constructor, Quotient, Refusal, Where};
pub use types::Types;
pub use typing::{Applied, Typing};

/// Why two constructors have no least upper bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JoinError {
    /// They are different constructors, and no constructor is above both.
    DifferentConstructors,
}

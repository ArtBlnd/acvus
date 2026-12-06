//! The Acvus type checker.
//!
//! A lowerer draws a program with [`Typing`] and reads its types from
//! [`Types`], over a [`TypeSystem`]. What a program exports is a
//! [`Signature`], which another program imports.
//!
//! [`type_system`] is the type system of the language: its constructors,
//! each defined alone, and their sum.
//!
//! Under it, a [`Solver`] solves a graph of variables ([`ClassId`]), the
//! quotients and domains accumulated on them, and the four relations between
//! them (`bound`, `gather`, `settle`, and `part`). It is polymorphic over
//! every [`TypeModel`] and treats quotients and domains as opaque; [`Lift`]
//! is the model of a type system.

mod graph;
mod model;
mod signature;
mod solver;
mod system;
mod type_model;
pub mod type_system;
mod typing;

pub use graph::ClassId;
pub use signature::{Clause, Signature, Structure, Term, Unexported};
pub use system::{Constructor, Rule, Rules, Shape, Stepped, TypeSystem, Variance};
pub use typing::{
    Alternative, Case, Declared, Error, Generic, Layer, Reason, Type, Types, Typing, Unsolved,
    Variable,
};

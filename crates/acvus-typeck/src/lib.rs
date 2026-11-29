//! The Acvus type checker.
//!
//! A [`Solver`] solves a graph of ids, the classes they are, and the bounds
//! between the classes. It knows no type system: what an id is made as, and
//! what a class is, is said by whatever implements [`TypeModel`].
//!
//! [`type_model`] holds the types of Acvus, which the type system that is
//! put on the solver is made of.
//!
//! The checker that was written before this one is `acvus-typeck-old`, which
//! is kept to be read and run beside this one.

mod graph;
mod model;
mod solver;
pub mod type_model;

pub use graph::ClassId;
pub use model::{Decided, Held, Instantiated, Node, Read, Same, Stage, Step, TypeModel};
pub use solver::Solver;

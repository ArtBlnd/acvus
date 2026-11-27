//! A type solver that knows no type system.
//!
//! The solver is given a graph: classes, each one type, and the bounds
//! between them. Every class and every bound is present before solving
//! begins; solving merges classes and takes their quotients, and adds
//! nothing.
//!
//! What a value is, how the bounds of a class make its value, and which
//! classes a conversion makes the same are all the [`Domain`]'s.

mod class;
mod domain;
mod node;
mod solver;
mod store;

pub use class::{Class, ClassId, Known};
pub use domain::{Domain, Outcome, Stage};
pub use node::{Node, NodeId};
pub use solver::{infinite, solve};
pub use store::Store;

// The type system the tests under `tests/` solve with, for the unit tests,
// which compare the solver against one that is inside the crate. The module
// names the crate from outside, so the crate is given that name here.
#[cfg(test)]
extern crate self as acvus_typeck;
#[cfg(test)]
#[path = "../tests/toy/mod.rs"]
mod toy;

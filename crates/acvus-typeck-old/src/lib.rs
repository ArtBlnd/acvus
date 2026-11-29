//! The Acvus type checker.
//!
//! [`solver`] solves a graph of classes and the bounds between them, and
//! knows no type system. [`value`] is the Acvus type system, which is what
//! the solver is given.

pub mod solver;
pub mod value;

// The type system the tests under `tests/` solve with, for the unit tests of
// the solver, which compare it against one that is inside the crate. The
// module names the crate from outside, so the crate is given that name here.
#[cfg(test)]
extern crate self as acvus_typeck_old;
#[cfg(test)]
#[path = "../tests/toy/mod.rs"]
mod toy;

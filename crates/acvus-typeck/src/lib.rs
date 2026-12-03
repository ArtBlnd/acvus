//! The Acvus type checker.
//!
//! A [`Solver`] solves a graph of variables ([`ClassId`]), the quotients and
//! domains accumulated on them, and the four relations between them (`bound`,
//! `apply`, `expect`, and `part`). It is polymorphic over every
//! [`TypeModel`] and treats quotients and domains as opaque.

mod graph;
mod lift;
mod model;
mod solver;
mod system;

pub use graph::ClassId;
pub use lift::{Domain, Identity, Layer, Lift, Mapping, Quotient, Vars};
pub use model::{Draw, Joined, Step, TypeModel};
pub use solver::{SemiLatticeJoin, SemiLatticeMeet, Solver};
pub use system::{Constructor, Range, Rule, Rules, Shape, Stepped, TypeSystem, Variance};

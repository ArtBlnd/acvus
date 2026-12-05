//! The Acvus type checker.
//!
//! A [`Solver`] solves a graph of variables ([`ClassId`]), the quotients and
//! domains accumulated on them, and the four relations between them (`bound`,
//! `gather`, `settle`, and `part`). It is polymorphic over every
//! [`TypeModel`] and treats quotients and domains as opaque.

mod graph;
mod model;
mod solver;
mod system;
mod type_model;

pub use graph::ClassId;
pub use model::{Draw, Joined, Settled, Step, TypeModel};
pub use solver::{Decided, SemiLatticeJoin, SemiLatticeMeet, Solver};
pub use system::{Constructor, Range, Rule, Rules, Shape, Stepped, TypeSystem, Variance};
pub use type_model::{
    Broken, Demand, Depth, Domain, Forall, Head, Layer, Lift, Mapping, Name, Quotient, Reason, Vars,
};

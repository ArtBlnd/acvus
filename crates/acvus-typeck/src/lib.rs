//! The Acvus type checker.
//!
//! A [`Solver`] solves a graph of variables ([`ClassId`]), the quotients and
//! domains accumulated on them, and the four relations between them (`bound`,
//! `apply`, `expect`, and `part`). It is polymorphic over every
//! [`TypeModel`] and treats quotients and domains as opaque.

mod graph;
mod model;
mod solver;
mod system;
mod type_model;

pub use graph::ClassId;
pub use model::{Draw, Joined, Step, TypeModel};
pub use solver::{SemiLatticeJoin, SemiLatticeMeet, Solver};
pub use system::{Constructor, Range, Rule, Rules, Shape, Stepped, TypeSystem, Variance};
pub use type_model::{
    Adjustment, Atom, Boundary, Choice, Chosen, Clause, Constraint, CopyOf, Demand, Described,
    Domain, Evaluation, Forall, Generic, Instance, Layer, Lift, Mapping, Name, Outcome, Quotient,
    Subject, Vars,
};

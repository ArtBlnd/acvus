//! The Acvus type checker.
//!
//! A [`Solver`] solves a graph of ids, the classes they are, and the bounds
//! between the classes. It knows no type system: what an id is made as, and
//! what a class is, is said by whatever implements [`TypeModel`].
//!
//! [`type_model`] is the type system of Acvus that is put on the solver:
//! [`type_model::Types`], and under it the constructors Acvus types are made
//! with.

mod graph;
mod model;
mod solver;
pub mod type_model;

pub use graph::ClassId;
pub use model::{
    Decided, Generalized, Held, Instantiated, Node, Read, ReadAbove, ReadBelow, Same, Stage,
    TypeModel,
};
pub use solver::{SemiLatticeJoin, SemiLatticeMeet, Solver};

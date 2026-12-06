//! The Acvus type checker.
//!
//! A lowerer draws a program with [`Typing`] and reads its types from
//! [`Types`], over a [`TypeSystem`].
//!
//! Under it, a [`Solver`] solves a graph of variables ([`ClassId`]), the
//! quotients and domains accumulated on them, and the four relations between
//! them (`bound`, `gather`, `settle`, and `part`). It is polymorphic over
//! every [`TypeModel`] and treats quotients and domains as opaque; [`Lift`]
//! is the model of a type system.

mod graph;
mod model;
mod solver;
mod system;
mod type_model;
mod typing;

pub use graph::ClassId;
pub use model::{Draw, Joined, Settled, Step, TypeModel};
pub use solver::{Decided, SemiLatticeJoin, SemiLatticeMeet, Solver};
pub use system::{Constructor, Rule, Rules, Shape, Stepped, TypeSystem, Variance};
pub use type_model::{
    Broken, Demand, Depth, Domain, Forall, Head, Lift, Mapping, Name, Quotient, Vars,
};
pub use typing::{
    Alternative, Case, Declared, Error, Generic, Layer, Reason, Type, Types, Typing, Unsolved,
    Variable,
};

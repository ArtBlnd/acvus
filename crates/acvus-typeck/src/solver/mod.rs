//! A type solver that knows no type system.
//!
//! The solver is given a graph: classes, each one type, and the bounds
//! between them. Every class and every bound is present before solving
//! begins; solving merges classes and takes their quotients, and adds
//! nothing.
//!
//! What a decided class holds, how the bounds of a class decide it, and
//! which classes a conversion makes the same are the type system's to say,
//! which it does by implementing [`Value`].

mod class;
mod graph;
mod memo;
mod node;
mod solve;
mod store;
mod value;
mod view;

pub use class::{Class, ClassId, Known, KnownId};
pub use node::{Node, NodeId};
pub use solve::{infinite, solve};
pub use store::Store;
pub use value::{Outcome, Stage, Value};
pub use view::View;

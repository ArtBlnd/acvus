//! A type solver that knows no type system.
//!
//! The solver is given a graph: classes, each one type, and the bounds
//! between them. Every bound the graph is built with is present before
//! solving begins. Solving merges classes and takes their quotients, and a
//! class that has its type is never changed.
//!
//! Where the type a class is decided to has a part that is only above the
//! parts of the types below it, solving adds a class above them. Where the
//! class had that part already, those parts are put below it instead; and
//! where the part it had has its type, they are put below a class that is
//! added to hold that type. A class that is a part of a type is asked about
//! only once the classes that bound it through that type are decided.
//!
//! What a decided class holds, how the bounds of a class decide it, and
//! which classes a conversion makes the same are the type system's to say,
//! which it does by implementing [`Value`].

mod class;
mod graph;
mod memo;
mod node;
mod slots;
mod solve;
mod store;
mod value;
mod view;

pub use class::{Class, ClassId, Known, KnownId};
pub use node::{Node, NodeId};
pub use solve::solve;
pub use store::Store;
pub use value::{Outcome, Parts, Stage, Value};
pub use view::View;

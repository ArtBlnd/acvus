//! The store of classes.
//!
//! It knows the graph alone: which handles name one node, which edges lie
//! between the nodes, and which nodes are decided. What a relation means, and
//! what a node is decided as, is its caller's.

pub mod classes;
#[cfg(test)]
mod definition;

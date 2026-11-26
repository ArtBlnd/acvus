//! What is recorded about vertices.
//!
//! A module of this folder changes what is recorded: which vertices there
//! are, what state each is in, what relations there are between them, and what
//! may still be brought to each. No module of this folder decides a
//! vertex; a module that records that a vertex takes a value is told which
//! vertex and which value. No module of this folder says of anything that
//! it failed, and no operation of this folder fails: what a domain does not
//! accept is, here, a value like any other. Each module keeps the statements listed at its
//! top true, and states them in terms it defines there.

pub mod apply;
pub mod ask;
pub mod decision;
pub mod due;
pub mod firing;
pub mod hand_down;
pub mod merge;
pub mod part;
pub mod relation;
pub mod rule;
pub mod share;
pub mod store;

#[cfg(test)]
pub(crate) mod toy;

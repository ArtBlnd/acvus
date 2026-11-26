//! What is recorded about variables.
//!
//! A module of this folder changes what is recorded: which variables there
//! are, what state each is in, what bonds there are between them, and what
//! may still be brought to each. No module of this folder decides what a
//! variable becomes; a module that makes a variable a whole or refuses it is
//! told which and with what. Each module keeps the statements listed at its
//! top true, and states them in terms it defines there.

pub mod apply;
pub mod ask;
pub mod bond;
pub mod due;
pub mod firing;
pub mod hand_down;
pub mod join;
pub mod part;
pub mod rule;
pub mod settle;
pub mod share;
pub mod store;

#[cfg(test)]
pub(crate) mod toy;

//! Data structures a type solver is built from.
//!
//! Each module of this crate is one data structure. A module keeps the
//! statements listed at its top true, states them in terms it defines there,
//! and uses no other module of this crate.

pub mod components;
pub mod entries;
pub mod ground;
pub mod partition;
pub mod pending;
pub mod relations;

#[cfg(test)]
mod sample;

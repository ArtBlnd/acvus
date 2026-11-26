//! A type solver, built from parts that each keep one statement true.
//!
//! The crate is divided into folders. Each folder says at the top of its
//! `mod.rs` what a module must be to belong to it, and each module says at
//! its own top what it keeps true.

pub mod declared;
pub mod domain;
pub mod graph;
pub mod solve;
pub mod structure;

#[cfg(test)]
mod sample;

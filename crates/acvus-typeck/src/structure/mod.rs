//! Data structures over keys.
//!
//! A module of this folder is one data structure. It issues its own keys,
//! gives no meaning to the values it is handed beyond comparing them where
//! its own statements say so, and uses no other module of this crate. It
//! keeps the statements listed at its top true, and states them in terms it
//! defines there.

pub mod components;
pub mod entries;
pub mod ground;
pub mod once;
pub mod partition;
pub mod pending;
pub mod relations;
pub mod states;

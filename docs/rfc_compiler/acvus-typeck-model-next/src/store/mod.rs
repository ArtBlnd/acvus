//! Domain-agnostic incremental graph, quotient, occurs-check, and scheduling
//! primitives.
//!
//! Nothing in this module knows about types, heads, domains, scopes, or
//! declarations.

pub mod id;
pub mod occurs;
pub mod scheduler;
pub mod union_find;

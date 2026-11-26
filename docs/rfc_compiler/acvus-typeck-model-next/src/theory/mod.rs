//! Dimensions 2, 3, and 4 of `DEFINITION.md`, decomposed along orthogonal
//! module boundaries:
//! - [`core`]: Dimension 2 (`S1`–`S9`) — pure constraint graph, dual quotients,
//!   3-stage head decision, incremental occurs check, structural propagation,
//!   and strongly connected component resolution.
//! - [`boundary`]: Dimension 3 (`B1`–`B8`) — coercions, declared conversions,
//!   `e?` error propagation, receiver adjustment / auto-dereference, candidate
//!   resolution, and argument grade selection.
//! - [`poly`]: Dimension 4 (`P1`–`P10`) — `TypeVertex` monomorphization,
//!   constrained type schemes, capture guards, recursive binding groups,
//!   declaration validation, and `where` requirements.
//! - [`solve`]: Unified external rule table and [`solve::Solver`] driver.

pub mod boundary;
pub mod core;
pub mod poly;
pub mod solve;

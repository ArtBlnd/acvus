//! Dimension 3 (`B1`–`B8`): Assignability, builtin coercions, declared
//! conversions, `e?` error propagation, receiver reference adjustment and
//! auto-dereference, candidate resolution, and argument grade selection.

pub mod autoderef;
pub mod call;
pub mod coercion;
pub mod conversion;

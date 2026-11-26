//! Dimension 4 (`P1`–`P10`): Monomorphization of `TypeVertex`, constrained type
//! schemes and capture dependencies, recursive binding group sharing, boundary
//! declaration validation, body-only `_` solving, and `where` requirements.

pub mod decl;
pub mod monomorph;
pub mod scheme;
pub mod where_check;

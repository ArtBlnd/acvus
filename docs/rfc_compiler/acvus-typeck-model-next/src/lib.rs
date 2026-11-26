//! Executable formal model of the Acvus type system (`DEFINITION.md`).
//!
//! Organized into four orthogonal layers:
//! - [`store`]: domain-agnostic disjoint-set quotients, incremental occurs-check
//!   graph, and single-edge dependency strongly connected component scheduler.
//! - [`primitive`]: Dimension 1 algebra — type constructors, heads, variances,
//!   domains, lexical scopes, brands, and refusal categories.
//! - [`theory`]: Dimensions 2–5 — constraint graph, 3-stage head decision,
//!   structural propagation, coercions and declared conversions, rank-1
//!   polymorphism, recursive binding groups, body-only `_` solving, `where`
//!   requirements, and refusal attribution.
//! - [`case`]: `a-mir-formality`-style core declaration and expression language,
//!   independent solution verifier, and order-independence checker.

#![forbid(unsafe_code)]

pub mod case;
pub mod primitive;
pub mod store;
pub mod theory;

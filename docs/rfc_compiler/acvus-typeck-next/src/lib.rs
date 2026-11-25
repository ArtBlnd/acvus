//! An executable model of the type system of `DEFINITION.md`: from the
//! text of declarations and a program to the verdict, the types of the
//! named variables, and the place and cause of each rejection.
//!
//! The layers, lowest first. Each names the part of the definition it is.
//!
//! Primitives — a signature and its axioms, nothing below them:
//! - `once`: a value settled at most once (G2).
//! - `order`: heads, their order and join, positions, variance, scopes and
//!   domains (§3, T1–T6).
//! - `graph`: vertices, relations that are only added, and the two
//!   quotients (§4.1, S1–S3).
//! - `choice`: an alternative that was settled on (G4).
//! - `cycle`: the strongly connected components of a graph whose edges
//!   only arrive, kept as they arrive (S7).
//!
//! Structure, defined over the primitives:
//! - `assign`: assignability over terms — exact, coercion, conversion
//!   (§5.1, B1, B2, and the condition of B7-2).
//! - `ir`: a body as a constrained type scheme and its partition (§6.2, P2).
//! - `solve`: the three properties, their dependencies and the decision
//!   of one vertex (§4.2–§4.3, S4–S6); the loop that takes one settled
//!   step at a time (G3).
//! - `effects`: where a pending rule can still record (S3-3, S5-1, P4).
//! - `quotient`: the occurs check and the judgment of dependency
//!   components (S7, S9).
//!
//! Detail, the rules themselves:
//! - `rules` reads and settles on an alternative; `apply` records (§5.2,
//!   §5.3, §6.1–§6.3: B3–B8, S8, P1, P3–P5, P10).
//! - `decl`: what is declared and the limits on declarations (P6, P8, P9).
//! - `lower`: program text to bodies; `check`: the order of solves (P7)
//!   and the report; `reject`: §7.
//! - `syntax` (a LALRPOP grammar), `ast`: the surface, which the definition
//!   does not define.
//! - `trace`: what a solve did, in order, for a reader; the `trace` binary
//!   prints it.

pub mod apply;
pub mod assign;
pub mod ast;
pub mod check;
pub mod choice;
pub mod cycle;
pub mod decl;
pub mod effects;
pub mod graph;
pub mod ir;
pub mod lower;
pub mod once;
pub mod order;
pub mod quotient;
pub mod reject;
pub mod rules;
pub mod schedule;
pub mod solve;
pub mod syntax;
pub mod trace;

pub use check::{Report, check, check_traced, check_with};
pub use reject::{Cause, Rejection};

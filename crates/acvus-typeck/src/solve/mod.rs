//! What is judged of vertices.
//!
//! A module of this folder says something of a vertex that depends on
//! nothing more being recorded: that what it reads has all arrived, what its
//! decision is, that it has no shared constructor, that it cannot take a value.
//! Such a statement is made only where what is recorded shows that nothing
//! that could change it can still arrive. A module of this folder records
//! nothing itself; it changes what is recorded only through the operations
//! of the modules that record. Each module keeps the statements listed at
//! its top true, and states them in terms it defines there.

pub mod classes;
pub mod judge;
pub mod knots;
pub mod poll;
pub mod ready;
pub mod rings;
pub mod run;

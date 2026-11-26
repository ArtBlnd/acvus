//! What is judged of vertices.
//!
//! A module of this folder says something of a vertex that depends on
//! nothing more being recorded: that what it reads has all arrived, what
//! value it takes, that it has no shared constructor, that it is on a cycle
//! for which there is no answer. Such a statement is made only where what
//! is recorded shows that nothing that could change it can still arrive. A
//! module of this folder records nothing itself; it changes what is
//! recorded only through the operations of the modules that record.
//!
//! No module of this folder says that something is wrong with a value, a
//! relation or a rule. The one thing found here that is not a value is a
//! cycle: there the solve stops, and nothing is recorded of it. Each module keeps the statements listed at
//! its top true, and states them in terms it defines there.

pub mod classes;
pub mod cycle;
pub mod judge;
pub mod knots;
pub mod poll;
pub mod ready;
pub mod rings;
pub mod run;

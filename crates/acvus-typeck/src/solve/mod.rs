//! What is judged of variables.
//!
//! A module of this folder says something of a variable that depends on
//! nothing more being recorded: that what it reads has all arrived, what it
//! becomes, that it has no shared category, that it cannot take a value.
//! Such a statement is made only where what is recorded shows that nothing
//! that could change it can still arrive. A module of this folder records
//! nothing itself; it changes what is recorded only through the operations
//! of the modules that record. Each module keeps the statements listed at
//! its top true, and states them in terms it defines there.

pub mod absent;
pub mod contract;
pub mod poll;
pub mod ready;
pub mod run;
pub mod shape;
pub mod stuck;

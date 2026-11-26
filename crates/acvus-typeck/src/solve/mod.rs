//! What is judged of vertices.
//!
//! A module of this folder says something that depends on nothing more
//! being recorded, and says it only where what is recorded shows that
//! nothing that could change it can still arrive. A module of this folder
//! records nothing itself; it changes what is recorded only through the
//! operations of the modules that record.
//!
//! No module of this folder says that something is wrong with a value, a
//! relation or a rule. Each module keeps the statements listed at its top
//! true, and states them in terms it defines there.
//!
//! There is one module: it asks a rule what it does next. Nothing here
//! decides a vertex, makes two vertices one, or says that a vertex has no
//! shared constructor.

pub mod poll;

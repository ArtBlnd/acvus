//! The front end of Acvus: what is between a unit's syntax (`acvus_ast`) and
//! its MIR module (`acvus_mir`).
//!
//! A unit is read into a graph of the type system (`acvus_typeck`), the
//! solver solves the graph, and the unit is lowered to a MIR module by
//! asking the solved graph: lowering decides nothing that the graph does
//! not answer. Nothing of it is written yet.

//! Layer 4: `a-mir-formality`-style core declaration and expression case
//! language, lowering, independent invariant checker, and `G3` order
//! independence verifier.

pub mod ast;
pub mod lower;
pub mod parse;
pub mod verify;

pub use lower::{CaseOutcome, run_case, run_case_str};
pub use parse::parse_case;
pub use verify::{CheckReport, check_case_str};

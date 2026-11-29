//! The types of Acvus: what the type system that is put on the solver is
//! made of.

mod context;
mod exact;
mod indexed;
mod type_error;

pub use context::{Context, NameSetId};
pub use exact::{Exact, Scalar};
pub use indexed::{Indexed, Mutability};
pub use type_error::TypeError;

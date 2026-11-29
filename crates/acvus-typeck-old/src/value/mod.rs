//! The values the Acvus type system gives the solver.

mod context;
mod decide;
mod decided;
mod domain;
mod exact;
mod failure;
mod indexed;
mod type_error;

pub use context::{Context, NameSetId};
pub use decided::Decided;
pub use domain::Domain;
pub use exact::{Exact, Scalar};
pub use failure::{Failure, FailureId};
pub use indexed::{Indexed, Mutability};
pub use type_error::TypeError;

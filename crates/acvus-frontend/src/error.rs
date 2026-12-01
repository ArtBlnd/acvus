//! What the front end finds wrong of a unit as it draws it, before anything
//! is solved.

use acvus_ast::Span;
use acvus_utils::QualifiedRef;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A name that is no binding in scope, and that nothing the unit sees
    /// stands at.
    Unresolved { name: QualifiedRef, span: Span },
    /// A construct the front end does not draw yet: what it is, and where.
    NotYet { construct: &'static str, span: Span },
}

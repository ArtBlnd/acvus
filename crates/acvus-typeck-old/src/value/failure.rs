//! The type of a class whose bounds do not agree.

use super::{Domain, TypeError};
use crate::solver::{ClassId, KnownId};

acvus_utils::declare_unordered_local_id!(pub FailureId);

/// The type a class is decided to when its bounds do not agree: why they
/// do not, and everything the class was.
///
/// Taking the quotient of a class lets go of its bounds. A class that is
/// decided to any other type needs them no more; a class that failed is
/// explained by nothing else, so the failure holds them. Every bound of the
/// class is here, and not only the ones that were found to disagree.
pub struct Failure {
    error: TypeError,
    below: Vec<ClassId>,
    known: Vec<KnownId>,
    domains: Vec<Domain>,
}

impl Failure {
    /// The failure of a class that was above `below`, held `known`, and was
    /// made in `domains`.
    pub fn new(
        error: TypeError,
        below: Vec<ClassId>,
        known: Vec<KnownId>,
        domains: Vec<Domain>,
    ) -> Self {
        Self {
            error,
            below,
            known,
            domains,
        }
    }

    pub fn error(&self) -> TypeError {
        self.error
    }

    /// The classes that were below the class.
    pub fn below(&self) -> &[ClassId] {
        &self.below
    }

    /// The known types the class held. A known type stays in the graph, and
    /// is read there.
    pub fn known(&self) -> &[KnownId] {
        &self.known
    }

    /// The domains the class and the classes merged into it were made in,
    /// in no order that means anything.
    pub fn domains(&self) -> &[Domain] {
        &self.domains
    }
}

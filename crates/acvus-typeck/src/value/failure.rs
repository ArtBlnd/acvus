//! The type of a class whose bounds do not agree.

use super::{Domain, TypeError};
use crate::solver::{KnownId, NodeId};

acvus_utils::declare_local_id!(pub FailureId);

/// The type a class is decided to when its bounds do not agree: why they
/// do not, and everything the class was.
///
/// Taking the quotient of a class lets go of its bounds. A class that is
/// decided to any other type needs them no more; a class that failed is
/// explained by nothing else, so the failure holds them. Every bound of the
/// class is here, and not only the ones that were found to disagree.
pub struct Failure {
    error: TypeError,
    nodes: Vec<NodeId>,
    known: Vec<KnownId>,
    domains: Vec<Domain>,
}

impl Failure {
    /// The failure of a class that was bounded by `nodes`, merged with
    /// `known`, and made in `domains`.
    pub fn new(
        error: TypeError,
        mut nodes: Vec<NodeId>,
        mut known: Vec<KnownId>,
        domains: Vec<Domain>,
    ) -> Self {
        nodes.sort();
        nodes.dedup();
        known.sort();
        known.dedup();
        Self {
            error,
            nodes,
            known,
            domains,
        }
    }

    pub fn error(&self) -> TypeError {
        self.error
    }

    /// The nodes that bounded the class, each once, in the order of their
    /// ids. A node stays in the graph, and the classes it names are read
    /// there.
    pub fn nodes(&self) -> &[NodeId] {
        &self.nodes
    }

    /// The known types the class had been merged with, each once, in the
    /// order of their ids. A known type stays in the graph, and is read
    /// there.
    pub fn known(&self) -> &[KnownId] {
        &self.known
    }

    /// The domains the class and the classes merged into it were made in,
    /// in no order that means anything.
    pub fn domains(&self) -> &[Domain] {
        &self.domains
    }
}

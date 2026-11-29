//! Why the bounds of a class do not agree.

use super::Domain;

/// One way the bounds of a class do not agree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypeError {
    /// The class is to be in both of two domains that have nothing in
    /// common. Which of the two is named first says nothing.
    DisjointDomains(Domain, Domain),
    /// The class is to be above two types of different constructors.
    DifferentConstructors,
    /// The class holds two known types that are not the same type: it was
    /// written out as one and made one with a class written out as the
    /// other.
    NotOneType,
    /// The class holds a known type, and a type below it is not below that
    /// type.
    NotBelowKnown,
    /// The class is to be in a domain, and what is merged into it or below
    /// it makes it a type that is not in the domain.
    OutsideDomain,
    /// The class holds or is above failures that are not one failure, and
    /// is neither of them.
    SeveralFailures,
}

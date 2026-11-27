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
}

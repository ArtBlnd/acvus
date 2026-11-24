//! Dimension 5 (§7, R1): a rejection names the rule that failed, where it
//! failed, and every input of that rule.

use std::collections::BTreeSet;
use std::fmt;

use crate::graph::Site;

/// One row of the table of R1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Cause {
    /// Written heads conflict, or the lower bounds have no join.
    HeadConflict,
    /// S6 stage 2: the admitted upper bounds are not exactly one head.
    UpperNotUnique,
    /// An empty domain, or a head outside the domain.
    Domain,
    /// A conditional rule has no single alternative.
    NoAlternative,
    /// S7.
    Occurs,
    /// S9-3.
    Deadlock,
    /// B8, B1, B2.
    NotAssignable,
    /// P10.
    Requirement,
    /// P6, P8, P9.
    Declaration,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Rejection {
    pub cause: Cause,
    pub at: BTreeSet<Site>,
    pub because: BTreeSet<Site>,
}

impl Rejection {
    pub fn new<A, B>(cause: Cause, at: A, because: B) -> Self
    where
        A: IntoIterator<Item = Site>,
        B: IntoIterator<Item = Site>,
    {
        Self { cause, at: at.into_iter().collect(), because: because.into_iter().collect() }
    }
}

impl fmt::Display for Rejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let list = |set: &BTreeSet<Site>| set.iter().map(|s| format!("`{s}`")).collect::<Vec<_>>().join(", ");
        write!(f, "{:?} at {} because of {}", self.cause, list(&self.at), list(&self.because))
    }
}

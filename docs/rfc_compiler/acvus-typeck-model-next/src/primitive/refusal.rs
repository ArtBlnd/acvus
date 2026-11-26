//! Dimension 5 refusal taxonomy and full-input attribution (`R1`).

use std::collections::BTreeSet;
use std::fmt;

use super::OriginId;

/// The nine invariant failure categories of `R1` (`DEFINITION.md` §7).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum RefusalKind {
    /// Written head conflict or absence of least upper bound among lower bounds
    /// (`S6` written/Stage 1, `T2`, `S3`).
    HeadConflict,
    /// Valid upper bounds in Stage 2 do not yield a single head (`S6` Stage 2).
    AmbiguousUpperBounds,
    /// Empty domain intersection, head outside domain, or missing default head
    /// in Stage 3 (`T5`, `T6`, `S6`).
    DomainViolation,
    /// Conditional rule has zero valid alternatives or multiple tied
    /// alternatives (`S9-2`, `B5`, `B6`, `B7`, `B8`).
    AmbiguousAlternative,
    /// Strongly connected component in the occurs-check graph contains a child
    /// edge (`S7`).
    OccursCycle,
    /// Dependency strongly connected component deadlock (`S9-3`).
    Deadlock,
    /// Value is not assignable to its target parameter upper bound (`B8`, `B1`,
    /// `B2`, or opaque struct field access outside `impl` `P6-2`).
    Unassignable,
    /// `where` clause requirement is not satisfied at a call or struct
    /// construction (`P10`).
    UnsatisfiedRequirement,
    /// Declaration violates completeness, `struct`-`impl` `where` forwarding,
    /// `where` finiteness, or conversion finiteness (`P6`, `P8`, `P9`, `B2`).
    InvalidDeclaration,
}

impl RefusalKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HeadConflict => "HeadConflict",
            Self::AmbiguousUpperBounds => "AmbiguousUpperBounds",
            Self::DomainViolation => "DomainViolation",
            Self::AmbiguousAlternative => "AmbiguousAlternative",
            Self::OccursCycle => "OccursCycle",
            Self::Deadlock => "Deadlock",
            Self::Unassignable => "Unassignable",
            Self::UnsatisfiedRequirement => "UnsatisfiedRequirement",
            Self::InvalidDeclaration => "InvalidDeclaration",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "HeadConflict" => Some(Self::HeadConflict),
            "AmbiguousUpperBounds" => Some(Self::AmbiguousUpperBounds),
            "DomainViolation" => Some(Self::DomainViolation),
            "AmbiguousAlternative" => Some(Self::AmbiguousAlternative),
            "OccursCycle" => Some(Self::OccursCycle),
            "Deadlock" => Some(Self::Deadlock),
            "Unassignable" => Some(Self::Unassignable),
            "UnsatisfiedRequirement" => Some(Self::UnsatisfiedRequirement),
            "InvalidDeclaration" => Some(Self::InvalidDeclaration),
            _ => None,
        }
    }
}

impl fmt::Display for RefusalKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A local refusal emitted at the failing vertex, call, or declaration, naming
/// every input contributing to the failed rule (`R1`).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Refusal {
    pub kind: RefusalKind,
    pub site: OriginId,
    pub causes: BTreeSet<OriginId>,
    pub detail: String,
}

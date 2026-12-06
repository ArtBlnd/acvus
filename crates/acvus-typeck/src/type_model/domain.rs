//! What is met above a variable, and how two are met.

use super::*;

/// What is met above a variable: how deep in lambdas it is ([`Depth`]). It
/// is what the AST says of a variable drawn in a lambda, and of one a lambda
/// deeper than it reaches; and what is above the part of a generic. What a
/// type of a level may have as its parts is of that level too.
///
/// What a variable may be, as what a literal may be, is no domain: it is a
/// type that is one of several, below the variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Domain {
    depth: Depth,
}

/// How deep in lambdas a variable is, by the variables that met above it.
/// A lambda in no lambda is 1 deep; what is in no lambda is at 0.
///
/// It says what the variable is where it is no one type and no layer is
/// left: a generic of a lambda, a generic with no part, or, in no lambda,
/// the default of what it is one of. And it says whether the variable is in
/// the type of a function: a generic that is in the type of no function of
/// its lambda is said by no use, and is no generic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Depth {
    /// The deepest lambda a generic of the variable may be of: of the
    /// variables that met, the shallowest.
    pub limit: u32,
    /// The deepest lambda a variable that met is drawn in, and 0 where none
    /// of them is drawn in a lambda: where it is not 0, what nothing says of
    /// is a generic, of the lambda `limit` deep.
    pub drawn: u32,
    /// The generic the variable is the part of, where it is the part of
    /// one: where nothing is below it, it is that generic with no part. Of
    /// the generics of the variables that met, the one of the shallowest
    /// lambda.
    pub part_of: Option<Name>,
    /// The shallowest lambda whose function has the variable in its type:
    /// at a place of the function, or a part of what is. None where it is
    /// in the type of no function.
    pub in_type: Option<u32>,
}

impl Depth {
    /// Both: the shallower limit, the deeper lambda drawn in, the generic of
    /// the shallower lambda, and the shallower function it is in the type
    /// of.
    fn met(self, other: Self) -> Self {
        // Of two generics of one lambda, the one whose variable was made
        // first: either is the generic the two are, and it is one of them
        // however they met.
        let part_of = match (self.part_of, other.part_of) {
            (Some(a), Some(b)) => {
                let first = (a.level, a.part.index()) <= (b.level, b.part.index());
                Some(if first { a } else { b })
            }
            (a, b) => a.or(b),
        };
        let in_type = match (self.in_type, other.in_type) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        Self {
            limit: self.limit.min(other.limit),
            drawn: self.drawn.max(other.drawn),
            part_of,
            in_type,
        }
    }
}

impl Domain {
    /// The level the generics of a type in the domain are at most of.
    pub fn level(&self) -> u32 {
        self.depth.limit
    }

    /// How deep in lambdas a variable of the domain is.
    pub fn depth(&self) -> Depth {
        self.depth
    }

    /// The types of generics of a level at most `level`: what a variable a
    /// lambda deeper than it reaches may be, and what its parts may.
    pub fn at_level(level: u32) -> Self {
        let depth = Depth {
            limit: level,
            drawn: 0,
            part_of: None,
            in_type: None,
        };
        Self { depth }
    }

    /// What a variable drawn in the lambda `level` deep may be: any type of
    /// generics of that level at most, and, where nothing says what it is, a
    /// generic of the lambda.
    pub fn in_lambda(level: u32) -> Self {
        let depth = Depth {
            limit: level,
            drawn: level,
            part_of: None,
            in_type: None,
        };
        Self { depth }
    }

    /// What is above the part of the generic `name`.
    pub fn part_of(name: Name) -> Self {
        let depth = Depth {
            limit: name.level,
            drawn: name.level,
            part_of: Some(name),
            in_type: None,
        };
        Self { depth }
    }

    /// What is in the type of the function of the lambda `level` deep, and
    /// says no more: a place of the function, and each part of what is in
    /// its type.
    pub fn in_type(level: u32) -> Self {
        let depth = Depth {
            limit: u32::MAX,
            drawn: 0,
            part_of: None,
            in_type: Some(level),
        };
        Self { depth }
    }
}

impl<S> SemiLatticeMeet<Lift<S>> for Domain
where
    S: TypeSystem,
{
    fn meet(self, other: &Self, (): &()) -> Self {
        meet_of(self, other)
    }
}

/// The meet of two domains: of both depths.
pub(super) fn meet_of(this: Domain, other: &Domain) -> Domain {
    Domain {
        depth: this.depth.met(other.depth),
    }
}

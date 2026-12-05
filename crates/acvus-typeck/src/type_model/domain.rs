//! What is met above a variable, and how two are met.

use std::fmt;

use super::*;

/// What is met above a variable: the heads it may be (`INITIAL_DESIGN.md`
/// T5).
///
/// `!` is below every type, and is within every domain but `Empty`.
pub enum Domain<S>
where
    S: TypeSystem,
{
    /// Any head.
    Any,
    /// The heads of the constructors in this range.
    Range(RangeOf<S>),
    /// No head.
    Empty,
    /// The heads of the domain, of a variable this deep in lambdas
    /// ([`Depth`]): what the AST says of a variable drawn in a lambda, and
    /// of one a lambda deeper than it reaches; and what is above the part
    /// of a generic. What a type of a level may have as
    /// its parts is of that level too. Never of `Empty`, and never of
    /// another `AtLevel`.
    AtLevel(Box<Domain<S>>, Depth),
}

/// How deep in lambdas a variable is, by the variables that met above it.
/// A lambda in no lambda is 1 deep; what is in no lambda is at 0.
///
/// It says what the variable is where nothing is below it and no layer is
/// left: the default of the domain, a generic of a lambda, or a generic with
/// no part.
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
}

impl Depth {
    /// Both: the shallower limit, the deeper lambda drawn in, and the
    /// generic of the shallower lambda.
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
        Self {
            limit: self.limit.min(other.limit),
            drawn: self.drawn.max(other.drawn),
            part_of,
        }
    }
}

impl<S> Domain<S>
where
    S: TypeSystem,
{
    /// The domain apart from its level.
    pub fn inner(&self) -> &Domain<S> {
        match self {
            Self::AtLevel(inner, _) => inner,
            other => other,
        }
    }

    /// The level the generics of a type in the domain are at most of.
    pub fn level(&self) -> Option<u32> {
        self.depth().map(|depth| depth.limit)
    }

    /// How deep in lambdas a variable of the domain is, where it says.
    pub fn depth(&self) -> Option<Depth> {
        match self {
            Self::AtLevel(_, depth) => Some(*depth),
            _ => None,
        }
    }

    /// The types of generics of a level at most `level`: what a variable a
    /// lambda deeper than it reaches may be, and what its parts may.
    pub fn at_level(level: u32) -> Self {
        let depth = Depth {
            limit: level,
            drawn: 0,
            part_of: None,
        };
        Self::AtLevel(Box::new(Self::Any), depth)
    }

    /// What a variable drawn in the lambda `level` deep may be: any type of
    /// generics of that level at most, and, where nothing says what it is, a
    /// generic of the lambda.
    pub fn in_lambda(level: u32) -> Self {
        let depth = Depth {
            limit: level,
            drawn: level,
            part_of: None,
        };
        Self::AtLevel(Box::new(Self::Any), depth)
    }

    /// What is above the part of the generic `name`: `domain`, which the
    /// generic met. `Empty` where `domain` is.
    pub fn part_of(name: Name, domain: Self) -> Self {
        let depth = Depth {
            limit: name.level,
            drawn: name.level,
            part_of: Some(name),
        };
        leveled(domain, depth)
    }
}

/// `inner` at `depth`: `Empty` where `inner` is.
fn leveled<S>(inner: Domain<S>, depth: Depth) -> Domain<S>
where
    S: TypeSystem,
{
    match inner {
        Domain::Empty => Domain::Empty,
        inner => Domain::AtLevel(Box::new(inner), depth),
    }
}

impl<S> Clone for Domain<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Any => Self::Any,
            Self::Range(range) => Self::Range(range.clone()),
            Self::Empty => Self::Empty,
            Self::AtLevel(inner, depth) => Self::AtLevel(inner.clone(), *depth),
        }
    }
}

impl<S> PartialEq for Domain<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Any, Self::Any) | (Self::Empty, Self::Empty) => true,
            (Self::Range(a), Self::Range(b)) => a == b,
            (Self::AtLevel(a, l), Self::AtLevel(b, m)) => a == b && l == m,
            _ => false,
        }
    }
}

impl<S> fmt::Debug for Domain<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Any => f.write_str("Any"),
            Self::Range(range) => f.debug_tuple("Range").field(range).finish(),
            Self::Empty => f.write_str("Empty"),
            Self::AtLevel(inner, depth) => {
                f.debug_tuple("AtLevel").field(inner).field(depth).finish()
            }
        }
    }
}

impl<S> SemiLatticeMeet<Lift<S>> for Domain<S>
where
    S: TypeSystem,
{
    fn meet(self, other: &Self, (): &()) -> Self {
        meet_of(self, other)
    }
}

/// The meet of two domains. It draws nothing, so what is met is a function
/// of the two alone.
pub(super) fn meet_of<S>(this: Domain<S>, other: &Domain<S>) -> Domain<S>
where
    S: TypeSystem,
{
    match (this, other) {
        (Domain::Any, other) => other.clone(),
        (this, Domain::Any) => this,
        (Domain::Empty, _) | (_, Domain::Empty) => Domain::Empty,
        (Domain::AtLevel(inner, depth), Domain::AtLevel(other, also)) => {
            leveled(meet_of(*inner, other), depth.met(*also))
        }
        (Domain::AtLevel(inner, depth), other) => leveled(meet_of(*inner, other), depth),
        (this, Domain::AtLevel(other, depth)) => leveled(meet_of(this, other), *depth),
        (Domain::Range(a), Domain::Range(b)) => a.meet(b).map_or(Domain::Empty, Domain::Range),
    }
}

/// Whether the head of `quotient` is within `domain`: each layer of it of a
/// constructor of the range. What generics are joined with it is not looked
/// at.
pub(super) fn is_within<S>(quotient: &Quotient<S>, domain: &Domain<S>) -> bool
where
    S: TypeSystem,
{
    if let Domain::AtLevel(inner, _) = domain {
        return is_within(quotient, inner);
    }
    if *domain == Domain::Empty || quotient.is_error() {
        return false;
    }
    if *domain == Domain::Any || quotient.is_never() {
        return true;
    }
    let layers = quotient.head_layers();
    !layers.is_empty()
        && layers.into_iter().all(|layer| match domain {
            Domain::Range(range) => range.contains(&layer.constructor),
            _ => false,
        })
}

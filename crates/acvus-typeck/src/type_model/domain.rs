//! What is met above a variable, and how two are met.

use std::fmt;

use super::*;

/// What is met above a variable: the heads it may be (`INITIAL_DESIGN.md`
/// T5).
///
/// `!` is the head of a variable with nothing that says what it is, and is
/// in no domain but `Any` and `Bottom`. So the domains of two constructors
/// have no head in common: they meet at `Empty`, and the variable is the
/// error, as it is where they are decided at once.
pub enum Domain<S>
where
    S: TypeSystem,
{
    /// Any head.
    Any,
    /// The heads of the constructors in this range.
    Range(RangeOf<S>),
    /// The heads of this layer's constructor at an index below its.
    Within(Layer<S>),
    /// `!` alone: what a variable below a variable decided as `!` may be.
    Bottom,
    /// No head.
    Empty,
    /// The heads of the domain, of which the where clauses hold too, and
    /// whose generics are of a level at most the level, where there is one:
    /// the types a variable of that level may be, which the AST says of a
    /// variable a lambda deeper than it reaches. What a type of a level may
    /// have as its parts is of that level too. Never without a clause or a
    /// level, never of `Empty`, and never of another `Where`.
    Where(Box<Domain<S>>, Vec<Clause<S>>, Option<u32>),
}

impl<S> Domain<S>
where
    S: TypeSystem,
{
    /// The domain apart from its where clauses and level, and the clauses.
    pub fn split(&self) -> (&Domain<S>, &[Clause<S>]) {
        match self {
            Self::Where(inner, clauses, _) => (inner, clauses),
            other => (other, &[]),
        }
    }

    /// The level the generics of a type in the domain are at most of.
    pub fn level(&self) -> Option<u32> {
        match self {
            Self::Where(_, _, level) => *level,
            _ => None,
        }
    }

    /// The types of generics of a level at most `level`.
    pub fn at_level(level: u32) -> Self {
        Self::Where(Box::new(Self::Any), Vec::new(), Some(level))
    }
}

/// `inner` with `clauses` and `level`: `inner` where there are neither, and
/// `Empty` where `inner` is.
pub(super) fn with_conditions<S>(
    inner: Domain<S>,
    clauses: Vec<Clause<S>>,
    level: Option<u32>,
) -> Domain<S>
where
    S: TypeSystem,
{
    match inner {
        Domain::Empty => Domain::Empty,
        inner if clauses.is_empty() && level.is_none() => inner,
        inner => Domain::Where(Box::new(inner), clauses, level),
    }
}

/// The shallower of two levels.
fn shallower(a: Option<u32>, b: Option<u32>) -> Option<u32> {
    match (a, b) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, None) => a,
        (None, b) => b,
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
            Self::Within(layer) => Self::Within(layer.clone()),
            Self::Bottom => Self::Bottom,
            Self::Empty => Self::Empty,
            Self::Where(inner, clauses, level) => {
                Self::Where(inner.clone(), clauses.clone(), *level)
            }
        }
    }
}

impl<S> PartialEq for Domain<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Any, Self::Any) | (Self::Bottom, Self::Bottom) | (Self::Empty, Self::Empty) => {
                true
            }
            (Self::Range(a), Self::Range(b)) => a == b,
            (Self::Within(a), Self::Within(b)) => a == b,
            (Self::Where(a, x, l), Self::Where(b, y, m)) => a == b && x == y && l == m,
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
            Self::Within(layer) => f.debug_tuple("Within").field(layer).finish(),
            Self::Bottom => f.write_str("Bottom"),
            Self::Empty => f.write_str("Empty"),
            Self::Where(inner, clauses, level) => f
                .debug_tuple("Where")
                .field(inner)
                .field(clauses)
                .field(level)
                .finish(),
        }
    }
}

impl<S> SemiLatticeMeet<Lift<S>> for Domain<S>
where
    S: TypeSystem,
{
    fn meet<D>(self, other: &Self, _draw: &mut D, (): &()) -> Self
    where
        D: Draw<Lift<S>>,
    {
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
        // Where clauses are kept, all of them: they hold together. Of two
        // levels, the shallower.
        (Domain::Where(inner, mut clauses, level), Domain::Where(other, more, also)) => {
            clauses.extend(more.iter().cloned());
            with_conditions(meet_of(*inner, other), clauses, shallower(level, *also))
        }
        (Domain::Where(inner, clauses, level), other) => {
            with_conditions(meet_of(*inner, other), clauses, level)
        }
        (this, Domain::Where(other, clauses, level)) => {
            with_conditions(meet_of(this, other), clauses.clone(), *level)
        }
        (Domain::Bottom, Domain::Bottom) => Domain::Bottom,
        (Domain::Bottom, Domain::Within(_) | Domain::Range(_))
        | (Domain::Within(_) | Domain::Range(_), Domain::Bottom) => Domain::Empty,
        (Domain::Range(a), Domain::Range(b)) => a.meet(b).map_or(Domain::Empty, Domain::Range),
        (Domain::Range(range), Domain::Within(layer)) => range_within(&range, layer),
        (Domain::Within(layer), Domain::Range(range)) => range_within(range, &layer),
        (Domain::Within(a), Domain::Within(b)) if a.constructor == b.constructor => {
            let index = a.constructor.meet(&a.index, &b.index);
            let mut places = a.places;
            places.retain(|place, _| b.places.contains_key(place));
            for (place, vars) in &mut places {
                vars.extend(&b.places[place]);
            }
            Domain::Within(Layer {
                constructor: a.constructor,
                index,
                places,
            })
        }
        (Domain::Within(_), Domain::Within(_)) => Domain::Empty,
    }
}

/// Whether `quotient`, a type with no generic, is within `domain`.
pub(super) fn is_within<S>(quotient: &Quotient<S>, domain: &Domain<S>) -> bool
where
    S: TypeSystem,
{
    match (quotient, domain) {
        (quotient, Domain::Where(inner, _, _)) => is_within(quotient, inner),
        (_, Domain::Empty) | (Quotient::Error, _) => false,
        (_, Domain::Any) | (Quotient::Never, _) => true,
        (Quotient::Is(layer), Domain::Range(range)) => range.contains(&layer.constructor),
        (Quotient::Is(layer), Domain::Within(upper)) => layer.is_below(upper),
        (
            Quotient::Is(_) | Quotient::Generic(_) | Quotient::Forall(_) | Quotient::Boundary(_),
            _,
        ) => false,
    }
}

/// What is in `range` and below `layer`: the layer, where the range has its
/// constructor, since a range has every index of a constructor or none.
fn range_within<S>(range: &RangeOf<S>, layer: &Layer<S>) -> Domain<S>
where
    S: TypeSystem,
{
    if range.contains(&layer.constructor) {
        Domain::Within(layer.clone())
    } else {
        Domain::Empty
    }
}

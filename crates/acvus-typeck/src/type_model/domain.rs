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
    /// The heads of the domain whose generics are of a level at most the
    /// level: the types a variable of that level may be, which the AST says
    /// of a variable a lambda deeper than it reaches. What a type of a level
    /// may have as its parts is of that level too. Never of `Empty`, and
    /// never of another `AtLevel`.
    AtLevel(Box<Domain<S>>, u32),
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
        match self {
            Self::AtLevel(_, level) => Some(*level),
            _ => None,
        }
    }

    /// The types of generics of a level at most `level`.
    pub fn at_level(level: u32) -> Self {
        Self::AtLevel(Box::new(Self::Any), level)
    }
}

/// `inner` at `level`: `inner` where there is none, and `Empty` where
/// `inner` is.
fn leveled<S>(inner: Domain<S>, level: u32) -> Domain<S>
where
    S: TypeSystem,
{
    match inner {
        Domain::Empty => Domain::Empty,
        inner => Domain::AtLevel(Box::new(inner), level),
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
            Self::AtLevel(inner, level) => Self::AtLevel(inner.clone(), *level),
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
            Self::Within(layer) => f.debug_tuple("Within").field(layer).finish(),
            Self::Bottom => f.write_str("Bottom"),
            Self::Empty => f.write_str("Empty"),
            Self::AtLevel(inner, level) => {
                f.debug_tuple("AtLevel").field(inner).field(level).finish()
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
        // Of two levels, the shallower.
        (Domain::AtLevel(inner, level), Domain::AtLevel(other, also)) => {
            leveled(meet_of(*inner, other), level.min(*also))
        }
        (Domain::AtLevel(inner, level), other) => leveled(meet_of(*inner, other), level),
        (this, Domain::AtLevel(other, level)) => leveled(meet_of(this, other), *level),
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

/// Whether the head of `quotient` is within `domain`: each layer of it of a
/// constructor of the range, or below the layer, of its constructor at an
/// index below it. What generics are joined with it is not looked at.
pub(super) fn is_within<S>(quotient: &Quotient<S>, domain: &Domain<S>) -> bool
where
    S: TypeSystem,
{
    if let Domain::AtLevel(inner, _) = domain {
        return is_within(quotient, inner);
    }
    if *domain == Domain::Empty || *quotient == Quotient::Error {
        return false;
    }
    if *domain == Domain::Any || quotient.is_never() {
        return true;
    }
    let layers = quotient.head_layers();
    !layers.is_empty()
        && layers.into_iter().all(|layer| match domain {
            Domain::Range(range) => range.contains(&layer.constructor),
            Domain::Within(upper) => layer.is_below(upper),
            _ => false,
        })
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

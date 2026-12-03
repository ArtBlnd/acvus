//! The atoms of a normal form: types that are joined and never compared
//! with another type until what they stand for is given.

use std::fmt;

use super::*;

/// A call of a function whose candidates are known by name, as the AST
/// labels it: one label for each call it draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::type_model) struct Site(pub u32);

/// What of a call a projection is the type of: what the call gives, or what
/// it takes at a position it does not read (a literal operand).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(in crate::type_model) enum Output {
    Result,
    At(usize),
}

/// A type that is not known yet and is not to be compared with others: a
/// generic, or the type a where clause gives where what it reads does not
/// yet say which candidate holds.
pub(in crate::type_model) enum Atom<S>
where
    S: TypeSystem,
{
    Name(Name),
    Projection(Projection<S>),
}

/// The type the candidate chosen at `site` gives as `output`, where the
/// operands read at each position are the types `reads`: a type-level
/// function applied to them, defined where some candidate holds of them.
pub(in crate::type_model) struct Projection<S>
where
    S: TypeSystem,
{
    site: Site,
    output: Output,
    /// In the order of the positions, each once.
    reads: Vec<(usize, Normal<S>)>,
}

impl<S> Projection<S>
where
    S: TypeSystem,
{
    /// The projection of `site` as `output`, of what is read at each
    /// position. A position read twice is read as the first of what it is
    /// given: the AST reads each position once.
    pub(in crate::type_model) fn new<I>(site: Site, output: Output, reads: I) -> Self
    where
        I: IntoIterator<Item = (usize, Normal<S>)>,
    {
        let mut ordered: Vec<(usize, Normal<S>)> = Vec::new();
        for (position, read) in reads {
            if !ordered.iter().any(|(at, _)| *at == position) {
                ordered.push((position, read));
            }
        }
        ordered.sort_by_key(|(position, _)| *position);
        Self {
            site,
            output,
            reads: ordered,
        }
    }
}

impl<S> Clone for Atom<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Name(name) => Self::Name(*name),
            Self::Projection(projection) => Self::Projection(projection.clone()),
        }
    }
}

impl<S> PartialEq for Atom<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Name(a), Self::Name(b)) => a == b,
            (Self::Projection(a), Self::Projection(b)) => a == b,
            _ => false,
        }
    }
}

impl<S> Clone for Projection<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            site: self.site,
            output: self.output,
            reads: self.reads.clone(),
        }
    }
}

impl<S> PartialEq for Projection<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.site == other.site && self.output == other.output && self.reads == other.reads
    }
}

impl<S> fmt::Debug for Atom<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name(name) => write!(f, "T{}", name.id),
            Self::Projection(projection) => write!(
                f,
                "proj({:?}, {:?}, {:?})",
                projection.site, projection.output, projection.reads
            ),
        }
    }
}

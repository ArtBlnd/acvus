//! What is no type: everything that met to make it, as it is.

use std::fmt;

use super::*;

/// What is no type. It is not made one value: it has what met in it, each
/// head by its constructor and what each generic is within, the reasons a
/// check or a rule gave, and the variables it was made of. What it shows is
/// read as it is: two heads are types of two constructors, a generic within
/// no type has bounds that do not meet.
///
/// Each of these is joined as it is in a type, and no join of two of them
/// fails, so what is no type is one value in whatever order it was joined.
pub struct Broken<S>
where
    S: TypeSystem,
{
    reasons: Set<Reason>,
    names: Set<Name>,
    /// Each of one constructor, and no two of the same; none is `!`.
    heads: Vec<Head<S>>,
    bounds: Bounds<S>,
    by: Vars,
}

impl<S> Broken<S>
where
    S: TypeSystem,
{
    /// What is no type for `reason` alone.
    pub(super) fn of_reason(reason: Reason) -> Self {
        Self {
            reasons: Set::one(reason),
            names: Set::new(),
            heads: Vec::new(),
            bounds: Bounds::none(),
            by: Vars::default(),
        }
    }

    /// These three, which are no type together.
    pub(super) fn of(names: Set<Name>, head: &Head<S>, bounds: Bounds<S>) -> Self {
        Self {
            reasons: Set::new(),
            names,
            heads: with_head(Vec::new(), head),
            bounds,
            by: Vars::default(),
        }
    }

    /// This with these three joined.
    pub(super) fn with(mut self, names: &Set<Name>, head: &Head<S>, bounds: &Bounds<S>) -> Self {
        self.names = self.names.union(names);
        self.heads = with_head(self.heads, head);
        self.bounds = self.bounds.join(bounds);
        self
    }

    /// Both.
    pub(super) fn join(mut self, other: &Self) -> Self {
        self.reasons = self.reasons.union(&other.reasons);
        self.by.extend(&other.by);
        other
            .heads
            .iter()
            .fold(self, |joined, head| {
                joined.with(&Set::new(), head, &Bounds::none())
            })
            .with(&other.names, &Head::Bottom, &other.bounds)
    }

    /// This, made of the variables `by`: each reason of a check is by them.
    pub(in crate::type_model) fn made_by(&self, by: &Vars) -> Self {
        Self {
            reasons: self.reasons.iter().map(|reason| reason.by(by)).collect(),
            names: self.names.clone(),
            heads: self.heads.clone(),
            bounds: self.bounds.clone(),
            by: by.clone(),
        }
    }

    /// The reasons a check or a rule gave.
    pub fn reasons(&self) -> impl Iterator<Item = &Reason> + '_ {
        self.reasons.iter()
    }

    /// The heads that met, each of one constructor: two or more are types
    /// that do not join.
    pub fn heads(&self) -> &[Head<S>] {
        &self.heads
    }

    /// The generics that are within no type: their bounds do not meet.
    pub fn unmet(&self) -> Vec<Name> {
        self.bounds.empty()
    }

    /// The variables this was made of.
    pub fn by(&self) -> &Vars {
        &self.by
    }
}

/// `heads` with `head` joined: with the one of its constructor, where there
/// is one, and beside them otherwise. `!` is none.
fn with_head<S>(mut heads: Vec<Head<S>>, head: &Head<S>) -> Vec<Head<S>>
where
    S: TypeSystem,
{
    if matches!(head, Head::Bottom) {
        return heads;
    }
    for at in &mut heads {
        if let Some(joined) = at.clone().join(head) {
            *at = joined;
            return heads;
        }
    }
    heads.push(head.clone());
    heads
}

impl<S> Clone for Broken<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            reasons: self.reasons.clone(),
            names: self.names.clone(),
            heads: self.heads.clone(),
            bounds: self.bounds.clone(),
            by: self.by.clone(),
        }
    }
}

impl<S> PartialEq for Broken<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.reasons == other.reasons
            && self.names == other.names
            && self.heads.len() == other.heads.len()
            && self.heads.iter().all(|head| other.heads.contains(head))
            && self.bounds == other.bounds
            && self.by == other.by
    }
}

impl<S> fmt::Debug for Broken<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Error")
            .field("reasons", &self.reasons)
            .field("names", &self.names)
            .field("heads", &self.heads)
            .field("bounds", &self.bounds)
            .field("by", &self.by)
            .finish()
    }
}

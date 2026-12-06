//! What is no type: everything that met to make it, as it is.

use std::fmt;

use super::*;

/// What is no type. It is not made one value: it has what met in it, each
/// head by its constructor, the reasons a check or a rule gave, and the
/// variables it was made of. What it shows is read as it is: two heads are
/// types of two constructors.
///
/// Each of these is joined as it is in a type, and no join of two of them
/// fails, so what is no type is one value in whatever order it was joined,
/// but for what is one of several: that leaves the cases a type it met left,
/// so which heads met in the error is by which type it met first. That it is
/// the error is by no order.
pub struct Broken<S>
where
    S: TypeSystem,
{
    reasons: Set<Reason>,
    names: Set<Name>,
    /// Each of one constructor, and no two of the same; none is `!`.
    heads: Vec<Head<S>>,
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
            by: Vars::default(),
        }
    }

    /// These two, which are no type together.
    pub(super) fn of(names: Set<Name>, head: &Head<S>) -> Self {
        Self {
            reasons: Set::new(),
            names,
            heads: with_head(Vec::new(), head),
            by: Vars::default(),
        }
    }

    /// This with these two joined.
    pub(super) fn with(mut self, names: &Set<Name>, head: &Head<S>) -> Self {
        self.names = self.names.union(names);
        self.heads = with_head(self.heads, head);
        self
    }

    /// Both.
    pub(super) fn join(mut self, other: &Self) -> Self {
        self.reasons = self.reasons.union(&other.reasons);
        self.by.extend(&other.by);
        other
            .heads
            .iter()
            .fold(self, |joined, head| joined.with(&Set::new(), head))
            .with(&other.names, &Head::Bottom)
    }

    /// This, made of the variables `by`: each reason of a check is by them.
    pub(in crate::type_model) fn made_by(&self, by: &Vars) -> Self {
        Self {
            reasons: self.reasons.iter().map(|reason| reason.by(by)).collect(),
            names: self.names.clone(),
            heads: self.heads.clone(),
            by: by.clone(),
        }
    }

    /// The reasons a check or a rule gave.
    pub fn reasons(&self) -> impl Iterator<Item = &Reason> + '_ {
        self.reasons.iter()
    }

    /// The heads that met, each of one constructor: two or more are types
    /// that do not join.
    #[cfg(test)]
    pub fn heads(&self) -> &[Head<S>] {
        &self.heads
    }

    /// What met, each as a type: a layer, or one of several.
    pub fn met(&self) -> Vec<Quotient<S>> {
        let alone = |head: &Head<S>| {
            Quotient::Is(Form {
                names: Set::new(),
                head: head.clone(),
            })
        };
        self.heads.iter().map(alone).collect()
    }

    /// The variables this was made of.
    pub fn by(&self) -> &Vars {
        &self.by
    }
}

/// `heads` with `head` joined: with each of them it is joined with, and
/// beside them where it is joined with none. `!` is none.
///
/// A layer is joined with the one of its constructor. What is one of
/// several is joined with each head one of its cases is joined with, and
/// leaves the cases that are: so what met is the same whichever of them met
/// first.
fn with_head<S>(heads: Vec<Head<S>>, head: &Head<S>) -> Vec<Head<S>>
where
    S: TypeSystem,
{
    if matches!(head, Head::Bottom) {
        return heads;
    }
    let mut joined: Vec<Head<S>> = Vec::with_capacity(heads.len() + 1);
    let mut is_joined = false;
    for at in heads {
        let with = match at.clone().join(head) {
            Some(with) => {
                is_joined = true;
                with
            }
            None => at,
        };
        if !joined.contains(&with) {
            joined.push(with);
        }
    }
    if !is_joined {
        joined.push(head.clone());
    }
    joined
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
            && self.by == other.by
    }
}

impl<S> fmt::Debug for Broken<S>
where
    S: TypeSystem,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Error")
            .field("reasons", &self.reasons)
            .field("names", &self.names)
            .field("heads", &self.heads)
            .field("by", &self.by)
            .finish()
    }
}

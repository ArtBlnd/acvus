//! What is below a class, by who reads it.
//!
//! A class that is put below another is read there in one of two ways:
//!
//! - as a **lower bound of the value** of the class it is below: `decide` of
//!   that class reads what it is, and waits for its quotient;
//! - as what the class it is below is **instantiated from**: `instantiate`
//!   of that class is given its signature, and waits for that.
//!
//! Which of the two a class is, is said in one place: [`is_value_bound`].
//! Whatever counts or goes through the lower bounds of a value asks through
//! [`Below`], and nothing else looks at what a class below is for. To have
//! every class below count as a lower bound of the value again,
//! [`is_value_bound`] is made to hold of every class, and nothing else
//! changes.

use std::collections::HashSet;

use super::Solver;
use super::class::{ClassState, ClassTable};
use crate::graph::ClassId;
use crate::model::TypeModel;

/// Whether a class in this state is a lower bound of the value of a class it
/// is below.
///
/// A class that a signature is of is not: it is made of what is above it, so
/// what it is below is what it reads, and reads it back only through
/// `instantiate`.
fn is_value_bound<S>(state: &ClassState<S>) -> bool {
    !state.is_generalized()
}

/// The classes below one class, as the value of that class reads them.
pub(super) struct Below<'a, S> {
    classes: &'a ClassTable<S>,
    below: &'a HashSet<ClassId>,
}

// It is two references, whatever `S` is: a derive would ask `S` to be `Copy`.
impl<S> Clone for Below<'_, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<S> Copy for Below<'_, S> {}

impl<'a, S> Below<'a, S> {
    /// `below` are the names of the classes below one class.
    pub(super) fn new(classes: &'a ClassTable<S>, below: &'a HashSet<ClassId>) -> Self {
        Self { classes, below }
    }

    /// The lower bounds of the value.
    pub(super) fn values(self) -> impl Iterator<Item = ClassId> + use<'a, S> {
        let classes = self.classes;
        self.below
            .iter()
            .copied()
            .filter(move |lower| is_value_bound(classes.of(*lower)))
    }

    /// Whether the value has a lower bound.
    pub(super) fn has_value(self) -> bool {
        self.values().next().is_some()
    }

    /// Whether every lower bound of the value has its quotient.
    pub(super) fn is_every_value_decided(self) -> bool {
        let classes = self.classes;
        self.values()
            .all(|lower| classes.of(lower).members().quotient().is_some())
    }
}

impl<S> ClassTable<S> {
    /// Whether `class` is a value that is not decided yet: it has no
    /// quotient, and is what the value of a class above it waits for.
    pub(super) fn is_undecided_value(&self, class: ClassId) -> bool {
        let state = self.of(class);
        state.members().quotient().is_none() && is_value_bound(state)
    }
}

impl<M> Solver<M>
where
    M: TypeModel,
{
    /// What is below `class`, as its value reads it.
    pub(super) fn below(&self, class: ClassId) -> Below<'_, M::Signature> {
        Below::new(&self.classes, self.graph.below(class))
    }
}

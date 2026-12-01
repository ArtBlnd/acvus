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
//! To have every class below count as a lower bound of the value again, it
//! is made to hold of every class, and nothing else changes.
//!
//! What a class waits for of the classes below it is not found by going
//! through them. It is counted: [`BelowCounts`] is kept of each class, one
//! count for each [`Counted`], and is brought up to date wherever a class is
//! put below another, a class loses what is counted of it, or two classes
//! are made one. Those are the three things here that change a count, and
//! nothing outside this module does.

use std::collections::HashSet;

use super::Solver;
use super::class::{ClassState, ClassTable};
use crate::graph::{ClassId, Graph, Merged};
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

/// What is counted, for each class, of the classes below it.
///
/// Each is something a class only ever loses, and that a class made of two
/// has where both had it. So a count never goes up but by a class being put
/// below.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Counted {
    /// It has no signature: an instance of the class above waits for it.
    Unsigned,
    /// It is a lower bound of the value of the class above.
    Value,
    /// It is a lower bound of the value of the class above and has no
    /// quotient: the value of the class above waits for it.
    UndecidedValue,
}

impl Counted {
    const ALL: [Counted; 3] = [Counted::Unsigned, Counted::Value, Counted::UndecidedValue];

    /// Whether it holds of a class in this state.
    fn holds<S>(self, state: &ClassState<S>) -> bool {
        match self {
            Counted::Unsigned => !state.has_signature(),
            Counted::Value => is_value_bound(state),
            Counted::UndecidedValue => {
                is_value_bound(state) && state.members().quotient().is_none()
            }
        }
    }
}

/// How many of the classes below one class each [`Counted`] holds of.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct BelowCounts([usize; Counted::ALL.len()]);

impl BelowCounts {
    pub(super) fn of(&self, counted: Counted) -> usize {
        self.0[counted as usize]
    }

    fn of_mut(&mut self, counted: Counted) -> &mut usize {
        &mut self.0[counted as usize]
    }
}

/// What is counted of one class, as it was at some moment.
pub(super) struct Held([bool; Counted::ALL.len()]);

impl<S> ClassTable<S> {
    /// `lower` was put below `upper`: it is counted there.
    pub(super) fn count_below(&mut self, lower: ClassId, upper: ClassId) {
        for counted in Counted::ALL {
            if counted.holds(self.of(lower)) {
                *self.of_mut(upper).below_counts_mut().of_mut(counted) += 1;
            }
        }
    }

    /// What is counted of `class` now, to be handed to
    /// [`ClassTable::uncount_lost`] once `class` is changed.
    pub(super) fn held(&self, class: ClassId) -> Held {
        Held(Counted::ALL.map(|counted| counted.holds(self.of(class))))
    }

    /// `class` was changed since `held` was taken: whatever it lost is taken
    /// off the counts of every class above it.
    pub(super) fn uncount_lost(&mut self, graph: &Graph, class: ClassId, held: Held) {
        for (counted, held) in Counted::ALL.into_iter().zip(held.0) {
            let holds = counted.holds(self.of(class));
            debug_assert!(held || !holds, "a class only loses what is counted of it");
            if !held || holds {
                continue;
            }
            for upper in graph.above(class) {
                *self.of_mut(*upper).below_counts_mut().of_mut(counted) -= 1;
            }
        }
    }

    /// Changes the state of `class`, and takes whatever it thereby lost off
    /// the counts of every class above it.
    pub(super) fn changing<T, F>(&mut self, graph: &Graph, class: ClassId, change: F) -> T
    where
        F: FnOnce(&mut ClassState<S>) -> T,
    {
        let held = self.held(class);
        let changed = change(self.of_mut(class));
        self.uncount_lost(graph, class, held);
        changed
    }

    /// Brings the counts to what they are once `from` is one class with
    /// `into`, while `graph` and the states are still as before: those of
    /// the classes above either are changed here, and those of the class the
    /// two are made into are returned.
    ///
    /// The class the two are made into has what is counted where both had
    /// it. So:
    ///
    /// - a class above both, where both had it, counted them twice;
    /// - a class above the one that had it, where the other had not, counted
    ///   what is now lost;
    /// - a class below both is below the one class once, and one of the two
    ///   that is below the other is below nothing.
    pub(super) fn counts_once_merged(
        &mut self,
        graph: &Graph,
        Merged { into, from }: Merged,
    ) -> BelowCounts {
        let (above_into, above_from) = (graph.above(into), graph.above(from));
        let (below_into, below_from) = (graph.below(into), graph.below(from));
        let is_neither = |class: &&ClassId| **class != into && **class != from;

        let mut counts = BelowCounts::default();
        for counted in Counted::ALL {
            let (of_into, of_from) = (counted.holds(self.of(into)), counted.holds(self.of(from)));
            let counted_too_often: Vec<ClassId> = match (of_into, of_from) {
                (true, true) => above_from
                    .iter()
                    .filter(|upper| above_into.contains(*upper))
                    .copied()
                    .collect(),
                (true, false) => above_into.iter().filter(is_neither).copied().collect(),
                (false, true) => above_from.iter().filter(is_neither).copied().collect(),
                (false, false) => Vec::new(),
            };
            for upper in counted_too_often {
                *self.of_mut(upper).below_counts_mut().of_mut(counted) -= 1;
            }

            let below_both = below_from
                .iter()
                .filter(|lower| below_into.contains(*lower) && counted.holds(self.of(**lower)))
                .count();
            let below_one_another = usize::from(below_into.contains(&from) && of_from)
                + usize::from(below_from.contains(&into) && of_into);
            let of_both =
                self.of(into).below_counts().of(counted) + self.of(from).below_counts().of(counted);
            *counts.of_mut(counted) = of_both - below_both - below_one_another;
        }
        counts
    }

    /// The counts of `below`, the classes below one class, gone through one
    /// by one: what the counts that are kept are to be.
    pub(super) fn recounted(&self, below: &HashSet<ClassId>) -> BelowCounts {
        let mut counts = BelowCounts::default();
        for lower in below {
            for counted in Counted::ALL {
                if counted.holds(self.of(*lower)) {
                    *counts.of_mut(counted) += 1;
                }
            }
        }
        counts
    }

    /// Whether `class` is a value that is not decided yet: it has no
    /// quotient, and is what the value of a class above it waits for.
    pub(super) fn is_undecided_value(&self, class: ClassId) -> bool {
        Counted::UndecidedValue.holds(self.of(class))
    }
}

/// The classes below one class, as the value of that class reads them.
pub(super) struct Below<'a, S> {
    classes: &'a ClassTable<S>,
    counts: BelowCounts,
    below: &'a HashSet<ClassId>,
}

impl<'a, S> Below<'a, S> {
    /// `below` are the names of the classes below `class`, a name.
    pub(super) fn new(
        classes: &'a ClassTable<S>,
        class: ClassId,
        below: &'a HashSet<ClassId>,
    ) -> Self {
        Self {
            classes,
            counts: *classes.of(class).below_counts(),
            below,
        }
    }

    /// The lower bounds of the value.
    pub(super) fn values(&self) -> impl Iterator<Item = ClassId> + use<'a, S> {
        let classes = self.classes;
        self.below
            .iter()
            .copied()
            .filter(move |lower| is_value_bound(classes.of(*lower)))
    }

    /// Whether the value has a lower bound.
    pub(super) fn has_value(&self) -> bool {
        self.counts.of(Counted::Value) > 0
    }

    /// Whether every lower bound of the value has its quotient.
    pub(super) fn is_every_value_decided(&self) -> bool {
        self.counts.of(Counted::UndecidedValue) == 0
    }
}

impl<M> Solver<M>
where
    M: TypeModel,
{
    /// What is below `class`, as its value reads it.
    pub(super) fn below(&self, class: ClassId) -> Below<'_, M::Signature> {
        Below::new(&self.classes, class, self.graph.below(class))
    }
}

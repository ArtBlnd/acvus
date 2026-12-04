//! What [`TypeModel::decide`] is given: the part of a `bound`-connected
//! component observed so far, and nothing after it.
//!
//! The solver walks a component by layers: a variable is observed once
//! every variable of the component below it is. What the model reads of a
//! variable is what was gathered on it from outside the component, and from
//! the variables of it below that are decided: so nothing that is not
//! observed yet can be read, and a decision is of what is observed alone. A
//! variable of the component that is not observed is not found, and has no
//! quotient, as it is not decided.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;

use super::class::ClassTable;
use crate::graph::{ClassId, Graph};
use crate::model::{Joined, TypeModel};

/// A variable observed and not decided yet, in one step of deciding a
/// component. It lives as long as the step: it is not to be kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Observed<'c> {
    class: ClassId,
    _step: PhantomData<fn(&'c ()) -> &'c ()>,
}

impl Observed<'_> {
    pub(super) fn class(self) -> ClassId {
        self.class
    }
}

/// What is observed of a component, as one step of deciding it reads it.
pub struct Prefix<'c, M>
where
    M: TypeModel,
{
    graph: RefCell<&'c mut Graph>,
    classes: &'c ClassTable<M>,
    /// Observed and not decided, in the order they were observed.
    pending: &'c [ClassId],
    /// Where each class of `pending` is in it.
    position: &'c HashMap<ClassId, usize>,
    is_last: bool,
}

impl<'c, M> Prefix<'c, M>
where
    M: TypeModel,
{
    /// `position` is where each class of `pending` is in it.
    pub(super) fn new(
        graph: &'c mut Graph,
        classes: &'c ClassTable<M>,
        pending: &'c [ClassId],
        position: &'c HashMap<ClassId, usize>,
        is_last: bool,
    ) -> Self {
        debug_assert_eq!(pending.len(), position.len());
        Self {
            graph: RefCell::new(graph),
            classes,
            pending,
            position,
            is_last,
        }
    }

    fn observed(&self, class: ClassId) -> Observed<'c> {
        Observed {
            class,
            _step: PhantomData,
        }
    }

    /// Whether the component has no layer more: the variables not decided
    /// are to be decided here.
    pub fn is_last(&self) -> bool {
        self.is_last
    }

    /// The variables observed and not decided, in the order observed: lower
    /// ones before.
    pub fn undecided(&self) -> impl Iterator<Item = Observed<'c>> + '_ {
        self.pending.iter().map(|class| self.observed(*class))
    }

    /// What was gathered on `variable`: from outside the component, and from
    /// the variables of it below that are decided.
    pub fn joined(&self, variable: Observed<'c>) -> &'c Joined<M> {
        self.classes.of(variable.class).joined()
    }

    /// The variables below `variable` that are observed and not decided.
    pub fn lowers(&self, variable: Observed<'c>) -> Vec<Observed<'c>> {
        self.among_pending(|graph| graph.below(variable.class).clone())
    }

    fn among_pending<F>(&self, of: F) -> Vec<Observed<'c>>
    where
        F: FnOnce(&Graph) -> HashSet<ClassId>,
    {
        let mut graph = self.graph.borrow_mut();
        let ids = of(&graph);
        let mut found = Vec::new();
        for id in ids {
            let class = graph.find(id);
            if self.position.contains_key(&class) && !found.contains(&class) {
                found.push(class);
            }
        }
        found.sort_by_key(|class| self.position[class]);
        found
            .into_iter()
            .map(|class| self.observed(class))
            .collect()
    }

    /// The variable observed and not decided that `id` is of, if it is one.
    pub fn find(&self, id: ClassId) -> Option<Observed<'c>> {
        let class = self.graph.borrow_mut().find(id);
        self.position
            .contains_key(&class)
            .then(|| self.observed(class))
    }

    /// The quotient of `id`, where it is decided: outside the component, or in
    /// it and observed. A variable of the component not observed is not
    /// decided, and has none.
    pub fn quotient(&self, id: ClassId) -> Option<&'c M::Quotient> {
        let class = self.graph.borrow_mut().find(id);
        self.classes.of(class).quotient()
    }
}

/// What is decided, as [`TypeModel::settle`] reads it: the quotient of a
/// variable that is decided, and nothing of one that is not.
pub struct Decided<'a, M>
where
    M: TypeModel,
{
    graph: RefCell<&'a mut Graph>,
    classes: &'a ClassTable<M>,
}

impl<'a, M> Decided<'a, M>
where
    M: TypeModel,
{
    pub(super) fn new(graph: &'a mut Graph, classes: &'a ClassTable<M>) -> Self {
        Self {
            graph: RefCell::new(graph),
            classes,
        }
    }

    /// The quotient of `id`, where it is decided.
    pub fn quotient(&self, id: ClassId) -> Option<&'a M::Quotient> {
        let class = self.graph.borrow_mut().find(id);
        self.classes.of(class).quotient()
    }
}

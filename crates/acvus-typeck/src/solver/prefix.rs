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
//!
//! Which variables are `bound` below a variable is read too, by their ids:
//! each was observed before it, and one that is decided does not change.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;

use super::class::ClassTable;
use crate::graph::{ClassId, Graph};
use crate::model::{Draw, Joined, TypeModel};

/// A variable observed and not decided yet, in one step of deciding a
/// component. It lives as long as the step: it is not to be kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Observed<'c> {
    class: ClassId,
    _step: PhantomData<fn(&'c ()) -> &'c ()>,
}

impl Observed<'_> {
    /// The id that names the variable.
    pub fn id(self) -> ClassId {
        self.class
    }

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
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "read by a model that skips until the last layer; the type model waits for what is above"
        )
    )]
    is_last: bool,
    /// Whether the step is of some classes of a component only (S9).
    is_partial: bool,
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
        is_partial: bool,
    ) -> Self {
        debug_assert_eq!(pending.len(), position.len());
        Self {
            graph: RefCell::new(graph),
            classes,
            pending,
            position,
            is_last,
            is_partial,
        }
    }

    /// The graph, for what the step draws: a variable it makes is an id of
    /// it at once.
    pub(super) fn graph(&self) -> &RefCell<&'c mut Graph> {
        &self.graph
    }

    fn observed(&self, class: ClassId) -> Observed<'c> {
        Observed {
            class,
            _step: PhantomData,
        }
    }

    /// Whether the component has no layer more: the variables not decided
    /// are to be decided here.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "read by a model that skips until the last layer; the type model waits for what is above"
        )
    )]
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

    /// Every variable `bound` below `variable`, decided or not, each once,
    /// by the id that names it, in the order the ids were made. Each was
    /// observed before `variable`, and one that is decided is as it is.
    pub fn below(&self, variable: Observed<'c>) -> Vec<ClassId> {
        let graph = self.graph.borrow();
        let mut below: Vec<ClassId> = graph.below(variable.class).iter().copied().collect();
        below.sort_by_key(|class| class.index());
        below
    }

    /// Whether the step is of some classes of a component only, the lowest
    /// that wait for nothing (S9): the rest of the component waits. No layer
    /// of such a step is the last.
    pub fn is_cut(&self) -> bool {
        self.is_partial
    }

    /// Whether a variable `variable` is `bound` below is neither decided nor
    /// observed yet: what `variable` is is not to be decided by what is above
    /// it. In a step of the lowest classes of a component some class of which
    /// waits (S9), such a one may never be observed.
    pub fn is_unobserved_above(&self, variable: Observed<'c>) -> bool {
        let mut graph = self.graph.borrow_mut();
        let above: Vec<ClassId> = graph.above(variable.class).iter().copied().collect();
        above.into_iter().any(|upper| {
            let upper = graph.find(upper);
            self.classes.is_class(upper)
                && self.classes.of(upper).is_undecided()
                && !self.position.contains_key(&upper)
        })
    }

    /// The variables above `variable` that are decided, each with what it is
    /// decided as, and whether it is below `variable` too, so that the two
    /// are one type. `variable` is decided against each: it is not changed by
    /// what is below it.
    pub fn decided_above(&self, variable: Observed<'c>) -> Vec<(ClassId, &'c M::Quotient, bool)> {
        let mut graph = self.graph.borrow_mut();
        let above: Vec<ClassId> = graph.above(variable.class).iter().copied().collect();
        let below: Vec<ClassId> = graph.below(variable.class).iter().copied().collect();
        let below: Vec<ClassId> = below.into_iter().map(|id| graph.find(id)).collect();
        let mut found: Vec<(ClassId, &'c M::Quotient, bool)> = Vec::new();
        for upper in above {
            let upper = graph.find(upper);
            if !self.classes.is_class(upper) || found.iter().any(|(at, ..)| *at == upper) {
                continue;
            }
            if let Some(quotient) = self.classes.of(upper).quotient() {
                found.push((upper, quotient, below.contains(&upper)));
            }
        }
        found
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
    /// decided, and has none; nor has a variable the step has made.
    pub fn quotient(&self, id: ClassId) -> Option<&'c M::Quotient> {
        let class = self.graph.borrow_mut().find(id);
        if !self.classes.is_class(class) {
            return None;
        }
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

/// What one step of deciding draws ([`TypeModel::decide`]): kept in the
/// order drawn, and drawn once the step is decided. A variable it makes is
/// an id at once, so that it can be put in what is decided.
pub(super) struct Drawn<'p, 'c, M>
where
    M: TypeModel,
{
    graph: &'p RefCell<&'c mut Graph>,
    drawn: Vec<DrawnOne<M>>,
}

/// One thing a step of deciding draws.
pub(super) enum DrawnOne<M>
where
    M: TypeModel,
{
    Variable(ClassId),
    Below(ClassId, M::Quotient),
    Above(ClassId, M::Domain),
    Bound(ClassId, ClassId),
    Gather(M::Mapping, Vec<ClassId>, Vec<ClassId>),
    Settle(M::Demand, Vec<ClassId>, ClassId),
}

impl<'p, 'c, M> Drawn<'p, 'c, M>
where
    M: TypeModel,
{
    pub(super) fn new(prefix: &'p Prefix<'c, M>) -> Self {
        Self {
            graph: prefix.graph(),
            drawn: Vec::new(),
        }
    }

    /// What was drawn, in the order drawn.
    pub(super) fn into_drawn(self) -> Vec<DrawnOne<M>> {
        self.drawn
    }
}

impl<M> Draw<M> for Drawn<'_, '_, M>
where
    M: TypeModel,
{
    fn variable(&mut self) -> ClassId {
        let id = self.graph.borrow_mut().add();
        self.drawn.push(DrawnOne::Variable(id));
        id
    }

    fn below(&mut self, variable: ClassId, quotient: M::Quotient) {
        self.drawn.push(DrawnOne::Below(variable, quotient));
    }

    fn above(&mut self, variable: ClassId, domain: M::Domain) {
        self.drawn.push(DrawnOne::Above(variable, domain));
    }

    fn bound(&mut self, lower: ClassId, upper: ClassId) {
        self.drawn.push(DrawnOne::Bound(lower, upper));
    }

    fn gather<F, O>(&mut self, mapping: M::Mapping, from: F, onto: O)
    where
        F: IntoIterator<Item = ClassId>,
        O: IntoIterator<Item = ClassId>,
    {
        let (from, onto) = (from.into_iter().collect(), onto.into_iter().collect());
        self.drawn.push(DrawnOne::Gather(mapping, from, onto));
    }

    fn settle<F>(&mut self, demand: M::Demand, from: F, onto: ClassId)
    where
        F: IntoIterator<Item = ClassId>,
    {
        let from = from.into_iter().collect();
        self.drawn.push(DrawnOne::Settle(demand, from, onto));
    }
}

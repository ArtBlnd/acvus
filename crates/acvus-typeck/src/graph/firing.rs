//! Firing: the stretch during which the domain acts on one rule, and what is
//! checked of everything recorded in it.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value.
//! - For every vertex there is a kind set of what may still be brought to
//!   it; a kind in it is *pending* at the vertex.
//! - A *relation* between two vertices *brings* a kind set to each of them.
//! - A *rule* is *fired* once: its firing *begins*, the domain records what
//!   it will, and the firing *ends*. At most one firing is under way.
//! - A vertex is *old* in a firing when it was made before the firing
//!   began, and *new* when it was made during it.
//!
//! # Operations
//!
//! - `begin_firing` begins the firing of a deferred rule and gives back what the
//!   domain handed over for it.
//! - `end_firing` ends the firing that is under way.
//! - `check_recorded` is called for each end of every relation that is recorded.
//!
//! # What holds
//!
//! 1. While a firing is under way, a relation is recorded at an old vertex
//!    only if every kind it brings to that vertex is pending there at that
//!    moment.
//! 2. When a firing ends, no kind has become pending at an old vertex
//!    since it began.
//! 3. The holds placed for the rule are live throughout its firing and are
//!    released when it ends, after statement 2 was checked.
//!
//! Statements 1 and 2 are not kept by this module: what the domain records
//! decides them. This module checks them and panics where they fail. Outside
//! a firing nothing is checked.
//!
//! # Panics
//!
//! Statement 1 or statement 2 fails; `begin_firing` is called while a firing is
//! under way, or for a rule that is not deferred; `end_firing` is called while none
//! is.

use crate::domain::Domain;
use crate::graph::store::{RuleId, Store, Vertex};
use crate::structure::pending::Kinds;
use acvus_utils::LocalIdOps;

/// The firing under way: its rule, and how many vertices there were when it
/// began. A vertex is old exactly when its index is below that number.
pub(super) struct Firing {
    rule: RuleId,
    vertices_before: usize,
}

impl<D> Store<D>
where
    D: Domain,
{
    /// Begins the firing of `rule` and gives back what the domain handed
    /// over for it.
    ///
    /// # Panics
    /// A firing is under way, or `rule` is not deferred.
    pub fn begin_firing(&mut self, rule: RuleId) -> D::Rule {
        assert!(self.firing.is_none(), "one rule fires at a time");
        let handed_over = self.start_rule(rule);
        self.firing = Some(Firing {
            rule,
            vertices_before: self.vertex_count(),
        });
        self.pending.watch();
        handed_over
    }

    /// Ends the firing that is under way.
    ///
    /// # Panics
    /// No firing is under way, or a kind became pending at an old vertex
    /// during it.
    pub fn end_firing(&mut self) {
        let Firing {
            rule,
            vertices_before,
        } = self.firing.take().expect("a firing that ends began");
        for (vertex, _) in self.pending.watched() {
            assert!(
                vertex.to_raw() >= vertices_before,
                "a firing makes nothing pending at a vertex that was there before it"
            );
        }
        self.finish_rule(rule);
    }

    /// Checks, when a firing is under way and `vertex` is old in it, that
    /// every kind of `brought` is pending at `vertex`.
    pub(super) fn check_recorded(&self, vertex: Vertex, brought: Kinds) {
        let Some(firing) = &self.firing else {
            return;
        };
        if vertex.to_raw() >= firing.vertices_before {
            return;
        }
        assert!(
            brought.without(self.pending.of(vertex)).is_empty(),
            "a firing records at a vertex only what was pending there"
        );
    }
}

#[cfg(test)]
mod tests {
    use crate::graph::rule::Stage;
    use crate::graph::store::{RelationId, RuleId, Store, Vertex};
    use crate::graph::toy::{Flow, Idle, LOWER, SAME, Toy, UPPER, Value};
    use crate::structure::pending::Kinds;
    use acvus_utils::LocalIdOps;

    /// Two undecided vertices and a rule whose role is `UPPER` at the first.
    fn one_sided() -> (Toy, Store<Toy>, Vertex, Vertex, RuleId) {
        let mut store = Store::<Toy>::new();
        let (source, target) = (store.add_vertex(0), store.add_vertex(0));
        let rule = store.defer_rule(Idle(1), vec![(source, UPPER)]);
        (Toy, store, source, target, rule)
    }

    #[test]
    fn a_firing_records_within_its_roles_and_releases_them_when_it_ends() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let (source, target) = (store.add_vertex(0), store.add_vertex(0));
        let rule = store.defer_rule(Idle(1), vec![(source, UPPER), (target, LOWER)]);
        assert_eq!(store.begin_firing(rule), Idle(1));
        assert_eq!(store.stage(rule), Stage::Firing);
        store.relate(&toy, source, Flow, target);
        // The holds are live until the firing ends.
        assert_eq!(
            (store.pending(source), store.pending(target)),
            (UPPER, LOWER)
        );
        store.end_firing();
        assert_eq!(store.stage(rule), Stage::Done);
        // What stays pending is what the relation brings each end while the
        // other is undecided; the holds of the rule are released.
        assert_eq!(
            (store.pending(source), store.pending(target)),
            (UPPER, LOWER)
        );
        store.record_value(&toy, target, Value::Number);
        assert_eq!(store.pending(source), Kinds::NONE);
    }

    #[test]
    fn a_firing_does_as_it_will_with_vertices_it_makes() {
        let (toy, mut store, source, _, rule) = one_sided();
        store.begin_firing(rule);
        let made = store.add_vertex(0);
        store.relate(&toy, source, Flow, made);
        let boxed = store.add_valued_vertex(&toy, Value::Boxed, vec![(0, made)]);
        store.defer_rule(Idle(2), vec![(made, LOWER.with(SAME)), (boxed, UPPER)]);
        store.end_firing();
        assert_eq!(store.pending(made), LOWER.with(SAME));
    }

    #[test]
    fn a_firing_hands_on_no_more_than_its_role() {
        let (_, mut store, source, _, rule) = one_sided();
        store.begin_firing(rule);
        let next = store.defer_rule(Idle(2), vec![(source, UPPER)]);
        store.end_firing();
        assert_eq!(store.stage(next), Stage::Deferred);
        assert_eq!(store.pending(source), UPPER);
    }

    #[test]
    fn what_a_relation_of_a_firing_hands_down_was_pending_at_the_old_parts() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let (left_part, right_part) = (store.add_vertex(0), store.add_vertex(0));
        let exclusive = Value::Reference(crate::graph::toy::Mode::Exclusive);
        let left = store.add_valued_vertex(&toy, exclusive, vec![(0, left_part)]);
        let right = store.add_valued_vertex(&toy, exclusive, vec![(0, right_part)]);
        let rule = store.defer_rule(Idle(1), vec![(left, UPPER), (right, LOWER)]);
        // The roles reach the parts through the tables below the two values.
        assert_eq!(store.pending(left_part), UPPER.with(SAME));
        assert_eq!(store.pending(right_part), SAME);
        store.begin_firing(rule);
        // Both ends are values, so the labelled relation is handed down at once: the
        // two old parts are recorded as the same, which was pending at both.
        store.relate(&toy, left, Flow, right);
        store.end_firing();
        assert_eq!(
            store.relation(RelationId::from_raw(1)),
            crate::domain::Relation::Same
        );
        // What stays pending at each part is what being the same as the
        // other brings it while the other is undecided.
        assert_eq!(
            (store.pending(left_part), store.pending(right_part)),
            (SAME, SAME)
        );
    }

    #[test]
    #[should_panic(expected = "a firing records at a vertex only what was pending there")]
    fn a_relation_outside_the_roles_of_the_firing_is_caught_when_it_is_recorded() {
        let (toy, mut store, source, target, rule) = one_sided();
        store.begin_firing(rule);
        // Nothing is pending at the target: the rule has no role there.
        store.relate(&toy, source, Flow, target);
    }

    #[test]
    #[should_panic(
        expected = "a firing makes nothing pending at a vertex that was there before it"
    )]
    fn a_rule_deferred_with_more_than_the_role_of_the_firing_is_caught_when_it_ends() {
        let (_, mut store, source, _, rule) = one_sided();
        store.begin_firing(rule);
        store.defer_rule(Idle(2), vec![(source, UPPER.with(LOWER))]);
        store.end_firing();
    }

    #[test]
    #[should_panic(
        expected = "a firing makes nothing pending at a vertex that was there before it"
    )]
    fn a_hold_on_a_new_value_that_reaches_an_old_part_is_caught_when_it_ends() {
        let (toy, mut store, source, _, rule) = one_sided();
        store.begin_firing(rule);
        // What `UPPER` at a box gives its part is `SAME`, which was not
        // pending at the old vertex.
        let boxed = store.add_valued_vertex(&toy, Value::Boxed, vec![(0, source)]);
        store.defer_rule(Idle(2), vec![(boxed, UPPER)]);
        store.end_firing();
    }

    #[test]
    #[should_panic(expected = "one rule fires at a time")]
    fn a_firing_does_not_begin_within_another() {
        let mut store = Store::<Toy>::new();
        let (first, second) = (
            store.defer_rule(Idle(1), Vec::new()),
            store.defer_rule(Idle(2), Vec::new()),
        );
        store.begin_firing(first);
        store.begin_firing(second);
    }
}

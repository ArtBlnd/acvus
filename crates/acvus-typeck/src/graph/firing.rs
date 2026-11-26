//! Firing: the stretch during which the domain acts on one rule, and what is
//! checked of everything recorded in it.
//!
//! # Terms
//!
//! - A *variable* stands for one type that is not yet known.
//! - For every variable there is a kind set of what may still be brought to
//!   it; a kind in it is *pending* at the variable.
//! - A *bond* between two variables *brings* a kind set to each of them.
//! - A *rule* is *fired* once: its firing *begins*, the domain records what
//!   it will, and the firing *ends*. At most one firing is under way.
//! - A variable is *old* in a firing when it was made before the firing
//!   began, and *new* when it was made during it.
//!
//! # Operations
//!
//! - `begin` begins the firing of a deferred rule and gives back what the
//!   domain handed over for it.
//! - `end` ends the firing that is under way.
//! - `check_recorded` is called for each end of every bond that is recorded.
//!
//! # What holds
//!
//! 1. While a firing is under way, a bond is recorded at an old variable
//!    only if every kind it brings to that variable is pending there at that
//!    moment.
//! 2. When a firing ends, no kind has become pending at an old variable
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
//! Statement 1 or statement 2 fails; `begin` is called while a firing is
//! under way, or for a rule that is not deferred; `end` is called while none
//! is.

use crate::domain::Domain;
use crate::graph::store::{RuleId, Store, Var};
use crate::structure::pending::Kinds;
use acvus_utils::LocalIdOps;

/// The firing under way: its rule, and how many variables there were when it
/// began. A variable is old exactly when its index is below that number.
pub(super) struct Firing {
    rule: RuleId,
    variables_before: usize,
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
    pub fn begin(&mut self, rule: RuleId) -> D::Rule {
        assert!(self.firing.is_none(), "one rule fires at a time");
        let handed_over = self.start(rule);
        self.firing = Some(Firing {
            rule,
            variables_before: self.variable_count(),
        });
        self.pending.watch();
        handed_over
    }

    /// Ends the firing that is under way.
    ///
    /// # Panics
    /// No firing is under way, or a kind became pending at an old variable
    /// during it.
    pub fn end(&mut self) {
        let Firing {
            rule,
            variables_before,
        } = self.firing.take().expect("a firing that ends began");
        for (variable, _) in self.pending.watched() {
            assert!(
                variable.to_raw() >= variables_before,
                "a firing makes nothing pending at a variable that was there before it"
            );
        }
        self.finish(rule);
    }

    /// Checks, when a firing is under way and `variable` is old in it, that
    /// every kind of `brought` is pending at `variable`.
    pub(super) fn check_recorded(&self, variable: Var, brought: Kinds) {
        let Some(firing) = &self.firing else {
            return;
        };
        if variable.to_raw() >= firing.variables_before {
            return;
        }
        assert!(
            brought.without(self.pending.of(variable)).is_empty(),
            "a firing records at a variable only what was pending there"
        );
    }
}

#[cfg(test)]
mod tests {
    use crate::graph::rule::Stage;
    use crate::graph::store::{RuleId, Store, Var};
    use crate::graph::toy::{Flow, Idle, LOWER, SAME, Toy, UPPER, Whole};
    use crate::structure::pending::Kinds;

    /// Two open variables and a rule whose role is `UPPER` at the first.
    fn one_sided() -> (Toy, Store<Toy>, Var, Var, RuleId) {
        let mut store = Store::<Toy>::new();
        let (source, target) = (store.open(0), store.open(0));
        let rule = store.defer(Idle(1), vec![(source, UPPER)]);
        (Toy, store, source, target, rule)
    }

    #[test]
    fn a_firing_records_within_its_roles_and_releases_them_when_it_ends() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let (source, target) = (store.open(0), store.open(0));
        let rule = store.defer(Idle(1), vec![(source, UPPER), (target, LOWER)]);
        assert_eq!(store.begin(rule), Idle(1));
        assert_eq!(store.stage(rule), Stage::Firing);
        store.relate(&toy, source, Flow, target, 0);
        // The holds are live until the firing ends.
        assert_eq!(
            (store.pending(source), store.pending(target)),
            (UPPER, LOWER)
        );
        store.end();
        assert_eq!(store.stage(rule), Stage::Done);
        assert_eq!(
            (store.pending(source), store.pending(target)),
            (Kinds::NONE, Kinds::NONE)
        );
    }

    #[test]
    fn a_firing_does_as_it_will_with_variables_it_makes() {
        let (toy, mut store, source, _, rule) = one_sided();
        store.begin(rule);
        let made = store.open(0);
        store.relate(&toy, source, Flow, made, 0);
        let boxed = store.born(&toy, Whole::Boxed, vec![(0, made)]);
        store.defer(Idle(2), vec![(made, LOWER.with(SAME)), (boxed, UPPER)]);
        store.end();
        assert_eq!(store.pending(made), LOWER.with(SAME));
    }

    #[test]
    fn a_firing_hands_on_no_more_than_its_role() {
        let (_, mut store, source, _, rule) = one_sided();
        store.begin(rule);
        let next = store.defer(Idle(2), vec![(source, UPPER)]);
        store.end();
        assert_eq!(store.stage(next), Stage::Deferred);
        assert_eq!(store.pending(source), UPPER);
    }

    #[test]
    fn what_a_relation_of_a_firing_hands_down_was_pending_at_the_old_parts() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let (left_part, right_part) = (store.open(0), store.open(0));
        let exclusive = Whole::Reference(crate::graph::toy::Mode::Exclusive);
        let left = store.born(&toy, exclusive, vec![(0, left_part)]);
        let right = store.born(&toy, exclusive, vec![(0, right_part)]);
        let rule = store.defer(Idle(1), vec![(left, UPPER), (right, LOWER)]);
        // The roles reach the parts through the tables below the two wholes.
        assert_eq!(store.pending(left_part), UPPER.with(SAME));
        assert_eq!(store.pending(right_part), SAME);
        store.begin(rule);
        // Both ends are wholes, so the relation is handed down at once: the
        // two old parts are recorded as the same, which was pending at both.
        store.relate(&toy, left, Flow, right, 0);
        store.end();
        assert_eq!(store.take_sames().len(), 1);
        assert_eq!(
            (store.pending(left_part), store.pending(right_part)),
            (Kinds::NONE, Kinds::NONE)
        );
    }

    #[test]
    #[should_panic(expected = "a firing records at a variable only what was pending there")]
    fn a_bond_outside_the_roles_of_the_firing_is_caught_when_it_is_recorded() {
        let (toy, mut store, source, target, rule) = one_sided();
        store.begin(rule);
        // Nothing is pending at the target: the rule has no role there.
        store.relate(&toy, source, Flow, target, 0);
    }

    #[test]
    #[should_panic(
        expected = "a firing makes nothing pending at a variable that was there before it"
    )]
    fn a_rule_deferred_with_more_than_the_role_of_the_firing_is_caught_when_it_ends() {
        let (_, mut store, source, _, rule) = one_sided();
        store.begin(rule);
        store.defer(Idle(2), vec![(source, UPPER.with(LOWER))]);
        store.end();
    }

    #[test]
    #[should_panic(
        expected = "a firing makes nothing pending at a variable that was there before it"
    )]
    fn a_hold_on_a_new_whole_that_reaches_an_old_part_is_caught_when_it_ends() {
        let (toy, mut store, source, _, rule) = one_sided();
        store.begin(rule);
        // What `UPPER` at a box gives its part is `SAME`, which was not
        // pending at the old variable.
        let boxed = store.born(&toy, Whole::Boxed, vec![(0, source)]);
        store.defer(Idle(2), vec![(boxed, UPPER)]);
        store.end();
    }

    #[test]
    #[should_panic(expected = "one rule fires at a time")]
    fn a_firing_does_not_begin_within_another() {
        let mut store = Store::<Toy>::new();
        let (first, second) = (
            store.defer(Idle(1), Vec::new()),
            store.defer(Idle(2), Vec::new()),
        );
        store.begin(first);
        store.begin(second);
    }
}

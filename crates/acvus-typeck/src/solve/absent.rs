//! Closing: saying of variables that no category will come to them.
//!
//! # Terms
//!
//! - A *variable* stands for one type that is not yet known.
//! - A *category* is a value the domain gives for a type. Every variable
//!   has a *shared category*: it is *unknown* until it becomes *known*, at
//!   most once, and known it is one category or *absent*.
//! - A *group* is a set of variables whose shared categories are kept as
//!   one, with no variable outside it whose shared category is kept as one
//!   with theirs. Every variable is a *member* of exactly one group.
//! - A *kind* is a number in `0..16`. A *bond* between two variables
//!   *brings* a set of kinds to each of them and is *recorded at* each. The
//!   domain declares of every kind whether it *shares a category*. A bond
//!   that brings such a kind to its ends makes, when it is recorded, their
//!   two groups one group, and the shared category of the one group is that
//!   of whichever of the two had a known one.
//! - The kinds *due* at a variable are the kinds in the roles that the rules
//!   still to act have at it, together with, where it is a part of a whole,
//!   what the table for that part gives for the kinds pending at the whole.
//! - For every variable there is the set of kinds that rules that *failed*
//!   would have brought to it.
//! - To *close* a group is to make its shared category known: as *failed*
//!   where a rule that failed would have brought a member a kind that
//!   shares a category, and as *absent* otherwise.
//!
//! # Operation
//!
//! `absent` closes every group whose shared category is unknown and at no
//! member of which a kind that shares a category is due.
//!
//! # What holds when `absent` returns
//!
//! 1. Every group whose shared category was unknown, and at no member of
//!    which a kind that shares a category was due, is closed, and those who
//!    waited for its shared category were put, once, among those woken.
//! 2. Every other group is as it was: a group whose shared category was
//!    known, and a group at a member of which such a kind was due.
//! 3. Nothing else is changed, and the domain is asked nothing. `absent`
//!    answers whether it closed a group.
//!
//! # Why a group is closed as failed
//!
//! A rule that failed might have given the group a category. To say the
//! group has none would let those who read its shared category go on as if
//! that were so; told that it failed, they fail with the rule, and no
//! refusal is met for them. A group that has a category already is not
//! touched: what it was given does not depend on the rule that failed.
//!
//! # Why a closed group never comes to have a category
//!
//! A group comes to have a category only when a bond that brings a kind
//! that shares a category is recorded at one of its members. After the
//! variables and bonds a solve starts with were made, bonds are recorded in
//! two ways. A rule that fires records at a variable that was there before
//! it fired; the kinds it brings there are due there. A bond between two
//! wholes is handed down to their parts; the kinds brought to a part are
//! within what its table gives for what was pending at its whole, so they
//! are due there. And no kind comes to be due at a variable that was there
//! already: a firing is checked not to have made one pending, and
//! everything else only releases what was held.
//!
//! So where no kind that shares a category is due at any member of a group,
//! none ever will be, and no such bond will be recorded at a member. The
//! group can be closed at that moment, whatever else is still to happen,
//! and the order in which groups are closed and rules fire does not change
//! which groups are closed.
//!
//! # What is relied on
//!
//! 1. Once `absent` has been called, bonds are recorded only by rules that
//!    fire and by handing down.
//! 2. A rule that fires records at a variable that was there before it
//!    fired only kinds that are due there.
//!
//! Neither is checked here. The check made of a firing compares what it
//! records with the pending kinds, which at a variable that has become a
//! whole can be more than the due kinds. Where either statement fails, the
//! recording of a bond that shares a category at a member of a closed group
//! panics.

use crate::declared::some_shares;
use crate::domain::Domain;
use crate::graph::share::Closed;
use crate::graph::store::{Store, Var};
use acvus_utils::LocalIdOps;

/// Closes every group whose shared category is unknown and at no member of
/// which a kind that shares a category is due. Answers whether it closed
/// one.
pub fn absent<D>(store: &mut Store<D>) -> bool
where
    D: Domain,
{
    let due = store.due();
    let mut to_close: Vec<Var> = Vec::new();
    for index in 0..store.variable_count() {
        let variable = Var::from_raw(index);
        // Each group is looked at once, at the variable its shared category
        // is kept under.
        if store.cell(variable) != variable || store.shared(variable).is_some() {
            continue;
        }
        let awaited = store
            .sharers(variable)
            .any(|member| some_shares::<D>(due.of(member)));
        if !awaited {
            to_close.push(variable);
        }
    }
    for &group in &to_close {
        assert!(
            store.cell(group) == group && store.shared(group).is_none(),
            "closing one group changes no other group"
        );
        let failed = store
            .sharers(group)
            .any(|member| some_shares::<D>(store.failed(member)));
        let closed = if failed {
            Closed::Failed
        } else {
            Closed::Absent
        };
        store.close(group, closed);
    }
    !to_close.is_empty()
}

#[cfg(test)]
mod tests {
    use super::absent;
    use crate::graph::ask::{Ask, Asked, Fact, Found};
    use crate::graph::store::{Shared, Store, Waiter};
    use crate::graph::toy::{CAST, Category, Flow, Idle, LOWER, SAME, Toy, UPPER, Whole};
    use crate::structure::pending::Kinds;

    #[test]
    fn a_group_at_which_nothing_is_due_is_closed_once() {
        let mut store = Store::<Toy>::new();
        let (left, right, alone) = (store.open(0), store.open(0), store.open(0));
        store.relate(&Toy, left, Flow, right, 0);
        assert!(absent(&mut store));
        for variable in [left, right, alone] {
            assert_eq!(store.shared(variable), Some(&Shared::Absent));
        }
        assert!(!absent(&mut store));
    }

    #[test]
    fn a_group_waits_for_a_rule_that_may_bring_any_member_what_shares_a_category() {
        // The rule is at the member the group is kept under, then at the other.
        for at in 0..2 {
            let mut store = Store::<Toy>::new();
            let members = [store.open(0), store.open(0)];
            store.relate(&Toy, members[0], Flow, members[1], 0);
            let rule = store.defer(Idle(1), vec![(members[at], LOWER)]);
            assert!(!absent(&mut store));
            assert_eq!(store.shared(members[0]), None);
            assert_eq!(store.shared(members[1]), None);
            // The rule might have given the group a category.
            store.fail(rule);
            assert!(absent(&mut store));
            assert_eq!(store.shared(members[1 - at]), Some(&Shared::Failed));
        }
    }

    #[test]
    fn a_group_is_closed_after_the_rule_it_waited_for_fired_and_brought_nothing() {
        let mut store = Store::<Toy>::new();
        let variable = store.open(0);
        let rule = store.defer(Idle(1), vec![(variable, UPPER)]);
        assert!(!absent(&mut store));
        store.begin(rule);
        store.end();
        assert!(absent(&mut store));
        assert_eq!(store.shared(variable), Some(&Shared::Absent));
    }

    #[test]
    fn a_group_the_rule_gave_a_category_is_left_with_it() {
        let mut store = Store::<Toy>::new();
        let variable = store.open(0);
        let rule = store.defer(Idle(1), vec![(variable, UPPER)]);
        store.begin(rule);
        let number = store.born(&Toy, Whole::Number, Vec::new());
        store.relate(&Toy, variable, Flow, number, 0);
        store.end();
        assert!(!absent(&mut store));
        assert_eq!(store.shared(variable), Some(&Shared::Has(Category::Number)));
    }

    #[test]
    fn a_rule_that_can_bring_only_what_shares_no_category_is_not_waited_for() {
        let mut store = Store::<Toy>::new();
        let variable = store.open(0);
        store.defer(Idle(1), vec![(variable, CAST)]);
        assert!(absent(&mut store));
        assert_eq!(store.shared(variable), Some(&Shared::Absent));
    }

    #[test]
    fn a_part_waits_for_what_a_bond_at_its_whole_will_bring_it() {
        let mut store = Store::<Toy>::new();
        let part = store.open(0);
        let boxed = store.born(&Toy, Whole::Boxed, vec![(0, part)]);
        let source = store.open(0);
        // The relation waits at the box for its source. Handed down, it
        // makes the part the same as a part of the source.
        store.relate(&Toy, source, Flow, boxed, 0);
        assert_eq!(store.pending(part), SAME);
        assert!(!absent(&mut store));
        assert_eq!(store.shared(part), None);
        store.become_whole(&Toy, source, Whole::Boxed);
        assert_eq!(store.pending(part), Kinds::NONE);
        assert!(absent(&mut store));
        assert_eq!(store.shared(part), Some(&Shared::Absent));
    }

    #[test]
    fn a_bond_that_waits_at_a_member_that_became_a_whole_does_not_keep_its_group_open() {
        let mut store = Store::<Toy>::new();
        let (whole, open) = (store.open(0), store.open(0));
        store.become_whole(&Toy, whole, Whole::Number);
        store.relate(&Toy, open, Flow, whole, 0);
        // The hold placed for the relation is on the whole, for the sake of
        // its parts; nothing more is to be recorded at the whole itself.
        assert_eq!(store.pending(whole), LOWER);
        assert!(absent(&mut store));
        assert_eq!(store.shared(open), Some(&Shared::Absent));
        assert_eq!(store.shared(whole), Some(&Shared::Absent));
    }

    #[test]
    fn a_group_whose_category_is_known_is_left_as_it_is() {
        let mut store = Store::<Toy>::new();
        let number = store.born(&Toy, Whole::Number, Vec::new());
        let open = store.open(0);
        store.relate(&Toy, number, Flow, open, 0);
        assert!(!absent(&mut store));
        assert_eq!(store.shared(open), Some(&Shared::Has(Category::Number)));
    }

    #[test]
    fn what_is_due_at_a_variable_keeps_the_variable_it_became_one_with_open() {
        let mut store = Store::<Toy>::new();
        let (left, right) = (store.open(0), store.open(0));
        store.same(&Toy, left, right, 0);
        let rule = store.defer(Idle(1), vec![(right, LOWER)]);
        store.join(left, right);
        assert!(!absent(&mut store));
        store.fail(rule);
        assert!(absent(&mut store));
        assert_eq!(store.shared(left), Some(&Shared::Failed));
    }

    #[test]
    fn those_who_waited_for_the_category_of_a_closed_group_are_woken() {
        let mut store = Store::<Toy>::new();
        let variable = store.open(0);
        let rule = store.defer(Idle(1), vec![(variable, Kinds::NONE)]);
        let question = Ask {
            operand: 0,
            path: Vec::new(),
            fact: Fact::SharedCategory,
        };
        assert_eq!(store.ask(&Toy, rule, &question), Asked::Waiting);
        store.take_woken();
        assert!(absent(&mut store));
        assert_eq!(store.take_woken(), [Waiter::Rule(rule)]);
        let rule = store.defer(Idle(2), vec![(variable, Kinds::NONE)]);
        let found = Asked::Found(Found::SharedCategory(Shared::Absent));
        assert_eq!(store.ask(&Toy, rule, &question), found);
    }

    #[test]
    fn a_failed_rule_that_could_bring_only_what_shares_no_category_leaves_the_group_absent() {
        let mut store = Store::<Toy>::new();
        let variable = store.open(0);
        let rule = store.defer(Idle(1), vec![(variable, CAST)]);
        store.fail(rule);
        assert!(absent(&mut store));
        assert_eq!(store.shared(variable), Some(&Shared::Absent));
    }

    #[test]
    fn a_group_that_has_a_category_keeps_it_when_a_rule_fails() {
        let mut store = Store::<Toy>::new();
        let number = store.born(&Toy, Whole::Number, Vec::new());
        let open = store.open(0);
        store.relate(&Toy, number, Flow, open, 0);
        let rule = store.defer(Idle(1), vec![(open, LOWER)]);
        store.fail(rule);
        assert!(!absent(&mut store));
        assert_eq!(store.shared(open), Some(&Shared::Has(Category::Number)));
    }

    #[test]
    fn those_who_ask_for_the_category_of_a_group_that_failed_fail() {
        let mut store = Store::<Toy>::new();
        let variable = store.open(0);
        let failing = store.defer(Idle(1), vec![(variable, LOWER)]);
        let asking = store.defer(Idle(2), vec![(variable, Kinds::NONE)]);
        let question = Ask {
            operand: 0,
            path: Vec::new(),
            fact: Fact::SharedCategory,
        };
        assert_eq!(store.ask(&Toy, asking, &question), Asked::Waiting);
        store.take_woken();
        store.fail(failing);
        assert!(absent(&mut store));
        assert_eq!(store.take_woken(), [Waiter::Rule(asking)]);
        assert_eq!(store.ask(&Toy, asking, &question), Asked::Failed);
        assert!(store.answered(asking).is_empty());
    }
}

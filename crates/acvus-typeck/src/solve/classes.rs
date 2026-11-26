//! Closing: saying of vertices that no constructor will come to them.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value.
//! - A *constructor* is what the domain gives for a value. Every vertex
//!   has a *shared constructor*: it is *unknown* until it becomes *known*, at
//!   most once, and known it is one constructor or *absent*.
//! - A *class* is a set of vertices whose shared constructors are kept as
//!   one, with no vertex outside it whose shared constructor is kept as one
//!   with theirs. Every vertex is a *member* of exactly one class.
//! - A *kind* is a number in `0..16`. A *relation* between two vertices
//!   *brings* a set of kinds to each of them and is *recorded at* each. The
//!   domain declares of every kind whether it *shares a constructor*. A relation
//!   that brings such a kind to its ends makes, when it is recorded, their
//!   two classes one class, and the shared constructor of the one class is that
//!   of whichever of the two had a known one.
//! - The kinds *due* at a vertex are the kinds in the roles that the rules
//!   still to act have at it, together with, where it is a part of a value,
//!   what the table for that part gives for the kinds pending at the value.
//! - For every vertex there is the set of kinds that rules that *failed*
//!   would have brought to it.
//! - To *close* a class is to make its shared constructor known: as *failed*
//!   where a rule that failed would have brought a member a kind that
//!   shares a constructor, and as *absent* otherwise.
//!
//! # Operation
//!
//! `close_classes` closes every class whose shared constructor is unknown and at no
//! member of which a kind that shares a constructor is due.
//!
//! # What holds when `close_classes` returns
//!
//! 1. Every class whose shared constructor was unknown, and at no member of
//!    which a kind that shares a constructor was due, is closed, and those who
//!    waited for its shared constructor were put, once, among those woken.
//! 2. Every other class is as it was: a class whose shared constructor was
//!    known, and a class at a member of which such a kind was due.
//! 3. Nothing else is changed, and the domain is asked nothing. `close_classes`
//!    answers whether it closed a class.
//!
//! # Why a class is closed as failed
//!
//! A rule that failed might have given the class a constructor. To say the
//! class has none would let those who read its shared constructor go on as if
//! that were so; told that it failed, they fail with the rule, and no
//! refusal is met for them. A class that has a constructor already is not
//! touched: what it was given does not depend on the rule that failed.
//!
//! # Why a closed class never comes to have a constructor
//!
//! A class comes to have a constructor only when a relation that brings a kind
//! that shares a constructor is recorded at one of its members. After the
//! vertices and relations a solve starts with were made, relations are recorded in
//! two ways. A rule that fires records at a vertex that was there before
//! it fired; the kinds it brings there are due there. A relation between two
//! values is handed down to their parts; the kinds brought to a part are
//! within what its table gives for what was pending at its value, so they
//! are due there. And no kind comes to be due at a vertex that was there
//! already: a firing is checked not to have made one pending, and
//! everything else only releases what was held.
//!
//! So where no kind that shares a constructor is due at any member of a class,
//! none ever will be, and no such relation will be recorded at a member. The
//! class can be closed at that moment, whatever else is still to happen,
//! and the order in which classes are closed and rules fire does not change
//! which classes are closed.
//!
//! # What is relied on
//!
//! 1. Once `close_classes` has been called, relations are recorded only by rules that
//!    fire and by handing down.
//! 2. A rule that fires records at a vertex that was there before it
//!    fired only kinds that are due there.
//!
//! Neither is checked here. The check made of a firing compares what it
//! records with the pending kinds, which at a vertex that has taken a
//! value can be more than the due kinds. Where either statement fails, the
//! recording of a relation that shares a constructor at a member of a closed class
//! panics.

use crate::declared::some_shares;
use crate::domain::Domain;
use crate::graph::share::Closed;
use crate::graph::store::{Store, Vertex};
use acvus_utils::LocalIdOps;

/// Closes every class whose shared constructor is unknown and at no member of
/// which a kind that shares a constructor is due. Answers whether it closed
/// one.
pub fn close_classes<D>(store: &mut Store<D>) -> bool
where
    D: Domain,
{
    let due = store.due();
    let mut to_close: Vec<Vertex> = Vec::new();
    for index in 0..store.vertex_count() {
        let vertex = Vertex::from_raw(index);
        // Each class is looked at once, at the vertex its shared constructor
        // is kept under.
        if store.class_of(vertex) != vertex || store.shared_constructor(vertex).is_some() {
            continue;
        }
        let awaited = store
            .class_members(vertex)
            .any(|member| some_shares::<D>(due.of(member)));
        if !awaited {
            to_close.push(vertex);
        }
    }
    for &class in &to_close {
        assert!(
            store.class_of(class) == class && store.shared_constructor(class).is_none(),
            "closing one class changes no other class"
        );
        let failed = store
            .class_members(class)
            .any(|member| some_shares::<D>(store.failed(member)));
        let closed = if failed {
            Closed::Failed
        } else {
            Closed::Absent
        };
        store.close_class(class, closed);
    }
    !to_close.is_empty()
}

#[cfg(test)]
mod tests {
    use super::close_classes;
    use crate::graph::ask::{Ask, Asked, Fact, Found};
    use crate::graph::store::{Shared, Store, Waiter};
    use crate::graph::toy::{CAST, Constructor, Flow, Idle, LOWER, SAME, Toy, UPPER, Value};
    use crate::structure::pending::Kinds;

    #[test]
    fn a_class_at_which_nothing_is_due_is_closed_once() {
        let mut store = Store::<Toy>::new();
        let (left, right, alone) = (
            store.add_vertex(0),
            store.add_vertex(0),
            store.add_vertex(0),
        );
        store.relate(&Toy, left, Flow, right, 0);
        assert!(close_classes(&mut store));
        for vertex in [left, right, alone] {
            assert_eq!(store.shared_constructor(vertex), Some(&Shared::Absent));
        }
        assert!(!close_classes(&mut store));
    }

    #[test]
    fn a_class_waits_for_a_rule_that_may_bring_any_member_what_shares_a_constructor() {
        // The rule is at the member the class is kept under, then at the other.
        for at in 0..2 {
            let mut store = Store::<Toy>::new();
            let members = [store.add_vertex(0), store.add_vertex(0)];
            store.relate(&Toy, members[0], Flow, members[1], 0);
            let rule = store.defer_rule(Idle(1), vec![(members[at], LOWER)]);
            assert!(!close_classes(&mut store));
            assert_eq!(store.shared_constructor(members[0]), None);
            assert_eq!(store.shared_constructor(members[1]), None);
            // The rule might have given the class a constructor.
            store.fail_rule(rule);
            assert!(close_classes(&mut store));
            assert_eq!(
                store.shared_constructor(members[1 - at]),
                Some(&Shared::Failed)
            );
        }
    }

    #[test]
    fn a_class_is_closed_after_the_rule_it_waited_for_fired_and_brought_nothing() {
        let mut store = Store::<Toy>::new();
        let vertex = store.add_vertex(0);
        let rule = store.defer_rule(Idle(1), vec![(vertex, UPPER)]);
        assert!(!close_classes(&mut store));
        store.begin_firing(rule);
        store.end_firing();
        assert!(close_classes(&mut store));
        assert_eq!(store.shared_constructor(vertex), Some(&Shared::Absent));
    }

    #[test]
    fn a_class_the_rule_gave_a_constructor_is_left_with_it() {
        let mut store = Store::<Toy>::new();
        let vertex = store.add_vertex(0);
        let rule = store.defer_rule(Idle(1), vec![(vertex, UPPER)]);
        store.begin_firing(rule);
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        store.relate(&Toy, vertex, Flow, number, 0);
        store.end_firing();
        assert!(!close_classes(&mut store));
        assert_eq!(
            store.shared_constructor(vertex),
            Some(&Shared::Has(Constructor::Number))
        );
    }

    #[test]
    fn a_rule_that_can_bring_only_what_shares_no_constructor_is_not_waited_for() {
        let mut store = Store::<Toy>::new();
        let vertex = store.add_vertex(0);
        store.defer_rule(Idle(1), vec![(vertex, CAST)]);
        assert!(close_classes(&mut store));
        assert_eq!(store.shared_constructor(vertex), Some(&Shared::Absent));
    }

    #[test]
    fn a_part_waits_for_what_a_relation_at_its_value_will_bring_it() {
        let mut store = Store::<Toy>::new();
        let part = store.add_vertex(0);
        let boxed = store.add_valued_vertex(&Toy, Value::Boxed, vec![(0, part)]);
        let source = store.add_vertex(0);
        // The labelled relation waits at the box for its source. Handed down, it
        // makes the part the same as a part of the source.
        store.relate(&Toy, source, Flow, boxed, 0);
        assert_eq!(store.pending(part), SAME);
        assert!(!close_classes(&mut store));
        assert_eq!(store.shared_constructor(part), None);
        store.record_value(&Toy, source, Value::Boxed);
        assert_eq!(store.pending(part), Kinds::NONE);
        assert!(close_classes(&mut store));
        assert_eq!(store.shared_constructor(part), Some(&Shared::Absent));
    }

    #[test]
    fn a_relation_that_waits_at_a_member_that_took_a_value_does_not_keep_its_class_open() {
        let mut store = Store::<Toy>::new();
        let (value, open) = (store.add_vertex(0), store.add_vertex(0));
        store.record_value(&Toy, value, Value::Number);
        store.relate(&Toy, open, Flow, value, 0);
        // The hold placed for the labelled relation is on the value, for the sake of
        // its parts; nothing more is to be recorded at the value itself.
        assert_eq!(store.pending(value), LOWER);
        assert!(close_classes(&mut store));
        assert_eq!(store.shared_constructor(open), Some(&Shared::Absent));
        assert_eq!(store.shared_constructor(value), Some(&Shared::Absent));
    }

    #[test]
    fn a_class_whose_constructor_is_known_is_left_as_it_is() {
        let mut store = Store::<Toy>::new();
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        let open = store.add_vertex(0);
        store.relate(&Toy, number, Flow, open, 0);
        assert!(!close_classes(&mut store));
        assert_eq!(
            store.shared_constructor(open),
            Some(&Shared::Has(Constructor::Number))
        );
    }

    #[test]
    fn what_is_due_at_a_vertex_keeps_the_vertex_it_became_one_with_open() {
        let mut store = Store::<Toy>::new();
        let (left, right) = (store.add_vertex(0), store.add_vertex(0));
        store.relate_same(&Toy, left, right, 0);
        let rule = store.defer_rule(Idle(1), vec![(right, LOWER)]);
        store.merge_vertices(left, right);
        assert!(!close_classes(&mut store));
        store.fail_rule(rule);
        assert!(close_classes(&mut store));
        assert_eq!(store.shared_constructor(left), Some(&Shared::Failed));
    }

    #[test]
    fn those_who_waited_for_the_constructor_of_a_closed_class_are_woken() {
        let mut store = Store::<Toy>::new();
        let vertex = store.add_vertex(0);
        let rule = store.defer_rule(Idle(1), vec![(vertex, Kinds::NONE)]);
        let question = Ask {
            operand: 0,
            path: Vec::new(),
            fact: Fact::SharedConstructor,
        };
        assert_eq!(store.answer_or_wait(&Toy, rule, &question), Asked::Waiting);
        store.take_woken();
        assert!(close_classes(&mut store));
        assert_eq!(store.take_woken(), [Waiter::Rule(rule)]);
        let rule = store.defer_rule(Idle(2), vec![(vertex, Kinds::NONE)]);
        let found = Asked::Found(Found::SharedConstructor(Shared::Absent));
        assert_eq!(store.answer_or_wait(&Toy, rule, &question), found);
    }

    #[test]
    fn a_failed_rule_that_could_bring_only_what_shares_no_constructor_leaves_the_class_absent() {
        let mut store = Store::<Toy>::new();
        let vertex = store.add_vertex(0);
        let rule = store.defer_rule(Idle(1), vec![(vertex, CAST)]);
        store.fail_rule(rule);
        assert!(close_classes(&mut store));
        assert_eq!(store.shared_constructor(vertex), Some(&Shared::Absent));
    }

    #[test]
    fn a_class_that_has_a_constructor_keeps_it_when_a_rule_fails() {
        let mut store = Store::<Toy>::new();
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        let open = store.add_vertex(0);
        store.relate(&Toy, number, Flow, open, 0);
        let rule = store.defer_rule(Idle(1), vec![(open, LOWER)]);
        store.fail_rule(rule);
        assert!(!close_classes(&mut store));
        assert_eq!(
            store.shared_constructor(open),
            Some(&Shared::Has(Constructor::Number))
        );
    }

    #[test]
    fn those_who_ask_for_the_constructor_of_a_class_that_failed_fail() {
        let mut store = Store::<Toy>::new();
        let vertex = store.add_vertex(0);
        let failing = store.defer_rule(Idle(1), vec![(vertex, LOWER)]);
        let asking = store.defer_rule(Idle(2), vec![(vertex, Kinds::NONE)]);
        let question = Ask {
            operand: 0,
            path: Vec::new(),
            fact: Fact::SharedConstructor,
        };
        assert_eq!(
            store.answer_or_wait(&Toy, asking, &question),
            Asked::Waiting
        );
        store.take_woken();
        store.fail_rule(failing);
        assert!(close_classes(&mut store));
        assert_eq!(store.take_woken(), [Waiter::Rule(asking)]);
        assert_eq!(store.answer_or_wait(&Toy, asking, &question), Asked::Failed);
        assert!(store.answered(asking).is_empty());
    }
}

//! Polling: taking one rule as far as what is known lets it go.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided*,
//!   or it has *taken a value*, or it was *refused*.
//! - A *rule* is kept with a list of vertices, its *operands*, and at each
//!   a *role*: the kinds of what it may bring there. A rule is *deferred*
//!   until it *fires* or *fails*; it does either at most once, and not
//!   both.
//! - A *question* of a rule asks for a fact about a vertex reached from
//!   one of its operands. The answer is *known*, or it is not known yet, or
//!   a vertex on the way to it was refused.
//! - The domain says what a rule does *next*, given the questions it asked
//!   so far and their answers: it asks a further question, or it fires with
//!   a list of records, or it is refused.
//! - A rule *waits* when it is registered to be put among those woken once
//!   the answer to the question it asked becomes known.
//! - A refusal is *met* when it is put, with the origins that led to it,
//!   among the refusals that are kept until they are taken.
//!
//! # Operation
//!
//! `poll_rule` takes one rule as far as it goes.
//!
//! # What holds when `poll_rule` returns
//!
//! The domain was asked what the rule does next, and again after each
//! answer that was known, until one of the following, which `poll_rule` answers.
//!
//! | What the domain said, and what was the case         | What was done                             | Answer       |
//! |-----------------------------------------------------|-------------------------------------------|--------------|
//! | the rule was not deferred                           | nothing; the domain was not asked         | not deferred |
//! | a question whose answer is not known yet            | the rule waits                            | waiting      |
//! | a question on the way to which a vertex was refused | the rule failed; no refusal was met       | failed       |
//! | it fires with a list of records                     | the rule fired with them                  | fired        |
//! | it is refused                                       | the refusal was met once; the rule failed | refused      |
//!
//! 1. Whatever the rule records, it records by firing, once, with the list
//!    the domain gave for the answers that were known.
//! 2. A rule that is deferred when `poll_rule` returns waits.
//! 3. Nothing is changed but what the table says, the answers noted for the
//!    rule, and the parts made on the way to them.
//!
//! # Why the order of polling does not matter
//!
//! What the domain says depends on the rule and on the answers it is given.
//! An answer, once known, does not change. So the questions a rule asks,
//! and the list it fires with or its refusal, are the same in whatever
//! order rules are polled and whatever else has happened in between; only
//! the moment differs.
//!
//! # Why a rule that can go on does
//!
//! A rule waits at the vertex where the answer to its question will
//! become known, and is woken when it does. Polled then, it is asked the
//! same question by the domain, the answer is known, and it goes on.
//!
//! # Panics
//!
//! The domain says the rule is stuck. No answer is withheld here.
//!
//! # What is not kept
//!
//! A rule may fire with a record that defers a further rule, and that one
//! likewise, without end. Nothing here bounds it.

use crate::domain::{Domain, Step};
use crate::graph::ask::Asked;
use crate::graph::rule::Stage;
use crate::graph::store::{Cause, RuleId, Store};

/// How far `poll_rule` took a rule.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Polled {
    NotDeferred,
    Waiting,
    Failed,
    Fired,
    Refused,
}

/// Takes `rule` as far as what is known lets it go.
pub fn poll_rule<D>(store: &mut Store<D>, domain: &D, rule: RuleId) -> Polled
where
    D: Domain,
{
    if store.stage(rule) != Stage::Deferred {
        return Polled::NotDeferred;
    }
    loop {
        let next = domain.poll(store.handed_over(rule), &store.known_answers(rule));
        match next {
            Step::Ask(ask) => match store.answer_or_wait(domain, rule, &ask) {
                Asked::Found(_) => {}
                Asked::Waiting => return Polled::Waiting,
                Asked::Failed => {
                    store.fail_rule(rule);
                    return Polled::Failed;
                }
            },
            Step::Fire(records) => {
                store.fire_rule(domain, rule, records);
                return Polled::Fired;
            }
            Step::Refuse { origins, refusal } => {
                store.meet_refusal(origins, Cause::Domain(refusal));
                store.fail_rule(rule);
                return Polled::Refused;
            }
            Step::Stuck { .. } => panic!("a rule is stuck only when an answer was withheld"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Polled, poll_rule};
    use crate::graph::rule::{Awaited, Stage};
    use crate::graph::store::{Cause, Decision, RelationId, RuleId, Store, Vertex, Waiter};
    use crate::graph::toy::{
        CAST, Choose, First, Flow, Idle, LOWER, Mirror, Mode, Toy, UPPER, Value,
    };
    use crate::solve::classes::close_classes;
    use crate::solve::judge::judge_and_record_vertex;
    use crate::solve::ready::Levels;
    use crate::structure::pending::Kinds;
    use acvus_utils::LocalIdOps;

    /// The value `vertex` has taken, when it has.
    fn taken(store: &Store<Toy>, vertex: Vertex) -> Option<Value> {
        match store.decision(vertex)? {
            Decision::Value(entry) => Some(*store.value(entry)),
            Decision::Refused => None,
        }
    }

    /// A store with two undecided vertices: what a rule reads, and where it
    /// records.
    fn two_open() -> (Store<Toy>, Vertex, Vertex) {
        let mut store = Store::<Toy>::new();
        let (read, recorded) = (store.add_vertex(0), store.add_vertex(0));
        (store, read, recorded)
    }

    #[test]
    fn a_rule_that_asks_nothing_fires_when_it_is_polled_and_is_then_left_alone() {
        let (mut store, _, recorded) = two_open();
        let rule = store.defer_rule(Idle(1), vec![(recorded, LOWER)]);
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Fired);
        assert_eq!(store.stage(rule), Stage::Done);
        assert_eq!(store.pending(recorded), Kinds::NONE);
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::NotDeferred);
    }

    #[test]
    fn a_rule_waits_for_what_it_asks_and_fires_with_what_the_answer_gives() {
        let (mut store, read, recorded) = two_open();
        let roles = vec![(read, Kinds::NONE), (recorded, LOWER.with(CAST))];
        let rule = store.defer_rule(Choose(7), roles);
        store.take_woken();
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Waiting);
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Waiting);
        assert_eq!(store.stage(rule), Stage::Deferred);
        assert_eq!(store.awaits(rule), Some(Awaited::Constructor(read)));
        assert_eq!(store.relation_count(), 0);

        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        store.relate(&Toy, number, Flow, read, 0);
        assert!(store.take_woken().contains(&Waiter::Rule(rule)));
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Fired);
        assert_eq!(store.stage(rule), Stage::Done);
        assert_eq!(store.awaits(rule), None);
        // A new number goes to where the rule records, with its origin.
        let recorded_by_rule = RelationId::from_raw(1);
        assert_eq!(store.relation(recorded_by_rule).origin, 7);
        assert_eq!(store.ends(recorded_by_rule).1, recorded);
        let mut levels = Levels::new();
        assert!(judge_and_record_vertex(
            &mut store,
            &Toy,
            &mut levels,
            recorded
        ));
        assert_eq!(taken(&store, recorded), Some(Value::Number));
    }

    #[test]
    fn what_a_rule_fires_with_follows_the_answer() {
        let (mut store, read, recorded) = two_open();
        let roles = vec![(read, Kinds::NONE), (recorded, LOWER.with(CAST))];
        let rule = store.defer_rule(Choose(7), roles);
        let pair = store.add_valued_vertex(&Toy, Value::Pair, Vec::new());
        store.relate(&Toy, pair, Flow, read, 0);
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Fired);
        // What it read goes, as a cast, to where it records.
        assert_eq!(store.ends(RelationId::from_raw(1)), (read, recorded));
    }

    #[test]
    fn a_refused_rule_meets_its_refusal_once_and_fails() {
        let (mut store, read, recorded) = two_open();
        let roles = vec![(read, Kinds::NONE), (recorded, LOWER.with(CAST))];
        let rule = store.defer_rule(Choose(7), roles);
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Waiting);
        // Nothing can give what it reads a constructor.
        assert!(close_classes(&mut store));
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Refused);
        assert_eq!(store.stage(rule), Stage::Failed);
        let met = store.take_refusals();
        let [refused] = met.as_slice() else {
            panic!("one refusal is met");
        };
        assert_eq!(refused.origins, [7]);
        let refusal = "there is no constructor to choose by".to_string();
        assert_eq!(refused.cause, Cause::Domain(refusal));
        // What waited for the rule is refused with it, without a refusal.
        assert_eq!(store.failed(recorded), LOWER.with(CAST));
        let mut levels = Levels::new();
        assert!(judge_and_record_vertex(
            &mut store,
            &Toy,
            &mut levels,
            recorded
        ));
        assert_eq!(store.decision(recorded), Some(Decision::Refused));
        assert!(store.take_refusals().is_empty());
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::NotDeferred);
    }

    #[test]
    fn a_rule_fails_without_a_refusal_when_what_it_reads_was_refused() {
        let (mut store, read, recorded) = two_open();
        let rule = store.defer_rule(First(7), vec![(read, Kinds::NONE), (recorded, LOWER)]);
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Waiting);
        store.record_refused(read);
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Failed);
        assert_eq!(store.stage(rule), Stage::Failed);
        assert!(store.take_refusals().is_empty());
        assert_eq!(store.failed(recorded), LOWER);
        assert_eq!(store.relation_count(), 0);
    }

    #[test]
    fn a_rule_records_at_a_part_of_what_it_read() {
        let mut store = Store::<Toy>::new();
        let part = store.add_vertex(0);
        let pair = store.add_valued_vertex(&Toy, Value::Pair, vec![(0, part)]);
        let recorded = store.add_vertex(0);
        let rule = store.defer_rule(First(7), vec![(pair, UPPER), (recorded, LOWER)]);
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Fired);
        assert_eq!(store.ends(RelationId::from_raw(0)), (part, recorded));
    }

    #[test]
    fn a_rule_is_refused_by_what_it_read() {
        let mut store = Store::<Toy>::new();
        let unit = store.add_valued_vertex(&Toy, Value::Unit, Vec::new());
        let recorded = store.add_vertex(0);
        let rule = store.defer_rule(First(7), vec![(unit, Kinds::NONE), (recorded, LOWER)]);
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Refused);
        let met = store.take_refusals();
        let [refused] = met.as_slice() else {
            panic!("one refusal is met");
        };
        assert_eq!(refused.origins, [7]);
        assert_eq!(
            refused.cause,
            Cause::Domain("Unit has no first part".to_string())
        );
    }

    #[test]
    fn a_rule_that_fires_defers_further_rules_on_what_it_made() {
        let (mut store, read, recorded) = two_open();
        let mut levels = Levels::new();
        let rule = store.defer_rule(Mirror(7), vec![(read, Kinds::NONE), (recorded, LOWER)]);
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Waiting);
        store.record_value(&Toy, read, Value::Reference(Mode::Shared));
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Fired);
        // The value it read goes, written anew, to where it records.
        assert!(judge_and_record_vertex(
            &mut store,
            &Toy,
            &mut levels,
            recorded
        ));
        assert_eq!(
            taken(&store, recorded),
            Some(Value::Reference(Mode::Shared))
        );
        // One further rule, for the one part, waits for that part of what
        // the first rule read.
        assert_eq!(store.rule_count(), 2);
        let further = RuleId::from_raw(1);
        assert_eq!(*store.handed_over(further), Mirror(7));
        assert_eq!(poll_rule(&mut store, &Toy, further), Polled::Waiting);
        let below_read = store.part(&Toy, read, 0).expect("a reference has a part");
        let below_recorded = store
            .part(&Toy, recorded, 0)
            .expect("a reference has a part");
        assert!(!judge_and_record_vertex(
            &mut store,
            &Toy,
            &mut levels,
            below_recorded
        ));
        store.record_value(&Toy, below_read, Value::Number);
        assert_eq!(poll_rule(&mut store, &Toy, further), Polled::Fired);
        // A number has no part: no rule was deferred for one.
        assert_eq!(store.rule_count(), 2);
        // The new part the first rule made takes the number, and the part
        // of where it recorded takes it from there.
        let (written_anew, _) = store.ends(RelationId::from_raw(0));
        let between = store
            .part(&Toy, written_anew, 0)
            .expect("a reference has a part");
        assert!(judge_and_record_vertex(
            &mut store,
            &Toy,
            &mut levels,
            between
        ));
        assert!(judge_and_record_vertex(
            &mut store,
            &Toy,
            &mut levels,
            below_recorded
        ));
        assert_eq!(taken(&store, below_recorded), Some(Value::Number));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_rule_fails_without_a_refusal_when_the_constructor_it_reads_failed() {
        let (mut store, read, recorded) = two_open();
        // A rule that might have given what is read a constructor fails.
        let lost = store.defer_rule(Idle(1), vec![(read, LOWER)]);
        let roles = vec![(read, Kinds::NONE), (recorded, LOWER.with(CAST))];
        let rule = store.defer_rule(Choose(7), roles);
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Waiting);
        store.fail_rule(lost);
        assert!(close_classes(&mut store));
        assert_eq!(poll_rule(&mut store, &Toy, rule), Polled::Failed);
        assert_eq!(store.stage(rule), Stage::Failed);
        assert!(store.take_refusals().is_empty());
    }
}

//! Asking: answering a rule's question about one of its operands, or having
//! the rule wait where the answer will become known.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided*,
//!   or it has *taken a value*, or it was *refused*.
//! - A value has *parts*, each a vertex, each at a *position*.
//! - The *shared constructor* of a vertex is unknown until it becomes known;
//!   known, it is a constructor or that there is none.
//! - A *rule* has a list of vertices, its *operands*.
//! - A *question* names one operand of a rule by its index, a *path*, which
//!   is a list of positions, and a *fact*: the shared constructor, or the
//!   decision.
//! - The *end* of a question is the vertex reached from the operand by
//!   taking, for each position of the path in turn, the part at that
//!   position of the value the vertex reached so far has taken.
//! - A rule *waits at* a vertex when it is registered to be put among
//!   those woken when something about that vertex becomes known.
//!
//! # Operations
//!
//! - `answer_or_wait` answers one question of one rule.
//! - `look_up` says what `answer_or_wait` would answer, and where the answer is not
//!   known, what the rule would come to await. It notes no answer and has
//!   no rule wait.
//! - `known_answers` lists the questions a rule was answered, each with its answer
//!   as the domain is given it: the shared constructor itself, or the value
//!   the end has taken. It changes nothing.
//!
//! # What holds
//!
//! The first line that applies, going along the path from the operand,
//! decides the answer.
//!
//! | What is met                                                      | Answer           |
//! |------------------------------------------------------------------|------------------|
//! | a vertex on the way was refused                                  | failed           |
//! | a vertex on the way is undecided and a position is still to take | waiting, there   |
//! | the domain says a value on the way has no part at the position   | found: no part   |
//! | the fact is the shared constructor, and it failed at the end     | failed           |
//! | the fact is the shared constructor, and it is known at the end   | found: it        |
//! | the fact is the shared constructor, and it is unknown at the end | waiting, there   |
//! | the fact is the decision, and the end has taken a value          | found: its entry |
//! | the fact is the decision, and the end was refused                | failed           |
//! | the fact is the decision, and the end is undecided               | waiting, there   |
//!
//! 1. When the answer is waiting, the rule waits at the vertex named, for
//!    its decision, or, in the fifth line, for its shared constructor; and that
//!    is noted as what the rule awaits.
//! 2. When the answer is found, the question and the answer are noted for
//!    the rule, after those noted before.
//! 3. `answer_or_wait` makes the parts along the path that the values have and that
//!    were not made yet. It changes nothing else.
//! 4. `look_up` answers found, failed or unknown exactly where `answer_or_wait` would
//!    answer found, failed or waiting. It makes the same parts and changes
//!    nothing else.
//!
//! # Panics
//!
//! The question names no operand of the rule; or the rule was already
//! answered the same question.

use crate::domain::{Answer, Domain, Known};
pub use crate::domain::{Ask, Fact};
use crate::graph::rule::Awaited;
use crate::graph::store::{Decision, EntryId, RuleId, Shared, Store, Waiter};

/// What a question was found to have for its answer.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Found<C> {
    /// A value on the way has no part at the position the path takes.
    NoPart,
    SharedConstructor(Shared<C>),
    /// The entry of the value the end has taken.
    Value(EntryId),
}

/// A question with what it was found to have for its answer.
pub type Answered<D> = (
    Ask<<D as crate::domain::Values>::Position>,
    Found<<D as crate::domain::Values>::Constructor>,
);

/// What a question is found to have for its answer, when it is only looked
/// at.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Probed<C> {
    Found(Found<C>),
    /// The answer is not known: it is what this stands for.
    Unknown(Awaited),
    /// A vertex the answer depends on was refused, or the shared constructor
    /// asked for failed.
    Failed,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Asked<C> {
    Found(Found<C>),
    /// The rule waits where the answer will become known.
    Waiting,
    /// A vertex the answer depends on was refused.
    Failed,
}

impl<D> Store<D>
where
    D: Domain,
{
    /// What the answer to the question `ask` of `rule` is, without noting
    /// it and without having the rule wait.
    ///
    /// # Panics
    /// `ask` names no operand of `rule`.
    pub fn look_up(
        &mut self,
        domain: &D,
        rule: RuleId,
        ask: &Ask<D::Position>,
    ) -> Probed<D::Constructor> {
        let operand = self.operands(rule).nth(ask.operand);
        let (mut at, _, _) = operand.expect("a question names an operand of its rule");
        for position in &ask.path {
            match self.decision(at) {
                None => return Probed::Unknown(Awaited::Decision(at)),
                Some(Decision::Refused) => return Probed::Failed,
                Some(Decision::Value(_)) => {}
            }
            let Some(part) = self.part(domain, at, position.clone()) else {
                return Probed::Found(Found::NoPart);
            };
            at = part;
        }
        match ask.fact {
            Fact::SharedConstructor => match self.shared.get(at).cloned() {
                Some(Shared::Failed) => Probed::Failed,
                Some(shared) => Probed::Found(Found::SharedConstructor(shared)),
                None => Probed::Unknown(Awaited::Constructor(at)),
            },
            Fact::Decision => match self.decision(at) {
                Some(Decision::Value(entry)) => Probed::Found(Found::Value(entry)),
                Some(Decision::Refused) => Probed::Failed,
                None => Probed::Unknown(Awaited::Decision(at)),
            },
        }
    }

    /// Answers the question `ask` of `rule`.
    ///
    /// # Panics
    /// `ask` names no operand of `rule`, or `rule` was answered it before.
    pub fn answer_or_wait(
        &mut self,
        domain: &D,
        rule: RuleId,
        ask: &Ask<D::Position>,
    ) -> Asked<D::Constructor> {
        match self.look_up(domain, rule, ask) {
            Probed::Found(found) => {
                self.rules.note(rule, ask.clone(), found.clone());
                Asked::Found(found)
            }
            Probed::Failed => Asked::Failed,
            Probed::Unknown(awaited) => {
                let waiter = Waiter::Rule(rule);
                let known = match awaited {
                    Awaited::Decision(at) => self.decisions.wait(at, waiter).is_some(),
                    Awaited::Constructor(at) => self.shared.wait(at, waiter).is_some(),
                };
                assert!(!known, "what a rule comes to await is not known");
                self.rules.awaits(rule, awaited);
                Asked::Waiting
            }
        }
    }

    /// What was found, as the domain is given it.
    pub fn as_answer<'a>(&'a self, found: &'a Found<D::Constructor>) -> Answer<'a, D> {
        match found {
            Found::NoPart => Answer::NoPart,
            Found::SharedConstructor(Shared::Has(constructor)) => Answer::Constructor(constructor),
            Found::SharedConstructor(Shared::Absent) => Answer::NoConstructor,
            Found::SharedConstructor(Shared::Failed) => {
                unreachable!("a shared constructor that failed is not an answer")
            }
            Found::Value(entry) => Answer::Value(self.value(*entry)),
        }
    }

    /// Every question `rule` asked and was answered, with the answer as the
    /// domain is given it, in the order the rule asked.
    pub fn known_answers(&self, rule: RuleId) -> Vec<Known<'_, D>> {
        let answered = self.answered(rule).iter();
        answered
            .map(|(ask, found)| (ask, self.as_answer(found)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{Ask, Asked, Fact, Found};
    use crate::graph::store::{Decision, Shared, Store, Waiter};
    use crate::graph::toy::{Constructor, Flow, Idle, Toy, Value};
    use crate::structure::pending::Kinds;

    fn ask(operand: usize, path: &[u8], fact: Fact) -> Ask<u8> {
        Ask {
            operand,
            path: path.to_vec(),
            fact,
        }
    }

    #[test]
    fn a_shared_constructor_is_waited_for_until_it_is_known() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let open = store.add_vertex(0);
        let rule = store.defer_rule(Idle(1), vec![(open, Kinds::NONE)]);
        store.take_woken();
        let question = ask(0, &[], Fact::SharedConstructor);
        assert_eq!(store.answer_or_wait(&toy, rule, &question), Asked::Waiting);
        assert_eq!(store.take_woken(), []);

        let pair = store.add_valued_vertex(&toy, Value::Pair, Vec::new());
        store.relate(&toy, pair, Flow, open, 0);
        assert_eq!(store.take_woken(), [Waiter::Rule(rule)]);
        let found = Found::SharedConstructor(Shared::Has(Constructor::Pair));
        assert_eq!(
            store.answer_or_wait(&toy, rule, &question),
            Asked::Found(found.clone())
        );
        assert_eq!(store.answered(rule), [(question, found)]);
    }

    #[test]
    fn an_decision_along_a_path_is_waited_for_where_the_path_stops() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let outer = store.add_vertex(0);
        let rule = store.defer_rule(Idle(1), vec![(outer, Kinds::NONE)]);
        store.take_woken();
        let question = ask(0, &[0], Fact::Decision);
        // The operand is undecided and a position is still to take.
        assert_eq!(store.answer_or_wait(&toy, rule, &question), Asked::Waiting);
        store.record_value(&toy, outer, Value::Boxed);
        assert_eq!(store.take_woken(), [Waiter::Rule(rule)]);
        // Its part was made by asking, and is undecided.
        assert_eq!(store.answer_or_wait(&toy, rule, &question), Asked::Waiting);
        let part = store.part(&toy, outer, 0).expect("a box has a part at 0");
        store.record_value(&toy, part, Value::Number);
        assert_eq!(store.take_woken(), [Waiter::Rule(rule)]);
        let Some(Decision::Value(entry)) = store.decision(part) else {
            panic!("the part has taken a value");
        };
        assert_eq!(
            store.answer_or_wait(&toy, rule, &question),
            Asked::Found(Found::Value(entry))
        );
    }

    #[test]
    fn a_position_the_value_has_no_part_at_is_answered_so() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let unit = store.add_valued_vertex(&toy, Value::Unit, Vec::new());
        let rule = store.defer_rule(Idle(1), vec![(unit, Kinds::NONE)]);
        let question = ask(0, &[0], Fact::SharedConstructor);
        assert_eq!(
            store.answer_or_wait(&toy, rule, &question),
            Asked::Found(Found::NoPart)
        );
    }

    #[test]
    fn a_refused_vertex_on_the_way_or_at_the_end_fails_the_question() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let refused = store.add_vertex(0);
        store.record_refused(refused);
        let rule = store.defer_rule(Idle(1), vec![(refused, Kinds::NONE)]);
        assert_eq!(
            store.answer_or_wait(&toy, rule, &ask(0, &[], Fact::Decision)),
            Asked::Failed
        );
        assert_eq!(
            store.answer_or_wait(&toy, rule, &ask(0, &[0], Fact::SharedConstructor)),
            Asked::Failed
        );
        assert_eq!(store.answered(rule), []);
    }

    #[test]
    #[should_panic(expected = "a rule asks for a fact once")]
    fn a_question_that_was_answered_is_not_asked_again() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        let rule = store.defer_rule(Idle(1), vec![(number, Kinds::NONE)]);
        let question = ask(0, &[], Fact::Decision);
        store.answer_or_wait(&toy, rule, &question);
        store.answer_or_wait(&toy, rule, &question);
    }

    #[test]
    fn what_a_rule_awaits_is_where_its_last_question_stopped() {
        use crate::graph::rule::Awaited;
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let outer = store.add_vertex(0);
        let rule = store.defer_rule(Idle(1), vec![(outer, Kinds::NONE)]);
        assert_eq!(store.awaits(rule), None);
        // A question along a path stops at the first vertex that has not
        // taken a value.
        let below = ask(0, &[0], Fact::SharedConstructor);
        assert_eq!(store.answer_or_wait(&toy, rule, &below), Asked::Waiting);
        assert_eq!(store.awaits(rule), Some(Awaited::Decision(outer)));
        store.record_value(&toy, outer, Value::Boxed);
        assert_eq!(store.answer_or_wait(&toy, rule, &below), Asked::Waiting);
        let part = store.part(&toy, outer, 0).expect("a box has a part");
        assert_eq!(store.awaits(rule), Some(Awaited::Constructor(part)));
        // Once it is answered a question it awaits nothing.
        let itself = ask(0, &[], Fact::Decision);
        assert!(matches!(
            store.answer_or_wait(&toy, rule, &itself),
            Asked::Found(_)
        ));
        assert_eq!(store.awaits(rule), None);
        let decision_below = ask(0, &[0], Fact::Decision);
        assert_eq!(
            store.answer_or_wait(&toy, rule, &decision_below),
            Asked::Waiting
        );
        assert_eq!(store.awaits(rule), Some(Awaited::Decision(part)));
        store.fail_rule(rule);
        assert_eq!(store.awaits(rule), None);
    }

    #[test]
    fn a_rule_that_fires_while_it_awaits_something_awaits_nothing_afterwards() {
        use crate::graph::rule::Awaited;
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let open = store.add_vertex(0);
        let rule = store.defer_rule(Idle(1), vec![(open, Kinds::NONE)]);
        let question = ask(0, &[], Fact::Decision);
        assert_eq!(store.answer_or_wait(&toy, rule, &question), Asked::Waiting);
        assert_eq!(store.awaits(rule), Some(Awaited::Decision(open)));
        store.begin_firing(rule);
        assert_eq!(store.awaits(rule), None);
        store.end_firing();
        assert_eq!(store.awaits(rule), None);
    }
}

//! Asking: answering a rule's question about one of its operands, or having
//! the rule wait where the answer will become known.
//!
//! # Terms
//!
//! - A *variable* stands for one type that is not yet known. It is *open*,
//!   or it has *become a whole*, or it was *refused*.
//! - A whole has *parts*, each a variable, each at a *position*.
//! - The *shared category* of a variable is unknown until it becomes known;
//!   known, it is a category or that there is none.
//! - A *rule* has a list of variables, its *operands*.
//! - A *question* names one operand of a rule by its index, a *path*, which
//!   is a list of positions, and a *fact*: the shared category, or the
//!   outcome.
//! - The *end* of a question is the variable reached from the operand by
//!   taking, for each position of the path in turn, the part at that
//!   position of the whole the variable reached so far has become.
//! - A rule *waits at* a variable when it is registered to be put among
//!   those woken when something about that variable becomes known.
//!
//! # Operations
//!
//! - `ask` answers one question of one rule.
//! - `probe` says what `ask` would answer, and where the answer is not
//!   known, what the rule would come to await. It notes no answer and has
//!   no rule wait.
//! - `known` lists the questions a rule was answered, each with its answer
//!   as the domain is given it: the shared category itself, or the whole
//!   the end has become. It changes nothing.
//!
//! # What holds
//!
//! The first line that applies, going along the path from the operand,
//! decides the answer.
//!
//! | What is met                                                   | Answer            |
//! |---------------------------------------------------------------|-------------------|
//! | a variable on the way was refused                             | failed            |
//! | a variable on the way is open and a position is still to take | waiting, there    |
//! | the domain says a whole on the way has no part at the position| found: no part    |
//! | the fact is the shared category, and it failed at the end     | failed            |
//! | the fact is the shared category, and it is known at the end   | found: it         |
//! | the fact is the shared category, and it is unknown at the end | waiting, there    |
//! | the fact is the outcome, and the end has become a whole       | found: its entry  |
//! | the fact is the outcome, and the end was refused              | failed            |
//! | the fact is the outcome, and the end is open                  | waiting, there    |
//!
//! 1. When the answer is waiting, the rule waits at the variable named, for
//!    its outcome, or, in the fifth line, for its shared category; and that
//!    is noted as what the rule awaits.
//! 2. When the answer is found, the question and the answer are noted for
//!    the rule, after those noted before.
//! 3. `ask` makes the parts along the path that the wholes have and that
//!    were not made yet. It changes nothing else.
//! 4. `probe` answers found, failed or unknown exactly where `ask` would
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
use crate::graph::store::{EntryId, Outcome, RuleId, Shared, Store, Waiter};

/// What a question was found to have for its answer.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Found<C> {
    /// A whole on the way has no part at the position the path takes.
    NoPart,
    SharedCategory(Shared<C>),
    /// The entry of the whole the end has become.
    Whole(EntryId),
}

/// A question with what it was found to have for its answer.
pub type Answered<D> = (
    Ask<<D as crate::domain::Wholes>::Position>,
    Found<<D as crate::domain::Wholes>::Category>,
);

/// What a question is found to have for its answer, when it is only looked
/// at.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Probed<C> {
    Found(Found<C>),
    /// The answer is not known: it is what this stands for.
    Unknown(Awaited),
    /// A variable the answer depends on was refused, or the shared category
    /// asked for failed.
    Failed,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Asked<C> {
    Found(Found<C>),
    /// The rule waits where the answer will become known.
    Waiting,
    /// A variable the answer depends on was refused.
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
    pub fn probe(
        &mut self,
        domain: &D,
        rule: RuleId,
        ask: &Ask<D::Position>,
    ) -> Probed<D::Category> {
        let operand = self.operands(rule).nth(ask.operand);
        let (mut at, _, _) = operand.expect("a question names an operand of its rule");
        for position in &ask.path {
            match self.outcome(at) {
                None => return Probed::Unknown(Awaited::Outcome(at)),
                Some(Outcome::Refused) => return Probed::Failed,
                Some(Outcome::Whole(_)) => {}
            }
            let Some(part) = self.part(domain, at, position.clone()) else {
                return Probed::Found(Found::NoPart);
            };
            at = part;
        }
        match ask.fact {
            Fact::SharedCategory => match self.shared.get(at).cloned() {
                Some(Shared::Failed) => Probed::Failed,
                Some(shared) => Probed::Found(Found::SharedCategory(shared)),
                None => Probed::Unknown(Awaited::Category(at)),
            },
            Fact::Outcome => match self.outcome(at) {
                Some(Outcome::Whole(entry)) => Probed::Found(Found::Whole(entry)),
                Some(Outcome::Refused) => Probed::Failed,
                None => Probed::Unknown(Awaited::Outcome(at)),
            },
        }
    }

    /// Answers the question `ask` of `rule`.
    ///
    /// # Panics
    /// `ask` names no operand of `rule`, or `rule` was answered it before.
    pub fn ask(&mut self, domain: &D, rule: RuleId, ask: &Ask<D::Position>) -> Asked<D::Category> {
        match self.probe(domain, rule, ask) {
            Probed::Found(found) => {
                self.rules.note(rule, ask.clone(), found.clone());
                Asked::Found(found)
            }
            Probed::Failed => Asked::Failed,
            Probed::Unknown(awaited) => {
                let waiter = Waiter::Rule(rule);
                let known = match awaited {
                    Awaited::Outcome(at) => self.outcomes.wait(at, waiter).is_some(),
                    Awaited::Category(at) => self.shared.wait(at, waiter).is_some(),
                };
                assert!(!known, "what a rule comes to await is not known");
                self.rules.awaits(rule, awaited);
                Asked::Waiting
            }
        }
    }

    /// What was found, as the domain is given it.
    pub fn answer<'a>(&'a self, found: &'a Found<D::Category>) -> Answer<'a, D> {
        match found {
            Found::NoPart => Answer::NoPart,
            Found::SharedCategory(Shared::Has(category)) => Answer::Category(category),
            Found::SharedCategory(Shared::Absent) => Answer::NoCategory,
            Found::SharedCategory(Shared::Failed) => {
                unreachable!("a shared category that failed is not an answer")
            }
            Found::Whole(entry) => Answer::Whole(self.whole(*entry)),
        }
    }

    /// Every question `rule` asked and was answered, with the answer as the
    /// domain is given it, in the order the rule asked.
    pub fn known(&self, rule: RuleId) -> Vec<Known<'_, D>> {
        let answered = self.answered(rule).iter();
        answered
            .map(|(ask, found)| (ask, self.answer(found)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{Ask, Asked, Fact, Found};
    use crate::graph::store::{Outcome, Shared, Store, Waiter};
    use crate::graph::toy::{Category, Flow, Idle, Toy, Whole};
    use crate::structure::pending::Kinds;

    fn ask(operand: usize, path: &[u8], fact: Fact) -> Ask<u8> {
        Ask {
            operand,
            path: path.to_vec(),
            fact,
        }
    }

    #[test]
    fn a_shared_category_is_waited_for_until_it_is_known() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let open = store.open(0);
        let rule = store.defer(Idle(1), vec![(open, Kinds::NONE)]);
        store.take_woken();
        let question = ask(0, &[], Fact::SharedCategory);
        assert_eq!(store.ask(&toy, rule, &question), Asked::Waiting);
        assert_eq!(store.take_woken(), []);

        let pair = store.born(&toy, Whole::Pair, Vec::new());
        store.relate(&toy, pair, Flow, open, 0);
        assert_eq!(store.take_woken(), [Waiter::Rule(rule)]);
        let found = Found::SharedCategory(Shared::Has(Category::Pair));
        assert_eq!(
            store.ask(&toy, rule, &question),
            Asked::Found(found.clone())
        );
        assert_eq!(store.answered(rule), [(question, found)]);
    }

    #[test]
    fn an_outcome_along_a_path_is_waited_for_where_the_path_stops() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let outer = store.open(0);
        let rule = store.defer(Idle(1), vec![(outer, Kinds::NONE)]);
        store.take_woken();
        let question = ask(0, &[0], Fact::Outcome);
        // The operand is open and a position is still to take.
        assert_eq!(store.ask(&toy, rule, &question), Asked::Waiting);
        store.become_whole(&toy, outer, Whole::Boxed);
        assert_eq!(store.take_woken(), [Waiter::Rule(rule)]);
        // Its part was made by asking, and is open.
        assert_eq!(store.ask(&toy, rule, &question), Asked::Waiting);
        let part = store.part(&toy, outer, 0).expect("a box has a part at 0");
        store.become_whole(&toy, part, Whole::Number);
        assert_eq!(store.take_woken(), [Waiter::Rule(rule)]);
        let Some(Outcome::Whole(entry)) = store.outcome(part) else {
            panic!("the part has become a whole");
        };
        assert_eq!(
            store.ask(&toy, rule, &question),
            Asked::Found(Found::Whole(entry))
        );
    }

    #[test]
    fn a_position_the_whole_has_no_part_at_is_answered_so() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let unit = store.born(&toy, Whole::Unit, Vec::new());
        let rule = store.defer(Idle(1), vec![(unit, Kinds::NONE)]);
        let question = ask(0, &[0], Fact::SharedCategory);
        assert_eq!(
            store.ask(&toy, rule, &question),
            Asked::Found(Found::NoPart)
        );
    }

    #[test]
    fn a_refused_variable_on_the_way_or_at_the_end_fails_the_question() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let refused = store.open(0);
        store.refuse(refused);
        let rule = store.defer(Idle(1), vec![(refused, Kinds::NONE)]);
        assert_eq!(
            store.ask(&toy, rule, &ask(0, &[], Fact::Outcome)),
            Asked::Failed
        );
        assert_eq!(
            store.ask(&toy, rule, &ask(0, &[0], Fact::SharedCategory)),
            Asked::Failed
        );
        assert_eq!(store.answered(rule), []);
    }

    #[test]
    #[should_panic(expected = "a rule asks for a fact once")]
    fn a_question_that_was_answered_is_not_asked_again() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let number = store.born(&toy, Whole::Number, Vec::new());
        let rule = store.defer(Idle(1), vec![(number, Kinds::NONE)]);
        let question = ask(0, &[], Fact::Outcome);
        store.ask(&toy, rule, &question);
        store.ask(&toy, rule, &question);
    }

    #[test]
    fn what_a_rule_awaits_is_where_its_last_question_stopped() {
        use crate::graph::rule::Awaited;
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let outer = store.open(0);
        let rule = store.defer(Idle(1), vec![(outer, Kinds::NONE)]);
        assert_eq!(store.awaits(rule), None);
        // A question along a path stops at the first variable that has not
        // become a whole.
        let below = ask(0, &[0], Fact::SharedCategory);
        assert_eq!(store.ask(&toy, rule, &below), Asked::Waiting);
        assert_eq!(store.awaits(rule), Some(Awaited::Outcome(outer)));
        store.become_whole(&toy, outer, Whole::Boxed);
        assert_eq!(store.ask(&toy, rule, &below), Asked::Waiting);
        let part = store.part(&toy, outer, 0).expect("a box has a part");
        assert_eq!(store.awaits(rule), Some(Awaited::Category(part)));
        // Once it is answered a question it awaits nothing.
        let itself = ask(0, &[], Fact::Outcome);
        assert!(matches!(store.ask(&toy, rule, &itself), Asked::Found(_)));
        assert_eq!(store.awaits(rule), None);
        let outcome_below = ask(0, &[0], Fact::Outcome);
        assert_eq!(store.ask(&toy, rule, &outcome_below), Asked::Waiting);
        assert_eq!(store.awaits(rule), Some(Awaited::Outcome(part)));
        store.fail(rule);
        assert_eq!(store.awaits(rule), None);
    }

    #[test]
    fn a_rule_that_fires_while_it_awaits_something_awaits_nothing_afterwards() {
        use crate::graph::rule::Awaited;
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let open = store.open(0);
        let rule = store.defer(Idle(1), vec![(open, Kinds::NONE)]);
        let question = ask(0, &[], Fact::Outcome);
        assert_eq!(store.ask(&toy, rule, &question), Asked::Waiting);
        assert_eq!(store.awaits(rule), Some(Awaited::Outcome(open)));
        store.begin(rule);
        assert_eq!(store.awaits(rule), None);
        store.end();
        assert_eq!(store.awaits(rule), None);
    }
}

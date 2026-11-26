//! Rules: what the domain has deferred, kept until it is to act.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value.
//! - A *rule* is what the domain hands over to be kept, with a list of
//!   vertices, its *operands*, and for each operand a kind set, its *role*
//!   at that operand: the kinds of what the rule may bring to it.
//! - A *hold* says that something of some kinds may still be brought to a
//!   vertex.
//! - The *stage* of a rule is one of: *deferred*, from when it is handed
//!   over; *firing*, while the domain acts on it; *done*, after that; or
//!   *failed*, when it is given up before it fired.
//! - For every vertex there is a kind set of what *failed rules would have
//!   brought* to it.
//! - A deferred rule *awaits* at most one thing: the decision of a vertex,
//!   or the shared constructor of a vertex. It is what the question the rule
//!   last asked, and was not answered, stopped at.
//!
//! # Operations
//!
//! - `defer_rule` takes a rule, its operands and its roles.
//! - `fail_rule` gives up a deferred rule.
//! - `start_rule` and `finish_rule` take a rule from deferred to firing and from
//!   firing to done; they are used by the code that brackets a firing.
//! - The rest read a rule.
//!
//! # What holds
//!
//! 1. A stage never goes back: from deferred to firing or to failed, from
//!    firing to done, and from done and from failed nowhere.
//! 2. While a rule is deferred or firing, there is for each of its operands
//!    one live hold on that operand with the role of the rule there. Once it
//!    is done or failed, no hold placed for it is live. No other hold is
//!    placed for a rule.
//! 3. What the domain handed over can be read, unchanged, while the rule is
//!    deferred. It is given back exactly once, by `start_rule`, unchanged. A rule
//!    that fails is never given back.
//! 4. When a rule fails, its role at each operand is added to what failed
//!    rules would have brought to that operand. That kind set only grows.
//! 5. A rule is put among those woken once when it is deferred.
//! 6. A rule awaits nothing when it is deferred, after it was answered a
//!    question, and once it is firing, done or failed. What it awaits is
//!    set only by the code that answers its questions.
//!
//! # Panics
//!
//! `fail_rule`, `start_rule` or `handed_over` is applied to a rule that is not
//! deferred, or `finish_rule` to one that is not firing.

use crate::domain::Domain;
use crate::graph::ask::{Answered, Ask, Found};
use crate::graph::store::{HoldId, RuleId, Store, Vertex, Waiter};
use crate::structure::pending::Kinds;
use acvus_utils::{LocalFactory, LocalVec};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Stage {
    Deferred,
    Firing,
    Done,
    Failed,
}

/// What a deferred rule awaits.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Awaited {
    /// The decision of this vertex.
    Decision(Vertex),
    /// The shared constructor of this vertex.
    Constructor(Vertex),
}

#[derive(Clone, Copy)]
struct Operand {
    vertex: Vertex,
    role: Kinds,
    hold: HoldId,
}

struct Rule<D>
where
    D: Domain,
{
    /// What the domain handed over, until it is given back.
    kept: Option<D::Rule>,
    operands: Vec<Operand>,
    stage: Stage,
    /// What the rule asked and was answered, in the order it asked.
    answered: Vec<Answered<D>>,
    awaits: Option<Awaited>,
}

/// The rules. Only this module changes the stage of a rule.
pub struct Rules<D>
where
    D: Domain,
{
    rules: LocalVec<RuleId, Rule<D>>,
}

impl<D> Rules<D>
where
    D: Domain,
{
    pub(super) fn new() -> Self {
        Self {
            rules: LocalFactory::new().build_vec(|| unreachable!("no rule was deferred")),
        }
    }

    /// Notes that `rule` asked `ask` and was answered `found`.
    ///
    /// # Panics
    /// `rule` was answered `ask` before.
    pub(super) fn note(
        &mut self,
        rule: RuleId,
        ask: Ask<D::Position>,
        found: Found<D::Constructor>,
    ) {
        let answered = &mut self.rules[rule].answered;
        assert!(
            answered.iter().all(|(asked, _)| *asked != ask),
            "a rule asks for a fact once"
        );
        answered.push((ask, found));
        self.rules[rule].awaits = None;
    }

    /// Notes that the deferred rule `rule` awaits `awaited`.
    pub(super) fn awaits(&mut self, rule: RuleId, awaited: Awaited) {
        let kept = &mut self.rules[rule];
        assert!(
            kept.stage == Stage::Deferred,
            "only a deferred rule awaits something"
        );
        kept.awaits = Some(awaited);
    }
}

impl<D> Store<D>
where
    D: Domain,
{
    /// Keeps `rule` with each listed vertex as an operand and the listed
    /// kind set as its role there.
    pub fn defer_rule(&mut self, rule: D::Rule, operands: Vec<(Vertex, Kinds)>) -> RuleId {
        let mut held = Vec::with_capacity(operands.len());
        for (vertex, role) in operands {
            let vertex = self.blocks.representative(vertex);
            let hold = self.pending.hold(vertex, role);
            held.push(Operand { vertex, role, hold });
        }
        let id = self.rules.rules.push(Rule {
            kept: Some(rule),
            operands: held,
            stage: Stage::Deferred,
            answered: Vec::new(),
            awaits: None,
        });
        self.woken.push(Waiter::Rule(id));
        id
    }

    /// Releases the holds placed for `rule`.
    fn release_holds(&mut self, rule: RuleId) {
        for at in 0..self.rules.rules[rule].operands.len() {
            let hold = self.rules.rules[rule].operands[at].hold;
            self.release_hold(Some(hold));
        }
    }

    /// Gives up the deferred rule `rule`.
    ///
    /// # Panics
    /// `rule` is not deferred.
    pub fn fail_rule(&mut self, rule: RuleId) {
        let kept = &mut self.rules.rules[rule];
        assert!(
            kept.stage == Stage::Deferred,
            "a rule that fails is deferred"
        );
        kept.stage = Stage::Failed;
        kept.kept = None;
        kept.awaits = None;
        self.release_holds(rule);
        for at in 0..self.rules.rules[rule].operands.len() {
            let Operand { vertex, role, .. } = self.rules.rules[rule].operands[at];
            let vertex = self.blocks.representative(vertex);
            self.failed[vertex] = self.failed[vertex].with(role);
            self.touched.push(vertex);
        }
    }

    /// Takes `rule` from deferred to firing and gives back what the domain
    /// handed over.
    ///
    /// # Panics
    /// `rule` is not deferred.
    pub(super) fn start_rule(&mut self, rule: RuleId) -> D::Rule {
        let kept = &mut self.rules.rules[rule];
        assert!(
            kept.stage == Stage::Deferred,
            "a rule that fires is deferred"
        );
        kept.stage = Stage::Firing;
        kept.awaits = None;
        kept.kept
            .take()
            .expect("a deferred rule keeps what was handed over")
    }

    /// Takes `rule` from firing to done.
    ///
    /// # Panics
    /// `rule` is not firing.
    pub(super) fn finish_rule(&mut self, rule: RuleId) {
        let kept = &mut self.rules.rules[rule];
        assert!(
            kept.stage == Stage::Firing,
            "a rule that is done was firing"
        );
        kept.stage = Stage::Done;
        self.release_holds(rule);
    }

    pub fn stage(&self, rule: RuleId) -> Stage {
        self.rules.rules[rule].stage
    }

    /// What the domain handed over for the deferred rule `rule`.
    ///
    /// # Panics
    /// `rule` is not deferred.
    pub fn handed_over(&self, rule: RuleId) -> &D::Rule {
        let kept = &self.rules.rules[rule];
        assert!(
            kept.stage == Stage::Deferred,
            "what was handed over is read while the rule is deferred"
        );
        kept.kept
            .as_ref()
            .expect("a deferred rule keeps what was handed over")
    }

    /// How many rules were deferred. Their keys have the indices below it.
    pub fn rule_count(&self) -> usize {
        self.rules.rules.len()
    }

    /// The operands of `rule`, each with the role of the rule there and the
    /// hold placed for it.
    pub fn operands(&self, rule: RuleId) -> impl Iterator<Item = (Vertex, Kinds, HoldId)> + '_ {
        let operands = self.rules.rules[rule].operands.iter();
        operands.map(|operand| (operand.vertex, operand.role, operand.hold))
    }

    /// What the deferred rule `rule` awaits, if it awaits something. The
    /// vertex is the one it was when the rule came to await it.
    pub fn awaits(&self, rule: RuleId) -> Option<Awaited> {
        self.rules.rules[rule].awaits
    }

    /// What `rule` asked and was answered, in the order it asked.
    pub fn answered(&self, rule: RuleId) -> &[Answered<D>] {
        &self.rules.rules[rule].answered
    }

    /// The kinds of what rules that failed would have brought to `vertex`.
    pub fn failed(&self, vertex: Vertex) -> Kinds {
        self.failed[self.states.named(vertex)]
    }
}

#[cfg(test)]
mod tests {
    use super::Stage;
    use crate::graph::store::{Store, Waiter};
    use crate::graph::toy::{Idle, LOWER, Toy, UPPER};
    use crate::structure::pending::Kinds;

    #[test]
    fn a_deferred_rule_holds_its_roles_until_it_fails_and_leaves_them_as_failed() {
        let mut store = Store::<Toy>::new();
        let (left, right) = (store.add_vertex(0), store.add_vertex(0));
        let rule = store.defer_rule(Idle(7), vec![(left, UPPER), (right, LOWER)]);
        assert_eq!(store.take_woken(), [Waiter::Rule(rule)]);
        assert_eq!(store.stage(rule), Stage::Deferred);
        assert_eq!((store.pending(left), store.pending(right)), (UPPER, LOWER));
        assert_eq!(
            (store.failed(left), store.failed(right)),
            (Kinds::NONE, Kinds::NONE)
        );

        store.fail_rule(rule);
        assert_eq!(store.stage(rule), Stage::Failed);
        assert_eq!(
            (store.pending(left), store.pending(right)),
            (Kinds::NONE, Kinds::NONE)
        );
        assert_eq!((store.failed(left), store.failed(right)), (UPPER, LOWER));
    }

    #[test]
    #[should_panic(expected = "a rule that fails is deferred")]
    fn a_rule_does_not_fail_twice() {
        let mut store = Store::<Toy>::new();
        let rule = store.defer_rule(Idle(7), Vec::new());
        store.fail_rule(rule);
        store.fail_rule(rule);
    }

    #[test]
    #[should_panic(expected = "a rule that fires is deferred")]
    fn a_rule_that_failed_does_not_fire() {
        let mut store = Store::<Toy>::new();
        let rule = store.defer_rule(Idle(7), Vec::new());
        store.fail_rule(rule);
        store.begin_firing(rule);
    }
}

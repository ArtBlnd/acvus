//! What is done when the agenda is empty: classes that are below one
//! another are made one, what rests is asked at the fixpoint, and what that
//! leaves is asked at a fixpoint that is the last.

use super::Solver;
use super::requests::Kind;
use crate::graph::ClassId;
use crate::model::{Decided, Stage, TypeModel};

impl<M> Solver<M>
where
    M: TypeModel,
{
    /// Makes one class of each group of classes that have no signature and
    /// are below one another, and says whether there was one. Being below
    /// is an order, so such classes are one type: see [`TypeModel`]. And
    /// each waits for the signature of the next, which is asked for only
    /// after that one has what is below it: nothing that is asked ends
    /// that. They are made one each time the agenda is empty, before
    /// anything is asked at the fixpoint.
    ///
    /// A class that has its signature is in no group, and no group is
    /// looked for by way of it: nothing waits for it, and what flows into
    /// it and out of it is for the type system to say, as of any other
    /// bound.
    ///
    /// A class never comes to have no signature, so a group that was not
    /// there when this last looked has a bound in it that was not: one that
    /// [`Solver::flow`] put, or one that an end of was merged. So it has in
    /// it the class that was put above another, or the class that the merge
    /// left; each has a class below it, and was kept for this. A group is
    /// found whole from any class of it.
    ///
    /// It goes once through the classes without a signature that are below
    /// those that were kept, and through the bounds of each.
    pub(super) fn merge_cycles(&mut self) -> bool {
        let Self {
            graph,
            requests,
            agenda,
            ..
        } = self;
        let has_no_signature = |class: ClassId| !requests.has_signature(class);
        let groups = graph.below_one_another(agenda.take_rebounded(), has_no_signature);
        let merged = !groups.is_empty();
        for group in groups {
            for pair in group.windows(2) {
                self.union(pair[0], pair[1]);
            }
        }
        // The classes these merges changed are on no cycle. Were two of them
        // on one, or one of them and a class below it, they were below one
        // another before, and are one class now.
        self.agenda.forget_rebounded();
        merged
    }

    /// Asks the instances that rest and whose turn it is, all about the
    /// graph as it is, and applies what they answer; says whether that
    /// changed anything.
    ///
    /// Each that is not ready waits from when it is asked, which is before
    /// anything is applied: so it is asked again for what another answered
    /// in this round, too.
    pub(super) fn ask_instances_at_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let mut answers = Vec::new();
        for request in self.agenda.take_resting(Kind::Instance, Stage::Fixpoint) {
            if let Some(turn) = self.turn(request, Stage::Fixpoint) {
                answers.push((request, self.ask_instance(turn, context)));
            }
        }
        let mut changed = false;
        for (request, answer) in answers {
            changed |= answer.says_something();
            self.apply_instance(request, answer, context);
        }
        changed
    }

    /// Asks for the signatures that rest and whose turn it is, all about
    /// the graph as it is, and makes those that are ready; says whether one
    /// was made.
    ///
    /// This is done when the instances that rest had nothing to say. So the
    /// class of each signature that is asked for has what is below it, and
    /// its instances were given that and have answered what they can: see
    /// [`Solver::turn`]. A signature that is made here has classes above
    /// instantiate it, and none of those has a signature asked for in this
    /// round: until now a class below each had none.
    pub(super) fn ask_signatures_at_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let mut ready = Vec::new();
        for request in self.agenda.take_resting(Kind::Signature, Stage::Fixpoint) {
            if let Some(turn) = self.turn(request, Stage::Fixpoint) {
                let asked = self.ask_signature(turn, context);
                ready.extend(asked.map(|signature| (request, signature)));
            }
        }
        let made = !ready.is_empty();
        for (request, signature) in ready {
            self.sign(request, signature);
        }
        made
    }

    /// Asks about the classes that have no value and have changed since
    /// they were last asked about at a fixpoint, all about the graph as it
    /// is, and takes what is said; says whether one was decided.
    ///
    /// One that is not decided is asked about again at a fixpoint that is
    /// the last.
    pub(super) fn decide_at_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let mut said = Vec::new();
        for class in self.agenda.take_valueless(Stage::Fixpoint) {
            match self.ask_decide(class, None, Stage::Fixpoint, context) {
                Some(decided) => said.push(Said::of(self, class, decided)),
                None => self.agenda.decide_at_last(class),
            }
        }
        let decided = !said.is_empty();
        for said in said {
            self.take_said(said);
        }
        decided
    }

    /// Asks whatever is still not made, and about every class that still has
    /// no value, at a fixpoint that is the last: all about the graph as it
    /// is, before any answer is applied. Says whether that changed anything.
    ///
    /// It is done when everything that is asked at the fixpoint had nothing
    /// to answer. What does not answer now is not asked again until the
    /// graph changes.
    pub(super) fn ask_at_last_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let stage = Stage::AtLastFixpoint;
        let mut answers = Vec::new();
        for request in self.agenda.take_resting(Kind::Instance, stage) {
            if let Some(turn) = self.turn(request, stage) {
                answers.push((request, self.ask_instance(turn, context)));
            }
        }
        let mut ready = Vec::new();
        for request in self.agenda.take_resting(Kind::Signature, stage) {
            if let Some(turn) = self.turn(request, stage) {
                let asked = self.ask_signature(turn, context);
                ready.extend(asked.map(|signature| (request, signature)));
            }
        }
        let mut said = Vec::new();
        for class in self.agenda.take_valueless(stage) {
            let decided = self.ask_decide(class, None, stage, context);
            said.extend(decided.map(|decided| Said::of(self, class, decided)));
        }

        let mut changed = !ready.is_empty() || !said.is_empty();
        for (request, answer) in answers {
            changed |= answer.says_something();
            self.apply_instance(request, answer, context);
        }
        for (request, signature) in ready {
            self.sign(request, signature);
        }
        for said in said {
            self.take_said(said);
        }
        changed
    }

    /// Takes the quotient that was said of a class at a fixpoint, if the
    /// class is still what it was asked about as. One that an answer applied
    /// before this made one with another has changed: it is to be decided
    /// again, of everything that is in it now, and what was said of a part
    /// of it is dropped.
    fn take_said(&mut self, said: Said<M::Quotient>) {
        let Said {
            class,
            len,
            decided: Decided { quotient, parts },
        } = said;
        if self.members.is_class(class) && self.members.len(class) == len {
            self.take(class, quotient, parts);
        }
    }
}

/// What the type system said a class without a value is, at a fixpoint.
struct Said<Q> {
    /// The class, by the name it was asked about by.
    class: ClassId,
    /// How many ids `decide` was given of it.
    len: usize,
    decided: Decided<Q>,
}

impl<Q> Said<Q> {
    fn of<M>(solver: &Solver<M>, class: ClassId, decided: Decided<Q>) -> Self
    where
        M: TypeModel<Quotient = Q>,
    {
        Self {
            class,
            len: solver.members.len(class),
            decided,
        }
    }
}

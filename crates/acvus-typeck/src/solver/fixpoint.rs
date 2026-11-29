//! What is done when the agenda is empty: classes that are below one
//! another are made one, and what rests is asked at the fixpoint.

use std::collections::HashSet;

use super::Solver;
use super::requests::{Kind, Making};
use crate::graph::ClassId;
use crate::model::{Stage, TypeModel};

impl<M> Solver<M>
where
    M: TypeModel,
{
    /// Makes one class of each group of classes that have no quotient and
    /// are below one another, and says whether there was one. Being below
    /// is an order, so such classes are one type: see [`TypeModel`]. They
    /// are made one each time the agenda is empty, before anything is asked
    /// at the fixpoint.
    ///
    /// A class that has its quotient is in no group, and no group is looked
    /// for by way of it: it is the type it is, and what flows into it and
    /// out of it is for the type system to say, as of any other bound.
    ///
    /// A class never comes to have no quotient, so a group that was not
    /// there when this last looked has a bound in it that was not: one that
    /// [`Solver::flow`] put, or one that an end of was merged. So it has in
    /// it the class that was put above another, or the class that the merge
    /// left; each has a class below it, and was kept for this. A group is
    /// found whole from any class of it.
    ///
    /// It goes once through the classes without a quotient that are below
    /// those that were kept, and through the bounds of each.
    pub(super) fn merge_cycles(&mut self) -> bool {
        let Self {
            graph,
            members,
            agenda,
            ..
        } = self;
        let has_no_quotient = |class: ClassId| members.quotient(class).is_none();
        let groups = graph.below_one_another(agenda.take_rebounded(), has_no_quotient);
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

    /// Asks the instances that rest, all about the graph as it is, and
    /// applies what they answer; says whether that changed anything.
    ///
    /// One that rests was asked, so every class below its class had its
    /// signature then; and it is put on the agenda, which is to rest no
    /// more, whenever a class comes below its class.
    ///
    /// Each that is not ready waits from when it is asked, which is before
    /// anything is applied: so it is asked again for what another answered
    /// in this round, too.
    pub(super) fn ask_instances_at_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let mut answers = Vec::new();
        for request in self.agenda.take_resting(Kind::Instance) {
            let answer = self.ask_instance(request, Stage::Fixpoint, context);
            answers.push((request, answer));
        }
        let mut changed = false;
        for (request, answer) in answers {
            changed |= answer.says_something();
            self.apply_instance(request, answer, context);
        }
        changed
    }

    /// Asks the signatures that rest, all about the graph as it is, and
    /// makes those that are ready; says whether one was made.
    ///
    /// A signature is made of classes that nothing has anything more to say
    /// of. An instance that still waits for a signature has said nothing
    /// yet, of its class or of what its class has for parts, all the way
    /// in: a signature that read one of those classes is not made in this
    /// round, and is asked again at the next fixpoint. Where that leaves
    /// none to make, the signatures wait for one another, and are made
    /// together.
    ///
    /// It goes once through what the classes of the waiting instances have
    /// for parts.
    pub(super) fn ask_signatures_at_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let mut ready = Vec::new();
        for request in self.agenda.take_resting(Kind::Signature) {
            let asked = self.ask_signature(request, Stage::Fixpoint, context);
            ready.extend(asked.map(|(signature, reads)| (request, signature, reads)));
        }
        if ready.is_empty() {
            return false;
        }
        let unsettled = self.inside_waiting_instances();
        let is_settled = |reads: &HashSet<ClassId>| reads.is_disjoint(&unsettled);
        let together = !ready.iter().any(|(_, _, reads)| is_settled(reads));
        for (request, signature, reads) in ready {
            if together || is_settled(&reads) {
                self.sign(request, signature);
            } else {
                self.requests
                    .hand_back(request, Making::Signature(signature));
                self.agenda.rest(request, Kind::Signature);
            }
        }
        true
    }

    /// The classes of the instances that still wait for a signature, and
    /// every class that is a part of one of them, all the way in: each by
    /// its name.
    fn inside_waiting_instances(&mut self) -> HashSet<ClassId> {
        let Self {
            graph,
            members,
            requests,
            agenda,
            ..
        } = self;
        let waiting = agenda.waiting_for_signature();
        let mut to_go_into: Vec<ClassId> = waiting.map(|request| requests.class(request)).collect();
        let mut inside = HashSet::new();
        while let Some(id) = to_go_into.pop() {
            let class = graph.find(id);
            if !inside.insert(class) {
                continue;
            }
            if let Some(quotient) = members.quotient(class) {
                to_go_into.extend(graph.parts(quotient));
            }
        }
        inside
    }

    /// Asks about the classes that have no value and have changed since
    /// they were last asked about at the fixpoint; says whether one was
    /// decided.
    pub(super) fn decide_at_fixpoint(&mut self, context: &mut M::Context) -> bool {
        let mut decided = false;
        for class in self.agenda.take_valueless() {
            // One that was merged into another by what was decided here is
            // asked about as that class, if it has no value.
            if self.members.is_class(class) {
                decided |= self.decide(class, None, Stage::Fixpoint, context);
            }
        }
        decided
    }
}

//! A call: one of the candidates below is applied.

use std::collections::{HashMap, HashSet};

use super::{Made, Mapped, Said};
use crate::type_model::{
    Axiom, Candidate, Chosen, Constructor, OpenCall, Refusal, TypeDomain, Types,
};
use crate::{ClassId, Node, Read, Same};

/// Applies one of `candidates` to `arguments`, if it can be told which, and
/// says what that candidate says of them.
///
/// A candidate that is the only one is the one: what it says of the arguments
/// holds whether or not anything is known of them. Among several, the one is
/// that which nothing known of the arguments and the result speaks against;
/// while that is more than one, the arguments are waited for. A literal among
/// them takes its default in time, and then this is asked again.
///
/// Where what is waited for is a hole, nothing here will ever tell: at the
/// last fixpoint the call is left open. A candidate that is applied brings
/// the calls that were left open where it was written, and they are chosen
/// here in turn, of the copies of this instance.
///
/// A call that is chosen by whoever applies the candidate it is written in
/// is not chosen here while it waits for a variable, though one candidate be
/// all there is: it is left open with every candidate, and is chosen where
/// the variable has a copy.
///
/// Where everything known speaks against every candidate, or where all is
/// known and more than one takes it, the result is refused.
#[allow(clippy::too_many_arguments)]
pub(super) fn call<'g, R>(
    arguments: &[ClassId],
    result: ClassId,
    candidates: &[&Candidate],
    chosen_where: Chosen,
    copies: &mut Copies<'_>,
    read: &mut R,
    is_last: bool,
    said: &mut Said,
) -> Made
where
    R: Read<'g, Types>,
{
    let of_the_arity: Vec<&Candidate> = candidates
        .iter()
        .copied()
        .filter(|candidate| candidate.parameters.len() == arguments.len())
        .collect();
    if chosen_where == Chosen::ByApplication {
        let mut waits_for_a_variable = false;
        let mut is_all_there = true;
        for id in arguments.iter().chain([&result]) {
            waits_for_a_variable |= is_variable(read, *id);
            is_all_there &= read.quotient(*id).is_some();
        }
        if waits_for_a_variable && is_last {
            return Made::Open(vec![OpenCall {
                arguments: arguments.to_vec(),
                result,
                candidates: of_the_arity.into_iter().cloned().collect(),
                chosen: chosen_where,
            }]);
        }
        // What is required says nothing of what its arguments are: it is
        // held to them once they are there, and decides none of them.
        if !is_all_there {
            return Made::Waiting;
        }
    }
    let chosen = match of_the_arity.as_slice() {
        [] => return Made::Waiting,
        // What is required is held to what is known, though one candidate be
        // all there is: that one takes the arguments, or none does.
        [only] if chosen_where == Chosen::Here => *only,
        several => {
            let mut fitting = Vec::with_capacity(several.len());
            for candidate in several {
                let mut is_fitting = fits(read, candidate.result, result);
                for (parameter, argument) in candidate.parameters.iter().zip(arguments) {
                    is_fitting &= fits(read, *parameter, *argument);
                }
                if is_fitting {
                    fitting.push(*candidate);
                }
            }
            match fitting.as_slice() {
                [] => return refuse(result, Refusal::NoCandidate, said),
                [one] => *one,
                _ => {
                    // The arguments are known, and what the call gives is, or
                    // nothing is left that may say it: nothing more is to come
                    // that could tell the candidates apart.
                    let mut is_all_known = is_last || is_known(read, result);
                    for argument in arguments {
                        is_all_known &= is_known(read, *argument);
                    }
                    if is_all_known {
                        return refuse(result, Refusal::Ambiguous, said);
                    }
                    let mut waits_for_a_hole = false;
                    for id in arguments.iter().chain([&result]) {
                        waits_for_a_hole |= is_variable(read, *id);
                    }
                    if !(is_last && waits_for_a_hole) {
                        return Made::Waiting;
                    }
                    return Made::Open(vec![OpenCall {
                        arguments: arguments.to_vec(),
                        result,
                        candidates: fitting.into_iter().cloned().collect(),
                        chosen: chosen_where,
                    }]);
                }
            }
        }
    };

    // The candidate as this instance has it: each of its variables is a class
    // of this instance alone, and of this application of the candidate.
    let outer = copies.begin();
    for (parameter, argument) in chosen.parameters.iter().zip(arguments) {
        copies.impose(read, *parameter, *argument, said);
    }
    copies.impose(read, chosen.result, result, said);
    let mut brought = Vec::with_capacity(chosen.open.len());
    for call in &chosen.open {
        let mut arguments = Vec::with_capacity(call.arguments.len());
        for argument in &call.arguments {
            arguments.push(copies.copy(read, *argument, said));
        }
        let result = copies.copy(read, call.result, said);
        brought.push((arguments, result, &call.candidates, call.chosen));
    }
    let applied = Axiom::Applied {
        at: result,
        candidate: chosen.signature,
        copies: copies.made(),
    };
    copies.end(outer);

    let mut open = Vec::new();
    let mut is_waiting = false;
    for (arguments, result, among, chosen_where) in brought {
        let among: Vec<&Candidate> = among.iter().collect();
        match call(
            &arguments,
            result,
            &among,
            chosen_where,
            copies,
            read,
            is_last,
            said,
        ) {
            Made::Done(_) => {}
            Made::Waiting => is_waiting = true,
            Made::Open(calls) => open.extend(calls),
        }
    }
    if is_waiting {
        return Made::Waiting;
    }
    if !open.is_empty() {
        return Made::Open(open);
    }
    // Said once all of it is chosen: what was applied here, and with which
    // classes for its variables.
    said.push((Same::from(result), vec![applied.clone()]));
    Made::Done(Mapped {
        below: result,
        above: vec![chosen.signature],
        axiom: vec![applied],
    })
}

/// Says that what a call gives is refused.
fn refuse(result: ClassId, refusal: Refusal, said: &mut Said) -> Made {
    said.push((Same::from(result), vec![Axiom::Refuse(refusal.clone())]));
    Made::Done(Mapped {
        below: result,
        above: Vec::new(),
        axiom: vec![Axiom::Refuse(refusal)],
    })
}

/// Whether everything of the type `id` is has its value: nothing that comes
/// later says more of it.
fn is_known<'g, R>(read: &mut R, id: ClassId) -> bool
where
    R: Read<'g, Types>,
{
    let mut seen = HashSet::new();
    let mut next = vec![id];
    while let Some(id) = next.pop() {
        if !seen.insert(read.find(id)) {
            continue;
        }
        let Some((_, parts)) = read.quotient(id) else {
            return false;
        };
        next.extend(parts);
    }
    true
}

/// Whether `id` is a variable: it has no value, and its class is nothing
/// but holes. Nothing but an instance, of its own copy, ever decides it.
///
/// A hole that has come to be one class with anything else is no variable:
/// it is what that is, where that is.
fn is_variable<'g, R>(read: &mut R, id: ClassId) -> bool
where
    R: Read<'g, Types>,
{
    read.quotient(id).is_none()
        && read
            .nodes(id)
            .all(|held| matches!(held.node, Node::Domain(TypeDomain::Hole)))
}

/// Whether nothing that is known of `actual` speaks against its being what
/// `pattern` is. What has no value speaks against nothing.
fn fits<'g, R>(read: &mut R, pattern: ClassId, actual: ClassId) -> bool
where
    R: Read<'g, Types>,
{
    let Some((wanted, wanted_parts)) = read.quotient(pattern) else {
        return true;
    };
    let Some((given, given_parts)) = read.quotient(actual) else {
        return true;
    };
    // What is refused speaks against nothing more: one refusal is not many.
    let (Some(wanted), Some(given)) = (wanted.constructor(), given.constructor()) else {
        return true;
    };
    // Never is whatever is wanted of it.
    if wanted == Constructor::Never || given == Constructor::Never {
        return true;
    }
    if wanted != given || wanted_parts.len() != given_parts.len() {
        return false;
    }
    let mut is_fitting = true;
    for (wanted, given) in wanted_parts.iter().zip(given_parts) {
        is_fitting &= fits(read, *wanted, *given);
    }
    is_fitting
}

/// The classes an instance was given for having asked, as the copies of what
/// the candidates it applies are made of.
pub(super) struct Copies<'h> {
    given: &'h [ClassId],
    /// What each class that was needed so far is to be made as, in the order
    /// they were needed: the first of them are `given`.
    needed: Vec<TypeDomain>,
    /// The copy of each variable of the candidate that is being applied.
    of_variable: HashMap<ClassId, ClassId>,
    /// What a class that is asked for is made as.
    pub(super) made_as: TypeDomain,
}

impl<'h> Copies<'h> {
    pub(super) fn new(given: &'h [ClassId]) -> Self {
        Self {
            given,
            needed: Vec::new(),
            of_variable: HashMap::new(),
            made_as: TypeDomain::Any,
        }
    }

    /// A candidate is applied: its variables are its own. What is handed
    /// back is for [`Copies::end`].
    fn begin(&mut self) -> HashMap<ClassId, ClassId> {
        std::mem::take(&mut self.of_variable)
    }

    fn end(&mut self, outer: HashMap<ClassId, ClassId>) {
        self.of_variable = outer;
    }

    /// Each variable of the candidate that is being applied, with its copy:
    /// in an order of their own, as they are kept in none.
    fn made(&self) -> Vec<(ClassId, ClassId)> {
        let mut made: Vec<(ClassId, ClassId)> = self
            .of_variable
            .iter()
            .map(|(variable, copy)| (*variable, *copy))
            .collect();
        made.sort_by_key(|(variable, _)| variable.index());
        made
    }

    /// What is to be asked for: the classes that were needed and not given.
    pub(super) fn lacking(&self) -> Vec<TypeDomain> {
        self.needed.iter().skip(self.given.len()).copied().collect()
    }

    /// The next class. Where it was not given yet, `instead` stands in:
    /// nothing that names it is said.
    fn fresh(&mut self, instead: ClassId) -> ClassId {
        let class = self.given.get(self.needed.len()).copied();
        self.needed.push(self.made_as);
        class.unwrap_or(instead)
    }

    /// Says that `target` is what `pattern` is, with a copy for each
    /// variable of `pattern`.
    fn impose<'g, R>(&mut self, read: &mut R, pattern: ClassId, target: ClassId, said: &mut Said)
    where
        R: Read<'g, Types>,
    {
        let Some((value, parts)) = read.quotient(pattern) else {
            let same = Same {
                first: target,
                rest: vec![self.copy(read, pattern, said)],
            };
            said.push((same, Vec::new()));
            return;
        };
        let mut copied = Vec::with_capacity(parts.len());
        for part in parts {
            copied.push(self.copy(read, *part, said));
        }
        // What is refused says nothing of what is applied to it.
        let Some(constructor) = value.constructor() else {
            return;
        };
        let holds = Axiom::DecideByUpper {
            constructor,
            parts: copied,
        };
        said.push((Same::from(target), vec![holds]));
    }

    /// A class that is what `pattern` is, for this application.
    ///
    /// A variable has a copy, one for each application however often the
    /// candidate names it. What has a value has a copy that is said to be
    /// that value, of copies in turn. What has no value and is no variable
    /// is written outside the candidate, and is itself: it is one for every
    /// application.
    fn copy<'g, R>(&mut self, read: &mut R, pattern: ClassId, said: &mut Said) -> ClassId
    where
        R: Read<'g, Types>,
    {
        if read.quotient(pattern).is_some() {
            let copy = self.fresh(pattern);
            self.impose(read, pattern, copy, said);
            return copy;
        }
        if !is_variable(read, pattern) {
            return pattern;
        }
        let class = read.find(pattern);
        if let Some(copy) = self.of_variable.get(&class) {
            return *copy;
        }
        let copy = self.fresh(pattern);
        self.of_variable.insert(class, copy);
        copy
    }
}

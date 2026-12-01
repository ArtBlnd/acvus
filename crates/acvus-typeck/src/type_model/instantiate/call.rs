//! A call: one of the functions it names is applied.

use std::collections::HashMap;

use super::wait::{Depth, Lowered, is_never, lower, unknown_among, unknown_within};
use super::{Made, Mapped, Said};
use crate::type_model::{
    Axiom, Constraint, Constructor, Context, Exact, Refusal, TypeDomain, Types,
};
use crate::{ClassId, Read, Same};

/// A function a call may apply, as the class it is of reads: the classes its
/// parameters and its result are, its variables, and what it requires.
struct Candidate {
    /// The class the function is.
    signature: ClassId,
    parameters: Vec<ClassId>,
    result: ClassId,
    variables: Vec<ClassId>,
    open: Vec<Constraint>,
}

/// Applies one of `callees` to `arguments`, if it can be told which, and
/// says what that function says of them.
///
/// What a callee is, is read from its class: a function is a type like any
/// other, and is instantiated only here, where it is used. A callee that is
/// not known yet is waited for, and a call of a variable is left: it is what
/// the function it is written in requires of that variable.
///
/// A function that is the only one is the one: what it says of the arguments
/// holds whether or not anything is known of them. Among several, the one is
/// that which nothing known of the arguments and the result speaks against;
/// while that is more than one, the arguments are waited for. A literal among
/// them takes its default in time, and then this is asked again.
///
/// A function that is applied brings what it requires, and each of those is
/// made hold here in turn, of the copies of this application.
///
/// Where everything known speaks against every function, or where all is
/// known and more than one takes it, the call is refused: that is handed
/// back, for whoever asked to say of what it gives.
#[allow(clippy::too_many_arguments)]
pub(super) fn call<'g, R>(
    arguments: &[ClassId],
    result: ClassId,
    callees: &[ClassId],
    copies: &mut Copies<'_>,
    read: &mut R,
    depth: Depth,
    context: &Context,
    said: &mut Said,
) -> Made
where
    R: Read<'g, Types>,
{
    let left_open = |callees: &[ClassId]| {
        Made::Open(vec![Constraint::Call {
            callees: callees.to_vec(),
            arguments: arguments.to_vec(),
            result,
        }])
    };

    // What each callee is: a function of as many parameters as there are
    // arguments, something else, or nothing yet.
    let mut functions: Vec<Candidate> = Vec::with_capacity(callees.len());
    let mut unknown = Vec::new();
    for callee in callees {
        let Some((value, parts)) = read.quotient(*callee) else {
            unknown.push(*callee);
            continue;
        };
        let Some(constructor) = value.constructor() else {
            // What is refused is called to no effect: one refusal is not many.
            return Made::Done(Mapped {
                below: result,
                above: Vec::new(),
                axiom: Vec::new(),
            });
        };
        let arity = arguments.len();
        if constructor != Constructor::Exact(Exact::Fn(arity)) || parts.len() != arity + 1 {
            continue;
        }
        let requires = value.requires().cloned().unwrap_or_default();
        functions.push(Candidate {
            signature: *callee,
            parameters: parts[..arity].to_vec(),
            result: parts[arity],
            variables: requires.variables,
            open: requires.constraints,
        });
    }
    match lower(read, &unknown, depth, said) {
        Lowered::AsItIs if unknown.is_empty() => {}
        Lowered::Wait | Lowered::AsItIs => return Made::Waiting,
        Lowered::Open => return left_open(callees),
    }
    let of_the_arity: Vec<&Candidate> = functions.iter().collect();

    // One of the functions: the one that nothing known of the arguments and
    // of what the call gives speaks against.
    let chosen = match of_the_arity.as_slice() {
        [] => return Made::Refused(Refusal::NoCandidate),
        // The only one is the one, whatever is known.
        [only] => *only,
        several => {
            let mut fitting = Vec::with_capacity(several.len());
            for candidate in several {
                // What has no value in what the function takes and gives is
                // one type all the same: what the arguments make it is what
                // the result is held to.
                let mut met = Met::default();
                let mut is_fitting = true;
                for (parameter, argument) in candidate.parameters.iter().zip(arguments) {
                    is_fitting &= fits(read, *parameter, *argument, &mut met);
                }
                is_fitting &= fits(read, candidate.result, result, &mut met);
                if is_fitting {
                    fitting.push(*candidate);
                }
            }
            match fitting.as_slice() {
                [] => return Made::Refused(Refusal::NoCandidate),
                [one] => *one,
                _ => {
                    // What is refused among them speaks against nothing, and
                    // so tells nothing apart: nothing is said of the call. One
                    // refusal is not many.
                    let mut is_any_refused = false;
                    for id in arguments.iter().chain([&result]) {
                        is_any_refused |= read
                            .quotient(*id)
                            .is_some_and(|(value, _)| value.constructor().is_none());
                    }
                    if is_any_refused {
                        return Made::Done(Mapped {
                            below: result,
                            above: Vec::new(),
                            axiom: Vec::new(),
                        });
                    }
                    // More than one is left. What is still to come of the
                    // arguments may tell them apart, and so may what the call
                    // gives, while anything is to come of that.
                    let unknown_arguments = unknown_within(read, arguments);
                    let mut unknown = unknown_arguments.clone();
                    unknown.extend(unknown_among(read, &[result]));
                    return match lower(read, &unknown, depth, said) {
                        Lowered::Wait => Made::Waiting,
                        _ if unknown_arguments.is_empty() => Made::Refused(Refusal::Ambiguous),
                        Lowered::Open => {
                            let among: Vec<ClassId> = fitting
                                .iter()
                                .map(|candidate| candidate.signature)
                                .collect();
                            left_open(&among)
                        }
                        Lowered::AsItIs => Made::Waiting,
                    };
                }
            }
        }
    };

    // The function as this instance has it: each of its variables is a class
    // of this instance alone, and of this application of the function.
    let outer = copies.begin(read, chosen);
    for (parameter, argument) in chosen.parameters.iter().zip(arguments) {
        copies.impose(read, *parameter, *argument, said);
    }
    copies.impose(read, chosen.result, result, said);
    // What the function brought: each constraint that was left in it, of
    // the classes this application has for the ones it names.
    let mut brought: Vec<Constraint> = Vec::with_capacity(chosen.open.len());
    for left in &chosen.open {
        brought.push(left.of(|id| copies.here(read, id)));
    }
    let applied = Axiom::Applied {
        at: result,
        function: chosen.signature,
        copies: copies.made(),
    };
    copies.end(outer);

    // Each is made hold here by what would have made it hold where it was
    // written, had the variables been what they are here.
    let mut open = Vec::new();
    let mut is_waiting = false;
    for left in &brought {
        match super::discharge(left, depth, depth, copies, read, context, said) {
            Made::Done(_) => {}
            Made::Waiting => is_waiting = true,
            Made::Open(left) => open.extend(left),
            // What the function requires and does not hold is wrong of this
            // use of the function.
            Made::Refused(refusal) => {
                said.push((Same::from(result), vec![Axiom::Refuse(refusal)]));
            }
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

/// What each class that has no value, in what a function takes and gives,
/// was first met with, while it is asked whether the function fits one call.
#[derive(Default)]
struct Met {
    with: HashMap<ClassId, ClassId>,
}

/// Whether nothing that is known of `actual` speaks against its being what
/// `pattern` is.
///
/// What has no value speaks against nothing by itself. But it is one type,
/// whether it is a variable of the function, of which this application has
/// one copy, or is written outside the function: so what it is met with a
/// second time is to be what it was met with first.
fn fits<'g, R>(read: &mut R, pattern: ClassId, actual: ClassId, met: &mut Met) -> bool
where
    R: Read<'g, Types>,
{
    let Some((wanted, wanted_parts)) = read.quotient(pattern) else {
        let class = read.find(pattern);
        let Some(first) = met.with.get(&class).copied() else {
            met.with.insert(class, actual);
            return true;
        };
        return agree(read, first, actual);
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
        is_fitting &= fits(read, *wanted, *given, met);
    }
    is_fitting
}

/// Whether nothing that is known of the two speaks against their being one
/// type.
fn agree<'g, R>(read: &mut R, one: ClassId, other: ClassId) -> bool
where
    R: Read<'g, Types>,
{
    if read.find(one) == read.find(other) {
        return true;
    }
    let (Some((one, one_parts)), Some((other, other_parts))) =
        (read.quotient(one), read.quotient(other))
    else {
        return true;
    };
    let (Some(one), Some(other)) = (one.constructor(), other.constructor()) else {
        return true;
    };
    if one == Constructor::Never || other == Constructor::Never {
        return true;
    }
    if one != other || one_parts.len() != other_parts.len() {
        return false;
    }
    let mut is_agreeing = true;
    for (one, other) in one_parts.iter().zip(other_parts) {
        is_agreeing &= agree(read, *one, *other);
    }
    is_agreeing
}

/// The classes an instance was given for having asked, as the copies of what
/// the functions it applies are made of.
pub(super) struct Copies<'h> {
    given: &'h [ClassId],
    /// What each class that was needed so far is to be made as, in the order
    /// they were needed: the first of them are `given`.
    needed: Vec<TypeDomain>,
    /// The copy of each variable of the function that is being applied.
    of_variable: HashMap<ClassId, ClassId>,
    /// The variables of the function that is being applied, as it says.
    variables: Vec<ClassId>,
    /// What a class that is asked for is made as.
    pub(super) made_as: TypeDomain,
}

/// What [`Copies`] had of the application around the one that is begun.
struct Outer {
    of_variable: HashMap<ClassId, ClassId>,
    variables: Vec<ClassId>,
}

impl<'h> Copies<'h> {
    pub(super) fn new(given: &'h [ClassId]) -> Self {
        Self {
            given,
            needed: Vec::new(),
            of_variable: HashMap::new(),
            variables: Vec::new(),
            made_as: TypeDomain::Any,
        }
    }

    /// A function is applied: its variables are its own. What is handed
    /// back is for [`Copies::end`].
    fn begin<'g, R>(&mut self, read: &mut R, candidate: &Candidate) -> Outer
    where
        R: Read<'g, Types>,
    {
        let mut variables = Vec::with_capacity(candidate.variables.len());
        for variable in &candidate.variables {
            variables.push(read.find(*variable));
        }
        Outer {
            of_variable: std::mem::take(&mut self.of_variable),
            variables: std::mem::replace(&mut self.variables, variables),
        }
    }

    fn end(&mut self, outer: Outer) {
        self.of_variable = outer.of_variable;
        self.variables = outer.variables;
    }

    /// Each variable of the function that is being applied, with its copy:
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
        self.fresh_as(instead, self.made_as)
    }

    /// The next class, made as `domain`.
    fn fresh_as(&mut self, instead: ClassId, domain: TypeDomain) -> ClassId {
        let class = self.given.get(self.needed.len()).copied();
        self.needed.push(domain);
        class.unwrap_or(instead)
    }

    /// Says that `target` is what `pattern` is, with a copy for each
    /// variable of `pattern`.
    fn impose<'g, R>(&mut self, read: &mut R, pattern: ClassId, target: ClassId, said: &mut Said)
    where
        R: Read<'g, Types>,
    {
        let valued = read.quotient(pattern).filter(|_| !is_never(read, pattern));
        let Some((value, parts)) = valued else {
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

    /// The class a use that the function brought names by `id`, in this
    /// application: the copy of a variable, and anything else itself. What a
    /// use names is what it is of, not a pattern of it: what is no variable
    /// is one for every application, and is not copied.
    fn here<'g, R>(&mut self, read: &mut R, id: ClassId) -> ClassId
    where
        R: Read<'g, Types>,
    {
        let class = read.find(id);
        if !self.variables.contains(&class) {
            return id;
        }
        if let Some(copy) = self.of_variable.get(&class) {
            return *copy;
        }
        let copy = self.fresh(id);
        self.of_variable.insert(class, copy);
        copy
    }

    /// A class that is what `pattern` is, for this application.
    ///
    /// A variable has a copy, one for each application however often the
    /// function names it. What has a value has a copy that is said to be
    /// that value, of copies in turn. What is never has a copy that is
    /// never, and adds as little to what it is made one class with. What
    /// else has no value and is no variable is written outside the function,
    /// and is itself: it is one for every application.
    fn copy<'g, R>(&mut self, read: &mut R, pattern: ClassId, said: &mut Said) -> ClassId
    where
        R: Read<'g, Types>,
    {
        if is_never(read, pattern) {
            return self.fresh_as(pattern, TypeDomain::Never);
        }
        if read.quotient(pattern).is_some() {
            let copy = self.fresh(pattern);
            self.impose(read, pattern, copy, said);
            return copy;
        }
        // What is a variable is what the function says is one: it is not
        // found out again here, where the graph has gone on.
        let class = read.find(pattern);
        if !self.variables.contains(&class) {
            return pattern;
        }
        if let Some(copy) = self.of_variable.get(&class) {
            return *copy;
        }
        let copy = self.fresh(pattern);
        self.of_variable.insert(class, copy);
        copy
    }
}

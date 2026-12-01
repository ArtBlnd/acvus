//! What a class is instantiated to: first what it is to make of the classes
//! below it, then what it made. The other side of [`Generalize`].

use std::collections::{BTreeMap, HashMap, HashSet};

use acvus_utils::Astr;

use super::{
    Answer, BrandId, Candidate, Constructor, Context, Exact, Generalize, Indexed, Mutability,
    OpenCall, Quotient, Refusal, ScopeId, TypeDomain,
};
use crate::{ClassId, Node, Read, Same, Stage, TypeModel};

/// The instance of a class.
///
/// It is made as an [`Instantiate::Query`] when the graph is built, which
/// says what the class is to make of what is below it; once that is made it
/// is an [`Instantiate::Result`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Instantiate {
    /// What is to be made, and is not made yet.
    Query { demands: Vec<Mapping> },
    /// What each demand was made into, in the order of the demands.
    Result { results: Vec<Mapped> },
    /// What is to be made, of which a part cannot be made here and never
    /// will be: calls that wait for a hole. They are left to whoever is
    /// instantiated from the signature of this class.
    Open {
        demands: Vec<Mapping>,
        open: Vec<OpenCall>,
    },
}

/// One thing an instance is to make. Each names the lower end; the upper ends
/// are what the signatures below asked of.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Mapping {
    /// The lower end is one type with the upper ends, as it is. Nothing of
    /// it is waited for.
    Identity(ClassId),
    /// The lower end is what the upper ends meet at. Nothing of it is waited
    /// for.
    Join(ClassId),
    /// The lower end is brought to the type of the upper end, by taking
    /// references off it or putting references on it. The lower end is
    /// waited for, until its references are all there.
    Adjustment(ClassId),
    /// One of the candidates below is applied to the arguments, and the
    /// arguments and the result are what that candidate says. The arguments
    /// are waited for while more than one candidate may still be the one.
    ///
    /// `copies` is what the classes it asks for are made as: holes where the
    /// call is written in what is itself a candidate, and so they are of
    /// that candidate.
    Call {
        arguments: Vec<ClassId>,
        result: ClassId,
        copies: TypeDomain,
    },
    /// The place is of this scope, and holds no brand that is made in a
    /// scope the place is not within. The place is watched for as long as
    /// something of its type is still to come.
    Scope { place: ClassId, scope: ScopeId },
}

/// What one [`Mapping`] was made into: `below` is what `above` come to by
/// `axiom`. By the empty axiom they are one type as they are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mapped {
    pub below: ClassId,
    pub above: Vec<ClassId>,
    pub axiom: Vec<Axiom>,
}

/// One step of what makes a class the type it is where its ids are not that
/// type as they are. What holds of a class is a stack of them: the empty
/// stack is the identity.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Axiom {
    /// This end is dereferenced once.
    Deref(ClassId),
    /// A reference is put on this end once.
    Autoref(ClassId),
    /// The references of the class meet, at a reference to this.
    Join(ClassId),
    /// The values of the class meet as they are: objects at the object of
    /// the fields of all, enums of one name at the enum of the variants of
    /// all, and what has parts by their place part by part.
    Meet,
    /// The class is what an end was adjusted to. It says nothing more than
    /// the steps before it do, and is not kept.
    Adjustment,
    /// The class is this type, of these parts, because what is above it says
    /// so: a candidate that was applied.
    DecideByUpper {
        constructor: Constructor,
        parts: Vec<ClassId>,
    },
    /// This does not hold of the class, as an instance found.
    Refuse(Refusal),
}

/// What an instance has come to when it was asked.
pub struct Advanced {
    pub so_far: Instantiate,
    /// The classes it asks for, each as what is known of it. It is asked
    /// again once it has them.
    pub holes: Vec<TypeDomain>,
    pub said: Vec<(Same, Vec<Axiom>)>,
}

/// What one demand has come to.
enum Made {
    Done(Mapped),
    /// It waits for what is not there yet.
    Waiting,
    /// It waits for what will never be there: these are left open.
    Open(Vec<OpenCall>),
}

impl Instantiate {
    /// Makes what the query asks for from the signatures of the classes
    /// below: the result and the where clauses that say it. While a demand
    /// waits, it is the query as it was, with what could be said already.
    ///
    /// `holes` are the classes this was given for having asked. A lower end
    /// that is waited for is the twin of what a signature waits for above:
    /// at the last fixpoint nothing is left that may give it a value, and it
    /// is taken as it is.
    pub fn advance<'g, M, S, R>(
        self,
        signatures: S,
        holes: &[ClassId],
        read: &mut R,
        stage: Stage,
        context: &Context,
    ) -> Advanced
    where
        M: TypeModel<Quotient = Quotient, Domain = TypeDomain> + 'g,
        S: Iterator<Item = (ClassId, &'g Generalize)>,
        R: Read<'g, M>,
    {
        let demands = match self {
            Instantiate::Query { demands } | Instantiate::Open { demands, .. } => demands,
            Instantiate::Result { .. } => {
                return Advanced {
                    so_far: self,
                    holes: Vec::new(),
                    said: Vec::new(),
                };
            }
        };
        // What each signature below answered. The signatures are a set, so
        // they are put in an order of their own; the answers of one are in
        // theirs.
        let mut answered: Vec<(ClassId, &[Answer])> = signatures
            .filter_map(|(class, signature)| match signature {
                Generalize::Result { results } => Some((class, results.as_slice())),
                Generalize::Query { .. } => None,
            })
            .collect();
        answered.sort_by_key(|(class, _)| class.index());
        let mut above: Vec<ClassId> = Vec::new();
        let mut candidates: Vec<&Candidate> = Vec::new();
        for answer in answered.iter().flat_map(|(_, results)| results.iter()) {
            match answer {
                Answer::StructuralEnd(through) => above.extend(through.first()),
                Answer::Candidate(candidate) => candidates.push(candidate),
            }
        }

        let is_last = stage == Stage::AtLastFixpoint;
        let mut copies = Copies::new(holes);
        let mut results = Vec::with_capacity(demands.len());
        let mut open = Vec::new();
        let mut is_waiting = false;
        let mut said = Said::new();
        for demand in &demands {
            let made = match demand {
                Mapping::Identity(_) | Mapping::Join(_) | Mapping::Adjustment(_)
                    if above.is_empty() =>
                {
                    Made::Waiting
                }
                Mapping::Identity(below) => done(Some(identity(*below, &above)), &mut said),
                Mapping::Join(below) => done(Some(join(*below, &above, read, context)), &mut said),
                Mapping::Adjustment(below) => {
                    done(adjustment(*below, &above, read, is_last), &mut said)
                }
                Mapping::Scope { place, scope } => within(*place, *scope, read, context, &mut said),
                Mapping::Call {
                    arguments,
                    result,
                    copies: made_as,
                } => {
                    copies.made_as = *made_as;
                    call(
                        arguments,
                        *result,
                        &candidates,
                        &mut copies,
                        read,
                        is_last,
                        &mut said,
                    )
                }
            };
            match made {
                Made::Done(mapped) => results.push(mapped),
                Made::Waiting => is_waiting = true,
                Made::Open(calls) => open.extend(calls),
            }
        }
        // What was said names classes this has not been given yet: it asks
        // for them, and says it when it is asked again.
        let lacking = copies.lacking();
        if !lacking.is_empty() {
            return Advanced {
                so_far: Instantiate::Query { demands },
                holes: lacking,
                said: Vec::new(),
            };
        }
        let so_far = if is_waiting {
            Instantiate::Query { demands }
        } else if open.is_empty() {
            Instantiate::Result { results }
        } else {
            Instantiate::Open { demands, open }
        };
        Advanced {
            so_far,
            holes: Vec::new(),
            said,
        }
    }
}

fn done(made: Option<(Mapped, Said)>, said: &mut Said) -> Made {
    let Some((mapped, clauses)) = made else {
        return Made::Waiting;
    };
    said.extend(clauses);
    Made::Done(mapped)
}

type Said = Vec<(Same, Vec<Axiom>)>;

fn identity(below: ClassId, above: &[ClassId]) -> (Mapped, Said) {
    let mapped = Mapped {
        below,
        above: above.to_vec(),
        axiom: Vec::new(),
    };
    let same = Same {
        first: below,
        rest: above.to_vec(),
    };
    (mapped, vec![(same, Vec::new())])
}

/// A type as far as it is references: each reference with its mutability,
/// the outermost first, and then what the innermost refers to.
struct Stack {
    references: Vec<(ClassId, Mutability)>,
    end: ClassId,
}

impl Stack {
    /// The stack that begins at `start`, as the graph has it now.
    fn of<'g, M, R>(read: &mut R, start: ClassId) -> Self
    where
        M: TypeModel<Quotient = Quotient> + 'g,
        R: Read<'g, M>,
    {
        let mut references = Vec::new();
        let mut seen = HashSet::new();
        let mut end = start;
        // A reference to itself is followed once.
        while seen.insert(read.find(end)) {
            let Some((value, parts)) = read.quotient(end) else {
                break;
            };
            let Some(mutability) = value.constructor().and_then(Constructor::as_reference) else {
                break;
            };
            references.push((end, mutability));
            end = parts[0];
        }
        Self { references, end }
    }

    fn depth(&self) -> usize {
        self.references.len()
    }

    /// The id at `place`: a reference, or after the last of them the end.
    fn at(&self, place: usize) -> Option<ClassId> {
        match place.cmp(&self.depth()) {
            std::cmp::Ordering::Less => Some(self.references[place].0),
            std::cmp::Ordering::Equal => Some(self.end),
            std::cmp::Ordering::Greater => None,
        }
    }

    fn mutability(&self, place: usize) -> Option<Mutability> {
        self.references
            .get(place)
            .map(|(_, mutability)| *mutability)
    }

    /// Whether nothing is known of what the references refer to.
    fn is_open<'g, M, R>(&self, read: &mut R) -> bool
    where
        M: TypeModel<Quotient = Quotient> + 'g,
        R: Read<'g, M>,
    {
        read.quotient(self.end).is_none()
    }

    /// Whether nothing is known of the type at all: it has no value, or it
    /// is never, which is whatever it meets.
    fn is_unknown<'g, M, R>(&self, read: &mut R) -> bool
    where
        M: TypeModel<Quotient = Quotient> + 'g,
        R: Read<'g, M>,
    {
        self.depth() == 0
            && read
                .quotient(self.end)
                .is_none_or(|(value, _)| value.constructor() == Some(Constructor::Never))
    }
}

/// Brings `below` to the type of each upper end, if the references of
/// `below` are all there, or if `is_last` and so they are not waited for.
///
/// The references of the two are counted. Where `below` has more, they are
/// taken off it; where it has fewer, they are put on it; and what is then as
/// deep as the upper end is one class with it, as it is. Whether the
/// references that are left are the same ones is thereby for
/// [`TypeModel::decide`] to say, as of any two that are made one class.
///
/// An end of which nothing is known is adjusted by nothing: the two are one
/// class.
fn adjustment<'g, M, R>(
    below: ClassId,
    above: &[ClassId],
    read: &mut R,
    is_last: bool,
) -> Option<(Mapped, Said)>
where
    M: TypeModel<Quotient = Quotient> + 'g,
    R: Read<'g, M>,
{
    let lower = Stack::of(read, below);
    let is_lower_open = lower.is_open(read);
    if is_lower_open && !is_last {
        return None;
    }
    let mut axiom = Vec::new();
    let mut said: Said = Vec::with_capacity(above.len() * 2);
    for target in above {
        let upper = Stack::of(read, *target);
        let is_unknown = lower.is_unknown(read) || upper.is_unknown(read);
        let (taken_off, put_on) = if is_unknown {
            (0, 0)
        } else {
            (
                lower.depth().saturating_sub(upper.depth()),
                upper.depth().saturating_sub(lower.depth()),
            )
        };
        let steps: Vec<Axiom> = std::iter::repeat_n(Axiom::Deref(below), taken_off)
            .chain(std::iter::repeat_n(Axiom::Autoref(below), put_on))
            .chain([Axiom::Adjustment])
            .collect();
        let same = Same {
            first: lower
                .at(taken_off)
                .expect("within the depth of the lower end"),
            rest: vec![upper.at(put_on).expect("within the depth of the upper end")],
        };
        // The two are one class as they are, and then the upper end is what
        // the steps made of the lower.
        said.push((same, Vec::new()));
        said.push((Same::from(*target), steps.clone()));
        axiom.extend(steps);
    }
    let mapped = Mapped {
        below,
        above: above.to_vec(),
        axiom,
    };
    Some((mapped, said))
}

/// Makes `below` what the upper ends meet at.
///
/// The signatures below have followed each upper end to where its structure
/// ends, so how many references each begins with is there to read. Those that
/// begin with more than the shallowest are dereferenced down to it. The
/// outermost references of every end, with every reference that was taken
/// off, are then one class, which is a reference; and what those refer to
/// meets in turn, as it is.
///
/// Nothing is waited for of `below`, or of an upper end of which nothing is
/// known: as far as either goes now, it is of the classes the others are.
fn join<'g, M, R>(
    below: ClassId,
    above: &[ClassId],
    read: &mut R,
    context: &Context,
) -> (Mapped, Said)
where
    M: TypeModel<Quotient = Quotient> + 'g,
    R: Read<'g, M>,
{
    // What sets the depth is an end that says what it is. The lower end and
    // an upper end of which nothing is known only take part.
    let mut ends: Vec<Stack> = Vec::with_capacity(above.len());
    let mut open: Vec<ClassId> = Vec::new();
    for start in above {
        let stack = Stack::of(read, *start);
        if stack.is_unknown(read) {
            open.push(stack.end);
        } else {
            ends.push(stack);
        }
    }
    let lower = Stack::of(read, below);
    let depth = ends.iter().map(Stack::depth).min().unwrap_or(0);

    // Each end deeper than the shallowest is dereferenced down to it.
    let derefs: Vec<Axiom> = ends
        .iter()
        .flat_map(|stack| {
            let end = stack.at(0).expect("a stack has a first id");
            std::iter::repeat_n(Axiom::Deref(end), stack.depth() - depth)
        })
        .collect();

    let mut said = Said::new();
    let mut ids = vec![below];
    if depth == 0 {
        // No reference is left on the shallowest: what the ends are under
        // their references meets as it is.
        ids.extend(ends.iter().filter_map(|stack| stack.at(stack.depth())));
        ids.extend(open);
        let class = meet(read, context, ids, false, &mut said);
        if !derefs.is_empty() {
            said.push((Same::from(class), derefs.clone()));
        }
    } else {
        let mut met = lower.mutability(0);
        let mut referents: Vec<ClassId> = lower.at(1).into_iter().collect();
        for stack in &ends {
            let taken_off = stack.depth() - depth;
            for own in 0..=taken_off {
                ids.extend(stack.at(own));
                met = match (met, stack.mutability(own)) {
                    (Some(a), Some(b)) => Some(a.join(b)),
                    (a, b) => a.or(b),
                };
            }
            referents.extend(stack.at(taken_off + 1));
        }
        ids.extend(open);
        let is_fixed = met == Some(Mutability::Mut);
        let inner = meet(read, context, referents, is_fixed, &mut said);
        let mut holds = derefs.clone();
        holds.push(Axiom::Join(inner));
        let same = Same::of(ids).expect("the lower end is among them");
        said.push((same, holds));
    }
    // Said from the innermost out: a class is one before it is named as a
    // part. The axiom is read from the outermost in.
    let axiom = said
        .iter()
        .rev()
        .flat_map(|(_, holds)| holds.iter().cloned())
        .collect();
    let mapped = Mapped {
        below,
        above: above.to_vec(),
        axiom,
    };
    (mapped, said)
}

/// Makes `ids` one class as what they meet at, as they are: no reference is
/// taken off. The class is named by the first of them.
///
/// - References meet at a reference, and what they refer to meets in turn.
///   Under a reference that came to be `&mut`, what it refers to is held
///   fixed: there the ids are one type or none.
/// - Objects meet at the object of the fields of all, and enums of one name
///   at the enum of the variants of all: what is under one name meets in
///   turn.
/// - What has parts by their place, and varies with them, meets part by
///   part.
/// - Anything else is one type or none.
///
/// Never is what the others are, and what has no value is of the class
/// whatever it comes to be.
fn meet<'g, M, R>(
    read: &mut R,
    context: &Context,
    ids: Vec<ClassId>,
    is_fixed: bool,
    said: &mut Said,
) -> ClassId
where
    M: TypeModel<Quotient = Quotient> + 'g,
    R: Read<'g, M>,
{
    let first = *ids.first().expect("something meets");
    if ids.len() == 1 {
        return first;
    }
    let mut valued: Vec<(Constructor, &'g [ClassId])> = Vec::with_capacity(ids.len());
    for id in &ids {
        let Some((value, parts)) = read.quotient(*id) else {
            continue;
        };
        match value.constructor() {
            None | Some(Constructor::Never) => {}
            Some(constructor) => valued.push((constructor, parts)),
        }
    }
    let same = Same::of(ids).expect("something meets");
    if is_fixed || valued.len() < 2 {
        said.push((same, Vec::new()));
        return first;
    }

    let mutabilities: Option<Vec<Mutability>> = valued
        .iter()
        .map(|(constructor, _)| constructor.as_reference())
        .collect();
    if let Some(met) = mutabilities.and_then(|all| all.into_iter().reduce(Mutability::join)) {
        let referents = valued.iter().map(|(_, parts)| parts[0]).collect();
        let inner = meet(read, context, referents, met == Mutability::Mut, said);
        said.push((same, vec![Axiom::Join(inner)]));
        return first;
    }

    let Some(groups) = by_name(context, &valued).or_else(|| by_place(&valued)) else {
        said.push((same, Vec::new()));
        return first;
    };
    for group in groups {
        if group.len() > 1 {
            meet(read, context, group, false, said);
        }
    }
    said.push((same, vec![Axiom::Meet]));
    first
}

/// The parts of `valued` that are under one name, for each name any of them
/// has: if they are all objects, all enums of one name, or all errors that
/// name their variants.
fn by_name(context: &Context, valued: &[(Constructor, &[ClassId])]) -> Option<Vec<Vec<ClassId>>> {
    let mut kind: Option<Indexed> = None;
    let mut groups: BTreeMap<Astr, Vec<ClassId>> = BTreeMap::new();
    for (constructor, parts) in valued {
        let Constructor::Indexed(indexed) = *constructor else {
            return None;
        };
        let is_of_the_kind = match (kind, indexed) {
            (None, _) => true,
            (Some(Indexed::Object(_)), Indexed::Object(_))
            | (Some(Indexed::ErrorVariants(_)), Indexed::ErrorVariants(_)) => true,
            (Some(Indexed::Enum(name, _)), Indexed::Enum(other, _)) => name == other,
            _ => false,
        };
        let names = context.names(indexed.name_set()?);
        if !is_of_the_kind || names.len() != parts.len() {
            return None;
        }
        kind = Some(indexed);
        for (name, part) in names.iter().zip(*parts) {
            groups.entry(*name).or_default().push(*part);
        }
    }
    Some(groups.into_values().collect())
}

/// The parts of `valued` that are at one place, for each place: if they are
/// all one constructor that varies with its parts.
fn by_place(valued: &[(Constructor, &[ClassId])]) -> Option<Vec<Vec<ClassId>>> {
    let (first, first_parts) = *valued.first()?;
    let is_one = valued
        .iter()
        .all(|(constructor, parts)| *constructor == first && parts.len() == first_parts.len());
    if !is_one || !first.is_structural() {
        return None;
    }
    Some(
        (0..first_parts.len())
            .map(|place| valued.iter().map(|(_, parts)| parts[place]).collect())
            .collect(),
    )
}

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
/// Where everything known speaks against every candidate, or where all is
/// known and more than one takes it, the result is refused.
fn call<'g, M, R>(
    arguments: &[ClassId],
    result: ClassId,
    candidates: &[&Candidate],
    copies: &mut Copies<'_>,
    read: &mut R,
    is_last: bool,
    said: &mut Said,
) -> Made
where
    M: TypeModel<Quotient = Quotient, Domain = TypeDomain> + 'g,
    R: Read<'g, M>,
{
    let of_the_arity: Vec<&Candidate> = candidates
        .iter()
        .copied()
        .filter(|candidate| candidate.parameters.len() == arguments.len())
        .collect();
    let chosen = match of_the_arity.as_slice() {
        [] => return Made::Waiting,
        [only] => *only,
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
        brought.push((arguments, result, &call.candidates));
    }
    copies.end(outer);

    let mut open = Vec::new();
    let mut is_waiting = false;
    for (arguments, result, among) in brought {
        let among: Vec<&Candidate> = among.iter().collect();
        match call(&arguments, result, &among, copies, read, is_last, said) {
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
    Made::Done(Mapped {
        below: result,
        above: chosen.parameters.clone(),
        axiom: Vec::new(),
    })
}

/// Holds the place to its scope: each brand in the type it has come to,
/// however deep, is to be made in a scope the place is within. What a scope
/// is within is not known here: `context` is asked.
///
/// A brand only ever comes into a type, so one that is found is refused at
/// once, and the place is done with once all of its type is there.
fn within<'g, M, R>(
    place: ClassId,
    scope: ScopeId,
    read: &mut R,
    context: &Context,
    said: &mut Said,
) -> Made
where
    M: TypeModel<Quotient = Quotient> + 'g,
    R: Read<'g, M>,
{
    let mut brands: Vec<BrandId> = Vec::new();
    let mut is_all_there = true;
    let mut seen = HashSet::new();
    let mut next = vec![place];
    while let Some(id) = next.pop() {
        if !seen.insert(read.find(id)) {
            continue;
        }
        let Some((value, parts)) = read.quotient(id) else {
            is_all_there = false;
            continue;
        };
        // A brand is in the class though the class be refused: what one
        // place refused of it does not hide it from the next.
        brands.extend(
            value
                .met()
                .iter()
                .filter_map(|constructor| match constructor {
                    Constructor::Exact(Exact::Brand(brand)) => Some(*brand),
                    _ => None,
                }),
        );
        next.extend(parts);
    }
    let mut axiom = Vec::new();
    for brand in brands {
        if context.scope_contains(context.brand_scope(brand), scope) {
            continue;
        }
        axiom.push(Axiom::Refuse(Refusal::Escapes { brand, scope }));
    }
    if !axiom.is_empty() {
        said.push((Same::from(place), axiom.clone()));
    }
    if !is_all_there {
        return Made::Waiting;
    }
    Made::Done(Mapped {
        below: place,
        above: Vec::new(),
        axiom,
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
fn is_known<'g, M, R>(read: &mut R, id: ClassId) -> bool
where
    M: TypeModel<Quotient = Quotient> + 'g,
    R: Read<'g, M>,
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
fn is_variable<'g, M, R>(read: &mut R, id: ClassId) -> bool
where
    M: TypeModel<Quotient = Quotient, Domain = TypeDomain> + 'g,
    R: Read<'g, M>,
{
    read.quotient(id).is_none()
        && read
            .nodes(id)
            .all(|held| matches!(held.node, Node::Domain(TypeDomain::Hole)))
}

/// Whether nothing that is known of `actual` speaks against its being what
/// `pattern` is. What has no value speaks against nothing.
fn fits<'g, M, R>(read: &mut R, pattern: ClassId, actual: ClassId) -> bool
where
    M: TypeModel<Quotient = Quotient> + 'g,
    R: Read<'g, M>,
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
struct Copies<'h> {
    given: &'h [ClassId],
    /// What each class that was needed so far is to be made as, in the order
    /// they were needed: the first of them are `given`.
    needed: Vec<TypeDomain>,
    /// The copy of each variable of the candidate that is being applied.
    of_variable: HashMap<ClassId, ClassId>,
    /// What a class that is asked for is made as.
    made_as: TypeDomain,
}

impl<'h> Copies<'h> {
    fn new(given: &'h [ClassId]) -> Self {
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

    /// What is to be asked for: the classes that were needed and not given.
    fn lacking(&self) -> Vec<TypeDomain> {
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
    fn impose<'g, M, R>(&mut self, read: &mut R, pattern: ClassId, target: ClassId, said: &mut Said)
    where
        M: TypeModel<Quotient = Quotient, Domain = TypeDomain> + 'g,
        R: Read<'g, M>,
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
    fn copy<'g, M, R>(&mut self, read: &mut R, pattern: ClassId, said: &mut Said) -> ClassId
    where
        M: TypeModel<Quotient = Quotient, Domain = TypeDomain> + 'g,
        R: Read<'g, M>,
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

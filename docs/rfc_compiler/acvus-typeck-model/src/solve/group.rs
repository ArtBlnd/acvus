//! Deciding what was taken: the classes that wait on one another, by what was
//! recorded of them and what they waited on, and nothing else. Deciding gives
//! the classes nothing: it reads what was taken, and gives decisions.
//!
//! A class is decided once everything that decides it is there, and is left as
//! it was until then. A class that takes its head from its upper bounds (O19)
//! has its parts only once it is decided and put back, and they make classes
//! one: so where one does, what is decided so far is given, and the members
//! with no head yet are decided when they are taken again. A projection or a
//! lend is of a class only once it is decided and put back, and it is the same.
//!
//! Several kinds of thing are taken: classes, what tells whether a class is
//! borrowed, projections and lends, types given, uses of several candidates,
//! what such a use gives until it is decided, and calls on a receiver. Each is
//! decided by its own rule.
//!
//! What cannot be decided yet is left as it was. It is taken again when
//! something comes to it, and a last time when nothing more does: it is then
//! decided as what it is, a class with no head or a use not decided (O21).

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::ItemId;
use crate::primitive::adjustment::{Adjustment, Subtyping};
use crate::primitive::class::{Candidate, Decision, Head, Held, Items, Reached, Record};
use crate::primitive::domain::Domain;
use crate::primitive::refusal::Cause;
use crate::primitive::ty::{Mutability, PartKey, Shape, Ty};
use crate::store::classes::{Member, Node, Taken};

use super::change::{self, Change, Conversion, Node as ClassNode, Tier};
use super::common;
use super::graph::Relation;

type Class = Node<Record>;

/// What deciding gives: the decision of each member, and the classes that took
/// their heads from their upper bounds.
pub(super) struct Decided {
    /// What each member is decided as, and none of a member left as it was.
    pub decisions: BTreeMap<Class, Option<Decision>>,
    /// Each class that took its head from its upper bounds (O19), with the key
    /// of each part that head has, and what decided it. Nothing the text writes
    /// entered such a class, so nothing gave it its parts.
    pub took_from_above: Vec<(Class, Vec<PartKey>, Items)>,
    /// Each projection whose adjustment was taken.
    pub projected: Vec<Projected>,
    /// Each lend that was told what it lends.
    pub lent: Vec<Lent>,
    /// Each type that the class it was given reached (O9, O11).
    pub reached: Vec<Reach>,
    /// Each class of an `as _` decided here, with the class of its operand, the
    /// key of each part its head has, and what recorded it.
    pub split: Vec<(Class, Class, Vec<PartKey>, Items)>,
    /// Each use decided here as one of its candidates (O15).
    pub chosen: Vec<Chosen>,
    /// Each class of the common part of a use that is not decided as a
    /// candidate, with what recorded the use: its arguments reach none, or it
    /// is not decided when solving ends.
    pub unresolved: Vec<(Class, Items)>,
    /// Each call on a receiver that was told whether its receiver is borrowed,
    /// and each whose adjustment was taken.
    pub receiving: Vec<(Call, bool)>,
    pub received: Vec<(Call, Option<Mutability>)>,
}

/// A call on a receiver: the receiver with what recorded it, the candidates of
/// the function, each other argument by the place of its parameter with what
/// recorded it, the class of the call's result, and what recorded the call.
#[derive(Clone)]
pub(super) struct Call {
    pub receiver: (Class, Items),
    pub candidates: Vec<Candidate>,
    pub arguments: BTreeMap<usize, (Class, Items)>,
    pub result: Class,
    pub by: Items,
}

/// A use decided as `candidate`: the boundary's class of each argument with
/// what recorded the argument, by the place of its parameter, and the class
/// the common part has at each parameter and at the result.
pub(super) struct Chosen {
    pub candidate: Candidate,
    pub passes: BTreeMap<usize, (Class, Items)>,
    pub commons: BTreeMap<PartKey, Class>,
    pub by: Items,
}

/// What an upper bound gives a class: one head or several, or every head.
enum Gift {
    Every,
    Of(BTreeSet<Head>),
}

/// A class that reached a type given it, by `change`. The parts of `lower`
/// then correspond to the parts of `given` of the same key, through the
/// conversions of the change.
#[derive(Clone)]
pub(super) struct Reach {
    /// The class whose parts lie below the class node: the class the type was
    /// given, or its target where the two are references.
    pub lower: Class,
    /// The key of each part the head of `lower` has.
    pub keys: Vec<PartKey>,
    /// The external class whose parts they correspond to, and its shape as the
    /// type writes it.
    pub given: Class,
    pub shape: Shape<Ty>,
    /// Whether the type's target is of its class node and not below it: the
    /// type is a reference to a hole's class, reached at a boundary.
    pub target_in_class_node: bool,
    pub change: Change,
    pub by: Items,
}

/// A projection as its adjustment makes it: the text it is.
pub(super) struct Projected {
    pub operand: Class,
    /// Whether it is of the operand's target: `p.f` is `(*p).f`.
    pub through: bool,
    pub key: PartKey,
    /// The class of the part it names.
    pub part: Class,
    pub at: ItemId,
}

/// A lend as whether its operand is borrowed makes it.
pub(super) struct Lent {
    pub operand: Class,
    /// Whether the operand is a reference, which the lend takes off.
    pub borrowed: bool,
    pub mutability: Mutability,
    /// The class of the reference it gives.
    pub reference: Class,
    pub at: ItemId,
}

struct Group<'a> {
    taken: &'a Taken<Record>,
    /// The conversions declared.
    conversions: &'a [Conversion],
    members: BTreeMap<Class, &'a Member<Record>>,
    /// The members not decided before: those to decide.
    fresh: BTreeSet<Class>,
    /// The classes that enter each class, each with what recorded it.
    lowers: BTreeMap<Class, Vec<(Class, &'a Items)>>,
    /// The classes each class enters.
    uppers: BTreeMap<Class, Vec<(Class, &'a Items)>>,
    /// The head of each member that has one, with what decided it.
    heads: BTreeMap<Class, (Head, Items)>,
    /// The members whose lower bounds do not join, as what they are decided as.
    mismatched: BTreeMap<Class, Decision>,
    /// The members that took their heads from their upper bounds.
    took_from_above: BTreeSet<Class>,
    /// The classes that have each class as a part.
    owners: BTreeMap<Class, Vec<Class>>,
    /// Whether the parts held back are decided as any other class is: nothing
    /// took its head from its upper bounds while they were held back.
    released: bool,
    /// The members not decided before that are no classes and are decided by
    /// what another node is decided as: projections, lends, types given, uses
    /// and calls on a receiver.
    asked: BTreeMap<Class, Asked>,
    /// Those decided here, each with what it is decided as.
    answered: BTreeMap<Class, Answer>,
    /// Those of this group that each class is the operand or the receiver of.
    asked_of: BTreeMap<Class, Vec<Class>>,
    /// Those of this group that each class waits on as what they give or pass:
    /// the class a projection names, the reference a lend gives, the result of
    /// a call on a receiver, and each argument such a call passes.
    awaited_by: BTreeMap<Class, Vec<Class>>,
    /// The members that tell whether a class is borrowed.
    holdings: BTreeSet<Class>,
    /// The types given each class, by their classes.
    givens: BTreeMap<Class, Vec<Class>>,
    /// What each thing that tells whether a class is borrowed is like, where
    /// nothing tells it.
    likes: BTreeMap<Class, Vec<Class>>,
    /// The classes each class of an `as _` is a lower bound of.
    taken_as: BTreeMap<Class, Vec<(Class, &'a Items)>>,
    /// The members that are what a use gives until it is decided.
    offers: BTreeSet<Class>,
    /// The uses of whose common part each class is a class.
    opened_by: BTreeMap<Class, Vec<Class>>,
    /// The types given and the calls of this group whose parts below are the
    /// parts of each class.
    changed_by: BTreeMap<Class, Vec<Class>>,
}

/// A member that is no class, by its edges: a projection, a lend, a type given,
/// a use or a call on a receiver. Each kind has some of these and not the
/// others.
///
/// What it is of (its operand, or its receiver), what it reads by the key it
/// reads it at, the class it gives, and, of a type given, the external class
/// whose parts the parts below correspond to.
#[derive(Clone, Default)]
struct Asked {
    operand: Option<Class>,
    reads: BTreeMap<Option<PartKey>, Class>,
    gives: Option<Class>,
    to: Option<Class>,
    /// Of a use: the boundary's class of each argument and that class's
    /// target, by the place of the parameter, the classes of the common part
    /// at each parameter and at the result, and those put where the candidates
    /// differ.
    passes: BTreeMap<usize, Class>,
    passed_by: BTreeMap<usize, Items>,
    targets: BTreeMap<usize, Class>,
    commons: BTreeMap<PartKey, Class>,
    opens: Vec<Class>,
    /// Of a use: the classes that stand where its candidates differ, by the
    /// place of the difference.
    fills: BTreeMap<usize, Vec<Class>>,
    /// Of a call on a receiver: what recorded the receiver, and each other
    /// argument by the place of its parameter with what recorded it.
    of_operand: Items,
    arguments: BTreeMap<usize, (Class, Items)>,
}

/// What a member that is no class is decided as.
#[derive(Clone)]
enum Answer {
    /// Of a projection, a lend, or a call on a receiver not yet told it:
    /// whether its operand, or its receiver, is borrowed.
    Borrowed(bool),
    /// Of a type given: how the class reaches it, where it does and has a
    /// head, and what refuses it where the class does not.
    Reached(Result<Option<Reach>, Cause>),
    /// Of a use: the candidate it is decided as, by its place, or what refuses
    /// it where its arguments reach none.
    Chose(Result<usize, Cause>),
    /// Of a call on a receiver: the lend its receiver is passed as, or none
    /// where it is passed as written, or what refuses it where the receiver
    /// reaches no candidate either way.
    Received(Result<Option<Mutability>, Cause>),
}

/// The join of `given`, with what registered them all, or none where two of
/// them are of two head classes (*Joins*).
fn joined(given: &[(Head, Items)]) -> Option<(Head, Items)> {
    let mut given = given.iter();
    let (mut head, mut by) = given.next()?.clone();
    for (other, items) in given {
        head = head.join(other)?;
        by.extend(items.iter().copied());
    }
    Some((head, by))
}

impl<'a> Group<'a> {
    fn of(taken: &'a Taken<Record>, conversions: &'a [Conversion]) -> Self {
        let members: BTreeMap<Class, &Member<Record>> = taken.members().iter().map(|member| (member.node, member)).collect();
        let undecided = members.iter().filter(|(_, member)| member.decision.is_none());
        let (asked, fresh): (Vec<_>, Vec<_>) = undecided.partition(|(_, member)| {
            let record = &member.record;
            let asked = !record.projections.is_empty() || !record.lends.is_empty() || !record.reaches.is_empty();
            asked || !record.uses.is_empty() || !record.receives.is_empty()
        });
        let (offers, fresh): (Vec<_>, Vec<_>) = fresh.into_iter().partition(|(_, member)| !member.record.offers.is_empty());
        let offers = offers.into_iter().map(|(offer, _)| *offer).collect();
        let asked = asked.into_iter().map(|(node, _)| (*node, Asked::default())).collect();
        let fresh: BTreeSet<Class> = fresh.into_iter().map(|(class, _)| *class).collect();
        let heads = members
            .iter()
            .filter_map(|(class, member)| {
                let decision = member.decision.as_ref()?;
                let head = decision.head()?;
                Some((*class, (head.clone(), decision.heads[head].clone())))
            })
            .collect();
        let mut group = Self {
            taken,
            conversions,
            members,
            fresh,
            lowers: BTreeMap::new(),
            uppers: BTreeMap::new(),
            heads,
            mismatched: BTreeMap::new(),
            took_from_above: BTreeSet::new(),
            owners: BTreeMap::new(),
            released: false,
            asked,
            answered: BTreeMap::new(),
            asked_of: BTreeMap::new(),
            awaited_by: BTreeMap::new(),
            holdings: BTreeSet::new(),
            givens: BTreeMap::new(),
            likes: BTreeMap::new(),
            taken_as: BTreeMap::new(),
            offers,
            opened_by: BTreeMap::new(),
            changed_by: BTreeMap::new(),
        };
        for edge in taken.edges() {
            match edge.relation {
                // A class that enters itself is one class already (O6).
                Relation::Enter if edge.source == edge.target => {}
                Relation::Enter => {
                    group.lowers.entry(edge.target).or_default().push((edge.source, &edge.label));
                    group.uppers.entry(edge.source).or_default().push((edge.target, &edge.label));
                }
                // No head is decided by a part: a part tells only which classes
                // are one, and that is told before a class is decided.
                Relation::Part if edge.source == edge.target => {}
                Relation::Part => group.owners.entry(edge.target).or_default().push(edge.source),
                // What a class's holding edge leads to is no class.
                Relation::Holding => {
                    if group.members.contains_key(&edge.target) {
                        group.fresh.remove(&edge.target);
                        group.holdings.insert(edge.target);
                    }
                }
                // A projection or a lend decided before is of nothing more.
                Relation::Of => {
                    if let Some(asked) = group.asked.get_mut(&edge.source) {
                        asked.operand = Some(edge.target);
                        asked.of_operand = edge.label.clone();
                        group.asked_of.entry(edge.target).or_default().push(edge.source);
                    }
                }
                Relation::Receiver => {
                    if let Some(asked) = group.asked.get_mut(&edge.source) {
                        asked.operand = Some(edge.target);
                        asked.of_operand = edge.label.clone();
                    }
                }
                Relation::Argument => {
                    if let (Some(asked), Some(PartKey::Param(place))) = (group.asked.get_mut(&edge.source), &edge.key) {
                        asked.arguments.insert(*place, (edge.target, edge.label.clone()));
                        group.awaited_by.entry(edge.target).or_default().push(edge.source);
                    }
                }
                Relation::Reads => {
                    if let Some(asked) = group.asked.get_mut(&edge.source) {
                        asked.reads.insert(edge.key.clone(), edge.target);
                    }
                }
                // The parts of the type given are those the parts below
                // correspond to: a hole's class among them is one with such a
                // part once the type is reached, and waits on that too.
                Relation::To => {
                    if let Some(asked) = group.asked.get_mut(&edge.source) {
                        asked.to = Some(edge.target);
                        group.changed_by.entry(edge.target).or_default().push(edge.source);
                    }
                }
                // The parts below a type given, or below the class node of a
                // call's receiver, wait on it.
                Relation::Changes => {
                    if group.asked.contains_key(&edge.source) {
                        group.changed_by.entry(edge.target).or_default().push(edge.source);
                    }
                }
                Relation::Passes | Relation::PassesTarget | Relation::Common | Relation::Open | Relation::Fills => {
                    if edge.relation == Relation::Open {
                        group.opened_by.entry(edge.target).or_default().push(edge.source);
                    }
                    let Some(asked) = group.asked.get_mut(&edge.source) else {
                        continue;
                    };
                    let place = match &edge.key {
                        Some(PartKey::Param(place) | PartKey::Arg(place)) => Some(*place),
                        _ => None,
                    };
                    match (edge.relation, place, &edge.key) {
                        (Relation::Passes, Some(place), _) => {
                            asked.passes.insert(place, edge.target);
                            asked.passed_by.insert(place, edge.label.clone());
                        }
                        (Relation::PassesTarget, Some(place), _) => {
                            asked.targets.insert(place, edge.target);
                        }
                        (Relation::Common, _, Some(key)) => {
                            asked.commons.insert(key.clone(), edge.target);
                        }
                        (Relation::Open, _, _) => asked.opens.push(edge.target),
                        (Relation::Fills, Some(place), _) => asked.fills.entry(place).or_default().push(edge.target),
                        (relation, _, key) => unreachable!("an edge of {relation:?} of a use has the key {key:?}"),
                    }
                }
                Relation::Given => group.givens.entry(edge.source).or_default().push(edge.target),
                Relation::Like => group.likes.entry(edge.source).or_default().push(edge.target),
                // Two classes that are one type are one class already.
                Relation::Same => {}
                // The class of `e as _` is a lower bound of the class of `e`,
                // which is no upper bound of it: it gives it no head.
                Relation::As => {
                    group.lowers.entry(edge.target).or_default().push((edge.source, &edge.label));
                    group.taken_as.entry(edge.source).or_default().push((edge.target, &edge.label));
                }
                Relation::Gives => {
                    if let Some(asked) = group.asked.get_mut(&edge.source) {
                        asked.gives = Some(edge.target);
                        group.awaited_by.entry(edge.target).or_default().push(edge.source);
                    }
                }
            }
        }
        group
    }

    /// The head of `class`, where it has one: a member's as decided here, and
    /// that of a class waited on as it was decided before.
    fn head(&self, class: Class) -> Option<Head> {
        match self.heads.get(&class) {
            Some((head, _)) => Some(head.clone()),
            None => self.taken.waited(class).and_then(Decision::head).cloned(),
        }
    }

    fn undecided(&self, class: Class) -> bool {
        self.fresh.contains(&class) && !self.heads.contains_key(&class) && !self.mismatched.contains_key(&class)
    }

    /// The heads written into `class`: by the text, as lower bounds of it, and
    /// by a signature, as the head it has (O13).
    fn written(&self, class: Class) -> impl Iterator<Item = (Head, Items)> + '_ {
        let record = self.members.get(&class).map(|member| &member.record);
        let written = record.into_iter().flat_map(|record| record.written.iter().chain(&record.given));
        written.map(|(head, items)| (head.clone(), items.clone()))
    }

    /// Whether `class` is decided: here, or before.
    fn is_decided(&self, class: Class) -> bool {
        match self.members.contains_key(&class) {
            true => !self.undecided(class),
            false => self.taken.waited(class).is_some(),
        }
    }

    fn lowers(&self, class: Class) -> &[(Class, &'a Items)] {
        self.lowers.get(&class).map_or(&[], Vec::as_slice)
    }

    fn uppers(&self, class: Class) -> &[(Class, &'a Items)] {
        self.uppers.get(&class).map_or(&[], Vec::as_slice)
    }

    /// Whether a lower bound enters `class`: a type the text writes, or a class
    /// (O17).
    fn is_entered(&self, class: Class) -> bool {
        self.written(class).next().is_some() || !self.lowers(class).is_empty()
    }

    /// The heads the lower bounds of `class` give, or none where one of them has
    /// not given its head (O18).
    fn entered(&self, class: Class) -> Option<Vec<(Head, Items)>> {
        let mut given: Vec<(Head, Items)> = self.written(class).collect();
        for (lower, by) in self.lowers(class) {
            given.push((self.head(*lower)?, (*by).clone()));
        }
        Some(given)
    }

    /// The head `upper` gives a class it is an upper bound of: its own, or,
    /// where it has lower bounds and no head yet, the join of the heads they
    /// have given (*Upper bounds*).
    fn gives(&self, upper: Class) -> Option<Head> {
        if let Some(head) = self.head(upper) {
            return Some(head);
        }
        if !self.undecided(upper) {
            return None;
        }
        let mut given: Vec<(Head, Items)> = self.written(upper).collect();
        for (lower, by) in self.lowers(upper) {
            if let Some(head) = self.head(*lower) {
                given.push((head, (*by).clone()));
            }
        }
        joined(&given).map(|(head, _)| head)
    }

    /// What the upper bounds of `class` give it: the heads of the classes it is
    /// a lower bound of, and of the classes those are lower bounds of in turn,
    /// as its head is in the class node of each, and what the types given it
    /// and them give, a head each, or the heads a use not yet decided gives
    /// (*Upper bounds*).
    fn given(&self, class: Class) -> Vec<Gift> {
        let mut reached = BTreeSet::new();
        let mut stack: Vec<Class> = self.uppers(class).iter().map(|(upper, _)| *upper).collect();
        while let Some(upper) = stack.pop() {
            if reached.insert(upper) {
                stack.extend(self.uppers(upper).iter().map(|(upper, _)| *upper));
            }
        }
        let types = reached.iter().chain([&class]).flat_map(|of| self.givens.get(of).into_iter().flatten());
        let of_types = types.filter_map(|ty| {
            let offers = self.taken.waited(*ty).map(|decided| &decided.offers).filter(|offers| !offers.is_empty());
            match offers {
                Some(offers) if offers.contains_key(&None) => Some(Gift::Every),
                Some(offers) => Some(Gift::Of(offers.keys().flatten().cloned().collect())),
                None => self.head(*ty).map(|head| Gift::Of(BTreeSet::from([head]))),
            }
        });
        let of_classes = reached.iter().filter_map(|upper| self.gives(*upper)).map(|head| Gift::Of(BTreeSet::from([head])));
        of_classes.chain(of_types).collect()
    }

    /// The lend the receiver of the call `node` is passed as, or none where it
    /// is passed as written; or none at all where the receiver's class node is
    /// not decided yet (O18).
    ///
    /// It is the first of the receiver as written, its `&mut` and its `&` that
    /// reaches a candidate's first parameter by a change (*Adjustments*;
    /// `ANSWERS.md`: owned, mut, ref). It is taken by the receiver alone, and
    /// before how a candidate is reached is looked at: which candidate the call
    /// is, is decided after it, as of the call written out.
    fn receives(&self, node: Class, asked: &Asked) -> Option<Result<Option<Mutability>, Cause>> {
        let ((candidates, borrowed), _) = self.members[&node].record.receives.iter().next()?;
        let receiver = *asked.reads.get(&None).expect("a call that takes its adjustment reads its receiver");
        if !self.is_decided(receiver) {
            return None;
        }
        // A receiver with no head is refused as that, and is passed as written.
        let Some(head) = self.head(receiver) else {
            return Some(Ok(None));
        };
        // The receiver's place, with the mutability of the reference above it:
        // a lend takes that reference off (O23).
        let (above, place) = match (borrowed, &head, asked.reads.get(&Some(PartKey::Target))) {
            (Some(true), Shape::Ref(mutability, ()), Some(target)) => {
                if !self.is_decided(*target) {
                    return None;
                }
                match self.head(*target) {
                    Some(of_target) => (Some(*mutability), of_target),
                    None => return Some(Ok(None)),
                }
            }
            _ => (None, head),
        };
        let lent = |mutability: Mutability| ClassNode::Reference(above.map_or(mutability, |above| above.join(mutability)), place.clone());
        let written = match above {
            Some(above) => ClassNode::Reference(above, place.clone()),
            None => ClassNode::Plain(place.clone()),
        };
        let passed_as = [(None, written), (Some(Mutability::Exclusive), lent(Mutability::Exclusive)), (Some(Mutability::Shared), lent(Mutability::Shared))];
        // Whether the receiver is owned, exclusively borrowed or shared is what
        // the adjustment chooses, so a candidate is reached where the receiver
        // goes to its parameter by a change that leaves that as it is: the
        // reborrow, which would make of a `&mut` a `&`, is the next adjustment
        // and no way to this one.
        let reaches = |from: &ClassNode| {
            candidates.iter().any(|candidate| match candidate.parameters.first().and_then(ClassNode::of) {
                Some(to) => change::change(from, &to, self.conversions).is_some_and(|change| !change.coerced.contains(&Subtyping::Reborrow)),
                // A hole is reached by any class, and a function of no
                // parameter takes no receiver.
                None => !candidate.parameters.is_empty(),
            })
        };
        let first = passed_as.into_iter().find(|(_, from)| reaches(from)).map(|(lend, _)| lend);
        Some(first.ok_or(Cause::NoChange))
    }

    /// Whether `class` is a class of the common part of a use not yet decided.
    /// It joins what enters it only once the use is decided (O14, O18).
    fn is_open(&self, class: Class) -> bool {
        let decided = |using: &Class| match self.members.get(using) {
            Some(member) => member.decision.is_some() || matches!(self.answered.get(using), Some(Answer::Chose(_))),
            None => self.taken.waited(*using).is_some(),
        };
        self.opened_by.get(&class).into_iter().flatten().any(|using| !decided(using))
    }

    /// Whether `class` is of the common part of a use that was not decided.
    fn is_unresolved(&self, class: Class) -> bool {
        self.members.get(&class).is_some_and(|member| !member.record.unresolved.is_empty())
    }

    /// The candidate the use `node` is decided as, or what refuses it, or none
    /// where what is decided of its arguments does not tell yet (O15).
    ///
    /// A candidate is reached where each argument that is decided goes to its
    /// parameter by a change. The use is the one candidate reached. Where
    /// several are and every argument is decided, it is the one each argument
    /// reaches no later than it reaches any other, in the order exact,
    /// coercion, casting (`ANSWERS.md`, 후보에 닿는 순서).
    fn chooses(&self, node: Class, asked: &Asked) -> Option<Result<usize, Cause>> {
        let (candidates, _) = self.members[&node].record.uses.iter().next()?;
        let mut known: BTreeMap<usize, ClassNode> = BTreeMap::new();
        let mut pending = false;
        for (place, boundary) in &asked.passes {
            if !self.is_decided(*boundary) {
                pending = true;
                continue;
            }
            // An argument decided with no head tells nothing of the use.
            let Some(head) = self.head(*boundary) else {
                continue;
            };
            let class_node = match (&head, asked.targets.get(place)) {
                (Shape::Ref(mutability, ()), Some(target)) => {
                    if !self.is_decided(*target) {
                        pending = true;
                        continue;
                    }
                    match self.head(*target) {
                        Some(of_target) => ClassNode::Reference(*mutability, of_target),
                        None => continue,
                    }
                }
                _ => ClassNode::Plain(head),
            };
            known.insert(*place, class_node);
        }
        // A class that stands where the candidates differ, once decided, has
        // the head a candidate writes there, or that candidate is not the use:
        // an argument's part, by the equality of a part (O9), and the result,
        // by equality to the candidate's result type (O15).
        let differing = common::common(candidates, "").differing;
        let filled: Vec<(usize, Head)> = asked
            .fills
            .iter()
            .flat_map(|(place, classes)| classes.iter().filter_map(|class| Some((*place, self.head(*class)?))))
            .collect();
        let fills = |index: usize| {
            filled.iter().all(|(place, head)| match differing.get(*place).map(|(_, written)| &written[index]) {
                Some(Ty::Node(shape)) => shape.map(|_| ()) == *head,
                Some(Ty::Hole(_)) | None => true,
            })
        };
        let reached: Vec<(usize, Vec<Tier>)> = candidates
            .iter()
            .enumerate()
            .filter(|(index, _)| fills(*index))
            .filter_map(|(index, candidate)| {
                let tiers: Option<Vec<Tier>> = known
                    .iter()
                    .map(|(place, from)| match ClassNode::of(&candidate.parameters[*place]) {
                        // A hole is reached by any class, which enters it (O2).
                        None => Some(Tier::Exact),
                        Some(to) => change::change(from, &to, self.conversions).map(|change| change.tier()),
                    })
                    .collect();
                Some((index, tiers?))
            })
            .collect();
        match reached.as_slice() {
            [] => Some(Err(Cause::NoChange)),
            [(index, _)] => Some(Ok(*index)),
            _ if pending => None,
            _ => {
                let no_later = |tiers: &[Tier]| reached.iter().all(|(_, other)| tiers.iter().zip(other).all(|(one, other)| one <= other));
                let first: Vec<usize> = reached.iter().filter(|(_, tiers)| no_later(tiers)).map(|(index, _)| *index).collect();
                match first.as_slice() {
                    [index] => Some(Ok(*index)),
                    _ => None,
                }
            }
        }
    }

    /// The domain of `class`: the intersection of every domain registered in
    /// it, and none, which is every type, where none is (O8).
    fn domain(&self, class: Class) -> Option<Domain> {
        Domain::intersection(self.members[&class].record.domains.keys())
    }

    fn holds(domain: Option<&Domain>, head: &Head) -> bool {
        match (domain, head) {
            (None, _) => true,
            (Some(domain), Shape::Scalar(scalar)) => domain.0.contains(scalar),
            (Some(_), _) => false,
        }
    }

    /// What recorded the classes `class` enters and those that enter it.
    fn bounds(&self, class: Class) -> Items {
        let ends = self.lowers(class).iter().chain(self.uppers(class));
        ends.flat_map(|(_, by)| by.iter().copied()).collect()
    }

    /// Whether what `class` is one with is still to be told: it is a part of a
    /// class one of whose lower bounds has no head, and is entered by nothing.
    /// Such a lower bound takes its head from its upper bounds, if it takes
    /// one (O17), and has its parts only then: its part of the key is one with
    /// `class`, and with the part of that key of every other class it enters.
    fn is_held_back(&self, class: Class) -> bool {
        if self.released {
            return false;
        }
        let mut reached = BTreeSet::new();
        let mut stack: Vec<Class> = self.owners.get(&class).into_iter().flatten().copied().collect();
        while let Some(owner) = stack.pop() {
            for (lower, _) in self.lowers(owner) {
                if reached.insert(*lower) {
                    stack.push(*lower);
                }
            }
        }
        reached.into_iter().any(|lower| lower != class && self.undecided(lower) && !self.is_entered(lower))
    }

    /// Whether `class` waits on a projection or a lend of this group: one that
    /// gives it, or one that is of it, of a class it is a part of, or of a
    /// class it is a part of a part of. What the class is one with is told only
    /// once that one is decided and put back.
    fn awaits_asked(&self, class: Class) -> bool {
        let of = |class: &Class| self.asked_of.contains_key(class);
        let owners = |class: &Class| self.owners.get(class).into_iter().flatten();
        // A part below a type given, or below the class node of a call's
        // receiver, waits on that.
        let below = owners(&class).any(|owner| self.changed_by.contains_key(owner));
        self.awaited_by.contains_key(&class) || of(&class) || below || owners(&class).any(|owner| of(owner) || owners(owner).any(of))
    }

    /// What `holding` tells: whether the values of its class are owned or
    /// borrowed, each with what tells it. Where nothing tells either, they are
    /// owned: a class is of references only where a lend, a Deref or a type
    /// written says so.
    fn tells(&self, holding: Class) -> BTreeMap<Held, Items> {
        let member = self.members.get(&holding);
        let mut held = member.and_then(|member| member.decision.as_ref()).map_or_else(BTreeMap::new, |decided| decided.held.clone());
        for (told, by) in member.into_iter().flat_map(|member| &member.record.held) {
            held.entry(*told).or_default().extend(by.iter().copied());
        }
        // Where nothing tells it of the class, the class is held as the types
        // given it are: it takes one of them as it is given, or none.
        if held.is_empty() {
            let like = self.likes.get(&holding).into_iter().flatten().filter_map(|like| self.taken.waited(*like));
            for (told, by) in like.flat_map(|decided| &decided.held) {
                held.entry(*told).or_default().extend(by.iter().copied());
            }
        }
        if held.is_empty() {
            held.insert(Held::Owned, Items::new());
        }
        held
    }

    /// What the type given, `node`, is decided as, or none where what it reads
    /// is not decided yet: how the class it is given reaches it, or what
    /// refuses it.
    ///
    /// At a boundary the class goes to the type by exactly one change, from its
    /// class node to the type's (O11). At a part the two heads are equal, as no
    /// change is made at a part (O9).
    fn reached(&self, node: Class, asked: &Asked) -> Option<Result<Option<Reach>, Cause>> {
        let ((reached, ty), by) = self.members[&node].record.reaches.iter().next()?;
        let lower = *asked.reads.get(&None).expect("a type given reads the class it is given");
        let given = asked.to.expect("a type given is of an external class");
        let Ty::Node(shape) = ty else {
            return Some(Ok(None));
        };
        if !self.is_decided(lower) {
            return None;
        }
        // A class with no head is refused as that, and reaches nothing.
        let Some(head) = self.head(lower) else {
            return Some(Ok(None));
        };
        let keys = |head: &Head| head.parts().into_iter().map(|(key, ())| key).collect();
        if *reached == Reached::Part {
            if head != shape.map(|_| ()) {
                return Some(Err(Cause::Mismatch));
            }
            return Some(Ok(Some(Reach {
                lower,
                keys: keys(&head),
                given,
                shape: (**shape).clone(),
                target_in_class_node: false,
                change: Change {
                    coerced: Vec::new(),
                    converted: Vec::new(),
                },
                by: by.clone(),
            })));
        }
        // The class node of a reference reaches its target's constructor.
        let (from, lower) = match (&head, asked.reads.get(&Some(PartKey::Target))) {
            (Shape::Ref(mutability, ()), Some(target)) => {
                if !self.is_decided(*target) {
                    return None;
                }
                let Some(of_target) = self.head(*target) else {
                    return Some(Ok(None));
                };
                (ClassNode::Reference(*mutability, of_target), *target)
            }
            _ => (ClassNode::Plain(head), lower),
        };
        let (Some(to), Some(below)) = (ClassNode::of(ty), change::below(ty)) else {
            return Some(Ok(None));
        };
        let Some(change) = change::change(&from, &to, self.conversions) else {
            return Some(Err(Cause::NoChange));
        };
        let (ClassNode::Plain(head) | ClassNode::Reference(_, head)) = &from;
        Some(Ok(Some(Reach {
            lower,
            keys: keys(head),
            given,
            shape: below.clone(),
            target_in_class_node: matches!(below, Shape::Ref(..)),
            change,
            by: by.clone(),
        })))
    }

    /// Whether the operand `holding` tells of is borrowed, or none where that
    /// is not decided. An operand told both is taken as owned, as the text
    /// writes it.
    fn borrowed(&self, holding: Class) -> Option<bool> {
        let held = match self.members.contains_key(&holding) {
            true => self.tells(holding),
            false => self.taken.waited(holding)?.held.clone(),
        };
        Some(held.contains_key(&Held::Borrowed) && !held.contains_key(&Held::Owned))
    }

    /// Gives `class` its head. A head is taken once and never taken back (O4):
    /// each step of [`Group::settle`] decides only a class with no head, by the
    /// heads decided before it.
    fn takes(&mut self, class: Class, head: Head, by: Items) {
        assert!(self.undecided(class), "{class:?} is given a head a second time");
        self.heads.insert(class, (head, by));
    }

    /// Decides every head that can be decided now, as O18 to O20 state it, in
    /// the order of the dimensions (O17). It stops where what was decided gives
    /// the classes something once it is put back: a class that took its head
    /// from its upper bounds has its parts only then, and a projection, a lend,
    /// a type given or a use is recorded only then. The members with no head are
    /// decided when they are taken again.
    fn settle(&mut self) {
        loop {
            // O18: a class a lower bound enters takes the join of the heads its
            // lower bounds give, once each has given its head.
            let mut settled = false;
            for class in self.fresh.clone() {
                if !self.undecided(class) {
                    continue;
                }
                // What a signature or a context type writes has the head it is
                // written with, whatever enters it (O13): it waits on nothing,
                // and what enters it is held against that head.
                let external: Vec<(Head, Items)> = self.members[&class].record.given.clone().into_iter().collect();
                let held = self.is_held_back(class) || self.awaits_asked(class) || self.is_unresolved(class) || self.is_open(class);
                let given = match external.is_empty() {
                    false => external,
                    true if !self.is_entered(class) || held => continue,
                    true => match self.entered(class) {
                        Some(given) => given,
                        None => continue,
                    },
                };
                match joined(&given) {
                    Some((head, by)) => self.takes(class, head, by),
                    None => {
                        let by = given.iter().flat_map(|(_, items)| items.iter().copied()).collect();
                        let decision = Decision {
                            heads: given.into_iter().fold(BTreeMap::new(), |mut heads: BTreeMap<Head, Items>, (head, items)| {
                                heads.entry(head).or_default().extend(items);
                                heads
                            }),
                            refused: BTreeMap::from([(Cause::Mismatch, by)]),
                            ..Decision::default()
                        };
                        self.mismatched.insert(class, decision);
                    }
                }
                settled = true;
            }
            if settled {
                continue;
            }

            // A projection or a lend is decided once whether its operand is
            // borrowed is (*Adjustments*, O23). What it is then of is given the
            // classes once this is put back, so nothing more is decided here.
            // A type given is decided once the class it is given is: the class
            // reaches it or is refused (O9, O11).
            let answered: Vec<(Class, Answer)> = self
                .asked
                .iter()
                .filter_map(|(node, asked)| {
                    let record = &self.members[node].record;
                    // A call on a receiver is first told whether its receiver
                    // is borrowed, and takes its adjustment once it is.
                    let receiving = record.receives.keys().any(|(_, borrowed)| borrowed.is_some());
                    let answer = match (record.reaches.is_empty(), record.uses.is_empty(), receiving) {
                        (false, _, _) => Answer::Reached(self.reached(*node, asked)?),
                        (_, false, _) => Answer::Chose(self.chooses(*node, asked)?),
                        (_, _, true) => Answer::Received(self.receives(*node, asked)?),
                        (true, true, false) => {
                            let holding = asked.reads.get(&None).expect("it reads what tells whether its operand is borrowed");
                            Answer::Borrowed(self.borrowed(*holding)?)
                        }
                    };
                    Some((*node, answer))
                })
                .collect();
            if !answered.is_empty() {
                self.answered.extend(answered);
                return;
            }

            // O19: at the fixpoint, a class nothing enters takes the head its
            // upper bounds give it, all at once: the one head that every one of
            // them gives and its domain holds. It is that head as it is given:
            // no change is made to reach an upper bound, and two that give two
            // heads give none (`ANSWERS.md`, coercion과 conversion). A class
            // they give no head is of the domain dimension (O17).
            let mut taking = Vec::new();
            let mut falling = Vec::new();
            let nothing_enters = |class: &Class| {
                self.undecided(*class) && !self.is_entered(*class) && !self.awaits_asked(*class) && !self.is_unresolved(*class)
            };
            for class in self.fresh.iter().copied().filter(nothing_enters) {
                let given = self.given(class);
                if given.is_empty() {
                    falling.push(class);
                    continue;
                }
                // The heads every upper bound gives: those in what each gives.
                let mut every: Option<BTreeSet<Head>> = None;
                for gift in given {
                    every = match (every, gift) {
                        (every, Gift::Every) => every,
                        (None, Gift::Of(heads)) => Some(heads),
                        (Some(every), Gift::Of(heads)) => Some(every.intersection(&heads).cloned().collect()),
                    };
                }
                let domain = self.domain(class);
                let mut one = every.into_iter().flatten().filter(|head| Self::holds(domain.as_ref(), head));
                if let (Some(head), None) = (one.next(), one.next()) {
                    taking.push((class, head));
                }
            }
            if !taking.is_empty() {
                for (class, head) in taking {
                    self.takes(class, head, self.bounds(class));
                    self.took_from_above.insert(class);
                }
                return;
            }

            // Nothing took a head from its upper bounds, so the parts held back
            // for one are one with nothing more for now, and are decided.
            if !self.released && self.fresh.iter().any(|class| self.undecided(*class) && self.is_held_back(*class)) {
                self.released = true;
                continue;
            }

            // O20: where O19 gives no class a head, a class of the domain
            // dimension takes the fallback type of the least row of *Domains*
            // that contains its domain, all at once.
            if falling.is_empty() {
                return;
            }
            for class in falling {
                let fallback = self.domain(class).and_then(|domain| domain.family()).map(|family| family.fallback());
                let head = fallback.map_or(Shape::Never, Shape::Scalar);
                let by = self.members[&class].record.domains.values().flatten().copied().collect();
                self.takes(class, head, by);
            }
        }
    }

    /// What `class` is decided as, with what its head does not hold of. Where
    /// not every member is decided now (`all` is false), a class with no head
    /// is left as it was, and so decided as none.
    fn decision(&self, class: Class, all: bool) -> Option<Decision> {
        let member = self.members[&class];
        if self.holdings.contains(&class) || member.decision.as_ref().is_some_and(|decided| !decided.held.is_empty()) {
            let held = self.tells(class);
            // A class told both owned and borrowed is of two head classes.
            let refused = match held.len() {
                1 => BTreeMap::new(),
                _ => BTreeMap::from([(Cause::Mismatch, held.values().flatten().copied().collect())]),
            };
            return Some(Decision {
                held,
                refused,
                ..Decision::default()
            });
        }
        if self.asked.contains_key(&class) {
            let record = &member.record;
            let projecting = record.projections.values().flatten().copied();
            let at = || {
                let recorded = record.projections.values().chain(record.lends.values()).chain(record.reaches.values());
                recorded.chain(record.uses.values()).chain(record.receives.values()).flatten().copied()
            };
            return match self.answered.get(&class) {
                // O24: a projection records the adjustment it takes.
                Some(Answer::Borrowed(true)) => Some(Decision {
                    adjusted: projecting.map(|at| (at, vec![Adjustment::Deref])).collect(),
                    ..Decision::default()
                }),
                Some(Answer::Borrowed(false) | Answer::Reached(Ok(None))) => Some(Decision::default()),
                // Where the type is the common part's parameter, what the
                // change is, is recorded with the candidate's parameter.
                Some(Answer::Reached(Ok(Some(_)))) if record.reaches.keys().all(|(reached, _)| *reached == Reached::Common) => {
                    Some(Decision::default())
                }
                // O24, O12: the coercions taken and the conversions called
                // where the class reaches the type.
                Some(Answer::Reached(Ok(Some(reach)))) => {
                    let called: Vec<_> = reach.change.converted.iter().map(|index| self.conversions[*index].name.clone()).collect();
                    Some(Decision {
                        coerced: reach.change.coerced.iter().map(|coerced| (*coerced, reach.by.clone())).collect(),
                        called: reach.by.iter().filter(|_| !called.is_empty()).map(|at| (*at, called.clone())).collect(),
                        ..Decision::default()
                    })
                }
                // O24: a receiver records the adjustment it takes.
                Some(Answer::Received(Ok(Some(mutability)))) => Some(Decision {
                    adjusted: at().map(|at| (at, vec![Adjustment::ReceiverAutoref(*mutability)])).collect(),
                    ..Decision::default()
                }),
                Some(Answer::Received(Ok(None))) => Some(Decision::default()),
                Some(Answer::Received(Err(cause))) => Some(Decision {
                    refused: BTreeMap::from([(*cause, self.asked[&class].of_operand.clone())]),
                    ..Decision::default()
                }),
                // O15: a use is decided as one candidate.
                Some(Answer::Chose(Ok(chose))) => Some(Decision {
                    chose: at().map(|at| (at, *chose)).collect(),
                    ..Decision::default()
                }),
                // O22: refused at what gave the class the type, or at the use.
                Some(Answer::Reached(Err(cause)) | Answer::Chose(Err(cause))) => Some(Decision {
                    refused: BTreeMap::from([(*cause, at().collect())]),
                    ..Decision::default()
                }),
                // Whether its operand is borrowed is told when nothing more is,
                // and so is not.
                None if all => Some(Decision {
                    refused: BTreeMap::from([(Cause::UndecidedClass, at().collect())]),
                    ..Decision::default()
                }),
                None => None,
            };
        }
        // What a use not yet decided gives is told by its candidates alone.
        if self.offers.contains(&class) {
            return Some(Decision {
                offers: member.record.offers.clone(),
                ..Decision::default()
            });
        }
        // O21: a class of the common part of a use that was not decided.
        if self.undecided(class) && self.is_unresolved(class) {
            return Some(Decision {
                refused: BTreeMap::from([(Cause::UndecidedClass, member.record.unresolved.clone())]),
                ..Decision::default()
            });
        }
        if !all && self.undecided(class) {
            return None;
        }
        let mut decision = match (&member.decision, self.heads.get(&class), self.mismatched.get(&class)) {
            (Some(decided), _, _) => decided.clone(),
            (None, Some((head, by)), _) => Decision {
                heads: BTreeMap::from([(head.clone(), by.clone())]),
                ..Decision::default()
            },
            (None, None, Some(mismatched)) => mismatched.clone(),
            // O21: a class with no head when nothing more is decided.
            (None, None, None) => Decision {
                refused: BTreeMap::from([(Cause::UndecidedClass, self.bounds(class))]),
                ..Decision::default()
            },
        };
        let Some(head) = decision.head().cloned() else {
            return Some(decision);
        };
        let mut refused: Vec<(Cause, Items)> = Vec::new();
        // O8: the domain holds the head decided.
        if !Self::holds(self.domain(class).as_ref(), &head) {
            refused.push((Cause::EmptyDomain, member.record.domains.values().flatten().copied().collect()));
        }
        // O7: the head decided has every part a structural constraint on the
        // class names. A constraint is on the class its projection is of, and
        // on no class that one enters.
        for (key, by) in &member.record.required {
            if head.part(key).is_none() {
                refused.push((Cause::NotHeld, by.clone()));
            }
        }
        // A lower bound that reaches a class decided before is joined into no
        // head: it enters the head the class has, or is refused (O4, O6). So
        // does a lower bound of a class a signature or a context type writes,
        // whose head is the one written (O13).
        if member.decision.is_some() || !member.record.given.is_empty() {
            for (written, by) in &member.record.written {
                if !written.enters(&head) {
                    refused.push((Cause::Mismatch, by.clone()));
                }
            }
            for (lower, by) in self.lowers(class) {
                if self.head(*lower).is_some_and(|lower| !lower.enters(&head)) {
                    refused.push((Cause::Mismatch, (*by).clone()));
                }
            }
        }
        for (cause, by) in refused {
            decision.refused.entry(cause).or_default().extend(by);
        }
        // O10, O24: a lower bound that is an exclusive reference reaches a
        // shared head by the reborrow, and records it.
        if matches!(head, Shape::Ref(Mutability::Shared, ())) {
            let exclusive = |head: &Head| matches!(head, Shape::Ref(Mutability::Exclusive, ()));
            let written = member.record.written.iter().filter(|(head, _)| exclusive(head)).map(|(_, by)| by);
            let entering = self.lowers(class).iter().filter(|(lower, _)| self.head(*lower).is_some_and(|head| exclusive(&head)));
            let reborrowed: Items = written.chain(entering.map(|(_, by)| *by)).flatten().copied().collect();
            if !reborrowed.is_empty() {
                decision.coerced.entry(Subtyping::Reborrow).or_default().extend(reborrowed);
            }
        }
        Some(decision)
    }
}

/// Decides each member of `taken`.
pub(super) fn decide(taken: &Taken<Record>, conversions: &[Conversion]) -> Decided {
    let mut group = Group::of(taken, conversions);
    group.settle();
    // What has no head is left as it was while something may still come to
    // it, and is decided as that once this is taken a last time (O21).
    let all = taken.is_last();
    let took_from_above = group
        .took_from_above
        .iter()
        .map(|class| {
            let (head, by) = &group.heads[class];
            (*class, head.parts().into_iter().map(|(key, ())| key).collect(), by.clone())
        })
        .collect();
    let (mut projected, mut lent, mut reached, mut chosen) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    // A use that is not decided when solving ends, or whose arguments reach no
    // candidate, leaves the classes of its common part with no head (O21).
    let mut unresolved = Vec::new();
    for (node, asked) in &group.asked {
        let uses = &group.members[node].record.uses;
        let undecided = match group.answered.get(node) {
            Some(Answer::Chose(Err(_))) => true,
            None => all,
            Some(_) => false,
        };
        if undecided && let Some(by) = uses.values().next() {
            unresolved.extend(asked.opens.iter().map(|open| (*open, by.clone())));
        }
    }
    let (mut receiving, mut received) = (Vec::new(), Vec::new());
    for (node, answer) in &group.answered {
        let asked = &group.asked[node];
        // A call on a receiver, as its edges and its record give it.
        let call = || {
            let ((candidates, _), by) = group.members[node].record.receives.iter().next()?;
            Some(Call {
                receiver: (asked.operand.expect("a call is on a receiver"), asked.of_operand.clone()),
                candidates: candidates.clone(),
                arguments: asked.arguments.clone(),
                result: asked.gives.expect("a call gives the class of its result"),
                by: by.clone(),
            })
        };
        let borrowed = match answer {
            Answer::Received(passed_as) => {
                received.extend(passed_as.iter().filter_map(|passed_as| Some((call()?, *passed_as))));
                continue;
            }
            Answer::Borrowed(borrowed) if !group.members[node].record.receives.is_empty() => {
                receiving.extend(call().map(|call| (call, *borrowed)));
                continue;
            }
            Answer::Borrowed(borrowed) => borrowed,
            Answer::Reached(reach) => {
                reached.extend(reach.iter().flatten().cloned());
                continue;
            }
            Answer::Chose(chose) => {
                let Some((candidates, by)) = group.members[node].record.uses.iter().next() else {
                    continue;
                };
                chosen.extend(chose.iter().map(|chose| Chosen {
                    candidate: candidates[*chose].clone(),
                    passes: asked.passes.iter().map(|(place, boundary)| (*place, (*boundary, asked.passed_by[place].clone()))).collect(),
                    commons: asked.commons.clone(),
                    by: by.clone(),
                }));
                continue;
            }
        };
        let operand = asked.operand.expect("a projection or a lend is of an operand");
        let gives = asked.gives.expect("a projection or a lend gives a class");
        let record = &group.members[node].record;
        for (key, by) in &record.projections {
            projected.extend(by.iter().map(|at| Projected {
                operand,
                through: *borrowed,
                key: key.clone(),
                part: gives,
                at: *at,
            }));
        }
        for (mutability, by) in &record.lends {
            lent.extend(by.iter().map(|at| Lent {
                operand,
                borrowed: *borrowed,
                mutability: *mutability,
                reference: gives,
                at: *at,
            }));
        }
    }
    // The class of an `as _` that took a head here has parts of the keys of
    // that head.
    let mut split = Vec::new();
    for (taken, operands) in &group.taken_as {
        let Some((head, _)) = group.heads.get(taken).filter(|_| group.fresh.contains(taken)) else {
            continue;
        };
        let keys: Vec<PartKey> = head.parts().into_iter().map(|(key, ())| key).collect();
        split.extend(operands.iter().map(|(operand, by)| (*taken, *operand, keys.clone(), (*by).clone())));
    }
    Decided {
        decisions: group.members.keys().map(|class| (*class, group.decision(*class, all))).collect(),
        took_from_above,
        projected,
        lent,
        reached,
        split,
        chosen,
        unresolved,
        receiving,
        received,
    }
}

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
//! Several kinds of thing are taken, the kinds of [`Record`]: classes, what
//! tells whether a class is borrowed, projections and lends, types given, uses
//! of several candidates, what such a use gives until it is decided, and calls
//! on a receiver. Each is decided by its own rule, and a member is of its kind
//! by its record, or by what it was decided as before.
//!
//! What cannot be decided yet is left as it was. It is taken again when
//! something comes to it, and a last time when nothing more does: it is then
//! decided as what it is, a class with no head or a use not decided (O21).

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::ItemId;
use crate::primitive::adjustment::{Adjustment, Subtyping};
use crate::primitive::class::{Candidate, Constraints, Decision, Head, Held, Items, Kind, Reached, Record};
use crate::primitive::domain::Domain;
use crate::primitive::refusal::Cause;
use crate::primitive::ty::{Mutability, PartKey, Shape, Ty};
use crate::store::classes::{Edge, Member, Node, Taken};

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
    /// what another node is decided as, each by its kind.
    asked: BTreeMap<Class, Asked>,
    /// Those decided here, each with what it is decided as.
    answered: BTreeMap<Class, Answered>,
    /// The classes that wait on one of those, as the classes do
    /// (`Record::WAITS`): its operand or its receiver; what it gives or passes;
    /// and the class whose parts lie below what it reaches by, with the class
    /// of the type reached.
    of_asked: BTreeSet<Class>,
    from_asked: BTreeSet<Class>,
    below_asked: BTreeSet<Class>,
    /// The members that tell whether a class is borrowed.
    holdings: BTreeSet<Class>,
    /// The types given each class, by their classes.
    givens: BTreeMap<Class, Vec<Class>>,
    /// What each thing that tells whether a class is borrowed is like, where
    /// nothing tells it.
    likes: BTreeMap<Class, Vec<Class>>,
    /// The classes each class of an `as _` is a lower bound of.
    taken_as: BTreeMap<Class, Vec<(Class, &'a Items)>>,
    /// The uses of whose common part each class is a class.
    opened_by: BTreeMap<Class, Vec<Class>>,
    /// What a class nothing is recorded of has.
    nothing: Constraints,
}

/// A projection or a lend, by its edges: its operand, what tells whether the
/// operand is borrowed, the class it gives, and what recorded it.
#[derive(Clone)]
struct Of {
    operand: Class,
    holding: Class,
    gives: Class,
    by: Items,
}

/// A type given, by its record and its edges.
#[derive(Clone)]
struct Given {
    reached: Reached,
    ty: Ty,
    by: Items,
    /// The class it is given, and that class's target, where the class node of
    /// a reference is to reach the type's.
    lower: Class,
    target: Option<Class>,
    /// The class whose parts lie below the class node, and the external class
    /// whose parts they correspond to.
    below: Class,
    to: Class,
}

/// A use of several candidates, by its record and its edges.
#[derive(Clone)]
struct Use {
    candidates: Vec<Candidate>,
    by: Items,
    /// The boundary's class of each argument with what recorded the argument,
    /// and that class's target, by the place of the parameter.
    passes: BTreeMap<usize, (Class, Items)>,
    targets: BTreeMap<usize, Class>,
    /// The class the common part has at each parameter and at the result.
    commons: BTreeMap<PartKey, Class>,
    /// The classes the common part puts where the candidates differ.
    opens: Vec<Class>,
    /// The classes that stand where the candidates differ, by the place of the
    /// difference.
    fills: BTreeMap<usize, Vec<Class>>,
}

/// What a call that takes its adjustment takes it by: whether its receiver is
/// borrowed, the receiver and its target where it is, and the class whose parts
/// lie below the receiver's class node.
#[derive(Clone)]
struct Taking {
    borrowed: bool,
    receiver: Class,
    target: Option<Class>,
    below: Class,
}

/// A member not decided before that is no class and is decided by what another
/// node is decided as, by its kind.
enum Asked {
    Projection(Of, PartKey),
    Lend(Of, Mutability),
    Given(Given),
    Use(Use),
    /// A call on a receiver, with what tells whether its receiver is borrowed.
    Call(Call, Class),
    Taking(Call, Taking),
}

impl Asked {
    /// What recorded it.
    fn by(&self) -> &Items {
        match self {
            Asked::Projection(of, _) | Asked::Lend(of, _) => &of.by,
            Asked::Given(given) => &given.by,
            Asked::Use(using) => &using.by,
            Asked::Call(call, _) | Asked::Taking(call, _) => &call.by,
        }
    }

    /// What one of its kind is decided as where nothing more is told of it.
    fn untold(&self) -> Kind {
        match self {
            Asked::Projection(..) => Kind::Projection { adjusted: BTreeMap::new() },
            Asked::Lend(..) => Kind::Lend,
            Asked::Given(_) => Kind::Given {
                coerced: BTreeMap::new(),
                called: BTreeMap::new(),
            },
            Asked::Use(_) => Kind::Use { chose: BTreeMap::new() },
            Asked::Call(..) => Kind::Call,
            Asked::Taking(..) => Kind::Taking { adjusted: BTreeMap::new() },
        }
    }
}

/// One of those, decided here: what it is, with what it is decided as.
enum Answered {
    /// Whether the projection is of its operand's target: its operand is
    /// borrowed.
    Projection(Of, PartKey, bool),
    /// Whether the lend's operand is borrowed.
    Lend(Of, Mutability, bool),
    /// How the class reaches the type, where it does and has a head, or what
    /// refuses it where the class does not.
    Given(Given, Result<Option<Reach>, Cause>),
    /// The candidate the use is decided as, by its place, or what refuses it
    /// where its arguments reach none.
    Use(Use, Result<usize, Cause>),
    /// Whether the call's receiver is borrowed.
    Call(Call, bool),
    /// The lend the receiver is passed as, or none where it is passed as
    /// written, or what refuses the call where the receiver reaches no
    /// candidate either way.
    Taking(Call, Result<Option<Mutability>, Cause>),
}

/// The edges that leave one member: those a node of its kind is made with.
struct Leaving<'e>(&'e [&'e Edge<Record>]);

impl<'e> Leaving<'e> {
    fn all(&self, relation: Relation) -> impl Iterator<Item = &'e Edge<Record>> + '_ {
        self.0.iter().copied().filter(move |edge| edge.relation == relation)
    }

    /// The end of the edge of `relation` whose key is `key`, where one leaves.
    fn find(&self, relation: Relation, key: Option<PartKey>) -> Option<Class> {
        self.all(relation).find(|edge| edge.key == key).map(|edge| edge.target)
    }

    /// The edge of `relation` and of no key, which the node is made with.
    fn one(&self, relation: Relation) -> &'e Edge<Record> {
        let found = self.all(relation).find(|edge| edge.key.is_none());
        found.unwrap_or_else(|| panic!("the node is made with an edge of {relation:?}"))
    }

    /// The place an edge of a use or of a call is of.
    fn place(edge: &Edge<Record>) -> usize {
        match &edge.key {
            Some(PartKey::Param(place) | PartKey::Arg(place)) => *place,
            key => panic!("an edge of {:?} is of a place, and not of {key:?}", edge.relation),
        }
    }

    /// A projection or a lend, which is of an operand.
    fn of_operand(&self, by: &Items) -> Of {
        Of {
            operand: self.one(Relation::Of).target,
            holding: self.one(Relation::Reads).target,
            gives: self.one(Relation::Gives).target,
            by: by.clone(),
        }
    }

    fn given(&self, reached: Reached, ty: &Ty, by: &Items) -> Given {
        Given {
            reached,
            ty: ty.clone(),
            by: by.clone(),
            lower: self.one(Relation::Reads).target,
            target: self.find(Relation::Reads, Some(PartKey::Target)),
            below: self.one(Relation::Changes).target,
            to: self.one(Relation::To).target,
        }
    }

    fn using(&self, candidates: &[Candidate], by: &Items) -> Use {
        let mut fills: BTreeMap<usize, Vec<Class>> = BTreeMap::new();
        for edge in self.all(Relation::Fills) {
            fills.entry(Self::place(edge)).or_default().push(edge.target);
        }
        let common = |edge: &Edge<Record>| edge.key.clone().expect("a class of the common part is at a parameter or at the result");
        Use {
            candidates: candidates.to_vec(),
            by: by.clone(),
            passes: self.all(Relation::Passes).map(|edge| (Self::place(edge), (edge.target, edge.label.clone()))).collect(),
            targets: self.all(Relation::PassesTarget).map(|edge| (Self::place(edge), edge.target)).collect(),
            commons: self.all(Relation::Common).map(|edge| (common(edge), edge.target)).collect(),
            opens: self.all(Relation::Open).map(|edge| edge.target).collect(),
            fills,
        }
    }

    /// A call on a receiver, which the edge of `receiver` leads to: `Of` until
    /// the call is told whether the receiver is borrowed, and `Receiver` once
    /// it is.
    fn call(&self, candidates: &[Candidate], receiver: Relation, by: &Items) -> Call {
        let receiver = self.one(receiver);
        Call {
            receiver: (receiver.target, receiver.label.clone()),
            candidates: candidates.to_vec(),
            arguments: self.all(Relation::Argument).map(|edge| (Self::place(edge), (edge.target, edge.label.clone()))).collect(),
            result: self.one(Relation::Gives).target,
            by: by.clone(),
        }
    }

    fn taking(&self, borrowed: bool) -> Taking {
        Taking {
            borrowed,
            receiver: self.one(Relation::Reads).target,
            target: self.find(Relation::Reads, Some(PartKey::Target)),
            below: self.one(Relation::Changes).target,
        }
    }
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
        let mut leaving: BTreeMap<Class, Vec<&Edge<Record>>> = BTreeMap::new();
        for edge in taken.edges() {
            leaving.entry(edge.source).or_default().push(edge);
        }
        let (mut fresh, mut holdings, mut asked) = (BTreeSet::new(), BTreeSet::new(), BTreeMap::new());
        for (node, member) in &members {
            let leaving = Leaving(leaving.get(node).map_or(&[], Vec::as_slice));
            let ask = match (&member.decision, &member.record) {
                // What tells whether a class is borrowed tells it again with
                // what has come to it since. Anything else decided before is
                // decided as nothing more, but a class, which holds what has
                // come to it against its head.
                (Some(decided), _) => {
                    if decided.held().is_some() {
                        holdings.insert(*node);
                    }
                    continue;
                }
                (None, Record::Nothing) => panic!("{node:?} is of no kind: a node is of one from where it is made"),
                (None, Record::Class(_)) => {
                    fresh.insert(*node);
                    continue;
                }
                (None, Record::Holding(_)) => {
                    holdings.insert(*node);
                    continue;
                }
                // What a use not yet decided gives is told by its candidates
                // alone: it is decided as what is recorded of it.
                (None, Record::Offer(_)) => continue,
                (None, Record::Projection { key, by }) => Asked::Projection(leaving.of_operand(by), key.clone()),
                (None, Record::Lend { mutability, by }) => Asked::Lend(leaving.of_operand(by), *mutability),
                (None, Record::Given { reached, ty, by }) => Asked::Given(leaving.given(*reached, ty, by)),
                (None, Record::Use { candidates, by }) => Asked::Use(leaving.using(candidates, by)),
                (None, Record::Call { candidates, by }) => {
                    Asked::Call(leaving.call(candidates, Relation::Of, by), leaving.one(Relation::Reads).target)
                }
                (None, Record::Taking { candidates, borrowed, by }) => {
                    Asked::Taking(leaving.call(candidates, Relation::Receiver, by), leaving.taking(*borrowed))
                }
            };
            asked.insert(*node, ask);
        }
        let heads = members
            .iter()
            .filter_map(|(class, member)| {
                let decision = member.decision.as_ref()?;
                let head = decision.head()?;
                Some((*class, (head.clone(), decision.heads()?[head].clone())))
            })
            .collect();
        // What waits on each of those in the classes waits on it here: each
        // path of `Record::WAITS` that leads to one of a kind is one line of
        // that kind below, and is read by `Group::awaits_asked`.
        let (mut of_asked, mut from_asked, mut below_asked) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        for ask in asked.values() {
            match ask {
                // `Of`, from the operand, from a part of it and from a part of
                // that; `Gives`.
                Asked::Projection(of, _) | Asked::Lend(of, _) => {
                    of_asked.insert(of.operand);
                    from_asked.insert(of.gives);
                }
                // `Changes` and `To`, each from a part.
                Asked::Given(given) => below_asked.extend([given.below, given.to]),
                // A use is watched, and nothing waits on it.
                Asked::Use(_) => {}
                // `Of`, as of a projection; `Gives`; `Argument`.
                Asked::Call(call, _) => {
                    of_asked.insert(call.receiver.0);
                    from_asked.insert(call.result);
                    from_asked.extend(call.arguments.values().map(|(argument, _)| *argument));
                }
                // `Changes`, from a part; `Gives`; `Argument`.
                Asked::Taking(call, taking) => {
                    below_asked.insert(taking.below);
                    from_asked.insert(call.result);
                    from_asked.extend(call.arguments.values().map(|(argument, _)| *argument));
                }
            }
        }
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
            of_asked,
            from_asked,
            below_asked,
            holdings,
            givens: BTreeMap::new(),
            likes: BTreeMap::new(),
            taken_as: BTreeMap::new(),
            opened_by: BTreeMap::new(),
            nothing: Constraints::default(),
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
                // A class is of the common part of a use whether that use is of
                // this group or not.
                Relation::Open => group.opened_by.entry(edge.target).or_default().push(edge.source),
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
                // What tells whether a class is borrowed is a member by its
                // kind, and the rest are the edges a member that is no class is
                // made with, read where it is asked.
                Relation::Holding
                | Relation::Of
                | Relation::Reads
                | Relation::Gives
                | Relation::Changes
                | Relation::To
                | Relation::Passes
                | Relation::PassesTarget
                | Relation::Common
                | Relation::Fills
                | Relation::Argument
                | Relation::Receiver => {}
            }
        }
        group
    }

    /// What is recorded of `class`: nothing of one that is no member, or that
    /// was decided before and has had nothing come to it since.
    fn constraints(&self, class: Class) -> &Constraints {
        match self.members.get(&class).map(|member| &member.record) {
            None | Some(Record::Nothing) => &self.nothing,
            Some(Record::Class(constraints)) => constraints,
            Some(other) => panic!("{class:?} is no class: {other:?}"),
        }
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
        let constraints = self.constraints(class);
        constraints.written.iter().chain(&constraints.given).map(|(head, items)| (head.clone(), items.clone()))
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
            match self.taken.waited(*ty).and_then(Decision::offered) {
                Some(offered) if offered.contains_key(&None) => Some(Gift::Every),
                Some(offered) => Some(Gift::Of(offered.keys().flatten().cloned().collect())),
                None => self.head(*ty).map(|head| Gift::Of(BTreeSet::from([head]))),
            }
        });
        let of_classes = reached.iter().filter_map(|upper| self.gives(*upper)).map(|head| Gift::Of(BTreeSet::from([head])));
        of_classes.chain(of_types).collect()
    }

    /// The lend the receiver of `call` is passed as, or none where it is passed
    /// as written; or none at all where the receiver's class node is not
    /// decided yet (O18).
    ///
    /// It is the first of the receiver as written, its `&mut` and its `&` that
    /// reaches a candidate's first parameter by a change (*Adjustments*;
    /// `ANSWERS.md`: owned, mut, ref). It is taken by the receiver alone, and
    /// before how a candidate is reached is looked at: which candidate the call
    /// is, is decided after it, as of the call written out.
    fn receives(&self, call: &Call, taking: &Taking) -> Option<Result<Option<Mutability>, Cause>> {
        let candidates = &call.candidates;
        if !self.is_decided(taking.receiver) {
            return None;
        }
        // A receiver with no head is refused as that, and is passed as written.
        let Some(head) = self.head(taking.receiver) else {
            return Some(Ok(None));
        };
        // The receiver's place, with the mutability of the reference above it:
        // a lend takes that reference off (O23).
        let (above, place) = match (taking.borrowed, &head, taking.target) {
            (true, Shape::Ref(mutability, ()), Some(target)) => {
                if !self.is_decided(target) {
                    return None;
                }
                match self.head(target) {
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
            Some(member) => member.decision.is_some() || matches!(self.answered.get(using), Some(Answered::Use(..))),
            None => self.taken.waited(*using).is_some(),
        };
        self.opened_by.get(&class).into_iter().flatten().any(|using| !decided(using))
    }

    /// Whether `class` is of the common part of a use that was not decided.
    fn is_unresolved(&self, class: Class) -> bool {
        !self.constraints(class).unresolved.is_empty()
    }

    /// The candidate the use `using` is decided as, or what refuses it, or none
    /// where what is decided of its arguments does not tell yet (O15).
    ///
    /// A candidate is reached where each argument that has a head goes to its
    /// parameter by a change. The use is the one candidate reached. Where
    /// several are and every argument has a head, it is the one each argument
    /// reaches no later than it reaches any other, in the order exact,
    /// coercion, casting (`ANSWERS.md`, 후보에 닿는 순서).
    fn chooses(&self, using: &Use) -> Option<Result<usize, Cause>> {
        let candidates = &using.candidates;
        let mut known: BTreeMap<usize, ClassNode> = BTreeMap::new();
        let mut pending = false;
        for (place, (boundary, _)) in &using.passes {
            if !self.is_decided(*boundary) {
                pending = true;
                continue;
            }
            // An argument decided with no head tells nothing of the use, as one
            // not decided yet tells nothing: it is decided so when nothing more
            // comes to it, and that it was found so before the use was tells
            // the use nothing either.
            let Some(head) = self.head(*boundary) else {
                pending = true;
                continue;
            };
            let class_node = match (&head, using.targets.get(place)) {
                (Shape::Ref(mutability, ()), Some(target)) => {
                    if !self.is_decided(*target) {
                        pending = true;
                        continue;
                    }
                    match self.head(*target) {
                        Some(of_target) => ClassNode::Reference(*mutability, of_target),
                        None => {
                            pending = true;
                            continue;
                        }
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
        let filled: Vec<(usize, Head)> = using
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
        Domain::intersection(self.constraints(class).domains.keys())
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

    /// Whether `class` waits on a member of this group that is no class and is
    /// not decided: one that is of it, of a class it is a part of, or of a
    /// class it is a part of a part of; one that gives or passes it; or one
    /// that reaches by a class it is a part of. What the class is one with is
    /// told only once that member is decided and put back.
    fn awaits_asked(&self, class: Class) -> bool {
        let of = |class: &Class| self.of_asked.contains(class);
        let owners = |class: &Class| self.owners.get(class).into_iter().flatten();
        let below = owners(&class).any(|owner| self.below_asked.contains(owner));
        self.from_asked.contains(&class) || of(&class) || below || owners(&class).any(|owner| of(owner) || owners(owner).any(of))
    }

    /// What `holding` tells: whether the values of its class are owned or
    /// borrowed, each with what tells it. Where nothing tells either, they are
    /// owned: a class is of references only where a lend, a Deref or a type
    /// written says so.
    fn tells(&self, holding: Class) -> BTreeMap<Held, Items> {
        let member = self.members.get(&holding);
        let before = member.and_then(|member| member.decision.as_ref()).and_then(Decision::held);
        let mut held = before.cloned().unwrap_or_default();
        let told = member.and_then(|member| match &member.record {
            Record::Holding(told) => Some(told),
            _ => None,
        });
        for (told, by) in told.into_iter().flatten() {
            held.entry(*told).or_default().extend(by.iter().copied());
        }
        // Where nothing tells it of the class, the class is held as the types
        // given it are: it takes one of them as it is given, or none.
        if held.is_empty() {
            let like = self.likes.get(&holding).into_iter().flatten().filter_map(|like| self.taken.waited(*like));
            for (told, by) in like.filter_map(Decision::held).flatten() {
                held.entry(*told).or_default().extend(by.iter().copied());
            }
        }
        if held.is_empty() {
            held.insert(Held::Owned, Items::new());
        }
        held
    }

    /// What the type given is decided as, or none where what it reads is not
    /// decided yet: how the class it is given reaches it, or what refuses it.
    ///
    /// At a boundary the class goes to the type by exactly one change, from its
    /// class node to the type's (O11). At a part the two heads are equal, as no
    /// change is made at a part (O9).
    fn reached(&self, given: &Given) -> Option<Result<Option<Reach>, Cause>> {
        let Given { reached, ty, by, lower, target, to, .. } = given;
        let (lower, given) = (*lower, *to);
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
        let (from, lower) = match (&head, target) {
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
            false => self.taken.waited(holding)?.held().expect("what tells whether a class is borrowed is decided as that").clone(),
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
                let external: Vec<(Head, Items)> = self.constraints(class).given.clone().into_iter().collect();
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
                        let heads = given.into_iter().fold(BTreeMap::new(), |mut heads: BTreeMap<Head, Items>, (head, items)| {
                            heads.entry(head).or_default().extend(items);
                            heads
                        });
                        let kind = Kind::Class {
                            heads,
                            coerced: BTreeMap::new(),
                        };
                        self.mismatched.insert(class, Decision::refused_by(kind, Cause::Mismatch, by));
                    }
                }
                settled = true;
            }
            if settled {
                continue;
            }

            // A projection or a lend is decided once whether its operand is
            // borrowed is (*Adjustments*, O23), and so is a call on a receiver,
            // which takes its adjustment once it is told that. A type given is
            // decided once the class it is given is: the class reaches it or is
            // refused (O9, O11). A use is decided once its arguments tell which
            // candidate it is (O15). What each is then is given the classes
            // once this is put back, so nothing more is decided here.
            let answered: Vec<(Class, Answered)> = self
                .asked
                .iter()
                .filter_map(|(node, asked)| {
                    let answered = match asked {
                        Asked::Projection(of, key) => Answered::Projection(of.clone(), key.clone(), self.borrowed(of.holding)?),
                        Asked::Lend(of, mutability) => Answered::Lend(of.clone(), *mutability, self.borrowed(of.holding)?),
                        Asked::Given(given) => Answered::Given(given.clone(), self.reached(given)?),
                        Asked::Use(using) => Answered::Use(using.clone(), self.chooses(using)?),
                        Asked::Call(call, holding) => Answered::Call(call.clone(), self.borrowed(*holding)?),
                        Asked::Taking(call, taking) => Answered::Taking(call.clone(), self.receives(call, taking)?),
                    };
                    Some((*node, answered))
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
                let by = self.constraints(class).domains.values().flatten().copied().collect();
                self.takes(class, head, by);
            }
        }
    }

    /// What the member `node` is decided as, by its kind; of a class, with what
    /// its head does not hold of. Where not every member is decided now (`all`
    /// is false), a class with no head, and a member not told what decides it,
    /// is left as it was, and so decided as none.
    fn decision(&self, node: Class, all: bool) -> Option<Decision> {
        let member = self.members[&node];
        if self.holdings.contains(&node) {
            let held = self.tells(node);
            // A class told both owned and borrowed is of two head classes.
            let refused = match held.len() {
                1 => BTreeMap::new(),
                _ => BTreeMap::from([(Cause::Mismatch, held.values().flatten().copied().collect())]),
            };
            return Some(Decision {
                refused,
                kind: Kind::Holding { held },
            });
        }
        if let Some(answered) = self.answered.get(&node) {
            let at = |by: &Items, adjustment: Adjustment| by.iter().map(|at| (*at, vec![adjustment.clone()])).collect();
            let none_given = || Kind::Given {
                coerced: BTreeMap::new(),
                called: BTreeMap::new(),
            };
            return Some(match answered {
                // O24: a projection records the adjustment it takes.
                Answered::Projection(of, _, true) => Decision::of(Kind::Projection {
                    adjusted: at(&of.by, Adjustment::Deref),
                }),
                Answered::Projection(_, _, false) => Decision::of(Kind::Projection { adjusted: BTreeMap::new() }),
                Answered::Lend(..) => Decision::of(Kind::Lend),
                Answered::Call(..) => Decision::of(Kind::Call),
                // O24, O12: the coercions taken and the conversions called
                // where the class reaches the type. Where the type is the
                // common part's parameter, what the change is, is recorded with
                // the candidate's parameter.
                Answered::Given(given, Ok(Some(reach))) if given.reached != Reached::Common => {
                    let called: Vec<_> = reach.change.converted.iter().map(|index| self.conversions[*index].name.clone()).collect();
                    Decision::of(Kind::Given {
                        coerced: reach.change.coerced.iter().map(|coerced| (*coerced, reach.by.clone())).collect(),
                        called: reach.by.iter().filter(|_| !called.is_empty()).map(|at| (*at, called.clone())).collect(),
                    })
                }
                Answered::Given(_, Ok(_)) => Decision::of(none_given()),
                // O22: refused at what gave the class the type.
                Answered::Given(given, Err(cause)) => Decision::refused_by(none_given(), *cause, given.by.clone()),
                // O15: a use is decided as one candidate, or refused at the use.
                Answered::Use(using, Ok(chose)) => Decision::of(Kind::Use {
                    chose: using.by.iter().map(|at| (*at, *chose)).collect(),
                }),
                Answered::Use(using, Err(cause)) => Decision::refused_by(Kind::Use { chose: BTreeMap::new() }, *cause, using.by.clone()),
                // O24: a receiver records the adjustment it takes.
                Answered::Taking(call, Ok(Some(mutability))) => Decision::of(Kind::Taking {
                    adjusted: at(&call.by, Adjustment::ReceiverAutoref(*mutability)),
                }),
                Answered::Taking(_, Ok(None)) => Decision::of(Kind::Taking { adjusted: BTreeMap::new() }),
                Answered::Taking(call, Err(cause)) => Decision::refused_by(Kind::Taking { adjusted: BTreeMap::new() }, *cause, call.receiver.1.clone()),
            });
        }
        // What decides it is told when nothing more is, and so is not.
        if let Some(asked) = self.asked.get(&node) {
            return all.then(|| Decision::refused_by(asked.untold(), Cause::UndecidedClass, asked.by().clone()));
        }
        // What a use not yet decided gives is told by its candidates alone.
        if let (None, Record::Offer(heads)) = (&member.decision, &member.record) {
            return Some(Decision::of(Kind::Offer { heads: heads.clone() }));
        }
        let none = || Kind::Class {
            heads: BTreeMap::new(),
            coerced: BTreeMap::new(),
        };
        // O21: a class of the common part of a use that was not decided has no
        // head, by that use and by what bounds it. It is refused by the same
        // where it was decided as having none before the use was.
        let unresolved = &self.constraints(node).unresolved;
        if self.undecided(node) && self.is_unresolved(node) {
            let by = unresolved.iter().copied().chain(self.bounds(node)).collect();
            return Some(Decision::refused_by(none(), Cause::UndecidedClass, by));
        }
        if !all && self.undecided(node) {
            return None;
        }
        let mut decision = match (&member.decision, self.heads.get(&node), self.mismatched.get(&node)) {
            (Some(decided), _, _) => decided.clone(),
            (None, Some((head, by)), _) => Decision::of(Kind::Class {
                heads: BTreeMap::from([(head.clone(), by.clone())]),
                coerced: BTreeMap::new(),
            }),
            (None, None, Some(mismatched)) => mismatched.clone(),
            // O21: a class with no head when nothing more is decided.
            (None, None, None) => Decision::refused_by(none(), Cause::UndecidedClass, self.bounds(node)),
        };
        let Some(head) = decision.head().cloned() else {
            // A class with no one head is held to nothing. So is what is no
            // class and was decided before: it stays as it was decided.
            if decision.heads().is_some_and(BTreeMap::is_empty) && !unresolved.is_empty() {
                decision.refused.entry(Cause::UndecidedClass).or_default().extend(unresolved.iter().copied());
            }
            return Some(decision);
        };
        let (class, constraints) = (node, self.constraints(node));
        let (heads, mut coerced) = match decision.kind {
            Kind::Class { heads, coerced } => (heads, coerced),
            other => unreachable!("what has a head is a class, and no {other:?}"),
        };
        let mut refused = decision.refused;
        let mut refuse = |cause: Cause, by: Items| refused.entry(cause).or_default().extend(by);
        // O8: the domain holds the head decided.
        if !Self::holds(self.domain(class).as_ref(), &head) {
            refuse(Cause::EmptyDomain, constraints.domains.values().flatten().copied().collect());
        }
        // O7: the head decided has every part a structural constraint on the
        // class names. A constraint is on the class its projection is of, and
        // on no class that one enters.
        for (key, by) in &constraints.required {
            if head.part(key).is_none() {
                refuse(Cause::NotHeld, by.clone());
            }
        }
        // A lower bound that reaches a class decided before is joined into no
        // head: it enters the head the class has, or is refused (O4, O6). So
        // does a lower bound of a class a signature or a context type writes,
        // whose head is the one written (O13).
        if member.decision.is_some() || !constraints.given.is_empty() {
            for (written, by) in &constraints.written {
                if !written.enters(&head) {
                    refuse(Cause::Mismatch, by.clone());
                }
            }
            for (lower, by) in self.lowers(class) {
                if self.head(*lower).is_some_and(|lower| !lower.enters(&head)) {
                    refuse(Cause::Mismatch, (*by).clone());
                }
            }
        }
        // O10, O24: a lower bound that is an exclusive reference reaches a
        // shared head by the reborrow, and records it.
        if matches!(head, Shape::Ref(Mutability::Shared, ())) {
            let exclusive = |head: &Head| matches!(head, Shape::Ref(Mutability::Exclusive, ()));
            let written = constraints.written.iter().filter(|(head, _)| exclusive(head)).map(|(_, by)| by);
            let entering = self.lowers(class).iter().filter(|(lower, _)| self.head(*lower).is_some_and(|head| exclusive(&head)));
            let reborrowed: Items = written.chain(entering.map(|(_, by)| *by)).flatten().copied().collect();
            if !reborrowed.is_empty() {
                coerced.entry(Subtyping::Reborrow).or_default().extend(reborrowed);
            }
        }
        Some(Decision {
            refused,
            kind: Kind::Class { heads, coerced },
        })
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
        let Asked::Use(using) = asked else {
            continue;
        };
        let undecided = match group.answered.get(node) {
            Some(Answered::Use(_, Err(_))) => true,
            None => all,
            Some(_) => false,
        };
        if undecided {
            unresolved.extend(using.opens.iter().map(|open| (*open, using.by.clone())));
        }
    }
    let (mut receiving, mut received) = (Vec::new(), Vec::new());
    for answered in group.answered.values() {
        match answered {
            Answered::Projection(of, key, through) => projected.extend(of.by.iter().map(|at| Projected {
                operand: of.operand,
                through: *through,
                key: key.clone(),
                part: of.gives,
                at: *at,
            })),
            Answered::Lend(of, mutability, borrowed) => lent.extend(of.by.iter().map(|at| Lent {
                operand: of.operand,
                borrowed: *borrowed,
                mutability: *mutability,
                reference: of.gives,
                at: *at,
            })),
            Answered::Given(_, reach) => reached.extend(reach.iter().flatten().cloned()),
            Answered::Use(using, chose) => chosen.extend(chose.iter().map(|chose| Chosen {
                candidate: using.candidates[*chose].clone(),
                passes: using.passes.clone(),
                commons: using.commons.clone(),
                by: using.by.clone(),
            })),
            Answered::Call(call, borrowed) => receiving.push((call.clone(), *borrowed)),
            Answered::Taking(call, passed_as) => received.extend(passed_as.iter().map(|passed_as| (call.clone(), *passed_as))),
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

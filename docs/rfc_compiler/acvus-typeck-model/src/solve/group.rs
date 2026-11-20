//! Deciding what was taken: the classes that wait on one another, by what was
//! recorded of them and what they waited on, and nothing else.

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::class::{Decision, Head, Items, Record};
use crate::primitive::domain::Domain;
use crate::primitive::refusal::Cause;
use crate::primitive::ty::{PartKey, Shape};
use crate::store::classes::{Member, Node, Taken};

use super::graph::Relation;

type Class = Node<Record>;

/// What deciding gives: the decision of each member, and the parts the
/// decisions make one.
pub(super) struct Decided {
    pub decisions: BTreeMap<Class, Decision>,
    pub shared: Vec<Shared>,
}

/// One part that each class of `of` has at `key`.
pub(super) struct Shared {
    pub of: Vec<Class>,
    pub key: PartKey,
    pub by: Items,
}

struct Group<'a> {
    taken: &'a Taken<Record>,
    members: BTreeMap<Class, &'a Member<Record>>,
    /// The members not decided before: those to decide.
    fresh: BTreeSet<Class>,
    /// The classes that enter each class, each with what recorded it.
    lowers: BTreeMap<Class, Vec<(Class, &'a Items)>>,
    /// The classes each class enters.
    uppers: BTreeMap<Class, Vec<(Class, &'a Items)>>,
    /// The parts named on each member.
    named: BTreeMap<Class, Vec<(&'a PartKey, &'a Items)>>,
    /// The head of each member that has one, with what decided it.
    heads: BTreeMap<Class, (Head, Items)>,
    /// The members whose lower bounds do not join, as what they are decided as.
    mismatched: BTreeMap<Class, Decision>,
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
    fn of(taken: &'a Taken<Record>) -> Self {
        let members: BTreeMap<Class, &Member<Record>> = taken.members().iter().map(|member| (member.node, member)).collect();
        let fresh: BTreeSet<Class> =
            members.iter().filter(|(_, member)| member.decision.is_none()).map(|(class, _)| *class).collect();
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
            members,
            fresh,
            lowers: BTreeMap::new(),
            uppers: BTreeMap::new(),
            named: BTreeMap::new(),
            heads,
            mismatched: BTreeMap::new(),
        };
        for edge in taken.edges() {
            match edge.relation {
                // A class that enters itself is one class already (O6).
                Relation::Enter if edge.source == edge.target => {}
                Relation::Enter => {
                    group.lowers.entry(edge.target).or_default().push((edge.source, &edge.label));
                    group.uppers.entry(edge.source).or_default().push((edge.target, &edge.label));
                }
                Relation::Part => {
                    assert!(
                        !(group.fresh.contains(&edge.source) && group.fresh.contains(&edge.target)),
                        "a class is decided together with a class it is a part of: how the two are decided is not written yet",
                    );
                    let key = edge.key.as_ref().expect("a part is of a key");
                    group.named.entry(edge.source).or_default().push((key, &edge.label));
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

    fn written(&self, class: Class) -> impl Iterator<Item = (Head, Items)> + '_ {
        let written = self.members.get(&class).map(|member| &member.record.written);
        written.into_iter().flatten().map(|(head, items)| (head.clone(), items.clone()))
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

    /// The heads the upper bounds of `class` give it: those of the classes it is
    /// a lower bound of, and of the classes those are lower bounds of in turn,
    /// as its head is in the class node of each (*Upper bounds*).
    fn given(&self, class: Class) -> Vec<Head> {
        let mut reached = BTreeSet::new();
        let mut stack: Vec<Class> = self.uppers(class).iter().map(|(upper, _)| *upper).collect();
        while let Some(upper) = stack.pop() {
            if reached.insert(upper) {
                stack.extend(self.uppers(upper).iter().map(|(upper, _)| *upper));
            }
        }
        reached.into_iter().filter_map(|upper| self.gives(upper)).collect()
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

    /// Gives `class` its head. A head is taken once and never taken back (O4):
    /// each step of [`Group::settle`] decides only a class with no head, by the
    /// heads decided before it.
    fn takes(&mut self, class: Class, head: Head, by: Items) {
        assert!(self.undecided(class), "{class:?} is given a head a second time");
        self.heads.insert(class, (head, by));
    }

    /// Decides every head that can be decided, as O18 to O20 state it. The
    /// steps are in the order of the dimensions (O17), and what they decide
    /// leaves here as one decision of each member.
    fn settle(&mut self) {
        loop {
            // O18: a class a lower bound enters takes the join of the heads its
            // lower bounds give, once each has given its head.
            let mut settled = false;
            for class in self.fresh.clone() {
                if !self.undecided(class) || !self.is_entered(class) {
                    continue;
                }
                let Some(given) = self.entered(class) else {
                    continue;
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
                        };
                        self.mismatched.insert(class, decision);
                    }
                }
                settled = true;
            }
            if settled {
                continue;
            }

            // O19: at the fixpoint, a class nothing enters takes the one head,
            // of those its upper bounds give it and in its domain, that goes to
            // every one of them, all at once. A class they give no head is of
            // the domain dimension (O17).
            let mut taking = Vec::new();
            let mut falling = Vec::new();
            for class in self.fresh.iter().copied().filter(|class| self.undecided(*class) && !self.is_entered(*class)) {
                let given = self.given(class);
                if given.is_empty() {
                    falling.push(class);
                    continue;
                }
                let domain = self.domain(class);
                let going: BTreeSet<&Head> = given
                    .iter()
                    .filter(|head| Self::holds(domain.as_ref(), head) && given.iter().all(|upper| head.enters(upper)))
                    .collect();
                if let Some(head) = going.first()
                    && going.len() == 1
                {
                    taking.push((class, (*head).clone()));
                }
            }
            if !taking.is_empty() {
                for (class, head) in taking {
                    self.takes(class, head, self.bounds(class));
                }
                continue;
            }

            // O20: where O19 gives no class a head, a class of the domain
            // dimension takes the fallback type of the least row of *Domains*
            // that contains its domain, all at once.
            if falling.is_empty() {
                break;
            }
            for class in falling {
                let fallback = self.domain(class).and_then(|domain| domain.family()).map(|family| family.fallback());
                let head = fallback.map_or(Shape::Never, Shape::Scalar);
                let by = self.members[&class].record.domains.values().flatten().copied().collect();
                self.takes(class, head, by);
            }
        }
    }

    /// What `class` is decided as, with what its head does not hold of.
    fn decision(&self, class: Class) -> Decision {
        let member = self.members[&class];
        let mut decision = match (&member.decision, self.heads.get(&class), self.mismatched.get(&class)) {
            (Some(decided), _, _) => decided.clone(),
            (None, Some((head, by)), _) => Decision {
                heads: BTreeMap::from([(head.clone(), by.clone())]),
                refused: BTreeMap::new(),
            },
            (None, None, Some(mismatched)) => mismatched.clone(),
            // O21: a class with no head when nothing more is decided.
            (None, None, None) => Decision {
                heads: BTreeMap::new(),
                refused: BTreeMap::from([(Cause::UndecidedClass, self.bounds(class))]),
            },
        };
        let Some(head) = decision.head().cloned() else {
            return decision;
        };
        let mut refused: Vec<(Cause, Items)> = Vec::new();
        // O8: the domain holds the head decided.
        if !Self::holds(self.domain(class).as_ref(), &head) {
            refused.push((Cause::EmptyDomain, member.record.domains.values().flatten().copied().collect()));
        }
        // O7: the head decided has every part a structural constraint names.
        for (key, by) in self.named.get(&class).into_iter().flatten() {
            if head.part(key).is_none() {
                refused.push((Cause::NotHeld, (*by).clone()));
            }
        }
        // A lower bound that reaches a class decided before is joined into no
        // head: it enters the head the class has, or is refused (O4, O6).
        if member.decision.is_some() {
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
        decision
    }

    /// The parts the heads decided here make one: each part a head has, and,
    /// between a class and each of its lower bounds, the part of each key both
    /// heads have (*Lower bounds*: each part is one type with the corresponding
    /// part of the class).
    fn shared(&self) -> Vec<Shared> {
        let keys = |head: &Head| -> Vec<PartKey> { head.parts().into_iter().map(|(key, _)| key).collect() };
        let mut shared = Vec::new();
        for class in &self.fresh {
            let Some((head, by)) = self.heads.get(class) else {
                continue;
            };
            shared.extend(keys(head).into_iter().map(|key| Shared {
                of: vec![*class],
                key,
                by: by.clone(),
            }));
        }
        for (upper, lowers) in &self.lowers {
            for (lower, by) in lowers {
                if !self.fresh.contains(upper) && !self.fresh.contains(lower) {
                    continue;
                }
                let (Some(of_upper), Some(of_lower)) = (self.head(*upper), self.head(*lower)) else {
                    continue;
                };
                let both = keys(&of_lower).into_iter().filter(|key| of_upper.part(key).is_some());
                shared.extend(both.map(|key| Shared {
                    of: vec![*lower, *upper],
                    key,
                    by: (*by).clone(),
                }));
            }
        }
        shared
    }
}

/// Decides each member of `taken`.
pub(super) fn decide(taken: &Taken<Record>) -> Decided {
    let mut group = Group::of(taken);
    group.settle();
    Decided {
        decisions: group.members.keys().map(|class| (*class, group.decision(*class))).collect(),
        shared: group.shared(),
    }
}

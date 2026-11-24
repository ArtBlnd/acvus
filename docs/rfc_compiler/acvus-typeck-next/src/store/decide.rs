//! The decision of a node (§1.3, §5.1, §5.3).
//!
//! A decision is the value of a total function from what is recorded at a
//! node to a head or a rejection. The function is here and nowhere else:
//! [`Store::decide`] takes no head from its caller. It is applied only when
//! nothing the node depends on is left, to the bounds as they are then, and
//! once.

use std::collections::BTreeSet;

use crate::order::{Domain, Head, Vocabulary};
use crate::recording::{Recording, Related};

use super::choose::ChoiceId;
use super::tables::{Join, Tables};
use super::{Decided, Node, Site, State, Store};

/// What a node waits for. The rows are those of §5.3; the fifth row, of what
/// a choice waits for, is [`super::Outcome::Waiting`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Dependency<'s> {
    /// A lower bound that is not decided, the operand of an `as` included
    /// (first row).
    Lower(Node<'s>),
    /// An upper bound that is not decided, of a node whose lower bounds
    /// join to `!`; one without a lower bound is such a node (§5.1). With
    /// the first row this is the SCC whose nodes are the same node (§5.5).
    Upper(Node<'s>),
    /// A parameter of the node that is not decided (second row).
    Parameter(Node<'s>),
    /// A choice that may still record on the node (third row).
    Choice(ChoiceId<'s>),
    /// A node this one is a part of, at any depth, not decided (fourth row).
    Owner(Node<'s>),
    /// A node that one of those is a lower bound of, not decided: its
    /// decision records on their parts (third row, §5.2).
    Above(Node<'s>),
}

/// Why a node is not decided now.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Pending<'s> {
    /// It has its decision, or heads were written at it.
    Decided,
    Waits(Vec<Dependency<'s>>),
}

/// Why the decision of a node is a rejection (§5.1, §11).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Why {
    /// The recorded domains have no type together (§4).
    EmptyDomain,
    /// The lower bounds have no join: their heads have more than one
    /// constructor, or their parts that must be the same node are not the
    /// same type (§5.2).
    NoJoin,
    /// The join of the lower bounds is outside the domain.
    OutsideDomain,
    /// The upper bounds in the domain are not one head.
    NotOneUpperBound,
    /// The fallback of the domain is outside the domain.
    FallbackOutsideDomain,
}

/// Everything recorded at a node when it was decided, with where each came
/// from: the whole input of the decision, and so the whole cause of a
/// rejection there (§11).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Bounds<'s, V>
where
    V: Vocabulary,
{
    pub lowers: Vec<(Node<'s>, V::Origin)>,
    /// The nodes this one is `as _` of.
    pub operands: Vec<(Node<'s>, V::Origin)>,
    /// The parameters that are upper bounds of the node, with their heads.
    pub parameters: Vec<(Node<'s>, Head<V>, V::Origin)>,
    pub domains: Vec<(V::Domain, V::Origin)>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Decision<'s, V>
where
    V: Vocabulary,
{
    Decided(Decided<'s, V>),
    Rejected {
        node: Node<'s>,
        why: Why,
        bounds: Bounds<'s, V>,
    },
}

/// The two nodes are not the same node by §5.5.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NotSame;

impl<'s, V> Store<'s, V>
where
    V: Vocabulary,
{
    /// The nodes whose heads are below the head of `node`: its lower bounds
    /// and the operands of `as`.
    fn below(&self, node: Node<'s>) -> Vec<Node<'s>> {
        self.lowers(node)
            .into_iter()
            .chain(self.operands(node))
            .map(|(lower, _)| lower)
            .collect()
    }

    /// Whether the lower bounds of `node` join to `!`: there is none, or all
    /// are decided `!` (§5.1).
    fn reads_uppers(&self, node: Node<'s>) -> bool {
        self.below(node)
            .into_iter()
            .all(|lower| matches!(self.state(lower.ix), State::Decided(Head::Never)))
    }

    /// What `node` still depends on (§5.3). Empty when it may be decided.
    pub fn dependencies(&self, node: Node<'s>) -> Vec<Dependency<'s>> {
        let node = self.representative(node);
        let awaited = |at: &Node<'s>| self.awaited(at.ix);
        let ancestors = self.ancestors(node.ix);
        let reads_uppers = self.reads_uppers(node);

        let below = self
            .below(node)
            .into_iter()
            .filter(awaited)
            .map(Dependency::Lower);
        let above = self
            .uppers(node)
            .into_iter()
            .map(|(upper, _)| upper)
            .filter(awaited)
            .map(Dependency::Upper)
            .chain(
                self.parameters(node)
                    .into_iter()
                    .map(|(parameter, _)| parameter)
                    .filter(awaited)
                    .map(Dependency::Parameter),
            )
            // A node a lower bound gives a head does not read its upper bounds.
            .filter(|_| reads_uppers);
        let choices = self
            .choosing_on(node.ix, &ancestors)
            .map(Dependency::Choice);
        let owning = ancestors
            .iter()
            .map(|owner| Node::new(*owner))
            .filter(awaited)
            .map(Dependency::Owner);
        let over = ancestors
            .iter()
            .flat_map(|owner| self.uppers(Node::new(*owner)))
            .map(|(upper, _)| upper)
            .filter(awaited)
            .map(Dependency::Above);

        below
            .chain(above)
            .chain(choices)
            .chain(owning)
            .chain(over)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    fn bounds(&self, node: Node<'s>) -> Bounds<'s, V> {
        Bounds {
            lowers: self.lowers(node),
            operands: self.operands(node),
            parameters: self
                .parameters(node)
                .into_iter()
                .filter_map(|(parameter, origin)| {
                    let head = self.head_of(parameter.ix)?;
                    Some((parameter, head, origin))
                })
                .collect(),
            domains: self.domains(node),
        }
    }

    /// The three steps of §5.1, in order. The second value is whether the
    /// upper bounds were read.
    fn value(&self, bounds: &Bounds<'s, V>) -> Result<(Head<V>, bool), Why> {
        let domain = bounds
            .domains
            .iter()
            .map(|(domain, _)| domain.clone())
            .reduce(Domain::meet);
        if domain.as_ref().is_some_and(Domain::is_empty) {
            return Err(Why::EmptyDomain);
        }
        let within = |head: &Head<V>| domain.as_ref().is_none_or(|domain| domain.contains(head));

        let mut below: Tables<V, Site> = Tables::default();
        for (lower, _) in bounds.lowers.iter().chain(&bounds.operands) {
            for (head, origin) in self.heads_at(lower.ix) {
                below.put(Site::Node(lower.ix), head, origin);
            }
        }
        match below.join() {
            Join::None => return Err(Why::NoJoin),
            Join::Head(head) if within(&head) => return Ok((head, false)),
            Join::Head(_) => return Err(Why::OutsideDomain),
            Join::Never => {}
        }

        // The heads of upper bounds are not joined: they must be one head.
        let uppers: BTreeSet<&Head<V>> = bounds
            .parameters
            .iter()
            .map(|(_, head, _)| head)
            .filter(|head| within(head))
            .collect();
        if !bounds.parameters.is_empty() {
            let mut uppers = uppers.into_iter();
            return match (uppers.next(), uppers.next()) {
                (Some(head), None) => Ok((head.clone(), true)),
                _ => Err(Why::NotOneUpperBound),
            };
        }

        let Some(domain) = domain else {
            return Ok((Head::Never, true));
        };
        let fallback = domain.fallback();
        if !domain.contains(&fallback) {
            return Err(Why::FallbackOutsideDomain);
        }
        Ok((fallback, true))
    }

    fn mismatched(&self) -> BTreeSet<u32> {
        self.classes()
            .filter(|class| matches!(self.state(*class), State::Mismatch))
            .collect()
    }

    /// Decides `node`, if nothing it depends on is left (§5.3).
    ///
    /// The decision is the value of §5.1 on the bounds of the node. `relate`
    /// writes what that decision records on parts (§5.2): it is given the
    /// head, and the parts of the node and of its bounds as places. What it
    /// writes is recorded with the decision, so no part is decided between
    /// the two. If parts that it says are the same node are not the same
    /// type, the lower bounds have no join and the decision is that
    /// rejection (§5.2, §11).
    pub fn decide<R>(
        &mut self,
        node: Node<'s>,
        origin: V::Origin,
        relate: R,
    ) -> Result<Decision<'s, V>, Pending<'s>>
    where
        R: for<'e> FnOnce(&Head<V>, Related<'e, V>, &mut Recording<'e, V>),
    {
        let node = self.representative(node);
        if !matches!(self.state(node.ix), State::Undecided) {
            return Err(Pending::Decided);
        }
        let waits = self.dependencies(node);
        if !waits.is_empty() {
            return Err(Pending::Waits(waits));
        }
        let bounds = self.bounds(node);
        let reject = |store: &mut Self, why: Why, bounds: Bounds<'s, V>| {
            store.rejected.insert(node.ix, why);
            Ok(Decision::Rejected { node, why, bounds })
        };
        let (head, from_uppers) = match self.value(&bounds) {
            Ok(value) => value,
            Err(why) => return reject(self, why, bounds),
        };

        let mut recording = Recording::new();
        let related = Related::declared(bounds.lowers.len(), bounds.operands.len());
        relate(&head, related, &mut recording);
        let owners: Vec<Node<'s>> = [node]
            .into_iter()
            .chain(bounds.lowers.iter().map(|(lower, _)| *lower))
            .chain(bounds.operands.iter().map(|(operand, _)| *operand))
            .collect();
        let before: BTreeSet<u32> = self.mismatched();
        self.apply(&recording.into_body(), &[], &[], &owners, &origin, None);
        let before: BTreeSet<u32> = before.into_iter().map(|class| self.class(class)).collect();
        if self.mismatched().difference(&before).next().is_some() {
            return reject(self, Why::NoJoin, bounds);
        }

        let component = self.component_root(node.ix);
        self.decided
            .entry(component)
            .or_default()
            .put(node.ix, head.clone(), origin);
        self.closed.insert(node.ix, from_uppers);
        Ok(Decision::Decided(Decided { node, head }))
    }

    /// Whether `to` is reached from `from` along lower bound relations.
    fn below_path(&self, from: Node<'s>, to: Node<'s>) -> bool {
        let mut seen = BTreeSet::from([from]);
        let mut pending = vec![from];
        while let Some(node) = pending.pop() {
            if node == to {
                return true;
            }
            for (upper, _) in self.uppers(node) {
                if seen.insert(upper) {
                    pending.push(upper);
                }
            }
        }
        false
    }

    /// §5.5, first case: two nodes that are lower bounds of each other,
    /// directly or through others, are the same node.
    pub fn same_as_mutual_lower_bounds(
        &mut self,
        one: Node<'s>,
        other: Node<'s>,
        origin: V::Origin,
    ) -> Result<(), NotSame> {
        let (one, other) = (self.representative(one), self.representative(other));
        let undecided = |node: Node<'s>| matches!(self.state(node.ix), State::Undecided);
        let mutual = self.below_path(one, other) && self.below_path(other, one);
        if !(undecided(one) && undecided(other) && mutual) {
            return Err(NotSame);
        }
        self.record_same(one.ix, other.ix, origin);
        Ok(())
    }

    /// §5.5, second case: a node whose lower bounds join to `!` and its
    /// upper bound are the same node. That the join is `!` must be so once
    /// and for all: the node waits for nothing but its upper bounds.
    pub fn same_as_upper_bound(
        &mut self,
        node: Node<'s>,
        upper: Node<'s>,
        origin: V::Origin,
    ) -> Result<(), NotSame> {
        let (node, upper) = (self.representative(node), self.representative(upper));
        let undecided = |node: Node<'s>| matches!(self.state(node.ix), State::Undecided);
        let is_upper = self.uppers(node).iter().any(|(at, _)| *at == upper);
        let waits_for_uppers_alone = self
            .dependencies(node)
            .iter()
            .all(|dependency| matches!(dependency, Dependency::Upper(_)));
        let unbounded_below = self.reads_uppers(node);
        if !(undecided(node)
            && undecided(upper)
            && is_upper
            && unbounded_below
            && waits_for_uppers_alone)
        {
            return Err(NotSame);
        }
        self.record_same(node.ix, upper.ix, origin);
        Ok(())
    }
}

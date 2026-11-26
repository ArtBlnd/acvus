//! A record of relations between nodes, to which relations are only added.
//!
//! # Terms
//!
//! - A *node* is a key of type `N` that this structure issued.
//! - A *relation* is a key of type `E` that this structure issued, together
//!   with the three values it was made with: a node called its *source*, a
//!   node called its *target*, and a *payload* of type `P`.
//! - Every relation has two *ends*: its *outgoing end* and its *incoming
//!   end*.
//! - At every moment every end is *held* by exactly one node. When a relation
//!   is made, its source holds its outgoing end and its target holds its
//!   incoming end.
//!
//! # Operations
//!
//! - `fresh` issues a new node, which holds no end.
//! - `relate` makes a new relation.
//! - `transfer` makes one node the holder of every end another node holds.
//! - `outgoing` and `incoming` list the relations whose outgoing end, or
//!   whose incoming end, a node holds.
//! - `get` gives the source, the target and the payload of a relation.
//!
//! # What holds
//!
//! 1. The source, the target and the payload of a relation never change, and
//!    no relation is removed.
//! 2. The holder of an end changes only by `transfer`. `transfer(from, into)`
//!    makes `into` the holder of every end `from` held, and leaves `from`
//!    holding none; it changes the holder of no other end.
//! 3. `outgoing(node)` yields each relation whose outgoing end `node` holds
//!    exactly once and yields no other relation; `incoming(node)` does the
//!    same for incoming ends.
//! 4. Nodes and relations are each issued in sequence: the first has the key
//!    of index 0, the next the key of index 1, and so on.
//!
//! The order in which `outgoing` and `incoming` yield relations is fixed by
//! the operations applied so far, and is otherwise unspecified.
//!
//! # How it is held
//!
//! The outgoing ends a node holds form a chain through the relations, and so
//! do the incoming ends it holds. A node keeps the first and the last
//! relation of each of its two chains; a relation keeps the relation after it
//! in each of the two chains it is in. `relate` appends to two chains, and
//! `transfer` joins the chains of one node to the ends of the chains of
//! another, each in a number of steps that does not depend on how long the
//! chains are. Statements 2 and 3 are checked by a test that applies random
//! operations to this structure and to a list of holders, and compares the
//! two after each operation.

use acvus_utils::{LocalFactory, LocalIdOps, LocalVec};

/// The three values a relation was made with.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Relation<N, P> {
    pub source: N,
    pub target: N,
    pub payload: P,
}

/// The relations one node holds one kind of end of, in the order they came
/// to be held. `first` and `last` are both absent or both present.
#[derive(Clone, Copy)]
struct Chain<E> {
    first: Option<E>,
    last: Option<E>,
}

impl<E> Chain<E>
where
    E: Copy,
{
    const EMPTY: Self = Self {
        first: None,
        last: None,
    };

    /// Makes `relation` the last of the chain and returns the one that was
    /// last, whose successor is now `relation`.
    fn append(&mut self, relation: E) -> Option<E> {
        let before = self.last.replace(relation);
        if before.is_none() {
            self.first = Some(relation);
        }
        before
    }
}

struct Held<E> {
    outgoing: Chain<E>,
    incoming: Chain<E>,
}

struct Slot<N, E, P> {
    relation: Relation<N, P>,
    /// The relation after this one in the chain its outgoing end is in.
    next_outgoing: Option<E>,
    /// The relation after this one in the chain its incoming end is in.
    next_incoming: Option<E>,
}

#[derive(Clone, Copy)]
enum End {
    Outgoing,
    Incoming,
}

pub struct Relations<N, E, P>
where
    N: LocalIdOps,
    E: LocalIdOps,
{
    nodes: LocalVec<N, Held<E>>,
    relations: LocalVec<E, Slot<N, E, P>>,
}

impl<N, E, P> Default for Relations<N, E, P>
where
    N: LocalIdOps,
    E: LocalIdOps,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<N, E, P> Relations<N, E, P>
where
    N: LocalIdOps,
    E: LocalIdOps,
{
    pub fn new() -> Self {
        Self {
            nodes: LocalFactory::new().build_vec(|| unreachable!("no node was issued")),
            relations: LocalFactory::new().build_vec(|| unreachable!("no relation was issued")),
        }
    }

    /// Issues a new node, which holds no end.
    pub fn fresh(&mut self) -> N {
        self.nodes.push(Held {
            outgoing: Chain::EMPTY,
            incoming: Chain::EMPTY,
        })
    }

    /// Makes a relation. Its outgoing end is held by `source` and its
    /// incoming end by `target`.
    pub fn relate(&mut self, source: N, target: N, payload: P) -> E {
        let relation = self.relations.push(Slot {
            relation: Relation {
                source,
                target,
                payload,
            },
            next_outgoing: None,
            next_incoming: None,
        });
        if let Some(before) = self.nodes[source].outgoing.append(relation) {
            self.relations[before].next_outgoing = Some(relation);
        }
        if let Some(before) = self.nodes[target].incoming.append(relation) {
            self.relations[before].next_incoming = Some(relation);
        }
        relation
    }

    pub fn get(&self, relation: E) -> &Relation<N, P> {
        &self.relations[relation].relation
    }

    /// Makes `into` the holder of every end `from` holds. Nothing changes
    /// when the two are the same node.
    pub fn transfer(&mut self, from: N, into: N) {
        if from == into {
            return;
        }
        let moved = std::mem::replace(
            &mut self.nodes[from],
            Held {
                outgoing: Chain::EMPTY,
                incoming: Chain::EMPTY,
            },
        );
        for (end, chain) in [
            (End::Outgoing, moved.outgoing),
            (End::Incoming, moved.incoming),
        ] {
            let (Some(first), Some(last)) = (chain.first, chain.last) else {
                continue;
            };
            let held = match end {
                End::Outgoing => &mut self.nodes[into].outgoing,
                End::Incoming => &mut self.nodes[into].incoming,
            };
            let Some(before) = held.last.replace(last) else {
                held.first = Some(first);
                continue;
            };
            match end {
                End::Outgoing => self.relations[before].next_outgoing = Some(first),
                End::Incoming => self.relations[before].next_incoming = Some(first),
            }
        }
    }

    /// The relations whose outgoing end `holder` holds.
    pub fn outgoing(&self, holder: N) -> Ends<'_, N, E, P> {
        Ends {
            relations: self,
            end: End::Outgoing,
            next: self.nodes[holder].outgoing.first,
        }
    }

    /// The relations whose incoming end `holder` holds.
    pub fn incoming(&self, holder: N) -> Ends<'_, N, E, P> {
        Ends {
            relations: self,
            end: End::Incoming,
            next: self.nodes[holder].incoming.first,
        }
    }
}

/// The relations of one chain, from its first to its last.
pub struct Ends<'a, N, E, P>
where
    N: LocalIdOps,
    E: LocalIdOps,
{
    relations: &'a Relations<N, E, P>,
    end: End,
    next: Option<E>,
}

impl<N, E, P> Iterator for Ends<'_, N, E, P>
where
    N: LocalIdOps,
    E: LocalIdOps,
{
    type Item = E;

    fn next(&mut self) -> Option<E> {
        let at = self.next?;
        let slot = &self.relations.relations[at];
        self.next = match self.end {
            End::Outgoing => slot.next_outgoing,
            End::Incoming => slot.next_incoming,
        };
        Some(at)
    }
}

#[cfg(test)]
mod tests {
    use super::{Relation, Relations};
    use crate::sample::Sample;
    use acvus_utils::LocalIdOps;

    acvus_utils::declare_local_id!(Node);
    acvus_utils::declare_local_id!(Edge);

    /// The index of the relations a chain yields, in increasing order.
    fn sorted<I>(ends: I) -> Vec<usize>
    where
        I: Iterator<Item = Edge>,
    {
        let mut indices: Vec<usize> = ends.map(Edge::to_raw).collect();
        indices.sort_unstable();
        indices
    }

    #[test]
    fn ends_are_held_as_a_list_of_holders_says_after_every_operation() {
        for seed in 0..200 {
            let mut sample = Sample::new(seed);
            let mut relations = Relations::<Node, Edge, usize>::new();
            let mut nodes = Vec::new();
            // Per relation: the node index holding its outgoing end, the one
            // holding its incoming end, and the values it was made with.
            let mut holders: Vec<(usize, usize)> = Vec::new();
            let mut made: Vec<Relation<Node, usize>> = Vec::new();
            for step in 0..60 {
                if nodes.is_empty() || sample.one_in(4) {
                    nodes.push(relations.fresh());
                } else if sample.one_in(3) {
                    let (from, into) = (sample.below(nodes.len()), sample.below(nodes.len()));
                    relations.transfer(nodes[from], nodes[into]);
                    for (outgoing, incoming) in &mut holders {
                        if *outgoing == from {
                            *outgoing = into;
                        }
                        if *incoming == from {
                            *incoming = into;
                        }
                    }
                } else {
                    let (source, target) = (sample.below(nodes.len()), sample.below(nodes.len()));
                    let relation = relations.relate(nodes[source], nodes[target], step);
                    assert_eq!(relation.to_raw(), holders.len(), "seed {seed}");
                    holders.push((source, target));
                    made.push(Relation {
                        source: nodes[source],
                        target: nodes[target],
                        payload: step,
                    });
                }
                for (at, &node) in nodes.iter().enumerate() {
                    let expected = |end: fn(&(usize, usize)) -> usize| -> Vec<usize> {
                        (0..holders.len())
                            .filter(|&relation| end(&holders[relation]) == at)
                            .collect()
                    };
                    assert_eq!(
                        sorted(relations.outgoing(node)),
                        expected(|held| held.0),
                        "seed {seed}"
                    );
                    assert_eq!(
                        sorted(relations.incoming(node)),
                        expected(|held| held.1),
                        "seed {seed}"
                    );
                }
                for (at, relation) in made.iter().enumerate() {
                    assert_eq!(relations.get(Edge::from_raw(at)), relation, "seed {seed}");
                }
            }
        }
    }

    #[test]
    fn a_relation_from_a_node_to_itself_has_both_ends_at_that_node() {
        let mut relations = Relations::<Node, Edge, ()>::new();
        let node = relations.fresh();
        let relation = relations.relate(node, node, ());
        assert_eq!(sorted(relations.outgoing(node)), [relation.to_raw()]);
        assert_eq!(sorted(relations.incoming(node)), [relation.to_raw()]);
    }
}

//! A recording becomes relations of a store.
//!
//! This is the map of §1.4: the places a recording was given go to the nodes
//! they stand for, each node the recording made goes to a new node, and the
//! relations go with them.

use crate::order::Vocabulary;
use crate::recording::{Body, Entry, Place, Scheme};

use super::{Node, Store};

/// The nodes the places of one recording stand for.
pub(super) struct Placed<'s> {
    bounded: Vec<Node<'s>>,
    given: Vec<Node<'s>>,
    owners: Vec<Node<'s>>,
    fresh: Vec<Node<'s>>,
    /// The exports of each instance the recording made, in order.
    exports: Vec<Vec<Node<'s>>>,
}

impl<'s, V> Store<'s, V>
where
    V: Vocabulary,
{
    /// The node of `place`. A place is made only by the recording it is
    /// used in, from what that recording was given, so each index is there.
    fn node_of(&mut self, placed: &Placed<'s>, place: &Place<V>, origin: &V::Origin) -> Node<'s> {
        match place {
            Place::Bounded(index) => placed.bounded[*index],
            Place::Given(index) => placed.given[*index],
            Place::Owner(index) => placed.owners[*index],
            Place::Fresh(index) => placed.fresh[*index],
            Place::Part(owner, key) => {
                let owner = self.node_of(placed, owner, origin);
                Node::new(self.part_of(owner.ix, key.clone(), origin.clone()))
            }
            Place::Export {
                instantiation,
                export,
            } => placed.exports[*instantiation][*export],
        }
    }

    /// Records `body` on the given nodes. `unit` is the call the recording
    /// belongs to when an alternative wrote it; a scheme belongs to none.
    pub(super) fn apply(
        &mut self,
        body: &Body<V>,
        bounded: &[Node<'s>],
        given: &[Node<'s>],
        owners: &[Node<'s>],
        origin: &V::Origin,
        unit: Option<u32>,
    ) -> Placed<'s> {
        let mut fresh = Vec::with_capacity(body.fresh);
        for _ in 0..body.fresh {
            fresh.push(self.fresh());
        }
        let mut placed = Placed {
            bounded: bounded.to_vec(),
            given: given.to_vec(),
            owners: owners.to_vec(),
            fresh,
            exports: Vec::new(),
        };
        for entry in &body.entries {
            match entry {
                Entry::Lower { lower, upper } => {
                    let lower = self.node_of(&placed, lower, origin);
                    let upper = self.node_of(&placed, upper, origin);
                    self.record_lower(lower.ix, upper.ix, origin.clone());
                }
                Entry::Parameter {
                    argument,
                    parameter,
                } => {
                    let argument = self.node_of(&placed, argument, origin);
                    let parameter = self.node_of(&placed, parameter, origin);
                    self.record_parameter(argument.ix, parameter.ix, origin.clone());
                }
                Entry::As { operand, result } => {
                    let operand = self.node_of(&placed, operand, origin);
                    let result = self.node_of(&placed, result, origin);
                    self.record_as(operand.ix, result.ix, origin.clone());
                }
                Entry::Same(one, other) => {
                    let one = self.node_of(&placed, one, origin);
                    let other = self.node_of(&placed, other, origin);
                    self.record_same(one.ix, other.ix, origin.clone());
                }
                Entry::Parts { owner, parts } => {
                    let owner = self.node_of(&placed, owner, origin);
                    for (key, part) in parts {
                        let part = self.node_of(&placed, part, origin);
                        self.record_part(owner.ix, key.clone(), part.ix, origin.clone());
                    }
                }
                Entry::Written { node, head } => {
                    let node = self.node_of(&placed, node, origin);
                    self.record_written(node.ix, head.clone(), origin.clone());
                }
                Entry::Domain { node, domain } => {
                    let node = self.node_of(&placed, node, origin);
                    self.record_domain(node.ix, domain.clone(), origin.clone());
                }
                Entry::Choice(choice) => {
                    let mut places = Vec::new();
                    // Parts are made before the choice is kept, in the order
                    // the choice names its places.
                    let choice = choice.clone().map(|place| {
                        places.push(place);
                        places.len() - 1
                    });
                    let mut nodes = Vec::with_capacity(places.len());
                    for place in &places {
                        nodes.push(self.node_of(&placed, place, origin));
                    }
                    self.register(choice.map(|index| nodes[index]), unit);
                }
                Entry::Instantiate {
                    body,
                    exports,
                    bounded,
                    given,
                    owners,
                } => {
                    let mut nodes = |places: &[Place<V>]| -> Vec<Node<'s>> {
                        let mut nodes = Vec::with_capacity(places.len());
                        for place in places {
                            nodes.push(self.node_of(&placed, place, origin));
                        }
                        nodes
                    };
                    let (bounded, given, owners) = (nodes(bounded), nodes(given), nodes(owners));
                    let made = self.apply(body, &bounded, &given, &owners, origin, None);
                    placed.exports.push(self.exported(&made, exports, origin));
                }
            }
        }
        placed
    }

    /// The nodes of the places a scheme exports, in the instance `placed`.
    fn exported(
        &mut self,
        placed: &Placed<'s>,
        exports: &[Place<V>],
        origin: &V::Origin,
    ) -> Vec<Node<'s>> {
        let mut nodes = Vec::with_capacity(exports.len());
        for export in exports {
            nodes.push(self.node_of(placed, export, origin));
        }
        nodes
    }

    pub(super) fn instantiate<const A: usize, const G: usize, const O: usize, const E: usize>(
        &mut self,
        scheme: &Scheme<V, A, G, O, E>,
        bounded: &[Node<'s>; A],
        given: &[Node<'s>; G],
        owners: &[Node<'s>; O],
        origin: V::Origin,
    ) -> [Node<'s>; E] {
        let made = self.apply(&scheme.body, bounded, given, owners, &origin, None);
        let exported = self.exported(&made, &scheme.exports, &origin);
        std::array::from_fn(|export| exported[export])
    }
}

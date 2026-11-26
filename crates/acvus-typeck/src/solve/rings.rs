//! Rings: vertices whose values come from one another, and what becomes of
//! them.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided*,
//!   or it has *taken a value*, or it was *refused*. A value has *parts*,
//!   each a vertex.
//! - An undecided vertex is *at* a level, and *reads* at it some of the relations
//!   it is an end of. A relation is *dropped* when it will never be handed down.
//! - The value of an undecided vertex *comes from* another vertex when the
//!   undecided vertex reads, at the level it is at or a lower one, a relation that
//!   is not dropped whose other end is that other vertex. A relation an end of
//!   which was refused is dropped. The relation *contracts* when every kind that it
//!   brings to the undecided vertex, and that is read at that level or a lower
//!   one, is declared by the domain to contract.
//! - There is an *arrow* from one vertex to another when the value of the
//!   second comes from the first, and when the first is a part of the value
//!   the second has taken. The second kind is a *part arrow*.
//! - A *ring* is a set of vertices each of which is reached from each other
//!   along arrows, to which no vertex can be added with that still true,
//!   and inside which there is at least one arrow.
//! - A refusal is *met* when it is put, with the origins that led to it,
//!   among the refusals that are kept until they are taken.
//!
//! # Operation
//!
//! `resolve_rings` looks at every ring there is and does to each what its arrows
//! say.
//!
//! # What holds when `resolve_rings` returns
//!
//! For each ring there was when it was called:
//!
//! 1. If a part arrow was inside it, every undecided vertex of it is refused,
//!    and a refusal that says that a vertex would be a part of itself is
//!    met once, with the origins of the relations whose arrows were inside it.
//! 2. Otherwise, if every arrow inside it was of a relation that contracts, its
//!    vertices, which are all undecided, are one vertex, and that vertex is
//!    at level 0.
//! 3. Otherwise nothing is done to it.
//!
//! Nothing else is changed, and the domain is asked nothing. `resolve_rings`
//! answers whether it changed anything.
//!
//! # Why a ring of the first kind is refused at once
//!
//! Give every vertex a depth so that a vertex is no deeper than a
//! vertex its value comes from, and a part is strictly less deep than the
//! vertex it is a part of. Going once around a ring returns to the same vertex, so the
//! depths met are equal all the way round; a part arrow inside the ring
//! contradicts that. No such depths exist, so taking parts of parts would never end. Arrows are
//! never removed while their ends stay undecided, so waiting changes
//! nothing; and deciding one of the vertices first would make parts for it
//! that are in a ring of the same kind, without end.

use crate::declared;
use crate::domain::Domain;
use crate::graph::store::{Cause, Decision, Life, RelationId, Store, Vertex};
use crate::solve::ready::{Levels, relations_read};
use crate::structure::components::{Arrow, Marks, components};
use acvus_utils::LocalIdOps;

/// The arrow is a part arrow.
const PART: u8 = 0;
/// The arrow is of a relation that contracts.
const CONTRACTS: u8 = 1;
/// The arrow is of a relation that does not contract.
const HOLDS: u8 = 2;

/// Looks at every ring and does to each what its arrows say. Answers whether
/// it changed anything.
pub fn resolve_rings<D>(store: &mut Store<D>, levels: &mut Levels) -> bool
where
    D: Domain,
{
    let count = store.vertex_count();
    let mut arrows: Vec<Arrow> = Vec::new();
    // For each arrow, the relation it is of; a part arrow is of none.
    let mut of_relation: Vec<Option<RelationId>> = Vec::new();
    for index in 0..count {
        let vertex = Vertex::from_raw(index);
        if store.named(vertex) != vertex {
            continue;
        }
        match store.decision(vertex) {
            Some(Decision::Refused) => {}
            Some(Decision::Value(entry)) => {
                for &(_, part) in store.parts_of(entry) {
                    arrows.push(Arrow {
                        from: store.named(part).to_raw(),
                        to: index,
                        marks: Marks::only(PART),
                    });
                    of_relation.push(None);
                }
            }
            None => {
                let level = levels.at(vertex);
                for read in relations_read(store, vertex, level) {
                    // A relation an end of which was refused is dropped.
                    if store.life(read.relation) == Life::Dropped {
                        continue;
                    }
                    let relation = store.relation(read.relation).relation;
                    let contracts = declared::contracts::<D>(relation, read.end, level);
                    arrows.push(Arrow {
                        from: read.other.to_raw(),
                        to: index,
                        marks: Marks::only(if contracts { CONTRACTS } else { HOLDS }),
                    });
                    of_relation.push(Some(read.relation));
                }
            }
        }
    }

    let found = components(count, &arrows);
    let mut ring_of = vec![usize::MAX; count];
    for (ring, component) in found.iter().enumerate() {
        for &member in &component.members {
            ring_of[member] = ring;
        }
    }
    let mut changed = false;
    for (ring, component) in found.iter().enumerate() {
        let Some(inside) = component.inside else {
            continue;
        };
        let members = component
            .members
            .iter()
            .map(|&member| Vertex::from_raw(member));
        if inside.has(PART) {
            let within = |arrow: &Arrow| ring_of[arrow.from] == ring && ring_of[arrow.to] == ring;
            let origins = arrows
                .iter()
                .zip(&of_relation)
                .filter(|(arrow, _)| within(arrow))
                .filter_map(|(_, relation)| {
                    relation.map(|relation| store.relation(relation).origin)
                })
                .collect();
            store.meet_refusal(origins, Cause::Endless);
            for member in members {
                if store.decision(member).is_none() {
                    store.record_refused(member);
                }
            }
            changed = true;
        } else if !inside.has(HOLDS) {
            let mut one: Option<Vertex> = None;
            for member in members {
                one = Some(match one {
                    None => member,
                    Some(so_far) => store.merge_vertices(so_far, member).unwrap_or(so_far),
                });
            }
            let one = one.expect("a ring has a vertex");
            levels.set(store.named(one), 0);
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::resolve_rings;
    use crate::graph::store::{Cause, Decision, Store};
    use crate::graph::toy::{Cast, Flow, Toy, Value};
    use crate::solve::judge::judge_and_record_vertex;
    use crate::solve::ready::Levels;
    use crate::structure::states::State;

    #[test]
    fn two_vertices_that_go_into_each_other_are_one_vertex() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (left, right) = (store.add_vertex(1), store.add_vertex(2));
        store.relate(&toy, left, Flow, right, 0);
        store.relate(&toy, right, Flow, left, 1);
        assert!(resolve_rings(&mut store, &mut levels));
        assert_eq!(store.named(left), store.named(right));
        let State::Open(contents) = store.state(left) else {
            panic!("two undecided vertices are one undecided vertex");
        };
        let mut contents = contents.to_vec();
        contents.sort_unstable();
        assert_eq!(contents, [1, 2]);
        // Nothing is a ring any more.
        assert!(!resolve_rings(&mut store, &mut levels));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_vertex_with_nothing_going_in_is_one_with_where_it_goes_once_it_reads_that() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (lower, upper) = (store.add_vertex(0), store.add_vertex(0));
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        store.relate(&toy, lower, Flow, upper, 0);
        store.relate(&toy, number, Flow, upper, 1);
        // The upper vertex reads the lower one, the lower reads nothing yet.
        assert!(!resolve_rings(&mut store, &mut levels));
        // With nothing going in, the lower vertex goes on to read where it goes.
        assert!(!judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            lower
        ));
        assert_eq!(levels.at(lower), 1);
        assert!(resolve_rings(&mut store, &mut levels));
        assert_eq!(store.named(lower), store.named(upper));
        assert_eq!(levels.at(store.named(lower)), 0);
        assert!(judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            lower
        ));
        let Some(Decision::Value(entry)) = store.decision(lower) else {
            panic!("the one vertex has taken a value");
        };
        assert_eq!(*store.value(entry), Value::Number);
    }

    #[test]
    fn a_vertex_that_goes_into_a_part_of_what_goes_into_it_is_refused_with_its_ring() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (vertex, part) = (store.add_vertex(0), store.add_vertex(0));
        let boxed = store.add_valued_vertex(&toy, Value::Boxed, vec![(0, part)]);
        store.relate(&toy, vertex, Flow, part, 1);
        store.relate(&toy, boxed, Flow, vertex, 2);
        // A vertex that goes into the ring and is not of it.
        let outside = store.add_vertex(0);
        store.relate(&toy, outside, Flow, vertex, 9);
        assert!(resolve_rings(&mut store, &mut levels));
        assert_eq!(store.decision(outside), None);
        assert_eq!(store.decision(vertex), Some(Decision::Refused));
        assert_eq!(store.decision(part), Some(Decision::Refused));
        let met = store.take_refusals();
        let [refused] = met.as_slice() else {
            panic!("one refusal is met for the ring");
        };
        let mut origins = refused.origins.clone();
        origins.sort_unstable();
        assert_eq!(origins, [1, 2]);
        assert_eq!(refused.cause, Cause::Endless);
        assert!(!resolve_rings(&mut store, &mut levels));
    }

    #[test]
    fn a_ring_with_a_relation_that_does_not_contract_is_left_alone() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (vertex, cast) = (store.add_vertex(0), store.add_vertex(0));
        store.relate(&toy, vertex, Cast, cast, 0);
        store.relate(&toy, cast, Flow, vertex, 1);
        assert!(!resolve_rings(&mut store, &mut levels));
        assert_ne!(store.named(vertex), store.named(cast));
        assert_eq!(store.decision(vertex), None);
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn vertices_that_are_in_no_ring_are_left_alone() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (lower, upper) = (store.add_vertex(0), store.add_vertex(0));
        let pair = store.add_valued_vertex(&toy, Value::Pair, vec![(0, lower)]);
        store.relate(&toy, lower, Flow, upper, 0);
        store.relate(&toy, pair, Flow, upper, 1);
        assert!(!resolve_rings(&mut store, &mut levels));
        assert_ne!(store.named(lower), store.named(upper));
    }

    #[test]
    fn a_refused_vertex_and_a_dropped_relation_make_no_ring() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        // Two vertices that go into each other, one of them refused.
        let (left, right) = (store.add_vertex(0), store.add_vertex(0));
        store.relate(&toy, left, Flow, right, 0);
        store.relate(&toy, right, Flow, left, 1);
        store.record_refused(right);
        // Two vertices of two constructors; the labelled relations between them clash
        // and are dropped as they are recorded.
        let (number, pair) = (store.add_vertex(0), store.add_vertex(0));
        let a_number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        let a_pair = store.add_valued_vertex(&toy, Value::Pair, Vec::new());
        store.relate(&toy, a_number, Flow, number, 2);
        store.relate(&toy, a_pair, Flow, pair, 3);
        store.relate(&toy, number, Flow, pair, 4);
        store.relate(&toy, pair, Flow, number, 5);
        assert_eq!(store.take_refusals().len(), 2);
        assert!(!resolve_rings(&mut store, &mut levels));
        assert_eq!(store.decision(left), None);
        assert_ne!(store.named(number), store.named(pair));
    }

    #[test]
    fn a_vertex_that_reads_a_relation_from_itself_is_left_alone() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let vertex = store.add_vertex(0);
        store.relate(&toy, vertex, Cast, vertex, 0);
        assert!(!resolve_rings(&mut store, &mut levels));
        assert_eq!(store.decision(vertex), None);
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn two_vertices_told_to_be_the_same_are_one_vertex() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (left, right) = (store.add_vertex(1), store.add_vertex(2));
        store.relate_same(&toy, left, right, 0);
        assert!(resolve_rings(&mut store, &mut levels));
        assert_eq!(store.named(left), store.named(right));
        assert!(!resolve_rings(&mut store, &mut levels));
    }
}

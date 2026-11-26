//! Rings: vertices whose values come from one another, and what becomes of
//! them.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided*, or it
//!   has *taken a value*. A value has *parts*,
//!   each a vertex.
//! - An undecided vertex is *at* a level, and *reads* at it some of the
//!   relations it is an end of. A relation is *trivial* when its two ends
//!   have become one vertex of which it asks nothing; a trivial relation is
//!   not read.
//! - The value of an undecided vertex *comes from* another vertex when the
//!   undecided vertex reads, at the level it is at or a lower one, a
//!   relation whose other end is that other vertex. The relation *contracts*
//!   when every kind that it brings to the undecided vertex, and that is
//!   read at that level or a lower one, is declared by the domain to
//!   contract.
//! - There is an *arrow* from one vertex to another when the value of the
//!   second comes from the first, and when the first is a part of the value
//!   the second has taken. The second kind is a *part arrow*.
//! - A *ring* is a set of vertices each of which is reached from each other
//!   along arrows, to which no vertex can be added with that still true,
//!   and inside which there is at least one arrow.
//! - A ring a part arrow is inside is a *cycle through a part*.
//!
//! # Operation
//!
//! `resolve_rings` looks at every ring there is. Where one is a cycle
//! through a part, it answers with every such cycle and changes nothing.
//! Otherwise it does to each ring what its arrows say.
//!
//! # What holds when `resolve_rings` returns
//!
//! 1. If a part arrow was inside some ring, nothing is changed, and the
//!    answer is every such ring: its vertices, and the relations whose
//!    arrows were inside it.
//! 2. Otherwise, for each ring every arrow inside which was of a relation
//!    that contracts, its vertices, which are all undecided, are one vertex,
//!    and that vertex is at level 0; and nothing is done to any other ring.
//!    The answer is whether anything was changed.
//!
//! The domain is asked nothing. Making the vertices of a ring one vertex
//! cannot fail: whether the values that go into them can stand together is
//! asked of the domain where the one vertex is decided.
//!
//! # Why there is no answer for a ring of the first kind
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
use crate::graph::store::{RelationId, Store, Vertex};
use crate::solve::cycle::{Cycle, Through};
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
pub fn resolve_rings<D>(store: &mut Store<D>, levels: &mut Levels) -> Result<bool, Vec<Cycle>>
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
        if let Some(entry) = store.decision(vertex) {
            for &(_, part) in store.parts_of(entry) {
                arrows.push(Arrow {
                    from: store.named(part).to_raw(),
                    to: index,
                    marks: Marks::only(PART),
                });
                of_relation.push(None);
            }
            continue;
        }
        let level = levels.at(vertex);
        for read in relations_read(store, vertex, level) {
            let relation = store.relation(read.relation);
            let contracts = declared::contracts::<D>(relation, read.end, level);
            arrows.push(Arrow {
                from: read.other.to_raw(),
                to: index,
                marks: Marks::only(if contracts { CONTRACTS } else { HOLDS }),
            });
            of_relation.push(Some(read.relation));
        }
    }

    let found = components(count, &arrows);
    let mut ring_of = vec![usize::MAX; count];
    for (ring, component) in found.iter().enumerate() {
        for &member in &component.members {
            ring_of[member] = ring;
        }
    }

    // The rings a part arrow is inside: for these there is no answer.
    let mut through_part = Vec::new();
    for (ring, component) in found.iter().enumerate() {
        if !component.inside.is_some_and(|inside| inside.has(PART)) {
            continue;
        }
        let within = |arrow: &Arrow| ring_of[arrow.from] == ring && ring_of[arrow.to] == ring;
        let mut relations: Vec<RelationId> = arrows
            .iter()
            .zip(&of_relation)
            .filter(|(arrow, _)| within(arrow))
            .filter_map(|(_, relation)| *relation)
            .collect();
        relations.sort_unstable_by_key(|relation| relation.to_raw());
        relations.dedup();
        through_part.push(Cycle {
            through: Through::Part,
            vertices: component
                .members
                .iter()
                .map(|&member| Vertex::from_raw(member))
                .collect(),
            classes: Vec::new(),
            rules: Vec::new(),
            relations,
        });
    }
    if !through_part.is_empty() {
        return Err(through_part);
    }

    let mut changed = false;
    for component in &found {
        if !component.inside.is_some_and(|inside| !inside.has(HOLDS)) {
            continue;
        }
        let mut one: Option<Vertex> = None;
        for &member in &component.members {
            let member = Vertex::from_raw(member);
            one = Some(match one {
                None => member,
                Some(so_far) => store.merge_vertices(so_far, member).unwrap_or(so_far),
            });
        }
        let one = one.expect("a ring has a vertex");
        levels.set(store.named(one), 0);
        changed = true;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::resolve_rings;
    use crate::graph::store::Store;
    use crate::graph::toy::{Cast, Flow, Toy, Value};
    use crate::solve::cycle::{Cycle, Through};
    use crate::solve::judge::judge_and_record_vertex;
    use crate::solve::ready::Levels;
    use crate::structure::states::State;

    #[test]
    fn two_vertices_that_go_into_each_other_are_one_vertex() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (left, right) = (store.add_vertex(1), store.add_vertex(2));
        store.relate(&toy, left, Flow, right);
        store.relate(&toy, right, Flow, left);
        assert_eq!(resolve_rings(&mut store, &mut levels), Ok(true));
        assert_eq!(store.named(left), store.named(right));
        let State::Open(contents) = store.state(left) else {
            panic!("two undecided vertices are one undecided vertex");
        };
        let mut contents = contents.to_vec();
        contents.sort_unstable();
        assert_eq!(contents, [1, 2]);
        // Nothing is a ring any more.
        assert_eq!(resolve_rings(&mut store, &mut levels), Ok(false));
    }

    #[test]
    fn a_vertex_with_nothing_going_in_is_one_with_where_it_goes_once_it_reads_that() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (lower, upper) = (store.add_vertex(0), store.add_vertex(0));
        let number = store.add_valued_vertex(&toy, Value::Number, Vec::new());
        store.relate(&toy, lower, Flow, upper);
        store.relate(&toy, number, Flow, upper);
        // The upper vertex reads the lower one, the lower reads nothing yet.
        assert_eq!(resolve_rings(&mut store, &mut levels), Ok(false));
        // With nothing going in, the lower vertex goes on to read where it goes.
        assert!(!judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            lower
        ));
        assert_eq!(levels.at(lower), 1);
        assert_eq!(resolve_rings(&mut store, &mut levels), Ok(true));
        assert_eq!(store.named(lower), store.named(upper));
        assert_eq!(levels.at(store.named(lower)), 0);
        assert!(judge_and_record_vertex(
            &mut store,
            &toy,
            &mut levels,
            lower
        ));
        let Some(entry) = store.decision(lower) else {
            panic!("the one vertex has taken a value");
        };
        assert_eq!(*store.value(entry), Value::Number);
    }

    #[test]
    fn a_vertex_that_goes_into_a_part_of_what_goes_into_it_is_a_cycle_through_a_part() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (vertex, part) = (store.add_vertex(0), store.add_vertex(0));
        let boxed = store.add_valued_vertex(&toy, Value::Boxed, vec![(0, part)]);
        let into_part = store.relate(&toy, vertex, Flow, part);
        let from_value = store.relate(&toy, boxed, Flow, vertex);
        // A vertex that goes into the ring and is not of it.
        let outside = store.add_vertex(0);
        store.relate(&toy, outside, Flow, vertex);
        let cycle = Cycle {
            through: Through::Part,
            vertices: vec![vertex, part, boxed],
            classes: Vec::new(),
            rules: Vec::new(),
            relations: vec![into_part, from_value],
        };
        assert_eq!(
            resolve_rings(&mut store, &mut levels),
            Err(vec![cycle.clone()])
        );
        // Nothing was changed: asked again, the answer is the same.
        for undecided in [outside, vertex, part] {
            assert_eq!(store.decision(undecided), None);
        }
        assert_eq!(resolve_rings(&mut store, &mut levels), Err(vec![cycle]));
    }

    #[test]
    fn a_ring_with_a_relation_that_does_not_contract_is_left_alone() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (vertex, cast) = (store.add_vertex(0), store.add_vertex(0));
        store.relate(&toy, vertex, Cast, cast);
        store.relate(&toy, cast, Flow, vertex);
        assert_eq!(resolve_rings(&mut store, &mut levels), Ok(false));
        assert_ne!(store.named(vertex), store.named(cast));
        assert_eq!(store.decision(vertex), None);
    }

    #[test]
    fn vertices_that_are_in_no_ring_are_left_alone() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (lower, upper) = (store.add_vertex(0), store.add_vertex(0));
        let pair = store.add_valued_vertex(&toy, Value::Pair, vec![(0, lower)]);
        store.relate(&toy, lower, Flow, upper);
        store.relate(&toy, pair, Flow, upper);
        assert_eq!(resolve_rings(&mut store, &mut levels), Ok(false));
        assert_ne!(store.named(lower), store.named(upper));
    }

    #[test]
    fn a_vertex_that_reads_a_relation_from_itself_is_left_alone() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let vertex = store.add_vertex(0);
        store.relate(&toy, vertex, Cast, vertex);
        assert_eq!(resolve_rings(&mut store, &mut levels), Ok(false));
        assert_eq!(store.decision(vertex), None);
    }

    #[test]
    fn two_vertices_told_to_be_the_same_are_one_vertex() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (left, right) = (store.add_vertex(1), store.add_vertex(2));
        store.relate_same(&toy, left, right);
        assert_eq!(resolve_rings(&mut store, &mut levels), Ok(true));
        assert_eq!(store.named(left), store.named(right));
        assert_eq!(resolve_rings(&mut store, &mut levels), Ok(false));
    }
}

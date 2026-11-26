//! Applying: recording, in one firing, the records a rule fires with.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It can have
//!   *taken a value*; a value has *parts*, each a vertex at a position.
//! - A *rule* is kept with a list of vertices, its *operands*, until it
//!   *fires*, which it does at most once. Its *firing* is the stretch from
//!   when it begins to fire to when it has fired.
//! - A *record* is one of: a new vertex with a content; a new vertex
//!   that has taken a value, with named vertices for parts; a labelled relation
//!   between two named vertices; two named vertices being the same; a
//!   further rule with named vertices for operands. The first two *make* a
//!   vertex.
//! - A record *names* a vertex by a start and a list of positions. The
//!   start is an operand of the rule that fires, by its index, or a
//!   vertex made by an earlier record of the same list, by how many
//!   records that make a vertex came before it. From the start, each
//!   position in turn takes the part at that position of the value the
//!   vertex reached so far has taken.
//!
//! # Operation
//!
//! `fire_rule` fires a deferred rule with a list of records.
//!
//! # What holds when `fire_rule` returns
//!
//! 1. The rule has fired: its firing began before the first record was
//!    recorded and ended after the last.
//! 2. Every record of the list was recorded once, in the order of the list,
//!    by the operation that records that thing, with the vertices it names
//!    in place of their names. A part that a record names and that its value
//!    has but that was not made yet is made.
//! 3. Nothing else is changed.
//!
//! What is checked of everything recorded in a firing is checked of these
//! records as each is recorded and when the firing ends.
//!
//! # Panics
//!
//! The rule is not deferred. A record names an operand the rule does not
//! have, or a vertex that no earlier record of the list made; or it takes
//! a position from a vertex that has not taken a value, or a position at
//! which the value has no part. And whatever the operations that record
//! panic for.

use crate::domain::{Domain, Named, Record, Start};
use crate::graph::store::{Decision, RuleId, Store, Vertex};

/// The vertices the records of one list can start from.
struct Starts {
    operands: Vec<Vertex>,
    made: Vec<Vertex>,
}

impl<D> Store<D>
where
    D: Domain,
{
    /// Fires the deferred rule `rule` with `records`.
    ///
    /// # Panics
    /// `rule` is not deferred, or a record names what is not there.
    pub fn fire_rule(&mut self, domain: &D, rule: RuleId, records: Vec<Record<D>>) {
        let operands = self.operands(rule).map(|(operand, _, _)| operand);
        let mut starts = Starts {
            operands: operands.collect(),
            made: Vec::new(),
        };
        // What was handed over for the rule is not needed to record.
        drop(self.begin_firing(rule));
        for record in records {
            match record {
                Record::AddVertex(content) => starts.made.push(self.add_vertex(content)),
                Record::AddValuedVertex { value, parts } => {
                    let mut named = Vec::with_capacity(parts.len());
                    for (position, part) in parts {
                        named.push((position, self.named_by(domain, &starts, &part)));
                    }
                    starts
                        .made
                        .push(self.add_valued_vertex(domain, value, named));
                }
                Record::Relate {
                    source,
                    label,
                    target,
                    origin,
                } => {
                    let source = self.named_by(domain, &starts, &source);
                    let target = self.named_by(domain, &starts, &target);
                    self.relate(domain, source, label, target, origin);
                }
                Record::Same {
                    left,
                    right,
                    origin,
                } => {
                    let left = self.named_by(domain, &starts, &left);
                    let right = self.named_by(domain, &starts, &right);
                    self.relate_same(domain, left, right, origin);
                }
                Record::Defer { rule, operands } => {
                    let mut named = Vec::with_capacity(operands.len());
                    for (operand, role) in operands {
                        named.push((self.named_by(domain, &starts, &operand), role));
                    }
                    self.defer_rule(rule, named);
                }
            }
        }
        self.end_firing();
    }

    /// The vertex `named` names, given what the records can start from.
    fn named_by(&mut self, domain: &D, starts: &Starts, named: &Named<D::Position>) -> Vertex {
        let start = match named.start {
            Start::Operand(index) => starts.operands.get(index).copied(),
            Start::Made(index) => starts.made.get(index).copied(),
        };
        let mut at = match (start, named.start) {
            (Some(start), _) => start,
            (None, Start::Operand(_)) => panic!("a record names an operand of the rule that fires"),
            (None, Start::Made(_)) => panic!("a record names a vertex an earlier record made"),
        };
        for position in &named.path {
            assert!(
                matches!(self.decision(at), Some(Decision::Value(_))),
                "a record takes a position from a vertex that has taken a value"
            );
            let part = self.part(domain, at, position.clone());
            at = part.expect("a record takes a position at which the value has a part");
        }
        at
    }
}

#[cfg(test)]
mod tests {
    use crate::domain::{Named, Record, Start};
    use crate::graph::rule::Stage;
    use crate::graph::store::{Decision, Life, RelationId, RuleId, Store, Vertex};
    use crate::graph::toy::{Flow, Idle, LOWER, SAME, Toy, UPPER, Value};
    use crate::structure::pending::Kinds;
    use crate::structure::states::State;
    use acvus_utils::LocalIdOps;

    fn operand(index: usize, path: &[u8]) -> Named<u8> {
        Named {
            start: Start::Operand(index),
            path: path.to_vec(),
        }
    }

    fn made(index: usize) -> Named<u8> {
        Named {
            start: Start::Made(index),
            path: Vec::new(),
        }
    }

    fn relate(source: Named<u8>, target: Named<u8>) -> Record<Toy> {
        Record::Relate {
            source,
            label: Flow,
            target,
            origin: 3,
        }
    }

    /// Two undecided vertices and a rule with the roles `UPPER` at the first and
    /// `LOWER` and `SAME` at the second.
    fn two_operands() -> (Store<Toy>, Vertex, Vertex, RuleId) {
        let mut store = Store::<Toy>::new();
        let (first, second) = (store.add_vertex(0), store.add_vertex(0));
        let rule = store.defer_rule(Idle(1), vec![(first, UPPER), (second, LOWER.with(SAME))]);
        (store, first, second, rule)
    }

    #[test]
    fn every_record_is_recorded_in_one_firing_with_what_it_names() {
        let (mut store, first, second, rule) = two_operands();
        let before = (store.vertex_count(), store.relation_count());
        store.fire_rule(
            &Toy,
            rule,
            vec![
                Record::AddVertex(5),
                Record::AddValuedVertex {
                    value: Value::Pair,
                    parts: vec![(0, made(0)), (1, operand(1, &[]))],
                },
                relate(operand(0, &[]), made(1)),
                Record::Same {
                    left: made(0),
                    right: operand(1, &[]),
                    origin: 4,
                },
                Record::Defer {
                    rule: Idle(2),
                    operands: vec![(made(0), SAME), (operand(0, &[]), UPPER)],
                },
            ],
        );
        assert_eq!(store.stage(rule), Stage::Done);
        assert_eq!(store.vertex_count(), before.0 + 2);
        assert_eq!(store.relation_count(), before.1 + 2);
        let (opened, born) = (Vertex::from_raw(before.0), Vertex::from_raw(before.0 + 1));
        assert_eq!(store.state(opened), State::Open(&[5][..]));
        let Some(Decision::Value(entry)) = store.decision(born) else {
            panic!("the second record made a value");
        };
        assert_eq!(*store.value(entry), Value::Pair);
        assert_eq!(store.parts_of(entry), [(0, opened), (1, second)]);
        let relation = RelationId::from_raw(before.1);
        assert_eq!(store.ends(relation), (first, born));
        assert_eq!(store.relation(relation).origin, 3);
        assert!(matches!(store.life(relation), Life::Holding(_)));
        let same = RelationId::from_raw(before.1 + 1);
        assert_eq!(store.ends(same), (opened, second));
        assert_eq!(store.relation(same).origin, 4);
        // The further rule holds its roles; the rule that fired holds none.
        let further = RuleId::from_raw(1);
        assert_eq!(store.stage(further), Stage::Deferred);
        assert_eq!(*store.handed_over(further), Idle(2));
        let operands: Vec<(Vertex, Kinds)> = store
            .operands(further)
            .map(|(vertex, role, _)| (vertex, role))
            .collect();
        assert_eq!(operands, [(opened, SAME), (first, UPPER)]);
        // What is still pending at the second operand is what the labelled relation
        // that waits at the pair will bring its part.
        assert_eq!(store.pending(second), LOWER);
    }

    #[test]
    fn a_record_reaches_a_part_through_a_value_and_makes_it_where_it_was_not_made() {
        let mut store = Store::<Toy>::new();
        let inner = store.add_valued_vertex(&Toy, Value::Boxed, Vec::new());
        let outer = store.add_valued_vertex(&Toy, Value::Pair, vec![(1, inner)]);
        let target = store.add_vertex(0);
        let rule = store.defer_rule(Idle(1), vec![(outer, UPPER), (target, LOWER)]);
        store.fire_rule(
            &Toy,
            rule,
            vec![relate(operand(0, &[1, 0]), operand(1, &[]))],
        );
        let Some(Decision::Value(entry)) = store.decision(inner) else {
            panic!("the inner vertex was born a value");
        };
        let [(0, part)] = *store.parts_of(entry) else {
            panic!("the part the record named was made");
        };
        let relation = RelationId::from_raw(0);
        assert_eq!(store.ends(relation), (part, target));
    }

    #[test]
    fn a_rule_that_fires_with_no_record_has_fired() {
        let (mut store, first, _, rule) = two_operands();
        store.fire_rule(&Toy, rule, Vec::new());
        assert_eq!(store.stage(rule), Stage::Done);
        assert_eq!(store.pending(first), Kinds::NONE);
        assert_eq!(store.relation_count(), 0);
    }

    #[test]
    #[should_panic(expected = "a record names an operand of the rule that fires")]
    fn a_record_does_not_name_an_operand_the_rule_does_not_have() {
        let (mut store, _, _, rule) = two_operands();
        store.fire_rule(&Toy, rule, vec![relate(operand(2, &[]), operand(1, &[]))]);
    }

    #[test]
    #[should_panic(expected = "a record names a vertex an earlier record made")]
    fn a_record_does_not_name_what_a_later_record_makes() {
        let (mut store, _, _, rule) = two_operands();
        let records = vec![relate(made(0), operand(1, &[])), Record::AddVertex(0)];
        store.fire_rule(&Toy, rule, records);
    }

    #[test]
    #[should_panic(expected = "a record takes a position from a vertex that has taken a value")]
    fn a_record_does_not_take_a_position_from_an_undecided_vertex() {
        let (mut store, _, _, rule) = two_operands();
        store.fire_rule(&Toy, rule, vec![relate(operand(0, &[0]), operand(1, &[]))]);
    }

    #[test]
    #[should_panic(expected = "a record takes a position at which the value has a part")]
    fn a_record_does_not_take_a_position_the_value_does_not_have() {
        let mut store = Store::<Toy>::new();
        let unit = store.add_valued_vertex(&Toy, Value::Unit, Vec::new());
        let target = store.add_vertex(0);
        let rule = store.defer_rule(Idle(1), vec![(unit, UPPER), (target, LOWER)]);
        store.fire_rule(&Toy, rule, vec![relate(operand(0, &[0]), operand(1, &[]))]);
    }

    #[test]
    #[should_panic(expected = "a firing records at a vertex only what was pending there")]
    fn what_is_checked_of_a_firing_is_checked_of_the_records() {
        let mut store = Store::<Toy>::new();
        let (first, second) = (store.add_vertex(0), store.add_vertex(0));
        let rule = store.defer_rule(Idle(1), vec![(first, Kinds::NONE), (second, LOWER)]);
        store.fire_rule(&Toy, rule, vec![relate(operand(0, &[]), operand(1, &[]))]);
    }

    #[test]
    #[should_panic(expected = "a rule that fires is deferred")]
    fn a_rule_does_not_fire_twice() {
        let (mut store, _, _, rule) = two_operands();
        store.fire_rule(&Toy, rule, Vec::new());
        store.fire_rule(&Toy, rule, Vec::new());
    }
}

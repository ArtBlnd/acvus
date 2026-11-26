//! What may still be recorded at a vertex.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It can have
//!   *taken a value*; a value has *parts*, each a vertex.
//! - A *kind* is a number in `0..16`, and a *kind set* is a set of kinds. A
//!   *relation* between two vertices, its *ends*, *brings* a kind set to each,
//!   and is *recorded at* each.
//! - A *hold* is placed on one vertex with one kind set, and is live until
//!   it is released. Holds are placed for two things. For a rule that is
//!   deferred or firing there is a live hold on each of its operands, with
//!   the role of the rule there. For a relation there is a live hold on
//!   each end of it whose other end has not taken a value, with the kinds
//!   the relation brings to the end the hold is on; but none where the two
//!   ends have become one vertex of which the relation asks nothing.
//! - A *table* gives a kind set for every kind, and the *image* of a kind
//!   set under it is the union of what it gives for its kinds. Every part
//!   has the table the domain gave for its value and its position.
//! - The kinds *pending* at a vertex are the kinds of the live holds on
//!   it, together with, where it is a part, the image under its table of
//!   the kinds pending at the vertex it is a part of.
//! - The kinds *due* at a vertex are the kinds of the live holds placed on
//!   it for rules, together with, where it is a part, the image under its
//!   table of the kinds pending at the vertex it is a part of.
//!
//! # Why the two differ
//!
//! A hold placed for a relation says that the value at the other end of the
//! relation has not come. It does not say that anything more will be recorded
//! at the vertex it is on: the relation is recorded there already and will
//! not be recorded there again. On an end that has taken a value it is
//! there so that the parts of that value have pending what the relation will
//! bring them when it is handed down. On an end that has not, it is there so
//! that the vertex is not decided before the value it is to read has come.
//! The pending kinds of a vertex count the holds placed on it for
//! relations; its due kinds do not.
//!
//! # Operation
//!
//! `due` computes the kinds due at every vertex.
//!
//! # What holds
//!
//! 1. `of` of what `due` returns gives, for a vertex, the kinds that were
//!    due at it when `due` was called. Two vertices that had become one
//!    vertex have the same.
//! 2. `due` changes nothing.
//!
//! # Panics
//!
//! For some vertex, the kinds pending at it are not the kinds due at it
//! together with the kinds of the holds placed on it for relations; or a
//! relation that is recorded has an end that has taken a value; or a
//! relation that is holding does not have exactly one end that has taken a
//! value.

use crate::domain::{Domain, End};
use crate::graph::rule::Stage;
use crate::graph::store::{Life, RelationId, RuleId, Store, Vertex};
use crate::structure::pending::Kinds;
use acvus_utils::LocalIdOps;

/// The kinds due at every vertex, as they were when `due` was called.
pub struct Due {
    /// By the index of the vertex.
    kinds: Vec<Kinds>,
}

impl Due {
    /// The kinds that were due at `vertex`.
    pub fn of(&self, vertex: Vertex) -> Kinds {
        self.kinds[vertex.to_raw()]
    }
}

impl<D> Store<D>
where
    D: Domain,
{
    /// The kinds due at every vertex.
    ///
    /// # Panics
    /// The kinds pending at a vertex are not those due at it together
    /// with those of the holds placed on it for relations.
    pub fn due(&self) -> Due {
        let count = self.vertex_count();
        let mut due = vec![Kinds::NONE; count];
        for index in 0..self.rule_count() {
            let rule = RuleId::from_raw(index);
            if !matches!(self.stage(rule), Stage::Deferred | Stage::Firing) {
                continue;
            }
            for (operand, role, _) in self.operands(rule) {
                let at = self.named(operand).to_raw();
                due[at] = due[at].with(role);
            }
        }
        for (above, below, table) in self.pending.steps() {
            let at = below.to_raw();
            due[at] = due[at].with(table.image(self.pending.of(above)));
        }

        let mut for_relations = vec![Kinds::NONE; count];
        for index in 0..self.relation_count() {
            let relation = RelationId::from_raw(index);
            let (source, target) = self.ends(relation);
            let decided = (
                self.decision(source).is_some(),
                self.decision(target).is_some(),
            );
            // The ends of the relation a hold is placed on for it.
            let held: &[End] = match (self.life(relation), decided) {
                (Life::HandedDown | Life::Trivial, _) => continue,
                (Life::Recorded { .. }, (false, false)) => &[End::Source, End::Target],
                (Life::Holding(_), (true, false)) => &[End::Source],
                (Life::Holding(_), (false, true)) => &[End::Target],
                (Life::Recorded { .. }, _) => {
                    panic!("no end of a relation that is recorded has taken a value")
                }
                (Life::Holding(_), _) => {
                    panic!("exactly one end of a relation that is holding has taken a value")
                }
            };
            for &end in held {
                let vertex = match end {
                    End::Source => source,
                    End::Target => target,
                };
                let at = self.named(vertex).to_raw();
                for_relations[at] = for_relations[at].with(D::brings(self.relation(relation), end));
            }
        }

        for index in 0..count {
            let vertex = Vertex::from_raw(index);
            let named = self.named(vertex);
            if named == vertex {
                assert!(
                    self.pending(vertex) == due[index].with(for_relations[index]),
                    "what is pending at a vertex is what is due at it and what relations hold at it"
                );
            }
        }
        for index in 0..count {
            let named = self.named(Vertex::from_raw(index));
            due[index] = due[named.to_raw()];
        }
        Due { kinds: due }
    }
}

#[cfg(test)]
mod tests {
    use crate::graph::store::Store;
    use crate::graph::toy::{CAST, Flow, Idle, LOWER, Mode, SAME, Toy, UPPER, Value};
    use crate::structure::pending::Kinds;

    #[test]
    fn the_roles_of_the_rules_that_are_still_to_act_are_due() {
        let mut store = Store::<Toy>::new();
        let (vertex, other) = (store.add_vertex(0), store.add_vertex(0));
        let first = store.defer_rule(Idle(1), vec![(vertex, LOWER), (other, CAST)]);
        let second = store.defer_rule(Idle(2), vec![(vertex, UPPER)]);
        assert_eq!(store.due().of(vertex), LOWER.with(UPPER));
        assert_eq!(store.due().of(other), CAST);
        store.fire_rule(&Toy, first, Vec::new());
        assert_eq!(store.due().of(vertex), UPPER);
        assert_eq!(store.due().of(other), Kinds::NONE);
        store.begin_firing(second);
        assert_eq!(store.due().of(vertex), UPPER);
        store.end_firing();
        assert_eq!(store.due().of(vertex), Kinds::NONE);
    }

    #[test]
    fn what_is_pending_at_a_value_is_due_at_its_part_through_the_table() {
        let mut store = Store::<Toy>::new();
        let part = store.add_vertex(0);
        let exclusive =
            store.add_valued_vertex(&Toy, Value::Reference(Mode::Exclusive), vec![(0, part)]);
        let target = store.add_vertex(0);
        // The labelled relation waits at the reference for its target. To the
        // reference itself nothing more is to be recorded; to its part, what
        // the table gives for what the labelled relation brought.
        store.relate(&Toy, exclusive, Flow, target);
        assert_eq!(store.pending(exclusive), UPPER);
        assert_eq!(store.due().of(exclusive), Kinds::NONE);
        assert_eq!(store.due().of(part), UPPER.with(SAME));
        // A rule at the value is due at the value and, through the table, at
        // the part.
        store.defer_rule(Idle(1), vec![(exclusive, LOWER)]);
        assert_eq!(store.due().of(exclusive), LOWER);
        assert_eq!(store.due().of(part), UPPER.with(SAME));
    }

    #[test]
    fn two_vertices_that_are_one_have_the_same_due() {
        let mut store = Store::<Toy>::new();
        let (left, right) = (store.add_vertex(0), store.add_vertex(0));
        store.relate_same(&Toy, left, right);
        store.defer_rule(Idle(1), vec![(right, LOWER)]);
        store.merge_vertices(left, right);
        assert_eq!(store.due().of(left), LOWER);
        assert_eq!(store.due().of(right), LOWER);
    }
}

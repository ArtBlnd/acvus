//! Relations: recording them, and keeping each where the states of its two
//! ends put it.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided*, or it
//!   has *taken a value*. Two undecided vertices can become *one vertex*.
//! - A *relation* between two vertices, its *ends*, is *labelled*, going from
//!   one to the other and carrying a label, or says that the two are the
//!   same.
//! - A relation *brings* to each of its ends the kinds the domain gives for it
//!   and that end. Every kind has a *nature*, declared by the domain: a
//!   level at which it is read, or none; whether it shares a constructor; and
//!   whether it contracts.
//! - A relation *shares a constructor* when it brings to its ends a kind
//!   that does. The ends of such a relation are told to have one
//!   constructor.
//! - A relation *asks nothing of* a vertex that is both its ends when every
//!   kind it brings to either end, and that is read at some level,
//!   contracts.
//! - A *hold* says that something of some kinds may still be brought to a
//!   vertex. What a relation brings to one of its ends has not all been
//!   brought there while its other end is undecided: the value that end
//!   will take has not come.
//! - To *hand down* a relation between two values is to replace it by what
//!   the domain answers for it.
//! - The *life* of a relation is one of: *recorded*, with two holds;
//!   *holding*, with one hold; *handed down*; *trivial*.
//!
//! # Operations
//!
//! - `relate` records a labelled relation, and `relate_same` records two
//!   vertices being the same.
//! - `place_relation` moves one relation to where the table below puts it.
//!   It is called when one of its ends takes a value and when its ends
//!   become one vertex. A relation that is recorded is put there at once.
//!
//! # Where a relation is put
//!
//! The first line that applies decides.
//!
//! | The ends                                 | Life        |
//! |------------------------------------------|-------------|
//! | are one vertex, of which it asks nothing | trivial     |
//! | both have taken values                   | handed down |
//! | exactly one has taken a value            | holding     |
//! | both are undecided                       | recorded    |
//!
//! In the last three lines the two ends may be one vertex.
//!
//! # What holds
//!
//! 1. What a relation was recorded with never changes. Its ends are
//!    recorded as the vertices that stood for their blocks when it was
//!    recorded.
//! 2. A life never goes back: from recorded to any other, from holding to
//!    handed down or trivial, and from those two nowhere.
//! 3. When an operation of this folder returns, the life of every relation
//!    is the one the table puts it at.
//! 4. When an operation of this folder returns, a relation has a live hold
//!    on one of its ends exactly when it is not trivial and its other end is
//!    undecided, and that hold has the kinds the relation brings to the end
//!    it is on. So a recorded relation has two live holds, a holding relation
//!    one, on its end that has taken a value, and a relation that was handed
//!    down or is trivial none. The hold of a holding relation that was
//!    recorded before is the one it had on that end while it was recorded.
//!    No other hold is placed for a relation.
//! 5. Recording a relation cannot fail, and no relation is ever given up:
//!    every relation that is recorded is handed down once both its ends
//!    have taken values, unless it has become trivial. Whether the values
//!    at its ends can stand in the relation is not looked at here.
//! 6. For every relation that shares a constructor, the two ends were told
//!    to have one constructor when it was recorded.
//! 7. A relation whose ends are one vertex, and that asks something of it,
//!    is not trivial: the vertex goes on reading a relation whose other end
//!    is itself.
//! 8. A relation of being the same that is recorded between two undecided
//!    vertices is put, once, among those to be taken.
//!
//! # Panics
//!
//! A relation is recorded that brings a kind that shares a constructor to
//! one of its ends and none to the other.
//!
//! Statements 3 and 4 are checked by a test that applies random operations
//! of this folder and after each one computes, for every relation, the line
//! of the table from the states of its ends.

use crate::declared;
use crate::domain::{Domain, End, Relation};
use crate::graph::store::{HoldId, Life, RelationId, Store, Vertex, Waiter};

impl<D> Store<D>
where
    D: Domain,
{
    /// Records a labelled relation with `label` from `source` to `target`.
    pub fn relate(
        &mut self,
        domain: &D,
        source: Vertex,
        label: D::Label,
        target: Vertex,
    ) -> RelationId {
        let relation = self.record_relation(source, target, Relation::Labelled(label));
        self.hand_down_all(domain);
        relation
    }

    /// Records `left` and `right` being the same.
    pub fn relate_same(&mut self, domain: &D, left: Vertex, right: Vertex) -> RelationId {
        let relation = self.record_relation(left, right, Relation::Same);
        self.hand_down_all(domain);
        relation
    }

    /// Records `relation` between `source` and `target` and places it. It hands
    /// nothing down.
    pub(super) fn record_relation(
        &mut self,
        source: Vertex,
        target: Vertex,
        relation: Relation<D::Label>,
    ) -> RelationId {
        let source = self.named(source);
        let target = self.named(target);
        self.check_recorded(source, D::brings(relation, End::Source));
        self.check_recorded(target, D::brings(relation, End::Target));
        let id = self.relations.relate(source, target, relation);

        if declared::shares::<D>(relation) {
            self.share_constructor(source, target);
        }
        // Where an end is undecided, the relation waits for its decision.
        for end in [source, target] {
            self.wait_for_decision(end, Waiter::Relation(id));
        }
        let both_undecided = self.decision(source).is_none() && self.decision(target).is_none();
        if matches!(relation, Relation::Same) && both_undecided && source != target {
            self.sames.push(id);
        }
        let life = self.first_life(id, source, target, relation);
        let key = self.lives.push(life);
        assert!(key == id, "a relation and its life have one key");
        id
    }

    /// Where the states of its ends put `relation`, which was just recorded
    /// as `id` between `source` and `target` and has no hold yet. Places the
    /// holds it has there.
    fn first_life(
        &mut self,
        id: RelationId,
        source: Vertex,
        target: Vertex,
        relation: Relation<D::Label>,
    ) -> Life {
        if source == target && declared::asks_nothing_of_itself::<D>(relation) {
            return Life::Trivial;
        }
        let on_source = D::brings(relation, End::Source);
        let on_target = D::brings(relation, End::Target);
        let decided = (
            self.decision(source).is_some(),
            self.decision(target).is_some(),
        );
        match decided {
            (true, true) => {
                self.to_hand_down.push((id, None));
                Life::HandedDown
            }
            (true, false) => Life::Holding(self.pending.hold(source, on_source)),
            (false, true) => Life::Holding(self.pending.hold(target, on_target)),
            (false, false) => Life::Recorded {
                source: self.pending.hold(source, on_source),
                target: self.pending.hold(target, on_target),
            },
        }
    }

    /// Releases a hold placed for a relation, if one is given, and notes the
    /// vertices that have less that may be brought to them.
    pub(super) fn release_hold(&mut self, held: Option<HoldId>) {
        let Some(hold) = held else {
            return;
        };
        let mut no_longer = Vec::new();
        self.pending.release(hold, &mut no_longer);
        self.touched
            .extend(no_longer.into_iter().map(|(vertex, _)| vertex));
    }

    /// Moves `relation` to where the states of its ends put it.
    pub(super) fn place_relation(&mut self, relation: RelationId) {
        let life = self.lives[relation];
        if matches!(life, Life::HandedDown | Life::Trivial) {
            return;
        }
        let kept = self.relations.get(relation);
        let recorded = kept.payload;
        let (source, target) = (kept.source, kept.target);
        let source = self.named(source);
        let target = self.named(target);

        if source == target && declared::asks_nothing_of_itself::<D>(recorded) {
            match life {
                Life::Recorded {
                    source: on_source,
                    target: on_target,
                } => {
                    self.release_hold(Some(on_source));
                    self.release_hold(Some(on_target));
                }
                Life::Holding(hold) => self.release_hold(Some(hold)),
                Life::HandedDown | Life::Trivial => {
                    unreachable!("a relation that was handed down or is trivial is left as it is")
                }
            }
            self.lives[relation] = Life::Trivial;
            return;
        }
        let decided = (
            self.decision(source).is_some(),
            self.decision(target).is_some(),
        );
        let next = match (life, decided) {
            (Life::Recorded { .. }, (false, false))
            | (Life::Holding(_), (true, false) | (false, true)) => return,
            // The value at one end has come: what the relation brings to the
            // other end is no longer held there, and the hold on the end
            // that took the value stays, for the sake of its parts.
            (
                Life::Recorded {
                    source: on_source,
                    target: on_target,
                },
                (true, false),
            ) => {
                self.release_hold(Some(on_target));
                Life::Holding(on_source)
            }
            (
                Life::Recorded {
                    source: on_source,
                    target: on_target,
                },
                (false, true),
            ) => {
                self.release_hold(Some(on_source));
                Life::Holding(on_target)
            }
            // Both ends took a value at once: they are one vertex.
            (
                Life::Recorded {
                    source: on_source,
                    target: on_target,
                },
                (true, true),
            ) => {
                self.release_hold(Some(on_source));
                self.release_hold(Some(on_target));
                self.to_hand_down.push((relation, None));
                Life::HandedDown
            }
            (Life::Holding(hold), (true, true)) => {
                self.to_hand_down.push((relation, Some(hold)));
                Life::HandedDown
            }
            (Life::Holding(_), (false, false)) => {
                unreachable!("a vertex that has taken a value keeps it")
            }
            (Life::HandedDown | Life::Trivial, _) => {
                unreachable!("a relation that was handed down or is trivial is left as it is")
            }
        };
        self.lives[relation] = next;
    }
}

#[cfg(test)]
mod tests {
    use crate::domain::Handed;
    use crate::domain::{Declared, End, Values};
    use crate::graph::ask::{Ask, Asked, Fact};
    use crate::graph::rule::Stage;
    use crate::graph::store::{HoldId, Life, RelationId, RuleId, Store, Vertex};
    use crate::graph::toy::{Cast, Flow, Idle, LOWER, Mode, SAME, Toy, UPPER, Value};
    use crate::sample::Sample;
    use crate::structure::pending::Kinds;
    use acvus_utils::LocalIdOps;

    const VALUES: [Value; 6] = [
        Value::Unit,
        Value::Number,
        Value::Pair,
        Value::Boxed,
        Value::Reference(Mode::Exclusive),
        Value::Reference(Mode::Shared),
    ];

    /// Where the table puts a relation, with the holds it has there, each as
    /// the vertex it is on and its kinds: for recorded, the one on its source
    /// and the one on its target; for holding, the one on the end that has
    /// taken a value.
    #[derive(PartialEq, Debug)]
    enum Put {
        Recorded((Vertex, Kinds), (Vertex, Kinds)),
        Holding(Vertex, Kinds),
        HandedDown,
        Trivial,
    }

    fn put(store: &mut Store<Toy>, relation: RelationId) -> Put {
        let (source, target) = store.ends(relation);
        let recorded = store.relation(relation);
        let (source, target) = (store.named(source), store.named(target));
        if source == target && crate::declared::asks_nothing_of_itself::<Toy>(recorded) {
            return Put::Trivial;
        }
        match (store.decision(source), store.decision(target)) {
            (Some(_), Some(_)) => Put::HandedDown,
            (Some(_), None) => Put::Holding(source, Toy::brings(recorded, End::Source)),
            (None, Some(_)) => Put::Holding(target, Toy::brings(recorded, End::Target)),
            (None, None) => Put::Recorded(
                (source, Toy::brings(recorded, End::Source)),
                (target, Toy::brings(recorded, End::Target)),
            ),
        }
    }

    /// Checks, of everything recorded so far, what this folder's modules say
    /// holds when an operation returns.
    fn check(store: &mut Store<Toy>, toy: &Toy, vertices: &[Vertex], seed: u64) {
        // Every record keeps a vertex under one and the same key.
        for &vertex in vertices {
            let block = store.named(vertex);
            assert_eq!(store.pending.named(vertex), block, "seed {seed}");
            if vertex != block {
                assert_eq!(store.relations.outgoing(vertex).count(), 0, "seed {seed}");
                assert_eq!(store.relations.incoming(vertex).count(), 0, "seed {seed}");
            }
            // A vertex has contents exactly while it has no decision.
            let undecided = store.contents(vertex).is_some();
            assert_eq!(store.decision(vertex).is_none(), undecided, "seed {seed}");
        }

        // What is pending at a vertex that has not taken a value is what is
        // due at it together with what the recorded relations bring it;
        // computing what is due checks the rest.
        let due = store.due();
        let mut of_recorded = vec![Kinds::NONE; store.vertex_count()];
        for index in 0..store.relation_count() {
            let Put::Recorded(on_source, on_target) = put(store, RelationId::from_raw(index))
            else {
                continue;
            };
            for (vertex, kinds) in [on_source, on_target] {
                of_recorded[vertex.to_raw()] = of_recorded[vertex.to_raw()].with(kinds);
            }
        }
        for &vertex in vertices {
            if store.decision(vertex).is_none() {
                let brought = of_recorded[store.named(vertex).to_raw()];
                assert_eq!(
                    due.of(vertex).with(brought),
                    store.pending(vertex),
                    "seed {seed}"
                );
            }
        }

        // Every relation is where the table puts it, and the holds are those of
        // the recorded and the holding relations.
        let live: Vec<(usize, Vertex, Kinds)> = store
            .pending
            .holds()
            .map(|(hold, vertex, kinds)| (hold.to_raw(), vertex, kinds))
            .collect();
        let mut of_relations = 0;
        for index in 0..store.relation_count() {
            let relation = RelationId::from_raw(index);
            let expected = put(store, relation);
            match (store.life(relation), &expected) {
                (Life::HandedDown, Put::HandedDown) | (Life::Trivial, Put::Trivial) => {}
                (Life::Recorded { source, target }, Put::Recorded(on_source, on_target)) => {
                    of_relations += 2;
                    for (hold, on_end) in [(source, on_source), (target, on_target)] {
                        let placed = live.iter().find(|held| held.0 == hold.to_raw());
                        assert_eq!(
                            placed.map(|held| (held.1, held.2)),
                            Some(*on_end),
                            "seed {seed}"
                        );
                    }
                }
                (Life::Holding(hold), Put::Holding(value, kinds)) => {
                    of_relations += 1;
                    let placed = live.iter().find(|held| held.0 == hold.to_raw());
                    assert_eq!(
                        placed.map(|held| (held.1, held.2)),
                        Some((*value, *kinds)),
                        "seed {seed}"
                    );
                }
                (life, _) => {
                    panic!("seed {seed}: relation {index} is {life:?}, expected {expected:?}")
                }
            }
        }
        // A rule that is deferred or firing has one hold at each operand,
        // with its role there; a rule that is done has none.
        let mut of_rules = 0;
        for index in 0..store.rule_count() {
            let rule = RuleId::from_raw(index);
            let operands: Vec<(Vertex, Kinds, HoldId)> = store.operands(rule).collect();
            let acts = matches!(store.stage(rule), Stage::Deferred | Stage::Firing);
            for (vertex, role, hold) in operands {
                let placed = live.iter().find(|held| held.0 == hold.to_raw());
                let placed = placed.map(|held| (held.1, held.2));
                if acts {
                    of_rules += 1;
                    assert_eq!(placed, Some((store.named(vertex), role)), "seed {seed}");
                } else {
                    assert_eq!(placed, None, "seed {seed}");
                }
            }
        }
        assert_eq!(live.len(), of_relations + of_rules, "seed {seed}");

        // What a handed-down relation was replaced by is recorded.
        for index in 0..store.relation_count() {
            let relation = RelationId::from_raw(index);
            if store.life(relation) != Life::HandedDown {
                continue;
            }
            let (source, target) = store.ends(relation);
            let above = store.relation(relation);
            let (Some(source_entry), Some(target_entry)) =
                (store.decision(source), store.decision(target))
            else {
                panic!("seed {seed}: a handed-down relation has two values for ends");
            };
            let (of_source, of_target) = (*store.value(source_entry), *store.value(target_entry));
            let handed = toy.hand_down(above, &of_source, &of_target);
            for part in handed {
                let Handed::Between {
                    source: at_source,
                    target: at_target,
                    relation: below_relation,
                } = part
                else {
                    continue;
                };
                let at = |entry, position: u8| {
                    let parts = store.parts_of(entry);
                    let found = parts.iter().find(|(held, _)| *held == position);
                    found.map(|&(_, part)| part)
                };
                let (Some(source_part), Some(target_part)) =
                    (at(source_entry, at_source), at(target_entry, at_target))
                else {
                    panic!("seed {seed}: a relation was handed down to parts that were not made");
                };
                let between = (store.named(source_part), store.named(target_part));
                let recorded = (0..store.relation_count())
                    .map(RelationId::from_raw)
                    .any(|below| {
                        let (below_source, below_target) = store.ends(below);
                        let ends = (store.named(below_source), store.named(below_target));
                        ends == between && store.relation(below) == below_relation
                    });
                assert!(
                    recorded,
                    "seed {seed}: what replaces relation {index} is recorded"
                );
            }
        }

        // No sequence of steps returns to the vertex it left.
        let steps: Vec<(Vertex, Vertex)> = store
            .pending
            .steps()
            .map(|(above, below, _)| (above, below))
            .collect();
        for &(start, _) in &steps {
            let mut seen: Vec<Vertex> = Vec::new();
            let mut work: Vec<Vertex> = vec![start];
            while let Some(at) = work.pop() {
                for &(above, below) in &steps {
                    if above != at {
                        continue;
                    }
                    assert_ne!(below, start, "seed {seed}: steps return to a vertex");
                    if !seen.contains(&below) {
                        seen.push(below);
                        work.push(below);
                    }
                }
            }
        }
    }

    #[test]
    fn every_relation_is_where_the_table_puts_it_after_every_operation() {
        for seed in 0..400 {
            let mut sample = Sample::new(seed);
            let toy = Toy;
            let mut store = Store::<Toy>::new();
            let mut vertices: Vec<Vertex> = Vec::new();
            for step in 0..50u32 {
                let choice = sample.below(15);
                if vertices.is_empty() || choice <= 1 {
                    vertices.push(store.add_vertex(step));
                } else if choice <= 3 {
                    let value = VALUES[sample.below(VALUES.len())];
                    let mut parts = Vec::new();
                    for position in 0..2u8 {
                        if toy.position(&value, &position).is_some() && sample.one_in(2) {
                            parts.push((position, vertices[sample.below(vertices.len())]));
                        }
                    }
                    vertices.push(store.add_valued_vertex(&toy, value, parts));
                } else if choice <= 5 {
                    let (source, target) =
                        (sample.below(vertices.len()), sample.below(vertices.len()));
                    let label = if sample.one_in(4) { Cast } else { Flow };
                    store.relate(&toy, vertices[source], label, vertices[target]);
                } else if choice == 6 {
                    let (left, right) =
                        (sample.below(vertices.len()), sample.below(vertices.len()));
                    store.relate_same(&toy, vertices[left], vertices[right]);
                } else if choice <= 8 {
                    let vertex = vertices[sample.below(vertices.len())];
                    if store.decision(vertex).is_some() {
                        continue;
                    }
                    // Any value: what is recorded does not judge whether it
                    // fits what the vertex was told to share.
                    let value = VALUES[sample.below(VALUES.len())];
                    store.record_value(&toy, vertex, value);
                } else if choice == 9 {
                    for relation in store.take_sames() {
                        let (left, right) = store.ends(relation);
                        let open =
                            store.decision(left).is_none() && store.decision(right).is_none();
                        if open && matches!(store.life(relation), Life::Recorded { .. }) {
                            store.merge_vertices(left, right);
                        }
                    }
                } else if choice == 10 {
                    let vertex = vertices[sample.below(vertices.len())];
                    let position = u8::try_from(sample.below(2)).expect("a number below 2 is a u8");
                    if store.decision(vertex).is_some() {
                        store.part(&toy, vertex, position);
                    }
                } else if choice == 11 {
                    let operands = (0..1 + sample.below(2))
                        .map(|_| {
                            let role = [LOWER, UPPER, SAME]
                                .into_iter()
                                .filter(|_| sample.one_in(2))
                                .fold(Kinds::NONE, Kinds::with);
                            (vertices[sample.below(vertices.len())], role)
                        })
                        .collect();
                    store.defer_rule(Idle(step), operands);
                } else {
                    let deferred: Vec<RuleId> = (0..store.rule_count())
                        .map(RuleId::from_raw)
                        .filter(|&rule| store.stage(rule) == Stage::Deferred)
                        .collect();
                    if deferred.is_empty() {
                        continue;
                    }
                    let rule = deferred[sample.below(deferred.len())];
                    let operands: Vec<(Vertex, Kinds)> = store
                        .operands(rule)
                        .map(|(vertex, role, _)| (vertex, role))
                        .collect();
                    let has = |role: Kinds, kinds: Kinds| kinds.without(role).is_empty();
                    if choice == 12 {
                        store.fire_rule(&toy, rule, Vec::new());
                    } else if choice == 13 {
                        // A firing that keeps within its roles: labelled relations between
                        // operands whose roles allow them, a labelled relation with a new
                        // vertex, and a rule deferred with no more than its roles.
                        store.begin_firing(rule);
                        for &(source, source_role) in &operands {
                            for &(target, target_role) in &operands {
                                let allowed = has(source_role, UPPER) && has(target_role, LOWER);
                                if allowed && sample.one_in(2) {
                                    store.relate(&toy, source, Flow, target);
                                }
                            }
                        }
                        let (operand, role) = operands[0];
                        if sample.one_in(2) {
                            let made = store.add_vertex(step);
                            if has(role, UPPER) {
                                store.relate(&toy, operand, Flow, made);
                            } else if has(role, LOWER) {
                                store.relate(&toy, made, Flow, operand);
                            }
                        }
                        if sample.one_in(2) {
                            let handed_on = operands
                                .iter()
                                .map(|&(vertex, role)| {
                                    (vertex, if sample.one_in(2) { role } else { Kinds::NONE })
                                })
                                .collect();
                            store.defer_rule(Idle(step), handed_on);
                        }
                        store.end_firing();
                    } else {
                        let path = if sample.one_in(2) { vec![] } else { vec![0u8] };
                        let fact = if sample.one_in(2) {
                            Fact::SharedConstructor
                        } else {
                            Fact::Decision
                        };
                        let question = Ask {
                            operand: sample.below(operands.len()),
                            path,
                            fact,
                        };
                        if store
                            .answered(rule)
                            .iter()
                            .any(|(asked, _)| *asked == question)
                        {
                            continue;
                        }
                        if let Asked::Found(found) = store.answer_or_wait(&toy, rule, &question) {
                            assert_eq!(
                                store.answered(rule).last(),
                                Some(&(question, found)),
                                "seed {seed}"
                            );
                        }
                    }
                }
                // Parts made while handing down and asking are vertices too.
                while vertices.len() < store.vertex_count() {
                    vertices.push(Vertex::from_raw(vertices.len()));
                }
                check(&mut store, &toy, &vertices, seed);
            }
        }
    }

    #[test]
    fn a_relation_between_two_exclusive_references_makes_their_parts_the_same() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let (left_part, right_part) = (store.add_vertex(1), store.add_vertex(2));
        let exclusive = Value::Reference(Mode::Exclusive);
        let left = store.add_valued_vertex(&toy, exclusive, vec![(0, left_part)]);
        let right = store.add_valued_vertex(&toy, exclusive, vec![(0, right_part)]);
        let above = store.relate(&toy, left, Flow, right);
        assert_eq!(store.life(above), Life::HandedDown);
        let sames = store.take_sames();
        let [below] = sames.as_slice() else {
            panic!("one relation of being the same was recorded between the parts");
        };
        assert_eq!(store.ends(*below), (left_part, right_part));
        let kept = store
            .merge_vertices(left_part, right_part)
            .expect("the two were two");
        let Some(contents) = store.contents(kept) else {
            panic!("two undecided vertices are one undecided vertex");
        };
        let mut contents = contents.to_vec();
        contents.sort_unstable();
        assert_eq!(contents, [1, 2]);
        assert_eq!(store.life(*below), Life::Trivial);
    }

    #[test]
    fn a_relation_that_asks_something_of_the_one_vertex_its_ends_became_stays() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let (vertex, cast) = (store.add_vertex(0), store.add_vertex(0));
        let asks_something = store.relate(&toy, vertex, Cast, cast);
        let asks_nothing = store.relate(&toy, vertex, Flow, cast);
        store.relate_same(&toy, vertex, cast);
        store.merge_vertices(vertex, cast);
        assert_eq!(store.life(asks_nothing), Life::Trivial);
        assert!(matches!(store.life(asks_something), Life::Recorded { .. }));
        // It goes where the state of its one end puts it.
        store.record_value(&toy, vertex, Value::Number);
        assert_eq!(store.life(asks_something), Life::HandedDown);
    }

    #[test]
    fn a_relation_recorded_from_a_vertex_to_itself_is_trivial_only_if_it_asks_nothing() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let vertex = store.add_vertex(0);
        let asks_nothing = store.relate(&toy, vertex, Flow, vertex);
        let asks_something = store.relate(&toy, vertex, Cast, vertex);
        assert_eq!(store.life(asks_nothing), Life::Trivial);
        assert!(matches!(store.life(asks_something), Life::Recorded { .. }));
    }
}

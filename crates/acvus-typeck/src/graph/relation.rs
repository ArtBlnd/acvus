//! Relations: recording them, and keeping each where the states of its two ends
//! put it.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided*,
//!   or it has *taken a value*, or it was *refused*. Two undecided vertices can
//!   become *one vertex*.
//! - A *relation* between two vertices, its *ends*, is *labelled*, going from
//!   one to the other and carrying a label, or says that the two are the
//!   same. It is recorded with an *origin*.
//! - A relation *brings* to each of its ends the kinds the domain gives for it
//!   and that end. Every kind has a *nature*, declared by the domain: a
//!   level at which it is read, or none; whether it shares a constructor; and
//!   whether it contracts.
//! - A relation *shares a constructor* when it brings to its ends a kind that
//!   does. The ends of such a relation must have one constructor; they *clash* when
//!   they are known to have two.
//! - A relation *asks nothing of* a vertex that is both its ends when every
//!   kind it brings to either end, and that is read at some level,
//!   contracts.
//! - A *hold* says that something of some kinds may still be brought to a
//!   vertex.
//! - A refusal is *met* when it is put, with the origins that led to it,
//!   among the refusals that are kept until they are taken.
//! - To *hand down* a relation between two values is to replace it by relations
//!   between their parts.
//! - The *life* of a relation is one of: *recorded*; *holding*, with one hold;
//!   *handed down*; *dropped*.
//!
//! # Operations
//!
//! - `relate` records a labelled relation, and `relate_same` records two vertices being the
//!   same.
//! - `place_relation` moves one relation to where the table below puts it. It is called
//!   when a relation is recorded, when one of its ends takes a value or is
//!   refused, and when its ends become one vertex.
//!
//! # Where a relation is put
//!
//! The first line that applies decides.
//!
//! | The ends                                 | Life        |
//! |------------------------------------------|-------------|
//! | clashed when the relation was recorded   | dropped     |
//! | are one vertex, of which it asks nothing | dropped     |
//! | one of them was refused                  | dropped     |
//! | both have taken values                   | handed down |
//! | exactly one has taken a value            | holding     |
//! | both are undecided                       | recorded    |
//!
//! In the last four lines the two ends may be one vertex.
//!
//! # What holds
//!
//! 1. What a relation was recorded with never changes. Its ends are recorded as
//!    the vertices that stood for their blocks when it was recorded.
//! 2. A life never goes back: from recorded to any other, from holding to
//!    handed down or dropped, and from those two nowhere.
//! 3. When an operation of this folder returns, the life of every relation is
//!    the one the table puts it at.
//! 4. A holding relation has one live hold, placed on its end that has taken a
//!    value, with the kinds the relation brings to that end. No other hold is
//!    placed for a relation, and the hold of a relation is released when the relation
//!    leaves holding.
//! 5. For every relation that shares a constructor, the two ends were told to have
//!    one constructor when it was recorded. A relation whose ends clashed then is
//!    dropped, and the refusal of the clash was met once.
//! 6. A relation whose ends are one vertex, and that asks something of it,
//!    is not dropped for that: the vertex goes on reading a relation whose
//!    other end is itself. No refusal is met for it here.
//! 7. A relation of being the same that is recorded between two undecided vertices
//!    is put, once, among those to be taken.
//!
//! # Panics
//!
//! A relation is recorded that brings a kind that shares a constructor to one of
//! its ends and none to the other.
//!
//! Statements 3 and 4 are checked by a test that applies random operations
//! of this folder and after each one computes, for every relation, the line of
//! the table from the states of its ends.

use crate::declared;
use crate::domain::{Domain, End, Relation};
use crate::graph::share::Sharing;
use crate::graph::store::{Decision, HoldId, Life, Recorded, RelationId, Store, Vertex, Waiter};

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
        origin: D::Origin,
    ) -> RelationId {
        let relation = self.record_relation(source, target, Relation::Labelled(label), origin);
        self.hand_down_all(domain);
        relation
    }

    /// Records `left` and `right` being the same.
    pub fn relate_same(
        &mut self,
        domain: &D,
        left: Vertex,
        right: Vertex,
        origin: D::Origin,
    ) -> RelationId {
        let relation = self.record_relation(left, right, Relation::Same, origin);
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
        origin: D::Origin,
    ) -> RelationId {
        let source = self.blocks.representative(source);
        let target = self.blocks.representative(target);
        self.check_recorded(source, D::brings(relation, End::Source));
        self.check_recorded(target, D::brings(relation, End::Target));
        let id = self
            .relations
            .relate(source, target, Recorded { relation, origin });
        let life = self.lives.push(Life::Recorded);
        assert!(life == id, "a relation and its life have one key");

        let shares = declared::shares::<D>(relation);
        if shares && self.share_constructor(source, target, origin) == Sharing::Clash {
            self.lives[id] = Life::Dropped;
            return id;
        }
        // Where an end is undecided, the relation waits for its decision.
        for end in [source, target] {
            self.decisions.wait(end, Waiter::Relation(id));
        }
        let both_open = self.decision(source).is_none() && self.decision(target).is_none();
        if matches!(relation, Relation::Same) && both_open && source != target {
            self.sames.push(id);
        }
        self.place_relation(id);
        id
    }

    /// Releases the hold of a relation that leaves holding, and notes the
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
        let held = match self.lives[relation] {
            Life::HandedDown | Life::Dropped => return,
            Life::Holding(hold) => Some(hold),
            Life::Recorded => None,
        };
        let kept = self.relations.get(relation);
        let recorded = kept.payload.relation;
        let (source, target) = (kept.source, kept.target);
        let source = self.blocks.representative(source);
        let target = self.blocks.representative(target);

        if source == target && declared::asks_nothing_of_itself::<D>(recorded) {
            self.release_hold(held);
            self.lives[relation] = Life::Dropped;
            return;
        }
        match (self.decision(source), self.decision(target)) {
            (Some(Decision::Refused), _) | (_, Some(Decision::Refused)) => {
                self.release_hold(held);
                self.lives[relation] = Life::Dropped;
                self.touched.extend([source, target]);
            }
            (Some(Decision::Value(_)), Some(Decision::Value(_))) => {
                self.lives[relation] = Life::HandedDown;
                self.to_hand_down.push((relation, held));
            }
            (Some(Decision::Value(_)), None) | (None, Some(Decision::Value(_))) => {
                if held.is_some() {
                    return;
                }
                let (value, end) = if self.decision(source).is_some() {
                    (source, End::Source)
                } else {
                    (target, End::Target)
                };
                let hold = self.pending.hold(value, D::brings(recorded, end));
                self.lives[relation] = Life::Holding(hold);
            }
            (None, None) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::domain::{Declared, End, Values};
    use crate::graph::ask::{Ask, Asked, Fact};
    use crate::graph::rule::Stage;
    use crate::graph::store::{
        Cause, Decision, HoldId, Life, RelationId, RuleId, Shared, Store, Vertex,
    };
    use crate::graph::toy::{Cast, Flow, Idle, LOWER, Mode, SAME, Toy, UPPER, Value};
    use crate::sample::Sample;
    use crate::structure::pending::Kinds;
    use crate::structure::states::State;
    use acvus_utils::LocalIdOps;

    const VALUES: [Value; 6] = [
        Value::Unit,
        Value::Number,
        Value::Pair,
        Value::Boxed,
        Value::Reference(Mode::Exclusive),
        Value::Reference(Mode::Shared),
    ];

    /// Where the table puts a relation; for holding, the end that has taken a
    /// value and the kinds the relation brings to it.
    #[derive(PartialEq, Debug)]
    enum Put {
        Recorded,
        Holding(Vertex, Kinds),
        HandedDown,
        Dropped,
    }

    fn put(store: &mut Store<Toy>, relation: RelationId) -> Put {
        let (source, target) = store.ends(relation);
        let recorded = store.relation(relation).relation;
        if crate::declared::shares::<Toy>(recorded)
            && let (Some(Shared::Has(of_source)), Some(Shared::Has(of_target))) = (
                store.shared_constructor(source),
                store.shared_constructor(target),
            )
            && of_source != of_target
        {
            return Put::Dropped;
        }
        let (source, target) = (store.block(source), store.block(target));
        if source == target && crate::declared::asks_nothing_of_itself::<Toy>(recorded) {
            return Put::Dropped;
        }
        match (store.decision(source), store.decision(target)) {
            (Some(Decision::Refused), _) | (_, Some(Decision::Refused)) => Put::Dropped,
            (Some(Decision::Value(_)), Some(Decision::Value(_))) => Put::HandedDown,
            (Some(Decision::Value(_)), None) => {
                Put::Holding(source, Toy::brings(recorded, End::Source))
            }
            (None, Some(Decision::Value(_))) => {
                Put::Holding(target, Toy::brings(recorded, End::Target))
            }
            (None, None) => Put::Recorded,
        }
    }

    /// Checks, of everything recorded so far, what this folder's modules say
    /// holds when an operation returns.
    fn check(store: &mut Store<Toy>, toy: &Toy, vertices: &[Vertex], seed: u64) {
        // Every record keeps a vertex under one and the same key.
        for &vertex in vertices {
            let block = store.block(vertex);
            assert_eq!(store.states.named(vertex), block, "seed {seed}");
            assert_eq!(store.decisions.named(vertex), block, "seed {seed}");
            assert_eq!(store.pending.named(vertex), block, "seed {seed}");
            if vertex != block {
                assert_eq!(store.relations.outgoing(vertex).count(), 0, "seed {seed}");
                assert_eq!(store.relations.incoming(vertex).count(), 0, "seed {seed}");
            }
            // The state and the record of decisions say the same.
            let decided = match store.state(vertex) {
                State::Open(_) => None,
                State::Settled(decision) => Some(decision),
            };
            assert_eq!(store.decision(vertex), decided, "seed {seed}");
        }

        // What is due at a vertex that has not taken a value is what is
        // pending at it; computing it checks the rest.
        let due = store.due();
        for &vertex in vertices {
            if !matches!(store.decision(vertex), Some(Decision::Value(_))) {
                assert_eq!(due.of(vertex), store.pending(vertex), "seed {seed}");
            }
        }

        // Every relation is where the table puts it, and the holds are those of
        // the holding relations.
        let live: Vec<(usize, Vertex, Kinds)> = store
            .pending
            .holds()
            .map(|(hold, vertex, kinds)| (hold.to_raw(), vertex, kinds))
            .collect();
        let mut holding = 0;
        for index in 0..store.relation_count() {
            let relation = RelationId::from_raw(index);
            let expected = put(store, relation);
            match (store.life(relation), &expected) {
                (Life::Recorded, Put::Recorded)
                | (Life::HandedDown, Put::HandedDown)
                | (Life::Dropped, Put::Dropped) => {}
                (Life::Holding(hold), Put::Holding(value, kinds)) => {
                    holding += 1;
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
        // with its role there; a rule that is done or failed has none.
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
                    assert_eq!(placed, Some((store.block(vertex), role)), "seed {seed}");
                } else {
                    assert_eq!(placed, None, "seed {seed}");
                }
            }
        }
        assert_eq!(live.len(), holding + of_rules, "seed {seed}");

        // What failed rules would have brought to a vertex is the union of
        // their roles at the operands that are that vertex.
        for &vertex in vertices {
            let block = store.block(vertex);
            let mut expected = Kinds::NONE;
            for index in 0..store.rule_count() {
                let rule = RuleId::from_raw(index);
                if store.stage(rule) != Stage::Failed {
                    continue;
                }
                let operands: Vec<(Vertex, Kinds, HoldId)> = store.operands(rule).collect();
                for (operand, role, _) in operands {
                    if store.block(operand) == block {
                        expected = expected.with(role);
                    }
                }
            }
            assert_eq!(store.failed(vertex), expected, "seed {seed}");
        }

        // What a handed-down relation was replaced by is recorded, or its
        // refusal was told.
        for index in 0..store.relation_count() {
            let relation = RelationId::from_raw(index);
            if store.life(relation) != Life::HandedDown {
                continue;
            }
            let (source, target) = store.ends(relation);
            let (above, origin) = (
                store.relation(relation).relation,
                store.relation(relation).origin,
            );
            let (Some(Decision::Value(source_entry)), Some(Decision::Value(target_entry))) =
                (store.decision(source), store.decision(target))
            else {
                panic!("seed {seed}: a handed-down relation has two values for ends");
            };
            let (of_source, of_target) = (*store.value(source_entry), *store.value(target_entry));
            let handed = match toy.hand_down(above, &of_source, &of_target) {
                Ok(handed) => handed,
                Err(refusal) => {
                    let told = store.refusals.iter().any(|met| {
                        met.origins == [origin] && met.cause == Cause::Domain(refusal.clone())
                    });
                    assert!(told, "seed {seed}");
                    continue;
                }
            };
            for part in handed {
                let at = |entry, position: u8| {
                    let parts = store.parts_of(entry);
                    let found = parts.iter().find(|(held, _)| *held == position);
                    found.map(|&(_, part)| part)
                };
                let (Some(source_part), Some(target_part)) =
                    (at(source_entry, part.source), at(target_entry, part.target))
                else {
                    panic!("seed {seed}: a relation was handed down to parts that were not made");
                };
                let between = (store.block(source_part), store.block(target_part));
                let recorded = (0..store.relation_count())
                    .map(RelationId::from_raw)
                    .any(|below| {
                        let (below_source, below_target) = store.ends(below);
                        let ends = (store.block(below_source), store.block(below_target));
                        let payload = store.relation(below);
                        ends == between
                            && payload.relation == part.relation
                            && payload.origin == origin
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
                    store.relate(&toy, vertices[source], label, vertices[target], step);
                } else if choice == 6 {
                    let (left, right) =
                        (sample.below(vertices.len()), sample.below(vertices.len()));
                    store.relate_same(&toy, vertices[left], vertices[right], step);
                } else if choice <= 8 {
                    let vertex = vertices[sample.below(vertices.len())];
                    if store.decision(vertex).is_some() {
                        continue;
                    }
                    if sample.one_in(4) {
                        store.record_refused(vertex);
                    } else {
                        // A value of the shared constructor, where that is known.
                        let fitting: Vec<Value> = VALUES
                            .into_iter()
                            .filter(|value| match store.shared_constructor(vertex) {
                                Some(Shared::Has(constructor)) => {
                                    toy.constructor(value) == *constructor
                                }
                                _ => true,
                            })
                            .collect();
                        let value = fitting[sample.below(fitting.len())];
                        store.record_value(&toy, vertex, value);
                    }
                } else if choice == 9 {
                    for relation in store.take_sames() {
                        let (left, right) = store.ends(relation);
                        let open =
                            store.decision(left).is_none() && store.decision(right).is_none();
                        if open && store.life(relation) == Life::Recorded {
                            store.merge_vertices(left, right);
                        }
                    }
                } else if choice == 10 {
                    let vertex = vertices[sample.below(vertices.len())];
                    let position = u8::try_from(sample.below(2)).expect("a number below 2 is a u8");
                    if matches!(store.decision(vertex), Some(Decision::Value(_))) {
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
                        store.fail_rule(rule);
                    } else if choice == 13 {
                        // A firing that keeps within its roles: labelled relations between
                        // operands whose roles allow them, a labelled relation with a new
                        // vertex, and a rule deferred with no more than its roles.
                        store.begin_firing(rule);
                        for &(source, source_role) in &operands {
                            for &(target, target_role) in &operands {
                                let allowed = has(source_role, UPPER) && has(target_role, LOWER);
                                if allowed && sample.one_in(2) {
                                    store.relate(&toy, source, Flow, target, step);
                                }
                            }
                        }
                        let (operand, role) = operands[0];
                        if sample.one_in(2) {
                            let made = store.add_vertex(step);
                            if has(role, UPPER) {
                                store.relate(&toy, operand, Flow, made, step);
                            } else if has(role, LOWER) {
                                store.relate(&toy, made, Flow, operand, step);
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
        let above = store.relate(&toy, left, Flow, right, 7);
        assert_eq!(store.life(above), Life::HandedDown);
        let sames = store.take_sames();
        let [below] = sames.as_slice() else {
            panic!("one relation of being the same was recorded between the parts");
        };
        assert_eq!(store.ends(*below), (left_part, right_part));
        assert_eq!(store.relation(*below).origin, 7);
        let kept = store
            .merge_vertices(left_part, right_part)
            .expect("the two were two");
        let State::Open(contents) = store.state(kept) else {
            panic!("two undecided vertices are one undecided vertex");
        };
        let mut contents = contents.to_vec();
        contents.sort_unstable();
        assert_eq!(contents, [1, 2]);
        assert_eq!(store.life(*below), Life::Dropped);
    }

    #[test]
    fn a_relation_that_asks_something_of_the_one_vertex_its_ends_became_stays() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let (vertex, cast) = (store.add_vertex(0), store.add_vertex(0));
        let asks_something = store.relate(&toy, vertex, Cast, cast, 4);
        let asks_nothing = store.relate(&toy, vertex, Flow, cast, 5);
        store.relate_same(&toy, vertex, cast, 6);
        store.merge_vertices(vertex, cast);
        assert_eq!(store.life(asks_nothing), Life::Dropped);
        assert_eq!(store.life(asks_something), Life::Recorded);
        assert!(store.take_refusals().is_empty());
        // It goes where the state of its one end puts it.
        store.record_refused(vertex);
        assert_eq!(store.life(asks_something), Life::Dropped);
    }

    #[test]
    fn a_relation_recorded_from_a_vertex_to_itself_is_dropped_only_if_it_asks_nothing() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let vertex = store.add_vertex(0);
        let asks_nothing = store.relate(&toy, vertex, Flow, vertex, 0);
        let asks_something = store.relate(&toy, vertex, Cast, vertex, 1);
        assert_eq!(store.life(asks_nothing), Life::Dropped);
        assert_eq!(store.life(asks_something), Life::Recorded);
    }
}

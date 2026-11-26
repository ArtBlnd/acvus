//! The parts of values, and the steps along which what may still be brought
//! to a value reaches its parts.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value.
//! - A *value* is what a vertex takes, apart from its parts. A
//!   vertex can *take* a value; it does so at most once and that value
//!   never changes. An *entry* is the record of the value a vertex has
//!   taken.
//! - A value has *parts*. A part is a vertex, and it is the part of the
//!   value *at* a *position*, which the domain compares.
//! - A *kind set* is a set of numbers in `0..16`; a *table* gives a kind set
//!   for every such number. For every vertex there is a kind set, kept
//!   elsewhere, of what may still be brought to it.
//! - A *step* goes from one vertex to another and carries a table. Where
//!   there is a step, the kind set of the vertex it goes to contains the
//!   image, under the table, of the kind set of the vertex it goes from.
//!
//! # Operations
//!
//! - `add_valued_vertex` makes a vertex that has taken a value from the start, and
//!   gives that value the listed vertices as parts at the listed positions.
//! - `part` gives the part of a vertex that has taken a value at a
//!   position. Where the value has no part there yet, it asks the domain; if
//!   the domain says the value has a part at that position, it makes a new
//!   undecided vertex with the content the domain gives and makes it that part.
//! - `value` and `parts_of` read an entry, and `steps` lists the steps.
//!
//! There is no operation that makes an existing vertex a part of a value
//! that already exists.
//!
//! # What holds
//!
//! 1. A value has at most one part at a position, and the part it has at a
//!    position is the same vertex after every later operation.
//! 2. For every value and every position at which it has a part there is
//!    exactly one step from the vertex that took the value to the part,
//!    made when the part was given, and its table is the one the domain
//!    answered for that value and that position. Parts are given by no other
//!    code than this module's.
//! 3. No sequence of steps made by this module leads from a vertex back to
//!    itself.
//!
//! # Why statement 3 holds
//!
//! A step is made in two places. `add_valued_vertex` makes steps from a vertex it has
//! just made; no step goes to that vertex yet, so no sequence of steps
//! returns to it. `part` makes a step to a vertex it has just made; no
//! step goes from that vertex yet, so no sequence of steps leaves it.
//! Statement 3 is also checked, with statements 1 and 2, by a test that
//! applies random operations and after each one computes the steps again
//! from the parts and looks for a sequence of steps that returns.
//!
//! # Panics
//!
//! `add_valued_vertex` is given two parts at one position, or a part at a position at
//! which the domain says the value has none; `part` is asked about a
//! vertex that has not taken a value.

use crate::domain::Domain;
use crate::graph::store::{Decision, EntryId, HoldId, Shared, Store, Vertex};
use crate::structure::entries::Entries;
use crate::structure::pending::{Pending, Table};

/// The entries and their parts. Only this module gives an entry a part.
pub struct Parts<D>
where
    D: Domain,
{
    entries: Entries<EntryId, D::Value, D::Position, Vertex>,
}

impl<D> Parts<D>
where
    D: Domain,
{
    pub(super) fn new() -> Self {
        Self {
            entries: Entries::new(),
        }
    }

    /// Records `value` as a new entry with no part.
    pub(super) fn record(&mut self, value: D::Value) -> EntryId {
        self.entries.add(value)
    }

    /// Makes `part` the part at `position` of the value `above` has taken,
    /// and makes the step from `above` to `part` with `table`, the table the
    /// domain answered for that value and that position.
    fn give(
        &mut self,
        pending: &mut Pending<Vertex, HoldId>,
        above: Vertex,
        entry: EntryId,
        position: D::Position,
        part: Vertex,
        table: Table,
    ) {
        self.entries.attach(entry, position, part);
        pending.step(above, part, table);
    }
}

impl<D> Store<D>
where
    D: Domain,
{
    /// Makes a vertex that has taken `value`, with each listed vertex
    /// as its part at the listed position.
    ///
    /// # Panics
    /// Two of `parts` are at one position, or one is at a position at which
    /// the domain says `value` has no part.
    pub fn add_valued_vertex(
        &mut self,
        domain: &D,
        value: D::Value,
        parts: Vec<(D::Position, Vertex)>,
    ) -> Vertex {
        let constructor = domain.constructor(&value);
        let entry = self.parts.record(value);
        let vertex = self.add_decided_vertex(Decision::Value(entry), Shared::Has(constructor));
        for (position, part) in parts {
            let Some(place) = domain.position(self.parts.entries.head(entry), &position) else {
                panic!("a part is named at a position at which the value has one");
            };
            self.parts.give(
                &mut self.pending,
                vertex,
                entry,
                position,
                part,
                place.below,
            );
        }
        vertex
    }

    /// The part at `position` of the value `vertex` has taken, or nothing
    /// when the domain says that value has no part there.
    ///
    /// # Panics
    /// `vertex` has not taken a value.
    pub fn part(&mut self, domain: &D, vertex: Vertex, position: D::Position) -> Option<Vertex> {
        let Some(Decision::Value(entry)) = self.decision(vertex) else {
            panic!("a part is of a vertex that has taken a value");
        };
        if let Some(&part) = self.parts.entries.part(entry, &position) {
            return Some(part);
        }
        let place = domain.position(self.parts.entries.head(entry), &position)?;
        let part = self.add_vertex(place.content);
        self.parts.give(
            &mut self.pending,
            vertex,
            entry,
            position,
            part,
            place.below,
        );
        Some(part)
    }

    /// The value recorded as `entry`.
    pub fn value(&self, entry: EntryId) -> &D::Value {
        self.parts.entries.head(entry)
    }

    /// Every step: the vertex it goes from, the vertex it goes to, and
    /// its table. Each vertex is given under the key every record keeps
    /// it under.
    pub fn steps(&self) -> impl Iterator<Item = (Vertex, Vertex, Table)> + '_ {
        self.pending.steps()
    }

    /// The parts of the value recorded as `entry`, in increasing order of
    /// position.
    pub fn parts_of(&self, entry: EntryId) -> &[(D::Position, Vertex)] {
        self.parts.entries.parts(entry)
    }
}

#[cfg(test)]
mod tests {
    use crate::domain::Values;
    use crate::graph::store::{Decision, Shared, Store, Vertex};
    use crate::graph::toy::{Constructor, Mode, SAME, Toy, UPPER, Value};
    use crate::sample::Sample;
    use crate::structure::pending::{Kinds, Table};
    use crate::structure::states::State;
    use acvus_utils::LocalIdOps;
    use std::collections::BTreeMap;

    const VALUES: [Value; 6] = [
        Value::Unit,
        Value::Number,
        Value::Pair,
        Value::Boxed,
        Value::Reference(Mode::Exclusive),
        Value::Reference(Mode::Shared),
    ];

    /// A table as the kind sets it gives, to compare and order tables by.
    fn given(table: Table) -> Vec<Vec<usize>> {
        (0..Kinds::COUNT)
            .map(|kind| table.gives(kind).each().collect())
            .collect()
    }

    #[test]
    fn a_vertex_born_with_a_value_has_that_value_its_constructor_and_its_parts() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let (left, right) = (store.add_vertex(1), store.add_vertex(2));
        let pair = store.add_valued_vertex(&toy, Value::Pair, vec![(1, right), (0, left)]);
        let Some(Decision::Value(entry)) = store.decision(pair) else {
            panic!("a vertex born a value has an entry for its decision");
        };
        assert_eq!(store.state(pair), State::Settled(Decision::Value(entry)));
        assert_eq!(*store.value(entry), Value::Pair);
        assert_eq!(
            store.shared_constructor(pair),
            Some(&Shared::Has(Constructor::Pair))
        );
        assert_eq!(store.parts_of(entry), [(0, left), (1, right)]);
        assert_eq!(store.part(&toy, pair, 0), Some(left));
    }

    #[test]
    fn a_part_that_is_asked_for_is_made_once_and_only_where_the_value_has_one() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let boxed = store.add_valued_vertex(&toy, Value::Boxed, Vec::new());
        let part = store.part(&toy, boxed, 0).expect("a box has a part at 0");
        assert_eq!(store.state(part), State::Open(&[100][..]));
        assert_eq!(store.part(&toy, boxed, 0), Some(part));
        assert_eq!(store.part(&toy, boxed, 1), None);
        let unit = store.add_valued_vertex(&toy, Value::Unit, Vec::new());
        assert_eq!(store.part(&toy, unit, 0), None);
    }

    #[test]
    fn what_may_be_brought_to_a_value_reaches_its_part_through_the_table() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let target = store.add_vertex(0);
        let exclusive =
            store.add_valued_vertex(&toy, Value::Reference(Mode::Exclusive), vec![(0, target)]);
        let shared =
            store.add_valued_vertex(&toy, Value::Reference(Mode::Shared), vec![(0, target)]);
        assert_eq!(store.pending(target), Kinds::NONE);
        // What `UPPER` at a shared reference gives its part is `UPPER`.
        let on_shared = store.pending.hold(shared, UPPER);
        assert_eq!(store.pending(target), UPPER);
        // At an exclusive reference it gives `UPPER` and `SAME`.
        let on_exclusive = store.pending.hold(exclusive, UPPER);
        assert_eq!(store.pending(target), UPPER.with(SAME));
        let mut no_longer = Vec::new();
        store.pending.release(on_exclusive, &mut no_longer);
        assert_eq!(store.pending(target), UPPER);
        store.pending.release(on_shared, &mut no_longer);
        assert_eq!(store.pending(target), Kinds::NONE);
    }

    #[test]
    fn steps_are_those_of_the_parts_and_none_returns_after_every_operation() {
        let toy = Toy;
        for seed in 0..300 {
            let mut sample = Sample::new(seed);
            let mut store = Store::<Toy>::new();
            let mut vertices: Vec<Vertex> = Vec::new();
            // Per vertex that has taken a value: the value, and its parts
            // as they were first given.
            let mut values: BTreeMap<usize, (Value, BTreeMap<u8, usize>)> = BTreeMap::new();
            for _ in 0..40 {
                let choice = sample.below(10);
                if vertices.is_empty() || choice <= 1 {
                    vertices.push(store.add_vertex(0));
                } else if choice <= 5 {
                    let value = VALUES[sample.below(VALUES.len())];
                    let mut named: BTreeMap<u8, usize> = BTreeMap::new();
                    for position in 0..2u8 {
                        if toy.position(&value, &position).is_some() && sample.one_in(2) {
                            named.insert(position, sample.below(vertices.len()));
                        }
                    }
                    let parts = named
                        .iter()
                        .map(|(&position, &part)| (position, vertices[part]))
                        .collect();
                    let born = store.add_valued_vertex(&toy, value, parts);
                    values.insert(vertices.len(), (value, named));
                    vertices.push(born);
                } else {
                    let candidates: Vec<usize> = values.keys().copied().collect();
                    if candidates.is_empty() {
                        continue;
                    }
                    let at = candidates[sample.below(candidates.len())];
                    let position = u8::try_from(sample.below(3)).expect("a number below 3 is a u8");
                    let (value, named) = values.get_mut(&at).expect("a candidate is a value");
                    let has = toy.position(value, &position).is_some();
                    let part = store.part(&toy, vertices[at], position);
                    assert_eq!(part.is_some(), has, "seed {seed}");
                    let Some(part) = part else { continue };
                    if part.to_raw() == vertices.len() {
                        vertices.push(part);
                    }
                    let first = *named.entry(position).or_insert(part.to_raw());
                    assert_eq!(part.to_raw(), first, "seed {seed}: a part does not change");
                }

                // Statement 2: the steps are those of the parts.
                let mut expected: Vec<(usize, usize, Vec<Vec<usize>>)> = values
                    .iter()
                    .flat_map(|(&above, (value, named))| {
                        let toy = &toy;
                        named.iter().map(move |(position, &part)| {
                            let place = toy.position(value, position);
                            let place = place.expect("a part is at a position the value has");
                            (above, part, given(place.below))
                        })
                    })
                    .collect();
                let mut found: Vec<(usize, usize, Vec<Vec<usize>>)> = store
                    .pending
                    .steps()
                    .map(|(above, below, table)| (above.to_raw(), below.to_raw(), given(table)))
                    .collect();
                expected.sort();
                found.sort();
                assert_eq!(found, expected, "seed {seed}");

                // Statement 3: following steps from a vertex does not return to it.
                for start in 0..vertices.len() {
                    let mut seen = vec![false; vertices.len()];
                    let mut work: Vec<usize> = found
                        .iter()
                        .filter(|step| step.0 == start)
                        .map(|step| step.1)
                        .collect();
                    while let Some(at) = work.pop() {
                        assert_ne!(at, start, "seed {seed}: steps return to a vertex");
                        if std::mem::replace(&mut seen[at], true) {
                            continue;
                        }
                        work.extend(found.iter().filter(|step| step.0 == at).map(|step| step.1));
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "a part is of a vertex that has taken a value")]
    fn an_undecided_vertex_has_no_part_to_ask_for() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let open = store.add_vertex(0);
        store.part(&toy, open, 0);
    }

    #[test]
    #[should_panic(expected = "a part is named at a position at which the value has one")]
    fn a_value_is_not_born_with_a_part_where_it_has_none() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let open = store.add_vertex(0);
        store.add_valued_vertex(&toy, Value::Boxed, vec![(1, open)]);
    }
}

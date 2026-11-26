//! The parts of wholes, and the steps along which what may still be brought
//! to a whole reaches its parts.
//!
//! # Terms
//!
//! - A *variable* stands for one type that is not yet known.
//! - A *whole* is one type as far as it is known without its parts. A
//!   variable can *become* a whole; it does so at most once and that whole
//!   never changes. An *entry* is the record of the whole a variable has
//!   become.
//! - A whole has *parts*. A part is a variable, and it is the part of the
//!   whole *at* a *position*, a value the domain compares.
//! - A *kind set* is a set of numbers in `0..16`; a *table* gives a kind set
//!   for every such number. For every variable there is a kind set, kept
//!   elsewhere, of what may still be brought to it.
//! - A *step* goes from one variable to another and carries a table. Where
//!   there is a step, the kind set of the variable it goes to contains the
//!   image, under the table, of the kind set of the variable it goes from.
//!
//! # Operations
//!
//! - `born` makes a variable that has become a whole from the start, and
//!   gives that whole the listed variables as parts at the listed positions.
//! - `part` gives the part of a variable that has become a whole at a
//!   position. Where the whole has no part there yet, it asks the domain; if
//!   the domain says the whole has a part at that position, it makes a new
//!   open variable with the content the domain gives and makes it that part.
//! - `whole` and `parts_of` read an entry, and `steps` lists the steps.
//!
//! There is no operation that makes an existing variable a part of a whole
//! that already exists.
//!
//! # What holds
//!
//! 1. A whole has at most one part at a position, and the part it has at a
//!    position is the same variable after every later operation.
//! 2. For every whole and every position at which it has a part there is
//!    exactly one step from the variable that became the whole to the part,
//!    made when the part was given, and its table is the one the domain
//!    answered for that whole and that position. Parts are given by no other
//!    code than this module's.
//! 3. No sequence of steps made by this module leads from a variable back to
//!    itself.
//!
//! # Why statement 3 holds
//!
//! A step is made in two places. `born` makes steps from a variable it has
//! just made; no step goes to that variable yet, so no sequence of steps
//! returns to it. `part` makes a step to a variable it has just made; no
//! step goes from that variable yet, so no sequence of steps leaves it.
//! Statement 3 is also checked, with statements 1 and 2, by a test that
//! applies random operations and after each one computes the steps again
//! from the parts and looks for a sequence of steps that returns.
//!
//! # Panics
//!
//! `born` is given two parts at one position, or a part at a position at
//! which the domain says the whole has none; `part` is asked about a
//! variable that has not become a whole.

use crate::domain::Domain;
use crate::graph::store::{EntryId, HoldId, Outcome, Shared, Store, Var};
use crate::structure::entries::Entries;
use crate::structure::pending::{Pending, Table};

/// The entries and their parts. Only this module gives an entry a part.
pub struct Parts<D>
where
    D: Domain,
{
    entries: Entries<EntryId, D::Whole, D::Position, Var>,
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

    /// Records `whole` as a new entry with no part.
    pub(super) fn record(&mut self, whole: D::Whole) -> EntryId {
        self.entries.add(whole)
    }

    /// Makes `part` the part at `position` of the whole `above` has become,
    /// and makes the step from `above` to `part` with `table`, the table the
    /// domain answered for that whole and that position.
    fn give(
        &mut self,
        pending: &mut Pending<Var, HoldId>,
        above: Var,
        entry: EntryId,
        position: D::Position,
        part: Var,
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
    /// Makes a variable that has become `whole`, with each listed variable
    /// as its part at the listed position.
    ///
    /// # Panics
    /// Two of `parts` are at one position, or one is at a position at which
    /// the domain says `whole` has no part.
    pub fn born(&mut self, domain: &D, whole: D::Whole, parts: Vec<(D::Position, Var)>) -> Var {
        let category = domain.category(&whole);
        let entry = self.parts.record(whole);
        let variable = self.settled(Outcome::Whole(entry), Shared::Has(category));
        for (position, part) in parts {
            let Some(place) = domain.position(self.parts.entries.head(entry), &position) else {
                panic!("a part is named at a position at which the whole has one");
            };
            self.parts.give(
                &mut self.pending,
                variable,
                entry,
                position,
                part,
                place.below,
            );
        }
        variable
    }

    /// The part at `position` of the whole `variable` has become, or nothing
    /// when the domain says that whole has no part there.
    ///
    /// # Panics
    /// `variable` has not become a whole.
    pub fn part(&mut self, domain: &D, variable: Var, position: D::Position) -> Option<Var> {
        let Some(Outcome::Whole(entry)) = self.outcome(variable) else {
            panic!("a part is of a variable that has become a whole");
        };
        if let Some(&part) = self.parts.entries.part(entry, &position) {
            return Some(part);
        }
        let place = domain.position(self.parts.entries.head(entry), &position)?;
        let part = self.open(place.content);
        self.parts.give(
            &mut self.pending,
            variable,
            entry,
            position,
            part,
            place.below,
        );
        Some(part)
    }

    /// The whole recorded as `entry`.
    pub fn whole(&self, entry: EntryId) -> &D::Whole {
        self.parts.entries.head(entry)
    }

    /// Every step: the variable it goes from, the variable it goes to, and
    /// its table. Each variable is given under the key every record keeps
    /// it under.
    pub fn steps(&self) -> impl Iterator<Item = (Var, Var, Table)> + '_ {
        self.pending.steps()
    }

    /// The parts of the whole recorded as `entry`, in increasing order of
    /// position.
    pub fn parts_of(&self, entry: EntryId) -> &[(D::Position, Var)] {
        self.parts.entries.parts(entry)
    }
}

#[cfg(test)]
mod tests {
    use crate::domain::Wholes;
    use crate::graph::store::{Outcome, Shared, Store, Var};
    use crate::graph::toy::{Category, Mode, SAME, Toy, UPPER, Whole};
    use crate::sample::Sample;
    use crate::structure::pending::{Kinds, Table};
    use crate::structure::states::State;
    use acvus_utils::LocalIdOps;
    use std::collections::BTreeMap;

    const WHOLES: [Whole; 6] = [
        Whole::Unit,
        Whole::Number,
        Whole::Pair,
        Whole::Boxed,
        Whole::Reference(Mode::Exclusive),
        Whole::Reference(Mode::Shared),
    ];

    /// A table as the kind sets it gives, to compare and order tables by.
    fn given(table: Table) -> Vec<Vec<usize>> {
        (0..Kinds::COUNT)
            .map(|kind| table.gives(kind).each().collect())
            .collect()
    }

    #[test]
    fn a_variable_born_a_whole_has_that_whole_its_category_and_its_parts() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let (left, right) = (store.open(1), store.open(2));
        let pair = store.born(&toy, Whole::Pair, vec![(1, right), (0, left)]);
        let Some(Outcome::Whole(entry)) = store.outcome(pair) else {
            panic!("a variable born a whole has an entry for its outcome");
        };
        assert_eq!(store.state(pair), State::Settled(Outcome::Whole(entry)));
        assert_eq!(*store.whole(entry), Whole::Pair);
        assert_eq!(store.shared(pair), Some(&Shared::Has(Category::Pair)));
        assert_eq!(store.parts_of(entry), [(0, left), (1, right)]);
        assert_eq!(store.part(&toy, pair, 0), Some(left));
    }

    #[test]
    fn a_part_that_is_asked_for_is_made_once_and_only_where_the_whole_has_one() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let boxed = store.born(&toy, Whole::Boxed, Vec::new());
        let part = store.part(&toy, boxed, 0).expect("a box has a part at 0");
        assert_eq!(store.state(part), State::Open(&[100][..]));
        assert_eq!(store.part(&toy, boxed, 0), Some(part));
        assert_eq!(store.part(&toy, boxed, 1), None);
        let unit = store.born(&toy, Whole::Unit, Vec::new());
        assert_eq!(store.part(&toy, unit, 0), None);
    }

    #[test]
    fn what_may_be_brought_to_a_whole_reaches_its_part_through_the_table() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let target = store.open(0);
        let exclusive = store.born(&toy, Whole::Reference(Mode::Exclusive), vec![(0, target)]);
        let shared = store.born(&toy, Whole::Reference(Mode::Shared), vec![(0, target)]);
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
            let mut variables: Vec<Var> = Vec::new();
            // Per variable that has become a whole: the whole, and its parts
            // as they were first given.
            let mut wholes: BTreeMap<usize, (Whole, BTreeMap<u8, usize>)> = BTreeMap::new();
            for _ in 0..40 {
                let choice = sample.below(10);
                if variables.is_empty() || choice <= 1 {
                    variables.push(store.open(0));
                } else if choice <= 5 {
                    let whole = WHOLES[sample.below(WHOLES.len())];
                    let mut named: BTreeMap<u8, usize> = BTreeMap::new();
                    for position in 0..2u8 {
                        if toy.position(&whole, &position).is_some() && sample.one_in(2) {
                            named.insert(position, sample.below(variables.len()));
                        }
                    }
                    let parts = named
                        .iter()
                        .map(|(&position, &part)| (position, variables[part]))
                        .collect();
                    let born = store.born(&toy, whole, parts);
                    wholes.insert(variables.len(), (whole, named));
                    variables.push(born);
                } else {
                    let candidates: Vec<usize> = wholes.keys().copied().collect();
                    if candidates.is_empty() {
                        continue;
                    }
                    let at = candidates[sample.below(candidates.len())];
                    let position = u8::try_from(sample.below(3)).expect("a number below 3 is a u8");
                    let (whole, named) = wholes.get_mut(&at).expect("a candidate is a whole");
                    let has = toy.position(whole, &position).is_some();
                    let part = store.part(&toy, variables[at], position);
                    assert_eq!(part.is_some(), has, "seed {seed}");
                    let Some(part) = part else { continue };
                    if part.to_raw() == variables.len() {
                        variables.push(part);
                    }
                    let first = *named.entry(position).or_insert(part.to_raw());
                    assert_eq!(part.to_raw(), first, "seed {seed}: a part does not change");
                }

                // Statement 2: the steps are those of the parts.
                let mut expected: Vec<(usize, usize, Vec<Vec<usize>>)> = wholes
                    .iter()
                    .flat_map(|(&above, (whole, named))| {
                        let toy = &toy;
                        named.iter().map(move |(position, &part)| {
                            let place = toy.position(whole, position);
                            let place = place.expect("a part is at a position the whole has");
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

                // Statement 3: following steps from a variable does not return to it.
                for start in 0..variables.len() {
                    let mut seen = vec![false; variables.len()];
                    let mut work: Vec<usize> = found
                        .iter()
                        .filter(|step| step.0 == start)
                        .map(|step| step.1)
                        .collect();
                    while let Some(at) = work.pop() {
                        assert_ne!(at, start, "seed {seed}: steps return to a variable");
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
    #[should_panic(expected = "a part is of a variable that has become a whole")]
    fn an_open_variable_has_no_part_to_ask_for() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let open = store.open(0);
        store.part(&toy, open, 0);
    }

    #[test]
    #[should_panic(expected = "a part is named at a position at which the whole has one")]
    fn a_whole_is_not_born_with_a_part_where_it_has_none() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let open = store.open(0);
        store.born(&toy, Whole::Boxed, vec![(1, open)]);
    }
}

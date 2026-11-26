//! Bonds: recording them, and keeping each where the states of its two ends
//! put it.
//!
//! # Terms
//!
//! - A *variable* stands for one type that is not yet known. It is *open*,
//!   or it has *become a whole*, or it was *refused*. Two open variables can
//!   become *one variable*.
//! - A *bond* between two variables, its *ends*, is a relation from one to
//!   the other that carries a label, or the two being the same. It is
//!   recorded with an *origin*.
//! - A bond *brings* to each of its ends the kinds the domain gives for it
//!   and that end. Every kind has a *nature*, declared by the domain: a
//!   level at which it is read, or none; whether it shares a category; and
//!   whether it contracts.
//! - A bond *shares a category* when it brings to its ends a kind that
//!   does. The ends of such a bond must have one category; they *clash* when
//!   they are known to have two.
//! - A bond *asks nothing of* a variable that is both its ends when every
//!   kind it brings to either end, and that is read at some level,
//!   contracts.
//! - A *hold* says that something of some kinds may still be brought to a
//!   variable.
//! - A refusal is *met* when it is put, with the origins that led to it,
//!   among the refusals that are kept until they are taken.
//! - To *hand down* a bond between two wholes is to replace it by bonds
//!   between their parts.
//! - The *life* of a bond is one of: *recorded*; *holding*, with one hold;
//!   *handed down*; *dropped*.
//!
//! # Operations
//!
//! - `relate` records a relation, and `same` records two variables being the
//!   same.
//! - `place` moves one bond to where the table below puts it. It is called
//!   when a bond is recorded, when one of its ends becomes a whole or is
//!   refused, and when its ends become one variable.
//!
//! # Where a bond is put
//!
//! The first line that applies decides.
//!
//! | The ends                                   | Life        |
//! |--------------------------------------------|-------------|
//! | clashed when the bond was recorded         | dropped     |
//! | are one variable, of which it asks nothing | dropped     |
//! | one of them was refused                    | dropped     |
//! | both have become wholes                    | handed down |
//! | exactly one has become a whole             | holding     |
//! | both are open                              | recorded    |
//!
//! In the last four lines the two ends may be one variable.
//!
//! # What holds
//!
//! 1. What a bond was recorded with never changes. Its ends are recorded as
//!    the variables that stood for their blocks when it was recorded.
//! 2. A life never goes back: from recorded to any other, from holding to
//!    handed down or dropped, and from those two nowhere.
//! 3. When an operation of this folder returns, the life of every bond is
//!    the one the table puts it at.
//! 4. A holding bond has one live hold, placed on its end that has become a
//!    whole, with the kinds the bond brings to that end. No other hold is
//!    placed for a bond, and the hold of a bond is released when the bond
//!    leaves holding.
//! 5. For every bond that shares a category, the two ends were told to have
//!    one category when it was recorded. A bond whose ends clashed then is
//!    dropped, and the refusal of the clash was met once.
//! 6. A bond whose ends are one variable, and that asks something of it,
//!    is not dropped for that: the variable goes on reading a bond whose
//!    other end is itself. No refusal is met for it here.
//! 7. A bond of being the same that is recorded between two open variables
//!    is put, once, among those to be taken.
//!
//! # Panics
//!
//! A bond is recorded that brings a kind that shares a category to one of
//! its ends and none to the other.
//!
//! Statements 3 and 4 are checked by a test that applies random operations
//! of this folder and after each one computes, for every bond, the line of
//! the table from the states of its ends.

use crate::declared;
use crate::domain::{Bond, Domain, End};
use crate::graph::share::Sharing;
use crate::graph::store::{BondId, HoldId, Life, Outcome, Recorded, Store, Var, Waiter};

impl<D> Store<D>
where
    D: Domain,
{
    /// Records a relation with `label` from `source` to `target`.
    pub fn relate(
        &mut self,
        domain: &D,
        source: Var,
        label: D::Label,
        target: Var,
        origin: D::Origin,
    ) -> BondId {
        let bond = self.record(source, target, Bond::Relation(label), origin);
        self.hand_down_all(domain);
        bond
    }

    /// Records `left` and `right` being the same.
    pub fn same(&mut self, domain: &D, left: Var, right: Var, origin: D::Origin) -> BondId {
        let bond = self.record(left, right, Bond::Same, origin);
        self.hand_down_all(domain);
        bond
    }

    /// Records `bond` between `source` and `target` and places it. It hands
    /// nothing down.
    pub(super) fn record(
        &mut self,
        source: Var,
        target: Var,
        bond: Bond<D::Label>,
        origin: D::Origin,
    ) -> BondId {
        let source = self.blocks.representative(source);
        let target = self.blocks.representative(target);
        self.check_recorded(source, D::brings(bond, End::Source));
        self.check_recorded(target, D::brings(bond, End::Target));
        let id = self.bonds.relate(source, target, Recorded { bond, origin });
        let life = self.lives.push(Life::Recorded);
        assert!(life == id, "a bond and its life have one key");

        let shares = declared::shares::<D>(bond);
        if shares && self.share(source, target, origin) == Sharing::Clash {
            self.lives[id] = Life::Dropped;
            return id;
        }
        // Where an end is open, the bond waits for its outcome.
        for end in [source, target] {
            self.outcomes.wait(end, Waiter::Bond(id));
        }
        let both_open = self.outcome(source).is_none() && self.outcome(target).is_none();
        if matches!(bond, Bond::Same) && both_open && source != target {
            self.sames.push(id);
        }
        self.place(id);
        id
    }

    /// Releases the hold of a bond that leaves holding, and notes the
    /// variables that have less that may be brought to them.
    pub(super) fn unhold(&mut self, held: Option<HoldId>) {
        let Some(hold) = held else {
            return;
        };
        let mut no_longer = Vec::new();
        self.pending.release(hold, &mut no_longer);
        self.touched
            .extend(no_longer.into_iter().map(|(variable, _)| variable));
    }

    /// Moves `bond` to where the states of its ends put it.
    pub(super) fn place(&mut self, bond: BondId) {
        let held = match self.lives[bond] {
            Life::HandedDown | Life::Dropped => return,
            Life::Holding(hold) => Some(hold),
            Life::Recorded => None,
        };
        let relation = self.bonds.get(bond);
        let recorded = relation.payload.bond;
        let (source, target) = (relation.source, relation.target);
        let source = self.blocks.representative(source);
        let target = self.blocks.representative(target);

        if source == target && declared::asks_nothing_of_itself::<D>(recorded) {
            self.unhold(held);
            self.lives[bond] = Life::Dropped;
            return;
        }
        match (self.outcome(source), self.outcome(target)) {
            (Some(Outcome::Refused), _) | (_, Some(Outcome::Refused)) => {
                self.unhold(held);
                self.lives[bond] = Life::Dropped;
                self.touched.extend([source, target]);
            }
            (Some(Outcome::Whole(_)), Some(Outcome::Whole(_))) => {
                self.lives[bond] = Life::HandedDown;
                self.to_hand_down.push((bond, held));
            }
            (Some(Outcome::Whole(_)), None) | (None, Some(Outcome::Whole(_))) => {
                if held.is_some() {
                    return;
                }
                let (whole, end) = if self.outcome(source).is_some() {
                    (source, End::Source)
                } else {
                    (target, End::Target)
                };
                let hold = self.pending.hold(whole, D::brings(recorded, end));
                self.lives[bond] = Life::Holding(hold);
            }
            (None, None) => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::domain::{Declared, End, Wholes};
    use crate::graph::ask::{Ask, Asked, Fact};
    use crate::graph::rule::Stage;
    use crate::graph::store::{BondId, Cause, HoldId, Life, Outcome, RuleId, Shared, Store, Var};
    use crate::graph::toy::{Cast, Flow, Idle, LOWER, Mode, SAME, Toy, UPPER, Whole};
    use crate::sample::Sample;
    use crate::structure::pending::Kinds;
    use crate::structure::states::State;
    use acvus_utils::LocalIdOps;

    const WHOLES: [Whole; 6] = [
        Whole::Unit,
        Whole::Number,
        Whole::Pair,
        Whole::Boxed,
        Whole::Reference(Mode::Exclusive),
        Whole::Reference(Mode::Shared),
    ];

    /// Where the table puts a bond; for holding, the end that has become a
    /// whole and the kinds the bond brings to it.
    #[derive(PartialEq, Debug)]
    enum Put {
        Recorded,
        Holding(Var, Kinds),
        HandedDown,
        Dropped,
    }

    fn put(store: &mut Store<Toy>, bond: BondId) -> Put {
        let (source, target) = store.ends(bond);
        let recorded = store.bond(bond).bond;
        if crate::declared::shares::<Toy>(recorded)
            && let (Some(Shared::Has(of_source)), Some(Shared::Has(of_target))) =
                (store.shared(source), store.shared(target))
            && of_source != of_target
        {
            return Put::Dropped;
        }
        let (source, target) = (store.block(source), store.block(target));
        if source == target && crate::declared::asks_nothing_of_itself::<Toy>(recorded) {
            return Put::Dropped;
        }
        match (store.outcome(source), store.outcome(target)) {
            (Some(Outcome::Refused), _) | (_, Some(Outcome::Refused)) => Put::Dropped,
            (Some(Outcome::Whole(_)), Some(Outcome::Whole(_))) => Put::HandedDown,
            (Some(Outcome::Whole(_)), None) => {
                Put::Holding(source, Toy::brings(recorded, End::Source))
            }
            (None, Some(Outcome::Whole(_))) => {
                Put::Holding(target, Toy::brings(recorded, End::Target))
            }
            (None, None) => Put::Recorded,
        }
    }

    /// Checks, of everything recorded so far, what this folder's modules say
    /// holds when an operation returns.
    fn check(store: &mut Store<Toy>, toy: &Toy, variables: &[Var], seed: u64) {
        // Every record keeps a variable under one and the same key.
        for &variable in variables {
            let block = store.block(variable);
            assert_eq!(store.states.named(variable), block, "seed {seed}");
            assert_eq!(store.outcomes.named(variable), block, "seed {seed}");
            assert_eq!(store.pending.named(variable), block, "seed {seed}");
            if variable != block {
                assert_eq!(store.bonds.outgoing(variable).count(), 0, "seed {seed}");
                assert_eq!(store.bonds.incoming(variable).count(), 0, "seed {seed}");
            }
            // The state and the record of outcomes say the same.
            let settled = match store.state(variable) {
                State::Open(_) => None,
                State::Settled(outcome) => Some(outcome),
            };
            assert_eq!(store.outcome(variable), settled, "seed {seed}");
        }

        // What is due at a variable that has not become a whole is what is
        // pending at it; computing it checks the rest.
        let due = store.due();
        for &variable in variables {
            if !matches!(store.outcome(variable), Some(Outcome::Whole(_))) {
                assert_eq!(due.of(variable), store.pending(variable), "seed {seed}");
            }
        }

        // Every bond is where the table puts it, and the holds are those of
        // the holding bonds.
        let live: Vec<(usize, Var, Kinds)> = store
            .pending
            .holds()
            .map(|(hold, variable, kinds)| (hold.to_raw(), variable, kinds))
            .collect();
        let mut holding = 0;
        for index in 0..store.bond_count() {
            let bond = BondId::from_raw(index);
            let expected = put(store, bond);
            match (store.life(bond), &expected) {
                (Life::Recorded, Put::Recorded)
                | (Life::HandedDown, Put::HandedDown)
                | (Life::Dropped, Put::Dropped) => {}
                (Life::Holding(hold), Put::Holding(whole, kinds)) => {
                    holding += 1;
                    let placed = live.iter().find(|held| held.0 == hold.to_raw());
                    assert_eq!(
                        placed.map(|held| (held.1, held.2)),
                        Some((*whole, *kinds)),
                        "seed {seed}"
                    );
                }
                (life, _) => panic!("seed {seed}: bond {index} is {life:?}, expected {expected:?}"),
            }
        }
        // A rule that is deferred or firing has one hold at each operand,
        // with its role there; a rule that is done or failed has none.
        let mut of_rules = 0;
        for index in 0..store.rule_count() {
            let rule = RuleId::from_raw(index);
            let operands: Vec<(Var, Kinds, HoldId)> = store.operands(rule).collect();
            let acts = matches!(store.stage(rule), Stage::Deferred | Stage::Firing);
            for (variable, role, hold) in operands {
                let placed = live.iter().find(|held| held.0 == hold.to_raw());
                let placed = placed.map(|held| (held.1, held.2));
                if acts {
                    of_rules += 1;
                    assert_eq!(placed, Some((store.block(variable), role)), "seed {seed}");
                } else {
                    assert_eq!(placed, None, "seed {seed}");
                }
            }
        }
        assert_eq!(live.len(), holding + of_rules, "seed {seed}");

        // What failed rules would have brought to a variable is the union of
        // their roles at the operands that are that variable.
        for &variable in variables {
            let block = store.block(variable);
            let mut expected = Kinds::NONE;
            for index in 0..store.rule_count() {
                let rule = RuleId::from_raw(index);
                if store.stage(rule) != Stage::Failed {
                    continue;
                }
                let operands: Vec<(Var, Kinds, HoldId)> = store.operands(rule).collect();
                for (operand, role, _) in operands {
                    if store.block(operand) == block {
                        expected = expected.with(role);
                    }
                }
            }
            assert_eq!(store.failed(variable), expected, "seed {seed}");
        }

        // What a handed-down bond was replaced by is recorded, or its
        // refusal was told.
        for index in 0..store.bond_count() {
            let bond = BondId::from_raw(index);
            if store.life(bond) != Life::HandedDown {
                continue;
            }
            let (source, target) = store.ends(bond);
            let (above, origin) = (store.bond(bond).bond, store.bond(bond).origin);
            let (Some(Outcome::Whole(source_entry)), Some(Outcome::Whole(target_entry))) =
                (store.outcome(source), store.outcome(target))
            else {
                panic!("seed {seed}: a handed-down bond has two wholes for ends");
            };
            let (of_source, of_target) = (*store.whole(source_entry), *store.whole(target_entry));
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
                    panic!("seed {seed}: a bond was handed down to parts that were not made");
                };
                let between = (store.block(source_part), store.block(target_part));
                let recorded = (0..store.bond_count()).map(BondId::from_raw).any(|below| {
                    let (below_source, below_target) = store.ends(below);
                    let ends = (store.block(below_source), store.block(below_target));
                    let payload = store.bond(below);
                    ends == between && payload.bond == part.bond && payload.origin == origin
                });
                assert!(
                    recorded,
                    "seed {seed}: what replaces bond {index} is recorded"
                );
            }
        }

        // No sequence of steps returns to the variable it left.
        let steps: Vec<(Var, Var)> = store
            .pending
            .steps()
            .map(|(above, below, _)| (above, below))
            .collect();
        for &(start, _) in &steps {
            let mut seen: Vec<Var> = Vec::new();
            let mut work: Vec<Var> = vec![start];
            while let Some(at) = work.pop() {
                for &(above, below) in &steps {
                    if above != at {
                        continue;
                    }
                    assert_ne!(below, start, "seed {seed}: steps return to a variable");
                    if !seen.contains(&below) {
                        seen.push(below);
                        work.push(below);
                    }
                }
            }
        }
    }

    #[test]
    fn every_bond_is_where_the_table_puts_it_after_every_operation() {
        for seed in 0..400 {
            let mut sample = Sample::new(seed);
            let toy = Toy;
            let mut store = Store::<Toy>::new();
            let mut variables: Vec<Var> = Vec::new();
            for step in 0..50u32 {
                let choice = sample.below(15);
                if variables.is_empty() || choice <= 1 {
                    variables.push(store.open(step));
                } else if choice <= 3 {
                    let whole = WHOLES[sample.below(WHOLES.len())];
                    let mut parts = Vec::new();
                    for position in 0..2u8 {
                        if toy.position(&whole, &position).is_some() && sample.one_in(2) {
                            parts.push((position, variables[sample.below(variables.len())]));
                        }
                    }
                    variables.push(store.born(&toy, whole, parts));
                } else if choice <= 5 {
                    let (source, target) =
                        (sample.below(variables.len()), sample.below(variables.len()));
                    let label = if sample.one_in(4) { Cast } else { Flow };
                    store.relate(&toy, variables[source], label, variables[target], step);
                } else if choice == 6 {
                    let (left, right) =
                        (sample.below(variables.len()), sample.below(variables.len()));
                    store.same(&toy, variables[left], variables[right], step);
                } else if choice <= 8 {
                    let variable = variables[sample.below(variables.len())];
                    if store.outcome(variable).is_some() {
                        continue;
                    }
                    if sample.one_in(4) {
                        store.refuse(variable);
                    } else {
                        // A whole of the shared category, where that is known.
                        let fitting: Vec<Whole> = WHOLES
                            .into_iter()
                            .filter(|whole| match store.shared(variable) {
                                Some(Shared::Has(category)) => toy.category(whole) == *category,
                                _ => true,
                            })
                            .collect();
                        let whole = fitting[sample.below(fitting.len())];
                        store.become_whole(&toy, variable, whole);
                    }
                } else if choice == 9 {
                    for bond in store.take_sames() {
                        let (left, right) = store.ends(bond);
                        let open = store.outcome(left).is_none() && store.outcome(right).is_none();
                        if open && store.life(bond) == Life::Recorded {
                            store.join(left, right);
                        }
                    }
                } else if choice == 10 {
                    let variable = variables[sample.below(variables.len())];
                    let position = u8::try_from(sample.below(2)).expect("a number below 2 is a u8");
                    if matches!(store.outcome(variable), Some(Outcome::Whole(_))) {
                        store.part(&toy, variable, position);
                    }
                } else if choice == 11 {
                    let operands = (0..1 + sample.below(2))
                        .map(|_| {
                            let role = [LOWER, UPPER, SAME]
                                .into_iter()
                                .filter(|_| sample.one_in(2))
                                .fold(Kinds::NONE, Kinds::with);
                            (variables[sample.below(variables.len())], role)
                        })
                        .collect();
                    store.defer(Idle(step), operands);
                } else {
                    let deferred: Vec<RuleId> = (0..store.rule_count())
                        .map(RuleId::from_raw)
                        .filter(|&rule| store.stage(rule) == Stage::Deferred)
                        .collect();
                    if deferred.is_empty() {
                        continue;
                    }
                    let rule = deferred[sample.below(deferred.len())];
                    let operands: Vec<(Var, Kinds)> = store
                        .operands(rule)
                        .map(|(variable, role, _)| (variable, role))
                        .collect();
                    let has = |role: Kinds, kinds: Kinds| kinds.without(role).is_empty();
                    if choice == 12 {
                        store.fail(rule);
                    } else if choice == 13 {
                        // A firing that keeps within its roles: relations between
                        // operands whose roles allow them, a relation with a new
                        // variable, and a rule deferred with no more than its roles.
                        store.begin(rule);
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
                            let made = store.open(step);
                            if has(role, UPPER) {
                                store.relate(&toy, operand, Flow, made, step);
                            } else if has(role, LOWER) {
                                store.relate(&toy, made, Flow, operand, step);
                            }
                        }
                        if sample.one_in(2) {
                            let handed_on = operands
                                .iter()
                                .map(|&(variable, role)| {
                                    (variable, if sample.one_in(2) { role } else { Kinds::NONE })
                                })
                                .collect();
                            store.defer(Idle(step), handed_on);
                        }
                        store.end();
                    } else {
                        let path = if sample.one_in(2) { vec![] } else { vec![0u8] };
                        let fact = if sample.one_in(2) {
                            Fact::SharedCategory
                        } else {
                            Fact::Outcome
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
                        if let Asked::Found(found) = store.ask(&toy, rule, &question) {
                            assert_eq!(
                                store.answered(rule).last(),
                                Some(&(question, found)),
                                "seed {seed}"
                            );
                        }
                    }
                }
                // Parts made while handing down and asking are variables too.
                while variables.len() < store.variable_count() {
                    variables.push(Var::from_raw(variables.len()));
                }
                check(&mut store, &toy, &variables, seed);
            }
        }
    }

    #[test]
    fn a_relation_between_two_exclusive_references_makes_their_parts_the_same() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let (left_part, right_part) = (store.open(1), store.open(2));
        let exclusive = Whole::Reference(Mode::Exclusive);
        let left = store.born(&toy, exclusive, vec![(0, left_part)]);
        let right = store.born(&toy, exclusive, vec![(0, right_part)]);
        let above = store.relate(&toy, left, Flow, right, 7);
        assert_eq!(store.life(above), Life::HandedDown);
        let sames = store.take_sames();
        let [below] = sames.as_slice() else {
            panic!("one bond of being the same was recorded between the parts");
        };
        assert_eq!(store.ends(*below), (left_part, right_part));
        assert_eq!(store.bond(*below).origin, 7);
        let kept = store.join(left_part, right_part).expect("the two were two");
        let State::Open(contents) = store.state(kept) else {
            panic!("two open variables are one open variable");
        };
        let mut contents = contents.to_vec();
        contents.sort_unstable();
        assert_eq!(contents, [1, 2]);
        assert_eq!(store.life(*below), Life::Dropped);
    }

    #[test]
    fn a_relation_that_asks_something_of_the_one_variable_its_ends_became_stays() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let (variable, cast) = (store.open(0), store.open(0));
        let asks_something = store.relate(&toy, variable, Cast, cast, 4);
        let asks_nothing = store.relate(&toy, variable, Flow, cast, 5);
        store.same(&toy, variable, cast, 6);
        store.join(variable, cast);
        assert_eq!(store.life(asks_nothing), Life::Dropped);
        assert_eq!(store.life(asks_something), Life::Recorded);
        assert!(store.take_refusals().is_empty());
        // It goes where the state of its one end puts it.
        store.refuse(variable);
        assert_eq!(store.life(asks_something), Life::Dropped);
    }

    #[test]
    fn a_relation_recorded_from_a_variable_to_itself_is_dropped_only_if_it_asks_nothing() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let variable = store.open(0);
        let asks_nothing = store.relate(&toy, variable, Flow, variable, 0);
        let asks_something = store.relate(&toy, variable, Cast, variable, 1);
        assert_eq!(store.life(asks_nothing), Life::Dropped);
        assert_eq!(store.life(asks_something), Life::Recorded);
    }
}

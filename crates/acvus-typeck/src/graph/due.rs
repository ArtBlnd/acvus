//! What may still be recorded at a variable.
//!
//! # Terms
//!
//! - A *variable* stands for one type that is not yet known. It can have
//!   *become a whole*; a whole has *parts*, each a variable.
//! - A *kind* is a number in `0..16`, and a *kind set* is a set of kinds. A
//!   *bond* between two variables, its *ends*, *brings* a kind set to each,
//!   and is *recorded at* each.
//! - A *hold* is placed on one variable with one kind set, and is live until
//!   it is released. Holds are placed for two things. For a rule that is
//!   deferred or firing there is a live hold on each of its operands, with
//!   the role of the rule there. For a bond exactly one end of which has
//!   become a whole there is a live hold on that end, with the kinds the
//!   bond brings to it.
//! - A *table* gives a kind set for every kind, and the *image* of a kind
//!   set under it is the union of what it gives for its kinds. Every part
//!   has the table the domain gave for its whole and its position.
//! - The kinds *pending* at a variable are the kinds of the live holds on
//!   it, together with, where it is a part, the image under its table of
//!   the kinds pending at the variable that became its whole.
//! - The kinds *due* at a variable are the kinds of the live holds placed on
//!   it for rules, together with, where it is a part, the image under its
//!   table of the kinds pending at the variable that became its whole.
//!
//! # Why the two differ
//!
//! The hold placed for a bond is on the end that has become a whole so that
//! the parts of that whole have pending what the bond will bring them when
//! it is handed down. Of the whole itself it says nothing: the bond is
//! recorded at it already and will not be recorded at it again. The pending
//! kinds of the whole count that hold; its due kinds do not. At a variable
//! that has not become a whole there is no such hold, and the two are the
//! same.
//!
//! # Operation
//!
//! `due` computes the kinds due at every variable.
//!
//! # What holds
//!
//! 1. `of` of what `due` returns gives, for a variable, the kinds that were
//!    due at it when `due` was called. Two variables that had become one
//!    variable have the same.
//! 2. `due` changes nothing.
//!
//! # Panics
//!
//! For some variable, the kinds pending at it are not the kinds due at it
//! together with the kinds of the holds placed on it for bonds; or a bond
//! for which a hold is placed does not have exactly one end that has become
//! a whole.

use crate::domain::{Domain, End};
use crate::graph::rule::Stage;
use crate::graph::store::{BondId, Life, Outcome, RuleId, Store, Var};
use crate::structure::pending::Kinds;
use acvus_utils::LocalIdOps;

/// The kinds due at every variable, as they were when `due` was called.
pub struct Due {
    /// By the index of the variable.
    kinds: Vec<Kinds>,
}

impl Due {
    /// The kinds that were due at `variable`.
    pub fn of(&self, variable: Var) -> Kinds {
        self.kinds[variable.to_raw()]
    }
}

impl<D> Store<D>
where
    D: Domain,
{
    /// The kinds due at every variable.
    ///
    /// # Panics
    /// The kinds pending at a variable are not those due at it together
    /// with those of the holds placed on it for bonds.
    pub fn due(&self) -> Due {
        let count = self.variable_count();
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

        let mut for_bonds = vec![Kinds::NONE; count];
        for index in 0..self.bond_count() {
            let bond = BondId::from_raw(index);
            if !matches!(self.life(bond), Life::Holding(_)) {
                continue;
            }
            let (source, target) = self.ends(bond);
            let (whole, end) = match (self.outcome(source), self.outcome(target)) {
                (Some(Outcome::Whole(_)), None) => (source, End::Source),
                (None, Some(Outcome::Whole(_))) => (target, End::Target),
                _ => panic!("exactly one end of a bond a hold is placed for has become a whole"),
            };
            let at = self.named(whole).to_raw();
            for_bonds[at] = for_bonds[at].with(D::brings(self.bond(bond).bond, end));
        }

        for index in 0..count {
            let variable = Var::from_raw(index);
            let named = self.named(variable);
            if named == variable {
                assert!(
                    self.pending(variable) == due[index].with(for_bonds[index]),
                    "what is pending at a variable is what is due at it and what bonds hold at it"
                );
            }
        }
        for index in 0..count {
            let named = self.named(Var::from_raw(index));
            due[index] = due[named.to_raw()];
        }
        Due { kinds: due }
    }
}

#[cfg(test)]
mod tests {
    use crate::graph::store::Store;
    use crate::graph::toy::{CAST, Flow, Idle, LOWER, Mode, SAME, Toy, UPPER, Whole};
    use crate::structure::pending::Kinds;

    #[test]
    fn the_roles_of_the_rules_that_are_still_to_act_are_due() {
        let mut store = Store::<Toy>::new();
        let (variable, other) = (store.open(0), store.open(0));
        let first = store.defer(Idle(1), vec![(variable, LOWER), (other, CAST)]);
        let second = store.defer(Idle(2), vec![(variable, UPPER)]);
        assert_eq!(store.due().of(variable), LOWER.with(UPPER));
        assert_eq!(store.due().of(other), CAST);
        store.fail(first);
        assert_eq!(store.due().of(variable), UPPER);
        assert_eq!(store.due().of(other), Kinds::NONE);
        store.begin(second);
        assert_eq!(store.due().of(variable), UPPER);
        store.end();
        assert_eq!(store.due().of(variable), Kinds::NONE);
    }

    #[test]
    fn what_is_pending_at_a_whole_is_due_at_its_part_through_the_table() {
        let mut store = Store::<Toy>::new();
        let part = store.open(0);
        let exclusive = store.born(&Toy, Whole::Reference(Mode::Exclusive), vec![(0, part)]);
        let target = store.open(0);
        // The relation waits at the reference for its target. To the
        // reference itself nothing more is to be recorded; to its part, what
        // the table gives for what the relation brought.
        store.relate(&Toy, exclusive, Flow, target, 0);
        assert_eq!(store.pending(exclusive), UPPER);
        assert_eq!(store.due().of(exclusive), Kinds::NONE);
        assert_eq!(store.due().of(part), UPPER.with(SAME));
        // A rule at the whole is due at the whole and, through the table, at
        // the part.
        store.defer(Idle(1), vec![(exclusive, LOWER)]);
        assert_eq!(store.due().of(exclusive), LOWER);
        assert_eq!(store.due().of(part), UPPER.with(SAME));
    }

    #[test]
    fn two_variables_that_are_one_have_the_same_due() {
        let mut store = Store::<Toy>::new();
        let (left, right) = (store.open(0), store.open(0));
        store.same(&Toy, left, right, 0);
        store.defer(Idle(1), vec![(right, LOWER)]);
        store.join(left, right);
        assert_eq!(store.due().of(left), LOWER);
        assert_eq!(store.due().of(right), LOWER);
    }
}

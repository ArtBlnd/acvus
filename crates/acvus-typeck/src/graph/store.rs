//! The records kept for every variable, and the making of a variable.
//!
//! # Terms
//!
//! - A *variable* stands for one type that is not yet known. It is a key of
//!   the type `Var`.
//! - An *entry* is one type as far as it is known without its parts, as it
//!   was recorded, under a key of the type `EntryId`.
//! - The *outcome* of a variable is either the entry it has become, or that
//!   it was refused. A variable that has an outcome is *settled*; a variable
//!   that has none is *open*, and has *contents*: the values the domain gave
//!   for the variables that have become one with it.
//! - A *bond* between two variables is a relation from one to the other that
//!   carries a label, or the two being the same. A bond is recorded under a
//!   key of the type `BondId`, with the *origin* it was recorded with. Its
//!   *life* says how far it has come: it is *recorded*; or a hold was placed
//!   for it; or it was handed down; or it was dropped.
//! - The *shared category* of a variable is, once it is known, a category,
//!   or that there is none, or that there is none because what could have
//!   given it one failed.
//! - A *refusal* is the *cause* for which something is not accepted, with
//!   the origins of what was recorded that led to it. A cause is what the
//!   domain answered, or one of three things found without asking it: two
//!   categories where there must be one; a variable that would be a part of
//!   itself; variables and rules none of which can go on before another of
//!   them does.
//! - For every variable this module keeps seven *records*: the block of
//!   variables it is one with; its state; the bonds it is an end of; the
//!   kinds of what may still be brought to it; its shared category, once
//!   known; its outcome, once it has one, together with those who wait for
//!   it; and the kinds of what rules that failed would have brought to it.
//!
//! # Operations
//!
//! - `new` makes the records, with no variable in them.
//! - `open` makes an open variable with one content.
//! - `settled` makes a variable that is settled from the start, with an
//!   outcome and a shared category it is given.
//! - `take_woken` gives, and forgets, those who waited for an outcome or a
//!   shared category that has become known since it was last called.
//! - `take_refusals` gives, and forgets, the refusals met while recording
//!   since it was last called; `refused` adds one to them.
//! - `take_sames` gives, and forgets, the bonds of being the same recorded
//!   between two open variables since it was last called.
//! - `take_touched` gives, and forgets, variables about which something
//!   changed since it was last called. It is a hint: it may leave out a
//!   variable about which something changed.
//! - The remaining operations read one record of a variable.
//!
//! # What holds
//!
//! 1. Every record has every variable under the same key.
//! 2. A variable made by `open` is open with the one content it was made with,
//!    is alone in its block, is an end of no bond, has nothing that may
//!    still be brought to it, has no shared category known, and has no
//!    outcome.
//! 3. A variable made by `settled` is settled with the outcome it was made
//!    with, and its shared category is known and is the one it was made
//!    with. It is alone in its block, is an end of no bond, and has nothing
//!    that may still be brought to it.
//!
//! # Panics
//!
//! `new` panics when the natures the domain declares for its kinds fail
//! what is checked of them. Making a variable panics when a record issues,
//! for it, a key other than the one the other records issue.

use crate::declared;
use crate::domain::{Bond, Domain, Wholes};
use crate::graph::firing::Firing;
use crate::graph::part::Parts;
use crate::graph::rule::Rules;
use crate::graph::share::Sharers;
use crate::structure::once::Once;
use crate::structure::partition::Partition;
use crate::structure::pending::{Kinds, Pending};
use crate::structure::relations::Relations;
use crate::structure::states::{State, States};
use acvus_utils::{LocalFactory, LocalVec};

acvus_utils::declare_local_id!(pub Var);
acvus_utils::declare_local_id!(pub EntryId);
acvus_utils::declare_local_id!(pub BondId);
acvus_utils::declare_local_id!(pub HoldId);
acvus_utils::declare_local_id!(pub RuleId);

/// What a settled variable is settled as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Outcome {
    Whole(EntryId),
    Refused,
}

/// The shared category of a variable, once it is known.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Shared<C> {
    /// It is this category.
    Has(C),
    /// There is none, and nothing could have given it one.
    Absent,
    /// There is none, and something that could have given it one failed.
    Failed,
}

/// What a bond was recorded with. It never changes.
pub struct Recorded<D>
where
    D: Domain,
{
    pub bond: Bond<D::Label>,
    pub origin: D::Origin,
}

/// How far a bond has come.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Life {
    Recorded,
    /// A hold was placed for it on the one end of it that is a whole.
    Holding(HoldId),
    HandedDown,
    Dropped,
}

/// Why something is not accepted.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Cause<R, C> {
    /// The domain refused it, with this.
    Domain(R),
    /// The two ends of a bond that shares a category have these two
    /// categories.
    Clash(C, C),
    /// A variable would be a part of itself.
    Endless,
    /// None of some variables and rules can go on before another of them
    /// does.
    Deadlock,
}

/// A cause, in the types of the domain `D`.
pub type CauseOf<D> = Cause<<D as Wholes>::Refusal, <D as Wholes>::Category>;

/// A refusal: its cause, with the origins of what was recorded that led to
/// it.
pub struct Refused<D>
where
    D: Domain,
{
    pub origins: Vec<D::Origin>,
    pub cause: CauseOf<D>,
}

/// One who waits for a variable to have an outcome or a shared category.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Waiter {
    Bond(BondId),
    Rule(RuleId),
}

pub struct Store<D>
where
    D: Domain,
{
    pub(super) blocks: Partition<Var>,
    pub(super) states: States<Var, Vec<D::Content>, Outcome>,
    pub(super) bonds: Relations<Var, BondId, Recorded<D>>,
    pub(super) lives: LocalVec<BondId, Life>,
    pub(super) pending: Pending<Var, HoldId>,
    pub(super) shared: Once<Var, Shared<D::Category>, Waiter>,
    pub(super) sharers: Sharers,
    pub(super) outcomes: Once<Var, Outcome, Waiter>,
    pub(super) parts: Parts<D>,
    pub(super) rules: Rules<D>,
    /// For every variable, the kinds of what rules that failed would have
    /// brought to it.
    pub(super) failed: LocalVec<Var, Kinds>,
    /// The firing that is under way, if one is.
    pub(super) firing: Option<Firing>,
    /// The refusals met while recording, in the order they were met, until
    /// they are taken.
    pub(super) refusals: Vec<Refused<D>>,
    /// Those who waited for something that has since become known, in the
    /// order they were given back, until they are taken.
    pub(super) woken: Vec<Waiter>,
    /// The bonds of being the same that were recorded between two open
    /// variables, until they are taken.
    pub(super) sames: Vec<BondId>,
    /// Variables about which something changed since they were last taken.
    /// A hint: a variable about which something changed may be missing.
    pub(super) touched: Vec<Var>,
    /// The bonds whose two ends have become wholes and that are yet to be
    /// handed down, each with the hold that was placed for it.
    pub(super) to_hand_down: Vec<(BondId, Option<HoldId>)>,
}

impl<D> Default for Store<D>
where
    D: Domain,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<D> Store<D>
where
    D: Domain,
{
    /// # Panics
    /// The natures `D` declares for its kinds fail what is checked of them.
    pub fn new() -> Self {
        declared::check::<D>();
        Self {
            blocks: Partition::new(),
            states: States::new(),
            bonds: Relations::new(),
            lives: LocalFactory::new().build_vec(|| unreachable!("no bond was recorded")),
            pending: Pending::new(),
            shared: Once::new(),
            sharers: Sharers::new(),
            outcomes: Once::new(),
            parts: Parts::new(),
            rules: Rules::new(),
            failed: LocalFactory::new().build_vec(|| unreachable!("no variable was made")),
            firing: None,
            refusals: Vec::new(),
            woken: Vec::new(),
            sames: Vec::new(),
            touched: Vec::new(),
            to_hand_down: Vec::new(),
        }
    }

    /// Issues, in every record but the state, the key the state issued for a
    /// new variable.
    fn issue(&mut self, variable: Var) {
        let issued = [
            self.blocks.fresh(),
            self.bonds.fresh(),
            self.pending.fresh(),
            self.shared.fresh(),
            self.sharers.fresh(),
            self.outcomes.fresh(),
            self.failed.push(Kinds::NONE),
        ];
        assert!(
            issued.iter().all(|&key| key == variable),
            "every record has a variable under the same key"
        );
    }

    /// Makes an open variable with the one content `content`.
    pub fn open(&mut self, content: D::Content) -> Var {
        let variable = self.states.open(vec![content]);
        self.issue(variable);
        variable
    }

    /// Makes a variable that is settled with `outcome` and whose shared
    /// category is known to be `shared`.
    pub(super) fn settled(&mut self, outcome: Outcome, shared: Shared<D::Category>) -> Var {
        let variable = self.states.settled(outcome);
        self.issue(variable);
        // A variable just made has no waiter, so setting gives back none.
        self.shared.set(variable, shared);
        self.outcomes.set(variable, outcome);
        variable
    }

    /// The state of `variable`: its contents while it is open, its outcome
    /// once it is settled.
    pub fn state(&self, variable: Var) -> State<&[D::Content], Outcome> {
        match self.states.get(variable) {
            State::Open(contents) => State::Open(contents.as_slice()),
            State::Settled(&outcome) => State::Settled(outcome),
        }
    }

    /// The outcome of `variable`, once it has one.
    pub fn outcome(&self, variable: Var) -> Option<Outcome> {
        self.outcomes.get(variable).copied()
    }

    /// The shared category of `variable`, once it is known.
    pub fn shared(&self, variable: Var) -> Option<&Shared<D::Category>> {
        self.shared.get(variable)
    }

    /// The kinds of what may still be brought to `variable`.
    pub fn pending(&self, variable: Var) -> Kinds {
        self.pending.of(variable)
    }

    /// The variable that stands, in every record, for the block `variable`
    /// is in.
    pub fn block(&mut self, variable: Var) -> Var {
        self.blocks.representative(variable)
    }

    /// Takes those who waited for something that has become known since
    /// they were last taken.
    pub fn take_woken(&mut self) -> Vec<Waiter> {
        std::mem::take(&mut self.woken)
    }

    /// Takes the refusals met since they were last taken.
    pub fn take_refusals(&mut self) -> Vec<Refused<D>> {
        std::mem::take(&mut self.refusals)
    }

    /// Adds a refusal to those to be taken.
    pub fn refused(&mut self, origins: Vec<D::Origin>, cause: CauseOf<D>) {
        self.refusals.push(Refused { origins, cause });
    }

    /// The key every record keeps `variable` under. It is the variable that
    /// stands for its block.
    pub fn named(&self, variable: Var) -> Var {
        self.states.named(variable)
    }

    /// Takes the bonds of being the same that were recorded between two open
    /// variables since they were last taken.
    pub fn take_sames(&mut self) -> Vec<BondId> {
        std::mem::take(&mut self.sames)
    }

    /// Takes the variables about which something changed since they were
    /// last taken. Some may be missing.
    pub fn take_touched(&mut self) -> Vec<Var> {
        std::mem::take(&mut self.touched)
    }

    /// How many variables were made. Their keys have the indices below it.
    pub fn variable_count(&self) -> usize {
        self.blocks.len()
    }

    /// How many bonds were recorded. Their keys have the indices below it.
    pub fn bond_count(&self) -> usize {
        self.lives.len()
    }

    /// The bonds an end of which `variable` holds, each with which end: every
    /// bond recorded at it or at a variable that has become one with it.
    pub fn bonds_of(
        &self,
        variable: Var,
    ) -> impl Iterator<Item = (BondId, crate::domain::End)> + '_ {
        let variable = self.named(variable);
        let outgoing = self.bonds.outgoing(variable);
        let incoming = self.bonds.incoming(variable);
        outgoing
            .map(|bond| (bond, crate::domain::End::Source))
            .chain(incoming.map(|bond| (bond, crate::domain::End::Target)))
    }

    /// The two variables `bond` was recorded between: for a relation, its
    /// source and then its target.
    pub fn ends(&self, bond: BondId) -> (Var, Var) {
        let relation = self.bonds.get(bond);
        (relation.source, relation.target)
    }

    /// What `bond` was recorded with.
    pub fn bond(&self, bond: BondId) -> &Recorded<D> {
        &self.bonds.get(bond).payload
    }

    /// How far `bond` has come.
    pub fn life(&self, bond: BondId) -> Life {
        self.lives[bond]
    }
}

#[cfg(test)]
mod tests {
    use super::Store;
    use crate::graph::toy::Toy;
    use crate::structure::pending::Kinds;
    use crate::structure::states::State;
    use acvus_utils::LocalIdOps;

    #[test]
    fn an_open_variable_has_its_content_and_nothing_else() {
        let mut store = Store::<Toy>::new();
        let variable = store.open(7);
        assert_eq!(variable.to_raw(), 0);
        assert_eq!(store.state(variable), State::Open(&[7][..]));
        assert_eq!(store.outcome(variable), None);
        assert_eq!(store.shared(variable), None);
        assert_eq!(store.pending(variable), Kinds::NONE);
        assert_eq!(store.block(variable), variable);
    }
}

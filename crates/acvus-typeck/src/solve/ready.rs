//! Whether what a variable reads at a level has all arrived.
//!
//! # Terms
//!
//! - A *variable* is a place for one value. It is *open*,
//!   or it has *taken a value*, or it was *refused*.
//! - A *bond* between two variables, its *ends*, *brings* a kind set to
//!   each. A bond is *dropped* when it will never be handed down.
//! - A *level* is a number. Every kind is *read at* one level or at none,
//!   as the domain declares. A variable *reads a bond at*
//!   the lowest level at which a kind the bond brings to it is read, and
//!   does not read the bond when there is none.
//! - For every variable there is a kind set of what may still be brought to
//!   it, and a kind set of what rules that failed would have brought to it.
//! - Every open variable is *at* a level. It starts at level 0.
//!
//! # Operations
//!
//! - `reads` lists the bonds a variable reads at a level or a lower one,
//!   each with the end the variable is at and the variable at the other
//!   end. It leaves out a dropped bond whose two ends are that one variable.
//! - `ready` says, of an open variable and a level, one of three things.
//! - `Levels` keeps the level every variable is at.
//!
//! # What `ready` says
//!
//! The first line that applies decides. "Below" means at the level asked
//! about or a lower one.
//!
//! | What is the case                                                          | Answer   |
//! |---------------------------------------------------------------------------|----------|
//! | a kind read below may still be brought to the variable                    | not yet  |
//! | a bond it reads below, not dropped, has an open variable at its other end | not yet  |
//! | a rule that failed would have brought it a kind read below                | absorbed |
//! | a bond it reads below has a refused variable at its other end             | absorbed |
//! | a bond it reads below was dropped                                         | absorbed |
//! | otherwise                                                                 | inputs   |
//!
//! With `inputs` it gives, for every bond the variable reads below: the
//! bond, the end the variable is at, and the value at the other end; and
//! the origins those bonds were recorded with.
//!
//! A dropped bond whose two ends are this one variable is not read: it
//! asked nothing of the variable. A bond whose two ends are this one
//! variable and that was not dropped is read like any other; its other end
//! is this variable, which is open, so the answer is "not yet".
//!
//! # What holds
//!
//! 1. `reads` and `ready` change nothing.
//! 2. When `ready` answers anything but "not yet", every bond the variable
//!    reads below has a settled variable at its other end or was dropped,
//!    and nothing of a kind read below may still be brought to the variable.
//! 3. A level kept by `Levels` changes only when it is set.

use crate::declared::read_below;
use crate::domain::{Bond, Domain, End, Input};
use crate::graph::store::{BondId, Life, Outcome, Store, Var};
use acvus_utils::LocalIdOps;

/// One bond a variable reads: the bond, the end of it the variable is at,
/// and the variable at its other end.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Read {
    pub bond: BondId,
    pub end: End,
    pub other: Var,
}

/// The bonds `variable` reads at `level` or a lower one, but for a dropped
/// bond whose two ends are `variable`.
pub fn reads<D>(store: &Store<D>, variable: Var, level: usize) -> Vec<Read>
where
    D: Domain,
{
    let variable = store.named(variable);
    let mut read = Vec::new();
    for (bond, end) in store.bonds_of(variable) {
        let label: Bond<D::Label> = store.bond(bond).bond;
        if !read_below::<D>(D::brings(label, end), level) {
            continue;
        }
        let (source, target) = store.ends(bond);
        let other = store.named(match end {
            End::Source => target,
            End::Target => source,
        });
        if other == variable && store.life(bond) == Life::Dropped {
            continue;
        }
        read.push(Read { bond, end, other });
    }
    read
}

pub enum Ready<'a, D>
where
    D: Domain,
{
    NotYet,
    /// Something the variable reads failed: it is to be refused, and no
    /// refusal is to be met for it.
    Absorbed,
    Inputs {
        inputs: Vec<Input<'a, D>>,
        origins: Vec<D::Origin>,
    },
}

/// What is the case of the open variable `variable` at `level`.
pub fn ready<D>(store: &Store<D>, variable: Var, level: usize) -> Ready<'_, D>
where
    D: Domain,
{
    let variable = store.named(variable);
    if read_below::<D>(store.pending(variable), level) {
        return Ready::NotYet;
    }
    let mut absorbed = read_below::<D>(store.failed(variable), level);
    let (mut inputs, mut origins) = (Vec::new(), Vec::new());
    for Read { bond, end, other } in reads(store, variable, level) {
        let recorded = store.bond(bond);
        let label: Bond<D::Label> = recorded.bond;
        let dropped = store.life(bond) == Life::Dropped;
        match store.outcome(other) {
            None if !dropped => return Ready::NotYet,
            None | Some(Outcome::Refused) => absorbed = true,
            Some(Outcome::Value(_)) if dropped => absorbed = true,
            Some(Outcome::Value(entry)) => {
                inputs.push(Input {
                    bond: label,
                    end,
                    value: store.value(entry),
                });
                origins.push(recorded.origin);
            }
        }
    }
    if absorbed {
        Ready::Absorbed
    } else {
        Ready::Inputs { inputs, origins }
    }
}

/// The level every variable is at.
#[derive(Default)]
pub struct Levels {
    /// By the index of the variable; a variable beyond the end is at 0.
    levels: Vec<usize>,
}

impl Levels {
    pub fn new() -> Self {
        Self::default()
    }

    /// The level `variable` is at.
    pub fn at(&self, variable: Var) -> usize {
        self.levels.get(variable.to_raw()).copied().unwrap_or(0)
    }

    /// Puts `variable` at `level`.
    pub fn set(&mut self, variable: Var, level: usize) {
        let index = variable.to_raw();
        if self.levels.len() <= index {
            self.levels.resize(index + 1, 0);
        }
        self.levels[index] = level;
    }
}

//! What a function type says its call joins (ownership §5, extern-fn §4):
//! which of its loan positions take each other's loans.
//!
//! A function type's loan positions are those of its parameters, in order,
//! then those of its result, then the one of what it captured; each type's
//! are counted as `ty::positions` counts them, at its concrete type. Each
//! position is of a lifetime of the function, and a position takes the
//! loans of every position of its lifetime: the result's take what the
//! arguments of its lifetimes lend, and a `&mut` parameter's what is
//! written through it. A call reads them off its callee's function type,
//! whether the callee is a value or a declaration: a declaration's are its
//! signature's, a lambda's its body's.

use serde::{Deserialize, Serialize};

/// One end of a call: a value it reads or writes, whose positions are a
/// run of the function type's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum FlowEnd {
    /// The call's result. An output only.
    Result,
    /// The argument at this index. As an input, every position it holds,
    /// what its references point at read from the storage they name at the
    /// call. As an output, what its `&mut` positions and its captures name:
    /// the storage the callee may write into.
    Param(usize),
    /// The callee value's one position, what it captured. As an input,
    /// every loan it reaches through its captures; as an output, what it
    /// captured mutably. A named function captures nothing.
    Captures,
}

/// The lifetime of each loan position of one function type.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Lifetimes {
    /// Every position is of one lifetime: what a declaration that states
    /// nothing gets (extern-fn §4). It is its own value because a
    /// declaration states it without counting the positions.
    Every,
    /// The lifetime of each position, in order. A position past those
    /// listed is of a lifetime of its own.
    Labelled(Box<[u32]>),
}

impl Default for Lifetimes {
    /// What a declaration that states nothing gets.
    fn default() -> Self {
        Lifetimes::Every
    }
}

/// The lifetime of one position: a listed one, or the position's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lifetime {
    Listed(u32),
    Own(usize),
}

impl Lifetimes {
    /// Every position of a lifetime of its own: no call of it joins
    /// anything.
    pub fn none() -> Self {
        Lifetimes::Labelled(Box::new([]))
    }

    /// The lifetime of the position at `at`; `None` where every position is
    /// of one lifetime.
    pub fn of(&self, at: usize) -> Option<Lifetime> {
        match self {
            Lifetimes::Every => None,
            Lifetimes::Labelled(labels) => Some(match labels.get(at) {
                Some(label) => Lifetime::Listed(*label),
                None => Lifetime::Own(at),
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_position_past_those_listed_is_of_a_lifetime_of_its_own() {
        let lifetimes = Lifetimes::Labelled(Box::new([0, 0]));
        assert_eq!(lifetimes.of(1), Some(Lifetime::Listed(0)));
        assert_eq!(lifetimes.of(2), Some(Lifetime::Own(2)));
        assert_ne!(Lifetimes::none().of(0), Lifetimes::none().of(1));
        assert_eq!(Lifetimes::Every.of(0), None);
    }
}

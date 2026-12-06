//! A partition as the solver gives it.

use std::collections::HashMap;

use super::*;
use crate::solver::Observed;

/// The variables of a partition, in the order observed: every variable
/// below one is before it. Each is named by where it is in that order.
pub(super) struct Partition<'c, S>
where
    S: TypeSystem,
{
    pub(super) pending: Vec<Observed<'c>>,
    /// Where each is in the order.
    pub(super) at: HashMap<Observed<'c>, usize>,
    /// The variables of the partition below each.
    pub(super) lowers: Vec<Vec<usize>>,
    /// What is placed below each, with what the decided variables below it
    /// are: each generic in it merged with what it is within
    /// ([`quotient::merged`]).
    pub(super) own: Vec<Option<Quotient<S>>>,
    /// What is met above each.
    pub(super) over: Vec<Option<&'c Domain<S>>>,
}

impl<'c, S> Partition<'c, S>
where
    S: TypeSystem,
{
    pub(super) fn read(prefix: &Prefix<'c, Lift<S>>) -> Self {
        let pending: Vec<Observed<'c>> = prefix.undecided().collect();
        let at: HashMap<Observed<'c>, usize> = pending
            .iter()
            .enumerate()
            .map(|(index, variable)| (*variable, index))
            .collect();
        let lowers = pending
            .iter()
            .map(|variable| {
                prefix
                    .lowers(*variable)
                    .into_iter()
                    .map(|lower| at[&lower])
                    .collect()
            })
            .collect();
        let mut read = |id| prefix.quotient(id).cloned();
        let own = pending
            .iter()
            .map(|variable| {
                let below = prefix.joined(*variable).below.clone();
                below.map(|below| quotient::merged(below, &mut read))
            })
            .collect();
        let over = pending
            .iter()
            .map(|variable| prefix.joined(*variable).above.as_ref())
            .collect();
        Self {
            pending,
            at,
            lowers,
            own,
            over,
        }
    }

    /// How many variables it is of.
    pub(super) fn len(&self) -> usize {
        self.pending.len()
    }
}

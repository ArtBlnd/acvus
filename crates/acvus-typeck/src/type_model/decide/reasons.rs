//! What a tie that is the error is made of.
//!
//! What is no type ([`Broken`]) has what met in it, and the reasons a check
//! gave ([`Reason`]). A join is of types and knows no variable, so the error
//! is said what it was made of where the tie is decided: the variables below
//! it, which are below a variable of it and are not of it.
//!
//! | made of | it is |
//! |---|---|
//! | the variables below it that are the error | the error propagated from them, and has that alone: what met is at the variable it met at |
//! | none of them | the error made here, by the variables below it and by the variables of it that say |

use super::*;

/// What the variables of a partition that are the error are made of.
pub(super) struct Reasons<'p, 'c, S>
where
    S: TypeSystem,
{
    pub(super) partition: &'p Partition<'c, S>,
    pub(super) ties: &'p Ties,
    /// Whether each is said from below.
    pub(super) from_below: &'p [bool],
    /// What each is.
    pub(super) values: &'p [Quotient<S>],
}

impl<'c, S> Reasons<'_, 'c, S>
where
    S: TypeSystem,
{
    /// What `member`, of the tie `members`, is: the error said what it is
    /// made of. An error made here is by the variables below the tie and by
    /// the other variables of it that say.
    pub(super) fn explained(
        &self,
        member: usize,
        members: &[usize],
        prefix: &Prefix<'c, Lift<S>>,
    ) -> Quotient<S> {
        let Quotient::Error(broken) = &self.values[member] else {
            return self.values[member].clone();
        };
        let partition = self.partition;
        let tie = self.ties.at(member);
        // The variables below the tie, and whether each is the error.
        let below: Vec<(ClassId, bool)> = members
            .iter()
            .flat_map(|member| prefix.below(partition.pending[*member]))
            .filter_map(|lower| match prefix.find(lower) {
                Some(observed) => {
                    let at = partition.at[&observed];
                    (self.ties.at(at) != tie).then(|| (lower, self.values[at].is_error()))
                }
                None => Some((
                    lower,
                    prefix.quotient(lower).is_some_and(Quotient::is_error),
                )),
            })
            .collect();
        let from: Vars = below
            .iter()
            .filter(|(_, is_error)| *is_error)
            .map(|(lower, _)| *lower)
            .collect();
        if !from.is_empty() {
            return Quotient::error(Reason::Propagated { by: from });
        }
        let by: Vars = below
            .iter()
            .map(|(lower, _)| *lower)
            .chain(
                members
                    .iter()
                    .filter(|other| **other != member && self.from_below[**other])
                    .map(|other| partition.pending[*other].id()),
            )
            .collect();
        Quotient::Error(broken.made_by(&by))
    }
}

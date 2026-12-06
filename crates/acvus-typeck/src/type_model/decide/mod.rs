//! What the variables of a partition are decided as.
//!
//! The solver observes a component by layers, lower ones first, and the
//! variables observed and not decided are a partition once they are decided
//! ([`decide`]). A partition is decided where each variable of it is said
//! what it is; while one is not, there is nothing to decide it by, the layer
//! is skipped, and the partition is one layer longer.
//!
//! One rule decides everything: what is below is joined, what is above is
//! met, and what is below is checked against what is above; where nothing is
//! below, what is decided is of what is above. What it is said along:
//!
//! | along | what there is | where |
//! |---|---|---|
//! | what is decided | a tie: the variables that are one type. A variable is of a partition only as it is read and as it is given back | [`Ties`] |
//! | the side | what is below, joined; what is above, met | [`Partition::above`], and what is below beside it |
//! | what is known | what is below, checked; nothing, and what is above is taken | [`sides::within`], [`sides::fallen`] |
//! | how deep | the head is decided here; a place of it is a variable, decided after | [`normal`] |
//!
//! A partition is decided in this order, nothing being drawn onto a variable
//! before the last:
//!
//! 1. it is read from the solver ([`Partition::read`]);
//! 2. each variable alone is what is below it ([`Partition::values`]), and
//!    one that nothing is said of is tied to each variable it is `bound`
//!    below ([`Ties::of_unsaid`]): `c ≥ t`, where nothing says what `t` is,
//!    makes `t` what `c` is;
//! 3. each tie is what its sides say ([`Partition::values`]); a tie nothing
//!    is said of waits for a layer more, or, no layer being left, is of
//!    what is above it ([`Partition::fallen`]): its default, or a generic,
//!    whose part is a variable made there;
//! 4. a tie that is the error is said what it is made of ([`Reasons`]);
//! 5. a tie that is a type is given one variable at each place
//!    ([`normal`]), once, and each variable of it is that. What a generic
//!    met is placed on its part there, and so is what is above it.
//!
//! Nothing above the partition is read.

mod normal;
mod partition;
mod reasons;
mod sides;
mod ties;

use super::*;
use normal::normal;
use partition::Partition;
use reasons::Reasons;
use sides::Below;
use ties::Ties;

/// The variables observed and not decided, as one partition, where each of
/// them is said what it is or no layer is left; skips otherwise.
pub(super) fn decide<'c, S, D>(prefix: &Prefix<'c, Lift<S>>, draw: &mut D) -> Step<'c, Lift<S>>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let partition = Partition::read(prefix);
    // Each variable alone: one that is not said to be one type is tied,
    // nothing being said of it or what is said being one of several.
    let alone = partition.values(&Ties::apart(partition.len()));
    let unsaid: Vec<bool> = alone
        .iter()
        .map(|alone| !matches!(alone, Below::Is(known) if !known.is_several()))
        .collect();
    // One that is tied to what is above it is not decided where what is
    // above it is cut off: the step is of some classes of a component only.
    let is_cut = (partition.pending.iter().zip(&unsaid))
        .any(|(variable, unsaid)| *unsaid && prefix.is_cut_above(*variable));
    if is_cut {
        return Step::Skip;
    }
    let ties = Ties::of_unsaid(&partition.lowers, &unsaid);
    // Each tie is said what it is, one type, or a layer more is observed.
    let is = partition.values(&ties);
    let is_one_type = |is: &Below<S>| matches!(is, Below::Is(known) if !known.is_several());
    if !prefix.is_last() && !is.iter().all(is_one_type) {
        return Step::Skip;
    }
    let values = partition.fallen(&ties, is, draw);

    let reasons = Reasons {
        partition: &partition,
        ties: &ties,
        unsaid: &unsaid,
        values: &values,
    };
    let mut decided: Vec<Option<Quotient<S>>> = vec![None; partition.len()];
    for members in ties.each() {
        if values[members[0]].is_error() {
            for &member in members {
                decided[member] = Some(reasons.explained(member, members, prefix));
            }
        } else {
            let above = partition.above(members);
            let value = normal(values[members[0]].clone(), above.as_ref(), prefix, draw);
            for &member in members {
                decided[member] = Some(value.clone());
            }
        }
    }
    let decided = decided
        .into_iter()
        .map(|decided| decided.expect("each variable is of one tie"));
    let decided = partition.pending.iter().copied().zip(decided).collect();
    // A step of some classes of a component only is of what is said
    // whatever is above it: the partition is committed, and the parts of
    // what it is are scheduled. The rest of the component may wait for one.
    if prefix.is_cut() {
        Step::Commit(decided)
    } else {
        Step::Decide(decided)
    }
}

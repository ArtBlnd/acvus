//! What follows from the natures a domain declares for its kinds.
//!
//! # Terms
//!
//! - A *kind* is a number in `0..16`, and a *kind set* is a set of kinds. A
//!   *relation* between two vertices, its *ends*, *brings* a kind set to each.
//! - Every kind has a *nature*, declared by the domain: a *level* at which
//!   what is of the kind is *read*, or none; whether it *shares a constructor*;
//!   and whether it *contracts*.
//! - A vertex *reads* a relation at a level when a kind the relation brings to it
//!   is read at that level or a lower one.
//!
//! # What each function answers
//!
//! - `lowest`: the lowest level at which a kind of a kind set is read, or
//!   none when none of them is read.
//! - `read_below`: whether a kind of a kind set is read at a level or a
//!   lower one.
//! - `levels`: one more than the highest level at which any kind is read,
//!   plus one for the level after all of them; 1 when no kind is read.
//! - `some_shares`: whether some kind of a kind set shares a constructor.
//! - `shares`: whether a relation brings a kind that shares a constructor to its
//!   ends. It brings one to both or to neither.
//! - `contracts`: whether every kind a relation brings to one end, and that is
//!   read at a level or a lower one, contracts. It is asked of a relation the
//!   vertex at that end reads at that level.
//! - `asks_nothing_of_itself`: whether every kind a relation brings to either
//!   end, and that is read at some level, contracts. A relation whose two ends
//!   are one vertex makes the value of that vertex come from itself; it
//!   asks nothing exactly when that is so of every kind it brings.
//! - `check`: nothing.
//!
//! These functions keep nothing and change nothing.
//!
//! # Panics
//!
//! `check` panics when a kind that contracts does not share a constructor, or
//! when being the same brings no kind to an end or brings a kind that does
//! not contract. `shares` panics when the relation brings a kind that shares a
//! constructor to one end and none to the other.

use crate::domain::{Domain, End, Relation};
use crate::structure::pending::Kinds;

/// The lowest level at which a kind of `kinds` is read.
pub fn lowest<D>(kinds: Kinds) -> Option<usize>
where
    D: Domain,
{
    kinds.each().filter_map(|kind| D::nature(kind).level).min()
}

/// Whether some kind of `kinds` is read at `level` or a lower one.
pub fn read_below<D>(kinds: Kinds, level: usize) -> bool
where
    D: Domain,
{
    lowest::<D>(kinds).is_some_and(|at| at <= level)
}

/// How many levels there are: those at which a kind is read, and one after
/// them.
pub fn levels<D>() -> usize
where
    D: Domain,
{
    let highest = (0..Kinds::COUNT)
        .filter_map(|kind| D::nature(kind).level)
        .max();
    highest.map_or(1, |highest| highest + 2)
}

/// Whether some kind of `kinds` shares a constructor.
pub fn some_shares<D>(kinds: Kinds) -> bool
where
    D: Domain,
{
    kinds.each().any(|kind| D::nature(kind).shares)
}

/// Whether `relation` brings a kind that shares a constructor to its ends.
///
/// # Panics
/// It brings one to one end and none to the other.
pub fn shares<D>(relation: Relation<D::Label>) -> bool
where
    D: Domain,
{
    let at = |end| some_shares::<D>(D::brings(relation, end));
    let (source, target) = (at(End::Source), at(End::Target));
    assert!(
        source == target,
        "a relation brings a kind that shares a constructor to both ends or to neither"
    );
    source
}

/// Whether every kind `relation` brings to `end_firing` that is read at `level` or a
/// lower one contracts.
pub fn contracts<D>(relation: Relation<D::Label>, end: End, level: usize) -> bool
where
    D: Domain,
{
    D::brings(relation, end)
        .each()
        .map(D::nature)
        .filter(|nature| nature.level.is_some_and(|at| at <= level))
        .all(|nature| nature.contracts)
}

/// Whether a relation like `relation` from a vertex to that same vertex asks
/// nothing of it.
pub fn asks_nothing_of_itself<D>(relation: Relation<D::Label>) -> bool
where
    D: Domain,
{
    [End::Source, End::Target]
        .into_iter()
        .flat_map(|end| D::brings(relation, end).each())
        .map(D::nature)
        .filter(|nature| nature.level.is_some())
        .all(|nature| nature.contracts)
}

/// Checks what the solver relies on of the natures of the kinds.
///
/// # Panics
/// A kind that contracts does not share a constructor; or being the same
/// brings no kind to an end, or brings one that does not contract.
pub fn check<D>()
where
    D: Domain,
{
    for kind in 0..Kinds::COUNT {
        let nature = D::nature(kind);
        assert!(
            !nature.contracts || nature.shares,
            "a kind that contracts shares a constructor"
        );
    }
    for end in [End::Source, End::Target] {
        let brought = D::brings(Relation::Same, end);
        assert!(
            !brought.is_empty() && brought.each().all(|kind| D::nature(kind).contracts),
            "what being the same brings contracts"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::{
        asks_nothing_of_itself, check, contracts, levels, lowest, read_below, shares, some_shares,
    };
    use crate::domain::{
        Decides, Declared, End, HandedDown, Input, Known, Last, Nature, Place, Relation, Rules,
        Step, Values, Verdict,
    };
    use crate::graph::store::Store;
    use crate::graph::toy::{CAST, Cast, Flow, LOWER, SAME, Toy, UPPER};
    use crate::structure::pending::Kinds;

    #[test]
    fn what_follows_from_the_natures_of_the_small_domain() {
        check::<Toy>();
        assert_eq!(levels::<Toy>(), 3);
        assert_eq!(lowest::<Toy>(LOWER.with(UPPER)), Some(0));
        assert_eq!(lowest::<Toy>(UPPER), Some(1));
        assert_eq!(lowest::<Toy>(Kinds::only(9)), None);
        assert_eq!(lowest::<Toy>(Kinds::NONE), None);
        assert!(read_below::<Toy>(SAME, 0));
        assert!(!read_below::<Toy>(UPPER, 0));
        assert!(read_below::<Toy>(UPPER, 1));
        assert!(!read_below::<Toy>(Kinds::only(9), 2));
        assert!(shares::<Toy>(Relation::Labelled(Flow)));
        assert!(shares::<Toy>(Relation::Same));
        assert!(!shares::<Toy>(Relation::Labelled(Cast)));
        assert!(some_shares::<Toy>(CAST.with(UPPER)));
        assert!(!some_shares::<Toy>(CAST));
        assert!(!some_shares::<Toy>(Kinds::NONE));
        assert!(contracts::<Toy>(Relation::Labelled(Flow), End::Target, 0));
        assert!(contracts::<Toy>(Relation::Labelled(Flow), End::Source, 1));
        assert!(contracts::<Toy>(Relation::Same, End::Source, 0));
        assert!(!contracts::<Toy>(Relation::Labelled(Cast), End::Target, 0));
        assert_eq!(Toy::brings(Relation::Labelled(Cast), End::Target), CAST);
        assert!(asks_nothing_of_itself::<Toy>(Relation::Labelled(Flow)));
        assert!(asks_nothing_of_itself::<Toy>(Relation::Same));
        assert!(!asks_nothing_of_itself::<Toy>(Relation::Labelled(Cast)));
    }

    /// A domain that declares its kinds in the way `N` says, wrongly for `N`
    /// below 4, and answers nothing else.
    ///
    /// - 0: kind 0 contracts and does not share a constructor.
    /// - 1: being the same brings kind 0, which does not contract.
    /// - 2: being the same brings nothing.
    /// - 3: a labelled relation brings kind 1, which shares a constructor, to its
    ///   target alone.
    /// - 4: no kind is read.
    /// - 5: a labelled relation brings kinds 0 and 1 to each end; kind 0 is read at
    ///   level 0, and kind 1, which does not contract, at level 1.
    struct Odd<const N: u8>;

    impl<const N: u8> Declared for Odd<N> {
        type Label = ();

        fn brings(relation: Relation<()>, end: End) -> Kinds {
            match (N, relation, end) {
                (2, Relation::Same, _) | (3, Relation::Labelled(()), End::Source) => Kinds::NONE,
                (_, Relation::Same, _) => Kinds::only(0),
                (5, Relation::Labelled(()), _) => Kinds::only(0).with(Kinds::only(1)),
                (_, Relation::Labelled(()), _) => Kinds::only(1),
            }
        }

        fn nature(kind: usize) -> Nature {
            let level = match N {
                4 => None,
                5 => Some(kind),
                _ => Some(0),
            };
            let (shares, contracts) = match (N, kind) {
                (0, 0) => (false, true),
                (1, 0) | (_, 1) => (true, false),
                (_, 0) => (true, true),
                _ => {
                    return Nature {
                        level: None,
                        shares: false,
                        contracts: false,
                    };
                }
            };
            Nature {
                level,
                shares,
                contracts,
            }
        }
    }

    impl<const N: u8> Values for Odd<N> {
        type Value = ();
        type Position = ();
        type Constructor = ();
        type Content = ();
        type Origin = ();
        type Refusal = ();

        fn constructor(&self, (): &()) {}

        fn position(&self, (): &(), (): &()) -> Option<Place<()>> {
            None
        }

        fn hand_down(&self, _: Relation<()>, (): &(), (): &()) -> HandedDown<Self> {
            Ok(Vec::new())
        }
    }

    impl<const N: u8> Decides for Odd<N> {
        fn decide_vertex(&self, _: usize, _: &[()], _: &[Input<'_, Self>]) -> Verdict<(), ()> {
            Verdict::Next
        }

        fn decide_vertex_at_last(&self, _: &[()], _: &[Input<'_, Self>]) -> Last<(), ()> {
            Last::Value(())
        }
    }

    impl<const N: u8> Rules for Odd<N> {
        type Rule = ();

        fn poll(&self, (): &(), _: &[Known<'_, Self>]) -> Step<Self> {
            Step::Fire(Vec::new())
        }
    }

    #[test]
    fn with_no_kind_read_there_is_one_level() {
        check::<Odd<4>>();
        assert_eq!(levels::<Odd<4>>(), 1);
        assert!(asks_nothing_of_itself::<Odd<4>>(Relation::Labelled(())));
    }

    #[test]
    fn a_relation_contracts_at_a_level_by_the_kinds_read_up_to_that_level() {
        check::<Odd<5>>();
        assert_eq!(levels::<Odd<5>>(), 3);
        let relation = Relation::Labelled(());
        assert!(shares::<Odd<5>>(relation));
        assert!(contracts::<Odd<5>>(relation, End::Source, 0));
        assert!(!contracts::<Odd<5>>(relation, End::Source, 1));
        assert!(!asks_nothing_of_itself::<Odd<5>>(relation));
    }

    #[test]
    #[should_panic(expected = "a kind that contracts shares a constructor")]
    fn a_kind_that_contracts_and_does_not_share_is_not_accepted() {
        check::<Odd<0>>();
    }

    #[test]
    #[should_panic(expected = "what being the same brings contracts")]
    fn being_the_same_does_not_bring_what_does_not_contract() {
        check::<Odd<1>>();
    }

    #[test]
    #[should_panic(expected = "what being the same brings contracts")]
    fn being_the_same_does_not_bring_nothing() {
        check::<Odd<2>>();
    }

    #[test]
    #[should_panic(expected = "a kind that contracts shares a constructor")]
    fn nothing_is_recorded_for_a_domain_whose_kinds_fail_the_check() {
        Store::<Odd<0>>::new();
    }

    #[test]
    #[should_panic(
        expected = "a relation brings a kind that shares a constructor to both ends or to neither"
    )]
    fn a_relation_does_not_share_a_constructor_at_one_end_alone() {
        shares::<Odd<3>>(Relation::Labelled(()));
    }
}

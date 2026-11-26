//! The shared category of variables that must have one category.
//!
//! # Terms
//!
//! - A *variable* stands for one type that is not yet known.
//! - A *category* is a value the domain gives for a type.
//! - Every variable has a *shared category*. It is *unknown* until it
//!   becomes *known*, and it becomes known at most once. A known shared
//!   category is one category; or *absent*: the variable is known to share
//!   a category with nothing that has one; or *failed*: it is absent, and
//!   something that could have given it a category failed. A shared
//!   category that is absent or failed is *closed*.
//! - Two variables *share one cell* when their shared categories are kept as
//!   one: both are unknown, or both are known and the same, now and after
//!   every later operation.
//! - A *waiter* waits for the shared category of a variable from when it is
//!   registered, while that shared category is unknown, until it becomes
//!   known.
//!
//! # Operations
//!
//! - `share` is told that two variables must have one category, with the
//!   *origin* of what says so.
//! - `sharers` lists the variables that share one cell with a variable, and
//!   `cell` gives the key their cell is kept under.
//! - `close` makes the shared category of a variable, which is unknown,
//!   known to be absent or to have failed, as it is told. It does not
//!   decide which, nor that it is either: the caller does.
//!
//! # What holds
//!
//! After `share` of two variables, exactly one of the following is true.
//!
//! 1. The two share one cell. If the shared category of one of them was
//!    known and the other's was not, the other's is now known and is the
//!    same, and every waiter that waited for it was put, once, among those
//!    woken.
//! 2. The shared categories of both were known before and are the same
//!    category. Nothing changed.
//! 3. The shared categories of both were known before and are two different
//!    categories. Nothing changed, and a refusal that names those two
//!    categories was put, once, with the origin, among the refusals to be
//!    taken.
//!
//! `share` answers `Clash` in the third case and `One` in the other two.
//! `share` never changes a shared category that is known.
//!
//! `sharers` of a variable yields every variable that shares one cell with
//! it, that variable among them, each exactly once, and yields no other.
//! `cell` gives the same key for two variables exactly when they share one
//! cell.
//!
//! After `close` of a variable, the shared category of every variable that
//! shares one cell with it is known to be what `close` was told, and every
//! waiter that waited for it was put, once, among those woken. Nothing else
//! changed.
//!
//! # How it is held
//!
//! The variables that share one cell form a chain. The variable under whose
//! key the cell is kept has the first and the last of the chain, and every
//! variable has the one after it. When two cells become one, the chain of
//! the one is joined to the end of the chain of the other.
//!
//! # Panics
//!
//! `close` is given a variable whose shared category is known.
//!
//! `share` panics when the shared category of either variable is closed. It was
//! made known as absent because nothing could say any more that the variable
//! must share a category with another; `share` being told so shows that to
//! have been wrong.

use crate::domain::Domain;
use crate::graph::store::{Cause, Shared, Store, Var};
use acvus_utils::{LocalFactory, LocalVec};

/// For every variable, its place in the chain of the variables it shares
/// one cell with.
pub struct Sharers {
    /// The variable after this one in its chain.
    next: LocalVec<Var, Option<Var>>,
    /// The first and the last of the chain, kept at the variable under whose
    /// key the cell is kept.
    ends: LocalVec<Var, (Var, Var)>,
}

impl Sharers {
    pub(super) fn new() -> Self {
        Self {
            next: LocalFactory::new().build_vec(|| unreachable!("no variable was made")),
            ends: LocalFactory::new().build_vec(|| unreachable!("no variable was made")),
        }
    }

    /// Issues the key of a new variable, alone in its chain.
    pub(super) fn fresh(&mut self) -> Var {
        let variable = self.next.push(None);
        let ends = self.ends.push((variable, variable));
        assert!(ends == variable, "a variable has one key in its chain");
        variable
    }

    /// Joins the chain kept at `absorbed` to the end of the chain kept at
    /// `kept`.
    fn join(&mut self, kept: Var, absorbed: Var) {
        let (first, last) = self.ends[absorbed];
        let (_, kept_last) = self.ends[kept];
        self.next[kept_last] = Some(first);
        self.ends[kept].1 = last;
    }
}

/// What a shared category is closed as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Closed {
    Absent,
    Failed,
}

/// Whether two variables told to have one category can.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sharing {
    One,
    Clash,
}

impl<D> Store<D>
where
    D: Domain,
{
    /// Records that `left` and `right` must have one category, as `origin`
    /// says.
    ///
    /// # Panics
    /// The shared category of `left` or of `right` is known to be absent.
    pub fn share(&mut self, left: Var, right: Var, origin: D::Origin) -> Sharing {
        if self.shared.named(left) == self.shared.named(right) {
            return Sharing::One;
        }
        let known = |shared: Option<&Shared<D::Category>>| match shared {
            Some(Shared::Has(category)) => Some(category.clone()),
            Some(Shared::Absent | Shared::Failed) => {
                panic!("a variable whose shared category is closed shares a category with none")
            }
            None => None,
        };
        let (of_left, of_right) = (known(self.shared.get(left)), known(self.shared.get(right)));
        if let (Some(of_left), Some(of_right)) = (of_left, of_right) {
            if of_left == of_right {
                return Sharing::One;
            }
            self.refused(vec![origin], Cause::Clash(of_left, of_right));
            return Sharing::Clash;
        }
        // The cell of the two is kept, from now on, under the key the cell of
        // `left` was kept under.
        let (kept, absorbed) = (self.shared.named(left), self.shared.named(right));
        let woken = self.shared.join(left, right);
        self.sharers.join(kept, absorbed);
        self.woken.extend(woken);
        Sharing::One
    }

    /// The key the cell of `variable` is kept under.
    pub fn cell(&self, variable: Var) -> Var {
        self.shared.named(variable)
    }

    /// Makes the unknown shared category of `variable` known to be absent,
    /// or to have failed, as `closed` says.
    ///
    /// # Panics
    /// The shared category of `variable` is known.
    pub fn close(&mut self, variable: Var, closed: Closed) {
        assert!(
            self.shared.get(variable).is_none(),
            "only an unknown shared category is closed"
        );
        let shared = match closed {
            Closed::Absent => Shared::Absent,
            Closed::Failed => Shared::Failed,
        };
        let woken = self.shared.set(variable, shared);
        self.woken.extend(woken);
    }

    /// The variables that share one cell with `variable`.
    pub fn sharers(&self, variable: Var) -> impl Iterator<Item = Var> + '_ {
        let (first, _) = self.sharers.ends[self.shared.named(variable)];
        std::iter::successors(Some(first), |&at| self.sharers.next[at])
    }
}

#[cfg(test)]
mod tests {
    use crate::domain::Wholes;
    use crate::graph::store::{BondId, Shared, Store, Var, Waiter};
    use crate::graph::toy::{Category, Mode, Toy, Whole};
    use crate::sample::Sample;
    use acvus_utils::LocalIdOps;

    const WHOLES: [Whole; 6] = [
        Whole::Unit,
        Whole::Number,
        Whole::Pair,
        Whole::Boxed,
        Whole::Reference(Mode::Exclusive),
        Whole::Reference(Mode::Shared),
    ];

    /// One cell as the list sees it: its category once known, and how many
    /// wait for it.
    #[derive(Default)]
    struct Group {
        category: Option<Category>,
        waiting: usize,
    }

    #[test]
    fn shared_categories_are_those_of_a_list_of_groups_after_every_operation() {
        for seed in 0..300 {
            let mut sample = Sample::new(seed);
            let toy = Toy;
            let mut store = Store::<Toy>::new();
            let mut variables: Vec<Var> = Vec::new();
            let mut group_of: Vec<usize> = Vec::new();
            let mut groups: Vec<Group> = Vec::new();
            let mut clashes: Vec<u32> = Vec::new();
            for step in 0..60u32 {
                let choice = sample.below(10);
                if variables.is_empty() || choice <= 2 {
                    variables.push(store.open(0));
                    group_of.push(groups.len());
                    groups.push(Group::default());
                } else if choice <= 4 {
                    let whole = WHOLES[sample.below(WHOLES.len())];
                    variables.push(store.born(&toy, whole, Vec::new()));
                    group_of.push(groups.len());
                    groups.push(Group {
                        category: Some(toy.category(&whole)),
                        waiting: 0,
                    });
                } else if choice == 5 {
                    // A waiter is registered where the shared category is unknown.
                    let at = sample.below(variables.len());
                    let waiter = Waiter::Bond(BondId::from_raw(0));
                    if store.shared.wait(variables[at], waiter).is_none() {
                        groups[group_of[at]].waiting += 1;
                    }
                } else {
                    let (left, right) =
                        (sample.below(variables.len()), sample.below(variables.len()));
                    store.share(variables[left], variables[right], step);
                    let (into, from) = (group_of[left], group_of[right]);
                    let mut woken = 0;
                    if into != from {
                        match (groups[into].category, groups[from].category) {
                            (Some(one), Some(other)) => {
                                if one != other {
                                    clashes.push(step);
                                }
                            }
                            (one, other) => {
                                woken = match (one, other) {
                                    (Some(_), None) => groups[from].waiting,
                                    (None, Some(_)) => groups[into].waiting,
                                    _ => 0,
                                };
                                let moved = std::mem::take(&mut groups[from]);
                                groups[into].category = one.or(other);
                                groups[into].waiting = if groups[into].category.is_some() {
                                    0
                                } else {
                                    groups[into].waiting + moved.waiting
                                };
                                for group in &mut group_of {
                                    if *group == from {
                                        *group = into;
                                    }
                                }
                            }
                        }
                    }
                    assert_eq!(store.take_woken().len(), woken, "seed {seed}");
                }
                for (at, &variable) in variables.iter().enumerate() {
                    let mut listed: Vec<usize> = store.sharers(variable).map(Var::to_raw).collect();
                    listed.sort_unstable();
                    let together: Vec<usize> = (0..variables.len())
                        .filter(|&other| group_of[other] == group_of[at])
                        .collect();
                    assert_eq!(listed, together, "seed {seed}");
                    let expected = groups[group_of[at]].category.map(Shared::Has);
                    assert_eq!(store.shared(variable), expected.as_ref(), "seed {seed}");
                }
                let told: Vec<u32> = store.refusals.iter().map(|met| met.origins[0]).collect();
                assert_eq!(told, clashes, "seed {seed}");
            }
        }
    }

    #[test]
    #[should_panic(
        expected = "a variable whose shared category is closed shares a category with none"
    )]
    fn a_variable_known_to_share_with_none_is_not_made_to_share() {
        let mut store = Store::<Toy>::new();
        let (absent, other) = (store.open(0), store.open(0));
        store.shared.set(absent, Shared::Absent);
        store.share(absent, other, 0);
    }

    #[test]
    #[should_panic(expected = "only an unknown shared category is closed")]
    fn a_known_shared_category_is_not_made_absent() {
        let mut store = Store::<Toy>::new();
        let number = store.born(&Toy, Whole::Number, Vec::new());
        store.close(number, super::Closed::Absent);
    }

    #[test]
    #[should_panic(
        expected = "a variable whose shared category is closed shares a category with none"
    )]
    fn a_variable_whose_shared_category_failed_is_not_made_to_share() {
        let mut store = Store::<Toy>::new();
        let (failed, other) = (store.open(0), store.open(0));
        store.close(failed, super::Closed::Failed);
        assert_eq!(store.shared(failed), Some(&Shared::Failed));
        store.share(failed, other, 0);
    }
}

//! Join and meet: the operation of a semilattice, each as a trait.

/// What can be joined: two come to the least that is above both.
///
/// `self` is what was joined so far, and is used up; `other` is read.
///
/// # Laws
///
/// As values, for every `a`, `b` and `c`:
///
/// - joining `a` with `b` is joining `b` with `a`;
/// - joining `a` with `b` and then with `c` is joining `a` with what `b`
///   and `c` join to;
/// - joining `a` with `a` is `a`.
///
/// So what several join to is of them alone: not of the order they were
/// joined in, nor of how often one of them was. Nothing checks the laws.
pub trait SemiLatticeJoin {
    /// What `self` and `other` are together: the least that is above both.
    #[must_use]
    fn join(self, other: &Self) -> Self;
}

/// What can be met: two come to the greatest that is below both.
///
/// `self` is what was met so far, and is used up; `other` is read.
///
/// # Laws
///
/// As values, for every `a`, `b` and `c`:
///
/// - meeting `a` with `b` is meeting `b` with `a`;
/// - meeting `a` with `b` and then with `c` is meeting `a` with what `b`
///   and `c` meet at;
/// - meeting `a` with `a` is `a`.
///
/// So what several meet at is of them alone: not of the order they were met
/// in, nor of how often one of them was. Nothing checks the laws.
pub trait SemiLatticeMeet {
    /// What `self` and `other` have in common: the greatest that is below
    /// both.
    #[must_use]
    fn meet(self, other: &Self) -> Self;
}

//! Which variables of a partition are one type.

/// The ties of a partition: each variable is of one, and the variables of
/// one are one type.
pub(super) struct Ties {
    /// The variables of each tie, lower ones first; the ties are in the
    /// order of their first variables.
    each: Vec<Vec<usize>>,
    /// Which tie each variable is of: where the tie is in `each`.
    at: Vec<usize>,
}

impl Ties {
    /// Each of `variables` variables a tie of its own.
    pub(super) fn apart(variables: usize) -> Self {
        Self::of((0..variables).collect())
    }

    /// Each variable tied to each variable it is below, by `lowers`, the
    /// variables below each, where `is_tied` says so of the lower and the
    /// upper.
    pub(super) fn of_bounds<F>(lowers: &[Vec<usize>], is_tied: F) -> Self
    where
        F: Fn(usize, usize) -> bool,
    {
        // The one each is tied to, itself where its tie is named by it.
        let mut to: Vec<usize> = (0..lowers.len()).collect();
        for (index, below) in lowers.iter().enumerate() {
            for &lower in below {
                if is_tied(lower, index) {
                    let (lower, index) = (named_by(&to, lower), named_by(&to, index));
                    to[lower] = index;
                }
            }
        }
        Self::of((0..to.len()).map(|index| named_by(&to, index)).collect())
    }

    /// The ties of variables named alike by `named`.
    fn of(named: Vec<usize>) -> Self {
        let mut tie_of: Vec<Option<usize>> = vec![None; named.len()];
        let mut each: Vec<Vec<usize>> = Vec::new();
        let mut at: Vec<usize> = Vec::with_capacity(named.len());
        for (index, name) in named.into_iter().enumerate() {
            let tie = *tie_of[name].get_or_insert(each.len());
            if tie == each.len() {
                each.push(Vec::new());
            }
            each[tie].push(index);
            at.push(tie);
        }
        Self { each, at }
    }

    /// The variables of each tie, lower ones first, the ties in the order
    /// of their first variables.
    pub(super) fn each(&self) -> &[Vec<usize>] {
        &self.each
    }

    /// Which tie `index` is of: where it is in [`each`](Self::each).
    pub(super) fn at(&self, index: usize) -> usize {
        self.at[index]
    }
}

/// The variable the tie of `index` is named by, where `to` is the one each
/// is tied to.
fn named_by(to: &[usize], mut index: usize) -> usize {
    while to[index] != index {
        index = to[index];
    }
    index
}

//! G4: a conditional rule records only after its alternatives have settled
//! on one.
//!
//! Signature: `ordered`, `unordered`, `best`.
//! Axiom: a `Chosen<A>` is built here and nowhere else, so a function that
//! takes one records the relations of an alternative that was determined.

/// The value of an alternative's condition over the properties settled so
/// far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Truth {
    True,
    False,
    Unknown,
}

impl Truth {
    pub fn of(value: bool) -> Truth {
        if value { Truth::True } else { Truth::False }
    }
}

/// The alternative a conditional rule settled on.
#[derive(Debug)]
pub struct Chosen<A>(A);

impl<A> Chosen<A> {
    pub fn get(&self) -> &A {
        &self.0
    }

    pub fn into_inner(self) -> A {
        self.0
    }

    /// The same alternative under another name.
    pub fn map<B, F>(self, name: F) -> Chosen<B>
    where
        F: FnOnce(A) -> B,
    {
        Chosen(name(self.0))
    }
}

#[derive(Debug)]
pub enum Choice<A> {
    Chosen(Chosen<A>),
    /// Some condition is not settled yet.
    Open,
    /// Every alternative is false.
    NoneTrue,
    /// More than one alternative is true; `best` may still rank them.
    Several(Vec<A>),
}

/// S9-2, B6: the first alternative that is true once all before it are
/// false.
pub fn ordered<A, I>(alternatives: I) -> Choice<A>
where
    I: IntoIterator<Item = (A, Truth)>,
{
    for (alternative, truth) in alternatives {
        match truth {
            Truth::False => continue,
            Truth::True => return Choice::Chosen(Chosen(alternative)),
            Truth::Unknown => return Choice::Open,
        }
    }
    Choice::NoneTrue
}

/// S9-2, B7: the only alternative that is not false.
pub fn unordered<A, I>(alternatives: I) -> Choice<A>
where
    I: IntoIterator<Item = (A, Truth)>,
{
    let mut open = false;
    let mut live: Vec<A> = Vec::new();
    for (alternative, truth) in alternatives {
        if truth == Truth::False {
            continue;
        }
        open |= truth == Truth::Unknown;
        live.push(alternative);
    }
    match live.len() {
        0 => Choice::NoneTrue,
        1 => Choice::Chosen(Chosen(live.remove(0))),
        _ if open => Choice::Open,
        _ => Choice::Several(live),
    }
}

/// B7-3: among several true alternatives, the one whose grade is the
/// highest at every argument, if exactly one is.
pub fn best<A, G, F>(alternatives: Vec<A>, grades: F) -> Result<Chosen<A>, Vec<A>>
where
    G: Ord,
    F: Fn(&A) -> Vec<G>,
{
    let table: Vec<Vec<G>> = alternatives.iter().map(&grades).collect();
    let width = table.iter().map(Vec::len).min().unwrap_or(0);
    let top = |column: usize| table.iter().map(|row| &row[column]).max();
    let winners: Vec<usize> = (0..table.len())
        .filter(|row| (0..width).all(|column| Some(&table[*row][column]) == top(column)))
        .collect();
    let [winner] = winners[..] else {
        return Err(alternatives);
    };
    let mut alternatives = alternatives;
    Ok(Chosen(alternatives.swap_remove(winner)))
}

/// S9-2: among alternatives not known false, the one that is strictly
/// above every other on the inputs settled so far, if there is one.
pub fn dominant<A, F>(alternatives: Vec<A>, above: F) -> Result<Chosen<A>, Vec<A>>
where
    F: Fn(&A, &A) -> bool,
{
    let dominates = |i: usize| {
        alternatives.iter().enumerate().all(|(j, other)| i == j || above(&alternatives[i], other))
    };
    let winners: Vec<usize> = (0..alternatives.len()).filter(|i| dominates(*i)).collect();
    let [winner] = winners[..] else {
        return Err(alternatives);
    };
    let mut alternatives = alternatives;
    Ok(Chosen(alternatives.swap_remove(winner)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ordered_choice_waits_for_the_alternatives_before_it() {
        let open = ordered([("a", Truth::Unknown), ("b", Truth::True)]);
        assert!(matches!(open, Choice::Open));
        let second = ordered([("a", Truth::False), ("b", Truth::True)]);
        assert!(matches!(second, Choice::Chosen(c) if *c.get() == "b"));
    }

    #[test]
    fn an_unordered_choice_takes_the_only_one_not_false() {
        let one = unordered([("a", Truth::False), ("b", Truth::Unknown)]);
        assert!(matches!(one, Choice::Chosen(c) if *c.get() == "b"));
        let two = unordered([("a", Truth::Unknown), ("b", Truth::True)]);
        assert!(matches!(two, Choice::Open));
    }

    #[test]
    fn the_dominant_is_strictly_above_every_other() {
        assert!(dominant(vec![1, 1], |a, b| a > b).is_err());
        assert_eq!(*dominant(vec![1, 3, 2], |a, b| a > b).expect("3 is above").get(), 3);
    }

    #[test]
    fn the_best_is_highest_at_every_argument() {
        assert!(best(vec![[2, 1], [1, 2]], |g| g.to_vec()).is_err());
        let chosen = best(vec![[2, 2], [1, 2]], |g| g.to_vec()).expect("one dominates");
        assert_eq!(*chosen.get(), [2, 2]);
    }
}

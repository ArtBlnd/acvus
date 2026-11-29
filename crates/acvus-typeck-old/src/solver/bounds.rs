//! Which classes are below which.

use std::collections::{HashMap, HashSet};

use super::ClassId;

/// The classes that are below one another: a directed graph over the
/// classes of a graph.
///
/// Three things hold of it whatever is done to it, so that what is below a
/// class is read off as it is kept:
///
/// - A class is named by its representative, and by no id that has been
///   merged away.
/// - A class is not below itself.
/// - A class is below another once.
///
/// A bound is kept from both of its ends. What is below a class is what is
/// asked for; what a class is below is what finds, when the class is merged
/// away, the classes that have it below them.
///
/// So what is below a class is answered without going through anything, and
/// a change costs one step for each bound that ends at the class that is
/// changed.
#[derive(Default)]
pub(crate) struct Bounds {
    below: Ends,
    above: Ends,
    /// What is below a class that nothing is below.
    nothing: HashSet<ClassId>,
}

/// For each class, the classes at the other end of its bounds, one way.
type Ends = HashMap<ClassId, HashSet<ClassId>>;

impl Bounds {
    /// The classes below `class`, a representative: each once, and `class`
    /// not among them.
    pub(crate) fn below(&self, class: ClassId) -> &HashSet<ClassId> {
        self.below.get(&class).unwrap_or(&self.nothing)
    }

    /// Puts `lower` below `class`, both representatives. A class is not put
    /// below itself, and one that is there already is there once.
    pub(crate) fn put_below(&mut self, lower: ClassId, class: ClassId) {
        if lower != class {
            self.below.entry(class).or_default().insert(lower);
            self.above.entry(lower).or_default().insert(class);
        }
    }

    /// `from` is merged into `into`: what was below either is below `into`,
    /// and `into` is below what either was below. `from` is named by no
    /// bound from here on.
    ///
    /// It takes one step for each bound `from` was an end of.
    pub(crate) fn merge(&mut self, from: ClassId, into: ClassId) {
        redirect(&mut self.below, &mut self.above, from, into);
        redirect(&mut self.above, &mut self.below, from, into);
    }

    /// How many bounds `class` is an end of: what merging it into another
    /// class moves.
    pub(crate) fn bounds_of(&self, class: ClassId) -> usize {
        self.below(class).len() + self.above.get(&class).map_or(0, HashSet::len)
    }
}

/// Gives `into` the ends that `ends` has for `from`, and has `others`, which
/// keeps the same bounds from their other ends, name `into` where it named
/// `from`. `into` is named for itself in neither.
fn redirect(ends: &mut Ends, others: &mut Ends, from: ClassId, into: ClassId) {
    let moved = ends.remove(&from).unwrap_or_default();
    for other in &moved {
        let named = others.entry(*other).or_default();
        named.remove(&from);
        if *other != into {
            named.insert(into);
        }
    }
    let kept = ends.entry(into).or_default();
    kept.extend(moved);
    kept.remove(&from);
    kept.remove(&into);
}

#[cfg(test)]
mod tests {
    use acvus_utils::LocalFactory;

    use super::*;

    fn classes<const N: usize>() -> [ClassId; N] {
        let mut factory = LocalFactory::<ClassId>::new();
        [(); N].map(|()| factory.next())
    }

    #[test]
    fn a_class_is_below_another_once_and_is_not_below_itself() {
        let [a, b] = classes();
        let mut bounds = Bounds::default();

        bounds.put_below(a, b);
        bounds.put_below(a, b);
        bounds.put_below(b, b);

        assert_eq!(*bounds.below(b), HashSet::from([a]));
        assert!(bounds.below(a).is_empty());
    }

    /// `a` is below `b`, `b` below `c`, `c` below `d`, and `a` below `c` too.
    /// `b` is merged into `c`: `a` is below the one class once, the class is
    /// not below itself, and it is below `d`.
    #[test]
    fn merging_keeps_every_bound_at_the_class_that_is_left_and_none_from_it_to_itself() {
        let [a, b, c, d] = classes();
        let mut bounds = Bounds::default();
        for (lower, class) in [(a, b), (b, c), (c, d), (a, c)] {
            bounds.put_below(lower, class);
        }

        bounds.merge(b, c);

        assert_eq!(*bounds.below(c), HashSet::from([a]));
        assert_eq!(*bounds.below(d), HashSet::from([c]));
        assert!(bounds.below(b).is_empty());
        assert_eq!(bounds.bounds_of(c), 2);
        assert_eq!(bounds.bounds_of(a), 1);
    }
}

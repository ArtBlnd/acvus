//! Which classes are below which.

use std::collections::HashSet;
use std::mem;

use super::ClassId;

/// The classes that are below one another: a directed graph over the
/// classes of a graph.
///
/// Three things hold of it whatever is done to it, so that the bounds of a
/// class are read off as they are kept:
///
/// - A class is named by its name, and by no id that has been merged away.
/// - A class is not below itself.
/// - A class is below another once.
///
/// A bound is kept from both of its ends, at the id that names the class,
/// and nothing is ever taken out but what merging makes a bound from a class
/// to itself or a second bound between two classes.
///
/// So what is below a class, and what is above it, is answered without going
/// through anything; putting a class below another costs two insertions;
/// and a merge costs one step for each bound that ends at the class that is
/// merged away.
#[derive(Default)]
pub(super) struct Bounds {
    /// For each id, the classes below the class it names.
    below: Ends,
    /// For each id, the classes above the class it names.
    above: Ends,
}

/// For each id, the classes at the other end of the bounds of the class it
/// names, one way. An id that names no class any more has none.
type Ends = Vec<HashSet<ClassId>>;

impl Bounds {
    /// Adds the id after the last that was added, which names a class with
    /// no bounds.
    pub(super) fn add(&mut self) {
        self.below.push(HashSet::new());
        self.above.push(HashSet::new());
    }

    /// The classes below `class`, a name: each once, and `class` not among
    /// them.
    pub(super) fn below(&self, class: ClassId) -> &HashSet<ClassId> {
        &self.below[class.index()]
    }

    /// The classes above `class`, a name: each once, and `class` not among
    /// them.
    pub(super) fn above(&self, class: ClassId) -> &HashSet<ClassId> {
        &self.above[class.index()]
    }

    /// How many bounds `class` is an end of: what merging it away moves.
    pub(super) fn degree(&self, class: ClassId) -> usize {
        self.below(class).len() + self.above(class).len()
    }

    /// Puts `lower` below `class`, both names, and says whether it was not
    /// there already. A class is not put below itself.
    pub(super) fn put_below(&mut self, lower: ClassId, class: ClassId) -> bool {
        if lower == class || !self.below[class.index()].insert(lower) {
            return false;
        }
        self.above[lower.index()].insert(class);
        true
    }

    /// `from` is merged into `into`: what was below either is below `into`,
    /// and `into` is below what either was below. `from` is named by no
    /// bound from here on.
    pub(super) fn merge(&mut self, from: ClassId, into: ClassId) {
        redirect(&mut self.below, &mut self.above, from, into);
        redirect(&mut self.above, &mut self.below, from, into);
    }
}

/// Gives `into` the ends that `ends` has for `from`, and has `others`, which
/// keeps the same bounds from their other ends, name `into` where it named
/// `from`. `into` is named for itself in neither.
fn redirect(ends: &mut Ends, others: &mut Ends, from: ClassId, into: ClassId) {
    let mut moved = mem::take(&mut ends[from.index()]);
    for other in &moved {
        let named = &mut others[other.index()];
        named.remove(&from);
        if *other != into {
            named.insert(into);
        }
    }
    let kept = &mut ends[into.index()];
    // The larger of the two sets is the one that is added to.
    if kept.len() < moved.len() {
        mem::swap(kept, &mut moved);
    }
    kept.extend(moved);
    kept.remove(&from);
    kept.remove(&into);
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    /// Bounds over a few classes, each named by its one id.
    pub(in crate::graph) fn classes<const N: usize>() -> (Bounds, [ClassId; N]) {
        let mut bounds = Bounds::default();
        let mut next = 0;
        let ids = [(); N].map(|()| {
            bounds.add();
            next += 1;
            ClassId(next - 1)
        });
        (bounds, ids)
    }

    #[test]
    fn a_class_is_below_another_once_and_is_not_below_itself() {
        let (mut bounds, [a, b]) = classes();

        assert!(bounds.put_below(a, b));
        assert!(!bounds.put_below(a, b));
        assert!(!bounds.put_below(b, b));

        assert_eq!(*bounds.below(b), HashSet::from([a]));
        assert_eq!(*bounds.above(a), HashSet::from([b]));
        assert!(bounds.below(a).is_empty());
        assert!(bounds.above(b).is_empty());
    }

    /// `a` is below `b`, `b` below `c`, `c` below `d`, and `a` below `c` too.
    /// `b` is merged into `c`: `a` is below the one class once, the class is
    /// not below itself, and it is below `d`.
    #[test]
    fn merging_keeps_every_bound_at_the_class_that_is_left_and_none_from_it_to_itself() {
        let (mut bounds, [a, b, c, d]) = classes();
        for (lower, class) in [(a, b), (b, c), (c, d), (a, c)] {
            bounds.put_below(lower, class);
        }

        bounds.merge(b, c);

        assert_eq!(*bounds.below(c), HashSet::from([a]));
        assert_eq!(*bounds.above(a), HashSet::from([c]));
        assert_eq!(*bounds.below(d), HashSet::from([c]));
        assert_eq!(*bounds.above(c), HashSet::from([d]));
        assert_eq!(bounds.degree(b), 0);
        assert_eq!(bounds.degree(c), 2);
        assert_eq!(bounds.degree(a), 1);
    }

    /// The same kind of merge the other way, of the class with more bounds
    /// into the one with fewer: the bounds are the same.
    #[test]
    fn merging_the_class_with_more_bounds_away_keeps_the_same_bounds() {
        let (mut bounds, [a, b, c, d, e]) = classes();
        for (lower, class) in [(a, b), (c, b), (d, b), (b, e), (a, e)] {
            bounds.put_below(lower, class);
        }

        bounds.merge(b, e);

        assert_eq!(*bounds.below(e), HashSet::from([a, c, d]));
        for lower in [a, c, d] {
            assert_eq!(*bounds.above(lower), HashSet::from([e]));
        }
        assert!(bounds.above(e).is_empty());
    }
}

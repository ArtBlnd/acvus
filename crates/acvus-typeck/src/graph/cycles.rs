//! The classes that wait for one another.

use std::collections::{HashMap, hash_set};

use super::ClassId;
use super::bounds::Bounds;

/// The classes that wait for one another, among those `from` wait for: each
/// group of two classes or more of which every one waits for every other, by
/// way of classes for which `open` holds. `from` are names.
///
/// A class waits for the classes below it. A class for which `is_held_up`
/// holds, and below which no class is for which `is_undecided` holds, has
/// nothing more to be decided from: it waits for the classes above it for
/// which `is_undecided` holds, which wait for it.
///
/// The groups are the strongly connected components of that waiting, found
/// with Tarjan's algorithm, which goes through each class it reaches and
/// each bound of it once.
///
/// A class for which `open` does not hold is in no group, and no group is
/// looked for by way of it. A group that one of `from` is in is found
/// whole.
pub(super) fn waiting_for_one_another<I, F, G, H>(
    bounds: &Bounds,
    from: I,
    open: F,
    is_held_up: G,
    is_undecided: H,
) -> Vec<Vec<ClassId>>
where
    I: IntoIterator<Item = ClassId>,
    F: Fn(ClassId) -> bool,
    G: Fn(ClassId) -> bool,
    H: Fn(ClassId) -> bool,
{
    // What `class` waits for: the classes below it, or those above it where
    // nothing more is to come from below. With them, whether they are the
    // ones above.
    let waited_for = |class: ClassId| {
        let below = bounds.below(class);
        let is_all_below_decided = below.iter().all(|lower| !is_undecided(*lower));
        if is_all_below_decided && is_held_up(class) {
            (bounds.above(class).iter(), true)
        } else {
            (below.iter(), false)
        }
    };

    let mut search = Search::default();
    for start in from {
        if search.reached.contains_key(&start) || !open(start) {
            continue;
        }
        // The classes on the way from `start`, each with the classes it
        // waits for that are still to be gone into.
        let (waited, is_above) = waited_for(start);
        let mut path: Vec<(ClassId, hash_set::Iter<'_, ClassId>, bool)> =
            vec![(start, waited, is_above)];
        search.reach(start);
        while let Some((class, waited, is_above)) = path.last_mut() {
            let class = *class;
            match waited.next().copied() {
                Some(next) if !open(next) => {}
                // What is above and has its quotient waits for nothing.
                Some(next) if *is_above && !is_undecided(next) => {}
                Some(next) => match search.reached.get(&next) {
                    None => {
                        search.reach(next);
                        let (waited, is_above) = waited_for(next);
                        path.push((next, waited, is_above));
                    }
                    // A class that is still unclosed is above `class` on the
                    // path, or in a group with one that is.
                    Some(reached) if reached.unclosed => {
                        let order = reached.order;
                        search.reaches(class, order);
                    }
                    Some(_) => {}
                },
                None => {
                    path.pop();
                    let Reached { order, least, .. } = search.reached[&class];
                    if let Some((waiting, _, _)) = path.last() {
                        search.reaches(*waiting, least);
                    }
                    if least == order {
                        search.close(class);
                    }
                }
            }
        }
    }
    search.groups
}

/// A search for the classes that are below one another.
#[derive(Default)]
struct Search {
    reached: HashMap<ClassId, Reached>,
    /// The classes reached that are in no closed group yet, in the order
    /// they were reached.
    unclosed: Vec<ClassId>,
    groups: Vec<Vec<ClassId>>,
}

/// What a search knows of a class it has reached.
#[derive(Clone, Copy)]
struct Reached {
    /// How many classes were reached before it.
    order: usize,
    /// The least `order` of an unclosed class that is known to be below it.
    /// If this is its own once everything below it is gone through, no
    /// class reached before it is below it, and its group is closed.
    least: usize,
    unclosed: bool,
}

impl Search {
    fn reach(&mut self, class: ClassId) {
        let order = self.reached.len();
        self.reached.insert(
            class,
            Reached {
                order,
                least: order,
                unclosed: true,
            },
        );
        self.unclosed.push(class);
    }

    /// `class` is above a class whose `order` or `least` this is.
    fn reaches(&mut self, class: ClassId, order: usize) {
        let reached = self
            .reached
            .get_mut(&class)
            .expect("a class on the path is reached");
        reached.least = reached.least.min(order);
    }

    /// Closes the group of `class`: every class reached since `class` that
    /// is still unclosed.
    fn close(&mut self, class: ClassId) {
        let mut group = Vec::new();
        loop {
            let member = self.unclosed.pop().expect("`class` is unclosed");
            self.reached
                .get_mut(&member)
                .expect("an unclosed class is reached")
                .unclosed = false;
            group.push(member);
            if member == class {
                break;
            }
        }
        if group.len() > 1 {
            self.groups.push(group);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::super::bounds::tests::classes;
    use super::*;

    /// The groups found below `from`, each as the set of its classes.
    fn groups<F>(bounds: &Bounds, from: &[ClassId], open: F) -> Vec<HashSet<ClassId>>
    where
        F: Fn(ClassId) -> bool,
    {
        let found =
            waiting_for_one_another(bounds, from.iter().copied(), open, |_| false, |_| false);
        found
            .into_iter()
            .map(|group| group.into_iter().collect())
            .collect()
    }

    /// Whether `found` are the groups `groups`, each once, in any order.
    fn are_groups(found: &[HashSet<ClassId>], groups: &[&[ClassId]]) -> bool {
        found.len() == groups.len()
            && groups
                .iter()
                .all(|group| found.contains(&group.iter().copied().collect()))
    }

    #[test]
    fn classes_in_a_ring_of_lower_bounds_are_a_group_and_classes_in_a_chain_are_not() {
        let (mut bounds, [a, b, c, d, e, f]) = classes();
        // `a` and `b` are below one another; `c`, `d`, `e` are in a ring,
        // and `a` is below `d`; `f` is above the ring and above `a`, and
        // nothing is above `f`.
        for (lower, class) in [
            (a, b),
            (b, a),
            (c, d),
            (d, e),
            (e, c),
            (a, d),
            (e, f),
            (a, f),
        ] {
            bounds.put_below(lower, class);
        }

        let both: [&[ClassId]; 2] = [&[a, b], &[c, d, e]];
        assert!(are_groups(&groups(&bounds, &[f], |_| true), &both));
        assert!(are_groups(&groups(&bounds, &[a, d], |_| true), &both));
        assert!(are_groups(
            &groups(&bounds, &[b, a, b], |_| true),
            &[&[a, b]]
        ));
    }

    /// `a`, `b`, `c` are in a ring, and `d` is above it.
    #[test]
    fn a_group_is_found_whole_from_any_class_of_it_and_from_what_is_above_it() {
        let (mut bounds, [a, b, c, d]) = classes();
        for (lower, class) in [(a, b), (b, c), (c, a), (a, d)] {
            bounds.put_below(lower, class);
        }

        for from in [a, b, c, d] {
            assert!(are_groups(
                &groups(&bounds, &[from], |_| true),
                &[&[a, b, c]]
            ));
        }
        assert!(groups(&bounds, &[], |_| true).is_empty());
    }

    /// `a` and `b` are below `c`, nothing is below them, and `c` is below
    /// `d`: `a` and `b` wait for `c`, which waits for them, and `d` waits for
    /// `c` alone.
    #[test]
    fn a_class_nothing_is_below_is_a_group_with_the_undecided_class_above_it() {
        let (mut bounds, [a, b, c, d]) = classes();
        for (lower, class) in [(a, c), (b, c), (c, d)] {
            bounds.put_below(lower, class);
        }
        let found = |is_held_up: &dyn Fn(ClassId) -> bool,
                     is_undecided: &dyn Fn(ClassId) -> bool|
         -> Vec<HashSet<ClassId>> {
            waiting_for_one_another(&bounds, [d], |_| true, is_held_up, is_undecided)
                .into_iter()
                .map(|group| group.into_iter().collect())
                .collect()
        };

        assert!(are_groups(&found(&|_| true, &|_| true), &[&[a, b, c]]));
        // `b` is not held up: it waits for nothing.
        assert!(are_groups(
            &found(&|class| class != b, &|_| true),
            &[&[a, c]]
        ));
        // `c` has its quotient: nothing waits for what is above.
        assert!(found(&|_| true, &|class| class != c).is_empty());
    }

    /// `a` is below `b`, which is below `c`. `a` has its quotient, and `b`
    /// and `c` have none: nothing more comes to `b` from below, so it waits
    /// for `c`, which waits for it.
    #[test]
    fn a_class_whose_lower_bounds_are_all_decided_is_a_group_with_the_undecided_class_above_it() {
        let (mut bounds, [a, b, c]) = classes();
        for (lower, class) in [(a, b), (b, c)] {
            bounds.put_below(lower, class);
        }
        let found: Vec<HashSet<ClassId>> =
            waiting_for_one_another(&bounds, [c], |_| true, |_| true, |class| class != a)
                .into_iter()
                .map(|group| group.into_iter().collect())
                .collect();

        assert!(are_groups(&found, &[&[b, c]]));
    }

    #[test]
    fn a_class_that_is_not_open_is_in_no_group_and_no_group_is_found_by_way_of_it() {
        let (mut bounds, [a, b, c]) = classes();
        for (lower, class) in [(a, b), (b, c), (c, a)] {
            bounds.put_below(lower, class);
        }

        assert!(are_groups(&groups(&bounds, &[a], |_| true), &[&[a, b, c]]));
        assert!(groups(&bounds, &[a, b, c], |class| class != b).is_empty());
    }
}

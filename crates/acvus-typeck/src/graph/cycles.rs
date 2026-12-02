//! The classes that are below one another.

use std::collections::{HashMap, hash_set};

use super::ClassId;
use super::bounds::Bounds;

/// The cycles of lower bounds among the classes that are below `from`: each
/// group of two classes or more of which every one is below every other, by
/// way of classes for which `open` holds. `from` are names.
///
/// They are the strongly connected components of those bounds, found with
/// Tarjan's algorithm, which goes through each class it reaches and each
/// bound of it once.
///
/// A class for which `open` does not hold is in no group, and no group is
/// looked for by way of it. A group that one of `from` is in is found
/// whole: every class of it is below that one.
pub(super) fn below_one_another<I, F>(bounds: &Bounds, from: I, open: F) -> Vec<Vec<ClassId>>
where
    I: IntoIterator<Item = ClassId>,
    F: Fn(ClassId) -> bool,
{
    let mut search = Search::default();
    for start in from {
        if search.reached.contains_key(&start) || !open(start) {
            continue;
        }
        // The classes on the way down from `start`, each with the classes
        // below it that are still to be gone into.
        let mut path: Vec<(ClassId, hash_set::Iter<'_, ClassId>)> =
            vec![(start, bounds.below(start).iter())];
        search.reach(start);
        while let Some((class, below)) = path.last_mut() {
            let class = *class;
            match below.next().copied() {
                Some(lower) if !open(lower) => {}
                Some(lower) => match search.reached.get(&lower) {
                    None => {
                        search.reach(lower);
                        path.push((lower, bounds.below(lower).iter()));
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
                    if let Some((above, _)) = path.last() {
                        search.reaches(*above, least);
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
        let found = below_one_another(bounds, from.iter().copied(), open);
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

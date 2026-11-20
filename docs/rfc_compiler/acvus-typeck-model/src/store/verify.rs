//! The invariants the store keeps, checked.

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::ClassId;
use crate::primitive::ItemId;
use crate::primitive::constraint::ConstraintOf;
use crate::primitive::class::{Class, State};
use crate::primitive::id::Id;
use crate::primitive::ty::PartKey;

use super::classes::{Classes, Slot, parts_in};
use super::ledger::{ROLES, Recorded, Role};

/// An invariant of the store that does not hold.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Violation<C>
where
    C: ConstraintOf,
{
    /// A link that does not point to a smaller id, so that following links to
    /// the root might not end.
    Link { from: ClassId, to: ClassId },
    /// An id that `holder` holds and that names no class made.
    Dangling { holder: ClassId, id: ClassId },
    /// A part of an undecided class that no item names.
    Unnamed { class: ClassId, key: PartKey },
    /// A class that a constraint guards and should not, or does not and should: what
    /// a constraint guards is every class below one it holds apart, but for those it
    /// holds apart.
    Guarded { class: ClassId, constraint: C, by: ItemId },
    /// What the ledger says `class` is to a constraint by the constraint and by
    /// the class do not agree, or the class is no root, or it is said to be an
    /// end of a constraint and is not, or is one and is not said to be.
    Misfiled { class: ClassId, constraint: C, by: ItemId },
    /// `part` is a part of the undecided class `owner` and the owners do not
    /// say so both ways, or they say so and it is not.
    Owned { owner: ClassId, part: ClassId },
    /// An undecided class that is held and should not be, or is not and should:
    /// what is held is found from the ledger and the owners, and here anew
    /// from every class, a part and its owner being decided together where they
    /// are of one strongly connected component of the parts.
    Held { class: ClassId },
}

impl<C> Classes<C>
where
    C: ConstraintOf,
{
    /// Checks every invariant of the store.
    ///
    /// The links and the ids held are checked first: where one fails, the root
    /// of an id cannot be found, and the rest is left unchecked.
    pub fn verify(&self) -> Result<(), Vec<Violation<C>>> {
        let mut violations = Vec::new();
        for (id, slot) in self.slots.iter() {
            match slot {
                Slot::Link(to) if *to >= id => violations.push(Violation::Link { from: id, to: *to }),
                Slot::Link(_) => {}
                Slot::Root(class) => {
                    let dangling = class
                        .state
                        .parts()
                        .into_iter()
                        .map(|(_, part)| part)
                        .chain(class.connections.iter().flat_map(|(a, b, _)| [*a, *b]))
                        .filter(|held| held.index() >= self.slots.len())
                        .map(|held| Violation::Dangling { holder: id, id: held });
                    violations.extend(dangling);
                }
            }
        }
        if !violations.is_empty() {
            return Err(violations);
        }

        // The ledger says what each constraint has to do with which class twice,
        // by constraint and by class: the two agree, name roots alone, and have
        // the ends the constraint has.
        let (classes_of, constraints_of) = self.ledger().both_ways();
        let misfiled = |class: ClassId, recorded: &Recorded<C>| Violation::Misfiled {
            class,
            constraint: recorded.0.clone(),
            by: recorded.1,
        };
        for (recorded, classes) in classes_of {
            for role in ROLES {
                for class in classes.of(role) {
                    let is_root = class.index() < self.slots.len() && self.lend_ref(*class).id() == *class;
                    let both = constraints_of.get(class).is_some_and(|constraints| constraints.of(role).contains(recorded));
                    if !is_root || !both {
                        violations.push(misfiled(*class, recorded));
                    }
                }
            }
            let ends = BTreeSet::from([self.lend_ref(recorded.0.lower()).id(), self.lend_ref(recorded.0.upper()).id()]);
            for class in ends.symmetric_difference(classes.of(Role::End)) {
                violations.push(misfiled(*class, recorded));
            }
        }
        for (class, constraints) in constraints_of {
            for role in ROLES {
                for recorded in constraints.of(role) {
                    if !classes_of.get(recorded).is_some_and(|classes| classes.of(role).contains(class)) {
                        violations.push(misfiled(*class, recorded));
                    }
                }
            }
        }
        // What each constraint guards, found anew by walking down from what it holds
        // apart, against what the ledger kept as structure grew.
        for (recorded, classes) in classes_of {
            let apart = classes.of(Role::Apart);
            let below: BTreeSet<ClassId> = apart.iter().flat_map(|class| self.lend_ref(*class).below()).collect();
            for root in self.roots() {
                let guarded = classes.of(Role::Guarded).contains(&root.id());
                let expected = below.contains(&root.id()) && !apart.contains(&root.id());
                if guarded != expected {
                    violations.push(Violation::Guarded {
                        class: root.id(),
                        constraint: recorded.0.clone(),
                        by: recorded.1,
                    });
                }
            }
        }

        for (id, slot) in self.slots.iter() {
            let Slot::Root(Class {
                state: State::Undecided(undecided),
                ..
            }) = slot
            else {
                continue;
            };
            for (key, part) in &undecided.parts {
                if part.lower.is_empty() && part.upper.is_empty() {
                    violations.push(Violation::Unnamed {
                        class: id,
                        key: key.clone(),
                    });
                }
            }
        }

        // What each undecided class owns, found anew from its parts, against what
        // the owners kept both ways.
        let owned: BTreeSet<(ClassId, ClassId)> = self
            .roots()
            .flat_map(|owner| owner.owned().into_iter().map(move |part| (owner.id(), part)))
            .collect();
        let (parts_of, owners_of) = self.owners.both_ways();
        let by_owner: BTreeSet<(ClassId, ClassId)> = parts_of.iter().flat_map(|(owner, parts)| parts.iter().map(|part| (*owner, *part))).collect();
        let by_part: BTreeSet<(ClassId, ClassId)> = owners_of.iter().flat_map(|(part, owners)| owners.iter().map(|owner| (*owner, *part))).collect();
        for (owner, part) in owned.iter().chain(&by_owner).chain(&by_part).collect::<BTreeSet<_>>() {
            if [&owned, &by_owner, &by_part].iter().any(|said| !said.contains(&(*owner, *part))) {
                violations.push(Violation::Owned {
                    owner: *owner,
                    part: *part,
                });
            }
        }

        // What is held, found anew from every class.
        let parts: BTreeMap<ClassId, Vec<ClassId>> = self.roots().map(|owner| (owner.id(), parts_in(&self.slots, owner.id()))).collect();
        let component = components(&parts);
        let decided = |class: ClassId| self.lend_ref(class).get_class().state.is_decided();
        let mut expected: BTreeSet<ClassId> = self.roots().map(|root| root.id()).filter(|root| self.ledger().guards(*root)).collect();
        for (owner, parts) in &parts {
            if !decided(*owner) {
                expected.extend(parts.iter().filter(|part| component[*part] != component[owner]));
            }
        }
        let held = self.held();
        for root in self.roots() {
            let class = root.id();
            if !decided(class) && held.contains(&class) != expected.contains(&class) {
                violations.push(Violation::Held { class });
            }
        }

        if violations.is_empty() { Ok(()) } else { Err(violations) }
    }
}

/// The strongly connected component of each node that `leads` leads from, as a
/// number: two nodes have one number where each reaches the other. A node that
/// is only led to, and leads nowhere, is in a component of its own and is given
/// its number too.
pub fn components<I>(leads: &BTreeMap<I, Vec<I>>) -> BTreeMap<I, usize>
where
    I: Copy + Ord,
{
    // Tarjan's algorithm, with the stack of the walk kept by hand: each frame is
    // a node and how many of the nodes it leads to have been walked.
    let nowhere = Vec::new();
    let leads_to = |node: &I| leads.get(node).unwrap_or(&nowhere);
    let mut index = BTreeMap::new();
    let mut lowest = BTreeMap::new();
    let mut component = BTreeMap::new();
    let mut open = Vec::new();
    for start in leads.keys() {
        if index.contains_key(start) {
            continue;
        }
        let mut walk = vec![(*start, 0)];
        while let Some((node, walked)) = walk.pop() {
            if walked == 0 {
                index.insert(node, index.len());
                lowest.insert(node, index[&node]);
                open.push(node);
            }
            if let Some(next) = leads_to(&node).get(walked) {
                walk.push((node, walked + 1));
                if !index.contains_key(next) {
                    walk.push((*next, 0));
                }
                continue;
            }
            // Every node it leads to is walked: the lowest index it reaches is
            // its own, or that of a node it leads to that is still open.
            for next in leads_to(&node) {
                if !component.contains_key(next) {
                    let reached = lowest[next].min(lowest[&node]);
                    lowest.insert(node, reached);
                }
            }
            if lowest[&node] == index[&node] {
                let number = component.len();
                while let Some(member) = open.pop() {
                    component.insert(member, number);
                    if member == node {
                        break;
                    }
                }
            }
        }
    }
    component
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::primitive::class::{Part, Side, Undecided};
    use crate::primitive::constraint::{Bound, Constraint};
    use crate::primitive::id::Arena;
    use crate::primitive::scope::Scopes;
    use crate::primitive::{ClassId, Name};

    struct World {
        classes: Classes<Constraint>,
        scopes: Scopes,
        items: Arena<ItemId, ()>,
    }

    impl World {
        fn new() -> Self {
            Self {
                classes: Classes::default(),
                scopes: Scopes::new(),
                items: Arena::default(),
            }
        }

        fn undecided(&mut self) -> ClassId {
            self.classes.new_undecided(self.scopes.root())
        }

        fn undecided_of(&mut self, class: ClassId) -> &mut Undecided {
            let Slot::Root(Class {
                state: State::Undecided(undecided),
                ..
            }) = self.classes.slots.get_mut(class)
            else {
                panic!("{class:?} is an undecided root");
            };
            undecided
        }
    }

    #[test]
    fn a_store_kept_by_its_own_operations_verifies() {
        let mut world = World::new();
        let a = world.undecided();
        let b = world.undecided();
        let at = world.items.push(());
        world.classes.constrain(Bound::Enter { lower: a, upper: b }.into(), at);
        world
            .classes
            .lend_mut(a)
            .part(PartKey::Field(Name::new("x")), Side::Upper, at)
            .expect("an undecided class names any part");
        let merged = world.classes.lend_mut(a).merge(b, &world.scopes, at);
        assert_eq!(merged.pairs, Vec::new());
        assert_eq!(world.classes.verify(), Ok(()));
    }

    /// The part is written past the store's own operations: no item names it,
    /// the owners were not told of it, and so it is not held as a part is.
    #[test]
    fn a_part_written_past_the_store_is_found_unnamed_unowned_and_not_held() {
        let mut world = World::new();
        let a = world.undecided();
        let part = world.undecided();
        let key = PartKey::Field(Name::new("x"));
        world.undecided_of(a).parts.insert(
            key.clone(),
            Part {
                class: part,
                lower: BTreeSet::new(),
                upper: BTreeSet::new(),
            },
        );
        assert_eq!(
            world.classes.verify(),
            Err(vec![Violation::Unnamed { class: a, key }, Violation::Owned { owner: a, part }, Violation::Held { class: part }])
        );
    }

    #[test]
    fn a_link_up_to_a_larger_id_is_found() {
        let mut world = World::new();
        let a = world.undecided();
        let b = world.undecided();
        *world.classes.slots.get_mut(a) = Slot::Link(b);
        assert_eq!(world.classes.verify(), Err(vec![Violation::Link { from: a, to: b }]));
    }

    #[test]
    fn an_id_of_no_class_made_is_found() {
        let mut world = World::new();
        let a = world.undecided();
        let mut elsewhere = Classes::<Constraint>::default();
        let stray = (0..4).map(|_| elsewhere.new_undecided(world.scopes.root())).last().expect("four classes were made");
        let at = world.items.push(());
        world.undecided_of(a).parts.insert(
            PartKey::Target,
            Part {
                class: stray,
                lower: BTreeSet::from([at]),
                upper: BTreeSet::new(),
            },
        );
        assert_eq!(world.classes.verify(), Err(vec![Violation::Dangling { holder: a, id: stray }]));
    }

    fn of(edges: &[(u32, u32)]) -> BTreeMap<u32, usize> {
        let mut leads: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
        for (from, to) in edges {
            leads.entry(*from).or_default().push(*to);
        }
        components(&leads)
    }

    #[test]
    fn nodes_on_one_cycle_are_one_component() {
        let component = of(&[(0, 1), (1, 2), (2, 0), (2, 3)]);
        assert_eq!(component[&0], component[&1]);
        assert_eq!(component[&1], component[&2]);
        assert_ne!(component[&2], component[&3]);
    }

    #[test]
    fn a_node_that_reaches_another_and_is_not_reached_is_another_component() {
        let component = of(&[(0, 1), (1, 2)]);
        assert_ne!(component[&0], component[&1]);
        assert_ne!(component[&1], component[&2]);
    }

    #[test]
    fn two_cycles_joined_one_way_are_two_components() {
        let component = of(&[(0, 1), (1, 0), (1, 2), (2, 3), (3, 2)]);
        assert_eq!(component[&0], component[&1]);
        assert_eq!(component[&2], component[&3]);
        assert_ne!(component[&0], component[&2]);
    }

    #[test]
    fn a_long_path_is_walked_without_recursion() {
        let edges: Vec<(u32, u32)> = (0..100_000).map(|node| (node, node + 1)).collect();
        assert_eq!(of(&edges).len(), 100_001);
    }
}

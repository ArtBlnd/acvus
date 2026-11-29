//! The classes that are exactly above a set of classes.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher, Hash, Hasher};

use super::ClassId;

/// A set of classes: which classes are in it, in no order.
#[derive(Clone, Default, PartialEq, Eq)]
pub(crate) struct ClassSet(HashSet<ClassId>);

impl ClassSet {
    pub(crate) fn insert(&mut self, class: ClassId) {
        self.0.insert(class);
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.0.iter().copied()
    }
}

impl Hash for ClassSet {
    /// The sum of what each class hashes to, which is the same whatever
    /// order the classes are gone through in.
    fn hash<H>(&self, state: &mut H)
    where
        H: Hasher,
    {
        let of_a_class = BuildHasherDefault::<DefaultHasher>::default();
        let sum = self.0.iter().fold(0u64, |sum, class| {
            sum.wrapping_add(of_a_class.hash_one(class))
        });
        state.write_u64(sum);
    }
}

/// The classes that were added above a set of classes, each with its set.
///
/// Such a class is above each class of the set and is bounded by nothing
/// else, so the set says which class it is: there is one for a set, and it
/// is found by the set. It is that until it is bounded by anything more,
/// and stays that when its quotient is taken.
///
/// A set is found by hashing it, which goes through its classes once.
#[derive(Default)]
pub(crate) struct Joins {
    above: HashMap<ClassSet, ClassId>,
    below: HashMap<ClassId, ClassSet>,
}

impl Joins {
    /// The class that is exactly above `set`, if there is one.
    pub(crate) fn above(&self, set: &ClassSet) -> Option<ClassId> {
        self.above.get(set).copied()
    }

    /// The set `class` is exactly above, when it is such a class.
    pub(crate) fn below(&self, class: ClassId) -> Option<&ClassSet> {
        self.below.get(&class)
    }

    /// `class` was added above exactly `set`.
    pub(crate) fn add(&mut self, set: ClassSet, class: ClassId) {
        self.above.insert(set.clone(), class);
        self.below.insert(class, set);
    }

    /// `class` is bounded by more than a set from here on, and is exactly
    /// above none.
    pub(crate) fn forget(&mut self, class: ClassId) {
        if let Some(set) = self.below.remove(&class) {
            self.above.remove(&set);
        }
    }
}

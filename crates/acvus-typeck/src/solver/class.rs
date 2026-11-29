//! A class: one type, quotiented or still a set of bounds.

use std::collections::HashSet;
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher, Hash, Hasher};

use super::Value;

// An id says which class or which known type, and nothing else: two ids are
// the same or they are not, and neither comes before the other.
acvus_utils::declare_unordered_local_id!(pub ClassId);
acvus_utils::declare_unordered_local_id!(pub KnownId);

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

/// A type that is known: one value, and the classes of its parts. With parts
/// it is a head, such as a reference to another type; without parts it is a
/// bare constructor, such as an integer type.
///
/// A known type is made once and never changed. The graph keeps every one
/// by id, and whatever holds a known type holds the id: a class that is
/// decided to a type some class already has holds the same one, and nothing
/// is copied.
pub struct Known<D> {
    pub value: D,
    pub parts: Vec<ClassId>,
}

/// One type. Whatever refers to a type refers to its class, and learns which
/// of the two states the class is in only by looking.
pub enum Class<V>
where
    V: Value,
{
    /// The class is decided, and its type is this one. It is decided once:
    /// from then on it is given no bound and is made one with no class. A
    /// type that is written out with parts that all have their types is in
    /// this state from the start.
    Quotient(KnownId),
    /// The type is still to be decided. Deciding the class takes the
    /// quotient of what is here, which leaves one known type in its place.
    ///
    /// None of the lists has an order that means anything: merging two
    /// classes appends one's lists to the other's, in an order that depends
    /// on which was merged into which.
    Set {
        /// The classes below: the type of the class is at least each of
        /// theirs.
        below: Vec<ClassId>,
        /// The known types the class holds: the one it was written out as,
        /// those of the classes merged into it, and those of the classes
        /// that have their types and that it is to be one type with. Merging
        /// compares
        /// nothing, so these may disagree; whether they do is for
        /// [`Value::decide`](crate::solver::Value::decide) to say.
        known: Vec<KnownId>,
        /// What the class was given when it was made, and what each class
        /// that has been merged into it was given. These may disagree too,
        /// and that is for `decide` to say as well. A class that was written
        /// out as a type, or that solving added, was given nothing.
        values: Vec<V>,
    },
}

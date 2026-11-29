//! Which ids are one class.

use ena::unify::{InPlaceUnificationTable, UnifyKey};

use super::ClassId;

/// An id, as the union-find table keys it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Key(u32);

impl UnifyKey for Key {
    type Value = ();

    fn index(&self) -> u32 {
        self.0
    }

    fn from_index(index: u32) -> Self {
        Self(index)
    }

    fn tag() -> &'static str {
        "ClassId"
    }
}

/// Which id is of which class: a union-find, which is `ena`'s, with a name
/// for each class beside it.
///
/// The table links two classes by rank and shortens the way to a root as it
/// is gone, so finding costs the inverse Ackermann function of the number of
/// ids, amortized. Which root it keeps is the table's to choose, and says
/// nothing of what else the two classes have. So a class is known by its
/// *name*, an id of the class that whoever links two classes chooses, and
/// the root only leads to it. What is kept by class elsewhere is kept by
/// name, and the lighter of two classes can be moved whichever root stays.
#[derive(Default)]
pub(super) struct Classes {
    table: InPlaceUnificationTable<Key>,
    /// For an id that is the root of its class in `table`, the name of the
    /// class. For any other id, a name the class once had.
    names: Vec<ClassId>,
}

impl Classes {
    /// Adds an id, which is a class of its own, named by itself.
    ///
    /// # Panics
    /// Every id is taken.
    pub(super) fn add(&mut self) -> ClassId {
        let taken = u32::try_from(self.names.len());
        assert!(
            taken.is_ok_and(|taken| taken < u32::MAX),
            "every class id is taken"
        );
        let Key(index) = self.table.new_key(());
        let id = ClassId(index);
        self.names.push(id);
        id
    }

    /// The name of the class `id` is in. Two ids are of one class exactly
    /// when this is the same for both.
    pub(super) fn find(&mut self, id: ClassId) -> ClassId {
        let Key(root) = self.table.find(Key(id.0));
        self.names[ClassId(root).index()]
    }

    /// Every id that was added, each once.
    pub(super) fn ids(&self) -> impl Iterator<Item = ClassId> + use<> {
        let added = u32::try_from(self.names.len()).expect("fewer ids than there are");
        (0..added).map(ClassId)
    }

    /// Makes the classes named `into` and `from` one class, named `into`.
    pub(super) fn link(&mut self, into: ClassId, from: ClassId) {
        self.table.union(Key(into.0), Key(from.0));
        let Key(root) = self.table.find(Key(into.0));
        self.names[ClassId(root).index()] = into;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids<const N: usize>(classes: &mut Classes) -> [ClassId; N] {
        [(); N].map(|()| classes.add())
    }

    #[test]
    fn an_id_is_a_class_of_its_own_until_it_is_linked() {
        let mut classes = Classes::default();
        let [a, b] = ids(&mut classes);

        assert_eq!(classes.find(a), a);
        assert_ne!(classes.find(a), classes.find(b));
    }

    #[test]
    fn a_linked_class_is_found_by_the_name_it_was_given_from_every_id_of_it() {
        let mut classes = Classes::default();
        let [a, b, c, d] = ids(&mut classes);

        classes.link(b, a);
        classes.link(d, c);
        classes.link(d, b);

        for id in [a, b, c, d] {
            assert_eq!(classes.find(id), d);
        }
    }
}

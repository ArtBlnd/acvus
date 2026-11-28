//! Where the class ids of a graph lead, and who is told when a class
//! changes.

use std::ops::Index;

use acvus_utils::{LocalFactory, LocalVec};

use super::{Class, ClassId, Value};

/// Whoever is told of every change to the classes of a graph.
pub(crate) trait Witness {
    /// A class id was added: the one after the last that was added.
    fn added(&mut self, class: ClassId);

    /// `class`, which was or is the representative of a class, is no longer
    /// what it was: it is new, it was given a bound, it was merged, or its
    /// quotient was taken. `bounded` says whether the id now stands for a
    /// class that holds bounds.
    fn changed(&mut self, class: ClassId, bounded: bool);
}

/// Where a class id leads.
pub(crate) enum Slot<V>
where
    V: Value,
{
    /// The id is the representative of a class. `size` is how many ids lead
    /// here, this one included.
    ///
    /// `above` is there for a class that was added above a set of classes
    /// and has not been merged since: the set, each class once, in the order
    /// of the ids. Such a class is above each class of the set and is
    /// bounded by nothing else, which is all there is to say which class it
    /// is; so it stays here when the quotient of the class is taken and the
    /// node that named the set is let go. Merging the class with another,
    /// or putting a class below it that is not of the set, makes it a class
    /// that is bounded by more, and takes this away.
    Root {
        class: Class<V>,
        size: u32,
        above: Option<Box<[ClassId]>>,
    },
    /// The id's class has been merged into another; the id it holds is one
    /// step nearer that class's representative.
    Merged(ClassId),
}

impl<V> Slot<V>
where
    V: Value,
{
    /// Whether the id is the representative of a class that holds bounds: a
    /// set, or a class that has been given bounds since it was decided.
    pub(crate) fn holds_bounds(&self) -> bool {
        matches!(
            self,
            Slot::Root {
                class: Class::Set { .. } | Class::Decided { .. },
                ..
            }
        )
    }
}

/// Where every class id of a graph leads.
///
/// A slot is read freely and is written in two ways only, [`Slots::add`] and
/// [`Slots::change`]. Both are given a witness and tell it, so no class is
/// added or changed that the witness does not hear of.
pub(crate) struct Slots<V>
where
    V: Value,
{
    slots: LocalVec<ClassId, Slot<V>>,
    /// Every class id, in the order the classes were added.
    ids: Vec<ClassId>,
}

impl<V> Default for Slots<V>
where
    V: Value,
{
    fn default() -> Self {
        Self {
            slots: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            ids: Vec::new(),
        }
    }
}

impl<V> Slots<V>
where
    V: Value,
{
    /// Adds a class id that leads to `slot`.
    pub(crate) fn add<W>(&mut self, slot: Slot<V>, witness: &mut W) -> ClassId
    where
        W: Witness,
    {
        let bounded = slot.holds_bounds();
        let id = self.slots.push(slot);
        self.ids.push(id);
        witness.added(id);
        witness.changed(id, bounded);
        id
    }

    /// Lets `change` write the slot of `id`, and tells `witness` that the
    /// class changed.
    pub(crate) fn change<W, F, R>(&mut self, id: ClassId, witness: &mut W, change: F) -> R
    where
        W: Witness,
        F: FnOnce(&mut Slot<V>) -> R,
    {
        let slot = &mut self.slots[id];
        let result = change(slot);
        witness.changed(id, slot.holds_bounds());
        result
    }

    /// Every class id, whether it stands for a class or has been merged
    /// into another, in the order the classes were added.
    pub(crate) fn ids(&self) -> &[ClassId] {
        &self.ids
    }
}

impl<V> Index<ClassId> for Slots<V>
where
    V: Value,
{
    type Output = Slot<V>;

    fn index(&self, id: ClassId) -> &Slot<V> {
        &self.slots[id]
    }
}

//! The classes: a union-find over their ids, each root holding its class, and
//! the ledger of every constraint recorded between them that is not finished
//! yet.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::mem;

use crate::primitive::ClassId;
use crate::primitive::ItemId;
use crate::primitive::ScopeId;
use crate::primitive::class::{Class, Connections, Decided, Merged, Origin, Part, Side, State, Undecided};
use crate::primitive::constraint::ConstraintOf;
use crate::primitive::domain::Domain;
use crate::primitive::id::Arena;
use crate::primitive::scope::Scopes;
use crate::primitive::ty::{PartKey, Shape};

use super::ledger::{Awake, Ledger, Recorded, Role};
use super::owners::Owners;

/// Every class made, by id.
///
/// An id stays valid forever, as a handle, but once classes are merged several
/// ids name one class, and only one of them, the root, holds it. A class is
/// read through a [`LentRef`] ([`Classes::lend_ref`]) and changed through a
/// [`LentMut`] ([`Classes::lend_mut`]), and each of the two finds the root.
#[derive(Clone, Debug)]
pub struct Classes<C>
where
    C: ConstraintOf,
{
    /// Open to the rest of the store for [`Classes::verify`].
    pub(super) slots: Arena<ClassId, Slot>,
    /// The constraints not finished, and what each has to do with which class.
    /// It is told of a change to a class where a [`LentMut`] is dropped, and
    /// nowhere else.
    ledger: Ledger<C>,
    /// Each undecided class with the parts named on it. It is told of a change
    /// to a class where a [`LentMut`] is dropped, and nowhere else. Open to the
    /// rest of the store for [`Classes::verify`].
    pub(super) owners: Owners<ClassId>,
}

// Written out, as a derive would ask a constraint to have a default, and none
// has.
impl<C> Default for Classes<C>
where
    C: ConstraintOf,
{
    fn default() -> Self {
        Self {
            slots: Arena::default(),
            ledger: Ledger::default(),
            owners: Owners::default(),
        }
    }
}

/// The root of the class `id` names.
fn root_in(slots: &Arena<ClassId, Slot>, mut id: ClassId) -> ClassId {
    while let Slot::Link(next) = slots.get(id) {
        id = *next;
    }
    id
}

/// The parts of the class at `root`, each by its root.
pub(super) fn parts_in(slots: &Arena<ClassId, Slot>, root: ClassId) -> Vec<ClassId> {
    let Slot::Root(class) = slots.get(root) else {
        unreachable!("{root:?} is not a root");
    };
    class.state.parts().into_iter().map(|(_, part)| root_in(slots, part)).collect()
}

/// The class itself where the id is a root, or the id it was merged into.
#[derive(Clone, Debug)]
pub(super) enum Slot {
    Root(Class),
    Link(ClassId),
}

/// A class lent to be read, as [`Classes::lend_ref`] gives it: the root that
/// holds the class now, and the classes it was found in.
///
/// It borrows the classes, so no class changes while it is held, and it never
/// names a class that has since been merged into another:
///
/// ```compile_fail
/// use acvus_typeck_model::primitive::ItemId;
/// use acvus_typeck_model::primitive::constraint::Constraint;
/// use acvus_typeck_model::primitive::id::Arena;
/// use acvus_typeck_model::primitive::scope::Scopes;
/// use acvus_typeck_model::store::classes::Classes;
///
/// let scopes = Scopes::new();
/// let mut items: Arena<ItemId, ()> = Arena::default();
/// let mut classes = Classes::<Constraint>::default();
/// let a = classes.new_undecided(scopes.root());
/// let b = classes.new_undecided(scopes.root());
/// let lent = classes.lend_ref(b);
/// classes.lend_mut(a).merge(b, &scopes, items.push(()));
/// lent.get_class();
/// ```
///
/// A class is lent again after a merge instead:
///
/// ```
/// use acvus_typeck_model::primitive::ItemId;
/// use acvus_typeck_model::primitive::constraint::Constraint;
/// use acvus_typeck_model::primitive::id::Arena;
/// use acvus_typeck_model::primitive::scope::Scopes;
/// use acvus_typeck_model::store::classes::Classes;
///
/// let scopes = Scopes::new();
/// let mut items: Arena<ItemId, ()> = Arena::default();
/// let mut classes = Classes::<Constraint>::default();
/// let a = classes.new_undecided(scopes.root());
/// let b = classes.new_undecided(scopes.root());
/// classes.lend_mut(a).merge(b, &scopes, items.push(()));
/// let lent = classes.lend_ref(b);
/// assert_eq!(lent, classes.lend_ref(a));
/// lent.get_class();
/// ```
pub struct LentRef<'a, C>
where
    C: ConstraintOf,
{
    /// The root that holds the class.
    id: ClassId,
    /// The classes the root was found in.
    classes: &'a Classes<C>,
}

impl<'a, C> LentRef<'a, C>
where
    C: ConstraintOf,
{
    /// The id of the root, as a handle to be stored.
    pub fn id(self) -> ClassId {
        self.id
    }

    pub fn get_class(self) -> &'a Class {
        self.classes.root(self.id)
    }

    /// Whether the class is a part of itself, at any depth.
    pub fn is_own_part(self) -> bool {
        self.below().contains(&self.id)
    }

    /// Every class below the class: its parts, and the parts of those, at any
    /// depth, each by its root. The class is among them only where it is a part
    /// of itself.
    pub fn below(self) -> BTreeSet<ClassId> {
        let mut found = BTreeSet::new();
        let mut stack = parts_in(&self.classes.slots, self.id);
        while let Some(part) = stack.pop() {
            if found.insert(part) {
                stack.extend(parts_in(&self.classes.slots, part));
            }
        }
        found
    }

    /// What the class owns: its parts where it is undecided, and nothing where
    /// it is decided.
    pub(super) fn owned(self) -> Vec<ClassId> {
        if self.get_class().state.is_decided() { Vec::new() } else { parts_in(&self.classes.slots, self.id) }
    }

    /// The constraints not finished that have the class as an end.
    pub fn constraints(self) -> impl Iterator<Item = &'a Recorded<C>> {
        self.classes.ledger.constraints(self.id, Role::End)
    }

    /// The constraints that wait on the class.
    pub fn waiting(self) -> impl Iterator<Item = &'a Recorded<C>> {
        self.classes.ledger.constraints(self.id, Role::Waited)
    }

    /// Every connection that made the class the class it is: those that made it
    /// one class, and those that made one class of a class that holds it as a
    /// part, in turn. Parts of one name are one class because the classes that
    /// hold them are, so what made those one made these one.
    pub fn connections(self) -> Connections {
        let mut holders: BTreeMap<ClassId, Vec<ClassId>> = BTreeMap::new();
        for holder in self.classes.roots() {
            for part in parts_in(&self.classes.slots, holder.id) {
                holders.entry(part).or_default().push(holder.id);
            }
        }
        let mut found = Connections::new();
        let mut seen = BTreeSet::new();
        let mut stack = vec![self.id];
        while let Some(class) = stack.pop() {
            if !seen.insert(class) {
                continue;
            }
            found.extend(self.classes.root(class).connections.iter().copied());
            stack.extend(holders.get(&class).into_iter().flatten());
        }
        found
    }
}

// Written out: a derive would require `Classes<C>` to implement each of these.
// A class lent is copied, compared and printed by the id of its root.
impl<C> Clone for LentRef<'_, C>
where
    C: ConstraintOf,
{
    fn clone(&self) -> Self {
        *self
    }
}

impl<C> Copy for LentRef<'_, C> where C: ConstraintOf {}

impl<C> PartialEq for LentRef<'_, C>
where
    C: ConstraintOf,
{
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl<C> Eq for LentRef<'_, C> where C: ConstraintOf {}

impl<C> fmt::Debug for LentRef<'_, C>
where
    C: ConstraintOf,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LentRef").field("id", &self.id).finish_non_exhaustive()
    }
}

/// A class lent to be changed, as [`Classes::lend_mut`] gives it. A class that
/// is in the store changes through this alone, and the owners and the ledger
/// are brought up to date with it where this is dropped.
pub struct LentMut<'a, C>
where
    C: ConstraintOf,
{
    classes: &'a mut Classes<C>,
    /// The id the class was lent by.
    given: ClassId,
    /// The root that holds the class.
    id: ClassId,
    /// The parts the class came to have during the loan.
    named: Vec<ClassId>,
    /// The root that was merged into the class during the loan.
    gone: Option<ClassId>,
}

impl<C> LentMut<'_, C>
where
    C: ConstraintOf,
{
    /// The class, lent to be read for as long as this loan is borrowed.
    pub fn as_ref(&self) -> LentRef<'_, C> {
        LentRef {
            id: self.id,
            classes: self.classes,
        }
    }

    /// The class of the part `key`, named on `side` by `at`.
    ///
    /// An undecided class keeps the name, and a class is made for the part where
    /// no part has that key yet. A decided class gives the part its shape has at
    /// that key, and none where its shape has no such key.
    pub fn part(&mut self, key: PartKey, side: Side, at: ItemId) -> Option<ClassId> {
        let class = self.classes.root(self.id);
        if class.state.is_decided() {
            return class.state.part(&key);
        }
        let class_of_part = match class.state.part(&key) {
            Some(class_of_part) => class_of_part,
            None => {
                let scope = class.scope;
                let class_of_part = self.classes.new_undecided(scope);
                self.named.push(class_of_part);
                class_of_part
            }
        };
        let State::Undecided(undecided) = &mut self.classes.root_mut(self.id).state else {
            unreachable!("a decided class returned above, and making a class decides none");
        };
        let part = undecided.parts.entry(key).or_insert_with(|| Part {
            class: class_of_part,
            lower: BTreeSet::new(),
            upper: BTreeSet::new(),
        });
        let items = match side {
            Side::Lower => &mut part.lower,
            Side::Upper => &mut part.upper,
        };
        items.insert(at);
        Some(class_of_part)
    }

    /// Registers `domain` on the class, by `at`. A decided class keeps no domain:
    /// the domain is returned, for the caller to check against the shape.
    pub fn domain(&mut self, domain: Domain, at: ItemId) -> Option<(Domain, ItemId)> {
        match &mut self.classes.root_mut(self.id).state {
            State::Undecided(undecided) => {
                undecided.domains.insert((domain, at));
                None
            }
            State::Decided(_) => Some((domain, at)),
        }
    }

    /// Decides the class as the head `shape` gives, by `by`: a decided class of
    /// that head is made, and the class is merged with it. Returns what the
    /// merge returns, and none, changing nothing, where the class is decided
    /// already.
    ///
    /// Only the constructor and members of `shape` are taken. At each part key of
    /// the head stands the class of the part the class already has at that key,
    /// or a class made for it where the class has none. The merged class keeps
    /// no connection for the decision.
    pub fn decide<P>(self, scopes: &Scopes, shape: &Shape<P>, by: BTreeSet<ItemId>) -> Option<Merged> {
        let class = self.classes.root(self.id);
        if class.state.is_decided() {
            return None;
        }
        let (id, scope) = (self.id, class.scope);
        let own = shape.map_keyed(|key, _| match self.classes.root(id).state.part(key) {
            Some(named) => named,
            None => self.classes.new_undecided(scope),
        });
        let head = self.classes.new_decided(scope, own, by, Origin::Free);
        Some(self.unite(head, scopes))
    }

    /// Merges the class with `other`, by `at`, and returns what [`Class::merge`]
    /// returns for the two.
    ///
    /// The pairs are returned and not merged: the caller compares the heads of
    /// two decided classes before it merges them, and merges none with a class a
    /// declaration writes.
    ///
    /// The merged class keeps the connection of the two ids as they were given,
    /// also where the two were one class already.
    ///
    /// # Panics
    ///
    /// Panics where [`Class::merge`] does: where both classes are decided and
    /// their shapes differ in constructor or members.
    pub fn merge(self, other: ClassId, scopes: &Scopes, at: ItemId) -> Merged {
        let connection = (self.given, other, at);
        self.classes.root_mut(self.id).connections.insert(connection);
        self.unite(other, scopes)
    }

    /// Merges the class with `other`. Of the two roots the smaller is kept as the
    /// root, and the other links to it.
    fn unite(mut self, other: ClassId, scopes: &Scopes) -> Merged {
        let classes = &mut *self.classes;
        let other = root_in(&classes.slots, other);
        if other == self.id {
            return Merged::default();
        }
        let (kept, gone) = (self.id.min(other), self.id.max(other));
        let Slot::Root(gone_class) = mem::replace(classes.slots.get_mut(gone), Slot::Link(kept)) else {
            unreachable!("{gone:?} is a root");
        };
        // The kept slot holds an empty class only while the two merge, which
        // reads nothing of the store.
        let empty = Slot::Root(Class {
            scope: classes.root(kept).scope,
            state: State::Undecided(Undecided::default()),
            connections: Connections::new(),
        });
        let Slot::Root(kept_class) = mem::replace(classes.slots.get_mut(kept), empty) else {
            unreachable!("{kept:?} is a root");
        };
        let (class, merged) = kept_class.merge(gone_class, scopes);
        *classes.slots.get_mut(kept) = Slot::Root(class);
        self.id = kept;
        self.gone = Some(gone);
        merged
    }
}

impl<C> Drop for LentMut<'_, C>
where
    C: ConstraintOf,
{
    /// Tells the owners and the ledger what the loan did to the class: that a
    /// class was merged into it, or else which parts it came to have.
    fn drop(&mut self) {
        let classes = &mut *self.classes;
        let parts = |class| parts_in(&classes.slots, class);
        match self.gone {
            Some(gone) => {
                classes.ledger.merged(self.id, gone, parts);
                let owned = classes.lend_ref(self.id).owned();
                classes.owners.merged(self.id, gone, owned);
            }
            None if self.named.is_empty() => {}
            None => {
                for part in &self.named {
                    classes.owners.named(self.id, *part);
                }
                classes.ledger.grew(self.id, parts);
            }
        }
    }
}

impl<C> Classes<C>
where
    C: ConstraintOf,
{
    pub fn new_undecided(&mut self, scope: ScopeId) -> ClassId {
        self.slots.push(Slot::Root(Class {
            scope,
            state: State::Undecided(Undecided::default()),
            connections: Connections::new(),
        }))
    }

    pub fn new_decided(&mut self, scope: ScopeId, shape: Shape<ClassId>, by: BTreeSet<ItemId>, origin: Origin) -> ClassId {
        self.slots.push(Slot::Root(Class {
            scope,
            state: State::Decided(Decided { shape, by, origin }),
            connections: Connections::new(),
        }))
    }

    /// Lends the class `class` names, to be read.
    pub fn lend_ref(&self, class: ClassId) -> LentRef<'_, C> {
        LentRef {
            id: root_in(&self.slots, class),
            classes: self,
        }
    }

    /// Every class, lent to be read, in the order of the ids of their roots.
    pub fn roots(&self) -> impl Iterator<Item = LentRef<'_, C>> {
        self.slots
            .iter()
            .filter_map(move |(id, slot)| matches!(slot, Slot::Root(_)).then_some(LentRef { id, classes: self }))
    }

    /// Lends the class `class` names, to be changed.
    pub fn lend_mut(&mut self, class: ClassId) -> LentMut<'_, C> {
        LentMut {
            id: root_in(&self.slots, class),
            classes: self,
            given: class,
            named: Vec::new(),
            gone: None,
        }
    }

    /// Records `constraint`, by `at`, and says whether it was not recorded before.
    /// It is awake, and the store holds it until it is finished.
    pub fn constrain(&mut self, constraint: C, at: ItemId) -> bool {
        let ends = [root_in(&self.slots, constraint.lower()), root_in(&self.slots, constraint.upper())];
        self.ledger.record(constraint, at, ends)
    }

    /// Takes out every constraint to look at: each recorded and not looked at
    /// yet, and each that waits on a class merged or decided since it was last
    /// looked at. Each is then finished ([`Classes::finish`]) or put to sleep
    /// ([`Classes::sleep`]).
    pub fn awake(&mut self) -> Vec<Awake<C>> {
        self.ledger.awake()
    }

    /// Finishes a constraint looked at: it has been judged or made, and the store
    /// holds it no longer.
    pub fn finish(&mut self, looked: Awake<C>) {
        self.ledger.finish(looked);
    }

    /// Puts a constraint looked at to sleep. It is looked at again when a class of
    /// `on` is merged with another or decided. Until it is finished it may still
    /// merge what lies below each class of `apart`, though not those classes
    /// themselves, so no class below one of them is decided: it guards them, and
    /// each part such a class comes to have, as structure grows.
    ///
    /// The store reads no more of a constraint here than anywhere: whoever knows
    /// what the constraint means says what it waits on and holds apart, and says
    /// it again each time the constraint is looked at.
    pub fn sleep(&mut self, looked: Awake<C>, on: &BTreeSet<ClassId>, apart: &BTreeSet<ClassId>) {
        let root = |class: &ClassId| root_in(&self.slots, *class);
        let (on, apart) = (on.iter().map(root).collect(), apart.iter().map(root).collect());
        self.ledger.sleep(looked, &on, &apart, |class| parts_in(&self.slots, class));
    }

    /// Every constraint recorded and not finished.
    pub fn constraints(&self) -> impl Iterator<Item = &Recorded<C>> {
        self.ledger.held()
    }

    /// The ledger, for [`Classes::verify`].
    pub(super) fn ledger(&self) -> &Ledger<C> {
        &self.ledger
    }

    /// Every undecided class that may not be decided now: one a constraint
    /// guards, and one named as a part on an undecided class that it does not
    /// hold in turn.
    ///
    /// A part is decided no earlier than the class it is named on. Where the
    /// part holds that class in turn, the order asks nothing of the two, and
    /// they are decided together: a part holds its owner where the owner lies
    /// below it.
    pub fn held(&self) -> BTreeSet<ClassId> {
        let decided = |class: ClassId| self.root(class).state.is_decided();
        let mut held: BTreeSet<ClassId> = self.ledger.guarded().filter(|class| !decided(*class)).collect();
        for part in self.owners.owned() {
            if decided(part) || held.contains(&part) {
                continue;
            }
            let below = self.lend_ref(part).below();
            if self.owners.of(part).any(|owner| !below.contains(&owner)) {
                held.insert(part);
            }
        }
        held
    }

    fn root(&self, id: ClassId) -> &Class {
        let Slot::Root(class) = self.slots.get(id) else {
            unreachable!("{id:?} is not a root");
        };
        class
    }

    fn root_mut(&mut self, id: ClassId) -> &mut Class {
        let Slot::Root(class) = self.slots.get_mut(id) else {
            unreachable!("{id:?} is not a root");
        };
        class
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitive::ClassId;
    use crate::primitive::Name;
    use crate::primitive::constraint::{Bound, Constraint};
    use crate::primitive::ty::{Mutability, Scalar, VariantOf};

    struct World {
        classes: Classes<Constraint>,
        scopes: Scopes,
        items: Arena<ItemId, &'static str>,
    }

    impl World {
        fn new() -> Self {
            Self {
                classes: Classes::default(),
                scopes: Scopes::new(),
                items: Arena::default(),
            }
        }

        fn item(&mut self, at: &'static str) -> ItemId {
            self.items.push(at)
        }

        fn undecided(&mut self) -> ClassId {
            self.classes.new_undecided(self.scopes.root())
        }

        fn decided(&mut self, shape: Shape<ClassId>) -> (ClassId, ItemId) {
            let by = self.item("written");
            let class = self.classes.new_decided(self.scopes.root(), shape, BTreeSet::from([by]), Origin::Free);
            self.verify();
            (class, by)
        }

        fn part(&mut self, class: ClassId, key: PartKey, side: Side) -> (ClassId, ItemId) {
            let at = self.item("projection");
            let part = self.classes.lend_mut(class).part(key, side, at).expect("the part is named");
            self.verify();
            (part, at)
        }

        fn merge(&mut self, a: ClassId, b: ClassId) -> (Merged, ItemId) {
            let at = self.item("merge");
            let merged = self.classes.lend_mut(a).merge(b, &self.scopes, at);
            self.verify();
            (merged, at)
        }

        fn decide(&mut self, class: ClassId, shape: &Shape<()>) -> Option<Merged> {
            let by = self.item("decision");
            let merged = self.classes.lend_mut(class).decide(&self.scopes, shape, BTreeSet::from([by]));
            self.verify();
            merged
        }

        fn enter(&mut self, lower: ClassId, upper: ClassId) -> ItemId {
            let at = self.item("bound");
            self.classes.constrain(Bound::Enter { lower, upper }.into(), at);
            self.verify();
            at
        }

        /// Puts every constraint awake to sleep, waiting on `on` and holding
        /// `apart` apart.
        fn sleep(&mut self, on: &[ClassId], apart: &[ClassId]) {
            let (on, apart) = (on.iter().copied().collect(), apart.iter().copied().collect());
            for looked in self.classes.awake() {
                self.classes.sleep(looked, &on, &apart);
            }
            self.verify();
        }

        fn verify(&self) {
            assert_eq!(self.classes.verify(), Ok(()));
        }

        fn same(&self, a: ClassId, b: ClassId) -> bool {
            self.classes.lend_ref(a) == self.classes.lend_ref(b)
        }

        fn state(&self, class: ClassId) -> &State {
            &self.classes.lend_ref(class).get_class().state
        }
    }

    /// Every test ends with the store verified, whatever it changed directly.
    impl Drop for World {
        fn drop(&mut self) {
            if !std::thread::panicking() {
                self.verify();
            }
        }
    }

    fn field(name: &str) -> PartKey {
        PartKey::Field(Name::new(name))
    }

    fn some() -> PartKey {
        PartKey::Payload(VariantOf::Option, Name::new("Some"))
    }

    fn object(fields: &[&str]) -> Shape<()> {
        Shape::Object(fields.iter().map(|field| (Name::new(*field), ())).collect())
    }

    #[test]
    fn a_merge_keeps_the_smaller_id_as_the_root() {
        let mut world = World::new();
        let a = world.undecided();
        let b = world.undecided();
        let (merged, _) = world.merge(b, a);
        assert_eq!(merged, Merged::default());
        assert_eq!(world.classes.lend_ref(b).id(), a);
        assert!(world.same(a, b));
    }

    #[test]
    fn parts_of_one_key_are_returned_as_a_pair_and_not_merged() {
        let mut world = World::new();
        let a = world.undecided();
        let b = world.undecided();
        let (read, read_at) = world.part(a, field("x"), Side::Upper);
        let (written, written_at) = world.part(b, field("x"), Side::Lower);
        let (merged, _) = world.merge(a, b);
        assert_eq!(merged.pairs, vec![(read, written)]);
        assert!(!world.same(read, written));
        let State::Undecided(undecided) = world.state(a) else {
            panic!("two undecided classes stay undecided");
        };
        let part = &undecided.parts[&field("x")];
        assert_eq!(part.class, read);
        assert_eq!(part.lower, BTreeSet::from([written_at]));
        assert_eq!(part.upper, BTreeSet::from([read_at]));
    }

    #[test]
    fn naming_a_part_twice_gives_one_class() {
        let mut world = World::new();
        let a = world.undecided();
        let (first, _) = world.part(a, field("x"), Side::Upper);
        let (second, _) = world.part(a, field("x"), Side::Lower);
        assert_eq!(first, second);
    }

    #[test]
    fn a_part_named_is_owned_from_the_end_of_the_loan() {
        let mut world = World::new();
        let a = world.undecided();
        let at = world.item("projection");
        let mut lent = world.classes.lend_mut(a);
        let x = lent.part(field("x"), Side::Upper, at).expect("an undecided class names any part");
        let y = lent.part(field("y"), Side::Upper, at).expect("an undecided class names any part");
        assert_eq!(lent.as_ref().get_class().state.part(&field("x")), Some(x));
        drop(lent);
        world.verify();
        assert_eq!(world.classes.held(), BTreeSet::from([x, y]));
    }

    #[test]
    fn decided_classes_of_one_head_return_the_pairs_of_their_parts() {
        let mut world = World::new();
        let p = world.undecided();
        let q = world.undecided();
        let (a, _) = world.decided(Shape::Option(p));
        let (b, _) = world.decided(Shape::Option(q));
        let (merged, _) = world.merge(a, b);
        assert_eq!(merged.pairs, vec![(p, q)]);
        assert!(!world.same(p, q));
    }

    #[test]
    #[should_panic(expected = "differ in constructor or members")]
    fn merging_decided_classes_of_two_heads_panics() {
        let mut world = World::new();
        let target = world.undecided();
        let (shared, _) = world.decided(Shape::Ref(Mutability::Shared, target));
        let (exclusive, _) = world.decided(Shape::Ref(Mutability::Exclusive, target));
        let _ = world.merge(shared, exclusive);
    }

    #[test]
    fn an_undecided_class_merged_with_a_decided_one_returns_its_parts_with_those_of_the_shape() {
        let mut world = World::new();
        let u = world.undecided();
        let (payload, _) = world.part(u, some(), Side::Upper);
        let p = world.undecided();
        let (d, _) = world.decided(Shape::Option(p));
        let (merged, _) = world.merge(u, d);
        assert_eq!(merged.pairs, vec![(p, payload)]);
        assert!(merged.unplaced.is_empty());
        assert!(world.state(u).is_decided());
    }

    #[test]
    fn a_part_whose_key_the_shape_lacks_is_returned() {
        let mut world = World::new();
        let u = world.undecided();
        let (part, named_at) = world.part(u, field("x"), Side::Upper);
        let (d, _) = world.decided(Shape::Scalar(Scalar::U8));
        let (merged, _) = world.merge(u, d);
        let named = Part {
            class: part,
            lower: BTreeSet::new(),
            upper: BTreeSet::from([named_at]),
        };
        assert_eq!(merged.unplaced, vec![(field("x"), named)]);
    }

    #[test]
    fn a_decided_class_gives_the_part_its_shape_has_or_none() {
        let mut world = World::new();
        let p = world.undecided();
        let (d, _) = world.decided(Shape::Option(p));
        let at = world.item("projection");
        assert_eq!(world.classes.lend_mut(d).part(some(), Side::Upper, at), Some(p));
        assert_eq!(world.classes.lend_mut(d).part(field("x"), Side::Upper, at), None);
    }

    #[test]
    fn a_class_that_becomes_its_own_part_is_found() {
        let mut world = World::new();
        let a = world.undecided();
        let (reference, _) = world.decided(Shape::Ref(Mutability::Shared, a));
        assert!(!world.classes.lend_ref(reference).is_own_part());
        let (merged, _) = world.merge(a, reference);
        assert_eq!(merged, Merged::default());
        assert!(world.classes.lend_ref(a).is_own_part());
        assert!(world.classes.lend_ref(reference).is_own_part());
    }

    #[test]
    fn the_domains_of_a_class_that_becomes_decided_are_returned() {
        let mut world = World::new();
        let u = world.undecided();
        let registered = world.item("literal");
        let domain = Domain(BTreeSet::from([Scalar::U8, Scalar::I32]));
        assert_eq!(world.classes.lend_mut(u).domain(domain.clone(), registered), None);
        let (d, _) = world.decided(Shape::Scalar(Scalar::U8));
        let (merged, _) = world.merge(u, d);
        assert_eq!(merged.pending, BTreeSet::from([(domain, registered)]));
    }

    #[test]
    fn a_domain_registered_on_a_decided_class_is_returned() {
        let mut world = World::new();
        let (d, _) = world.decided(Shape::Scalar(Scalar::U8));
        let at = world.item("literal");
        let domain = Domain(BTreeSet::from([Scalar::U8]));
        assert_eq!(world.classes.lend_mut(d).domain(domain.clone(), at), Some((domain, at)));
    }

    #[test]
    fn deciding_keeps_the_parts_named_and_makes_the_others() {
        let mut world = World::new();
        let a = world.undecided();
        let (x, _) = world.part(a, field("x"), Side::Upper);
        let (z, named_at) = world.part(a, field("z"), Side::Upper);
        let merged = world.decide(a, &object(&["x", "y"])).expect("the class was undecided");
        let named = Part {
            class: z,
            lower: BTreeSet::new(),
            upper: BTreeSet::from([named_at]),
        };
        assert_eq!(merged.pairs, Vec::new());
        assert_eq!(merged.unplaced, vec![(field("z"), named)]);
        let decided = world.state(a);
        assert_eq!(decided.part(&field("x")), Some(x));
        assert!(decided.part(&field("y")).is_some());
        assert_eq!(decided.part(&field("z")), None);
    }

    #[test]
    fn deciding_wakes_what_waited_and_a_decided_class_is_decided_no_more() {
        let mut world = World::new();
        let (a, b) = (world.undecided(), world.undecided());
        world.enter(a, b);
        world.sleep(&[a], &[]);
        assert!(world.classes.awake().is_empty());
        let merged = world.decide(a, &Shape::Scalar(Scalar::U8)).expect("the class was undecided");
        assert_eq!(merged, Merged::default());
        let woken = world.classes.awake();
        assert_eq!(woken.len(), 1);
        for looked in woken {
            world.classes.finish(looked);
        }
        assert_eq!(world.decide(a, &Shape::Scalar(Scalar::Bool)), None);
        assert!(matches!(world.state(a), State::Decided(decided) if decided.shape == Shape::Scalar(Scalar::U8)));
    }

    #[test]
    fn the_classes_are_whole_once_the_pairs_of_a_merge_are_merged_whichever_class_was_lent() {
        for kept_is_lent in [true, false] {
            let mut world = World::new();
            let (c, d, upper) = (world.undecided(), world.undecided(), world.undecided());
            let (of_c, _) = world.part(c, field("x"), Side::Upper);
            let (of_d, _) = world.part(d, field("x"), Side::Upper);
            let (only_of_d, _) = world.part(d, field("y"), Side::Upper);
            world.enter(d, upper);
            world.sleep(&[d], &[d]);
            let (merged, _) = if kept_is_lent { world.merge(c, d) } else { world.merge(d, c) };
            assert_eq!(merged.pairs, vec![(of_c, of_d)]);
            world.verify();
            let (merged, _) = world.merge(of_c, of_d);
            assert_eq!(merged, Merged::default());
            assert_eq!(world.classes.held(), BTreeSet::from([of_c, only_of_d]));
            assert_eq!(world.classes.awake().len(), 1, "a merge wakes what waited on either class");
        }
    }

    /// The pair a merge returns is not always merged: where one of the two is a
    /// class a declaration writes, its caller compares them instead. The class of
    /// the pair that is a part no longer is then below no class held apart.
    #[test]
    fn a_class_that_is_a_part_no_longer_is_held_no_longer() {
        let mut world = World::new();
        let root = world.scopes.root();
        let (c, d, upper) = (world.undecided(), world.undecided(), world.undecided());
        let (of_c, _) = world.part(c, field("x"), Side::Upper);
        let (of_d, _) = world.part(d, field("x"), Side::Upper);
        let at = world.item("declared");
        let declared = world.classes.new_decided(root, Shape::Scalar(Scalar::U8), BTreeSet::from([at]), Origin::External);
        let (merged, _) = world.merge(of_c, declared);
        assert_eq!(merged, Merged::default());
        world.enter(d, upper);
        world.sleep(&[of_d], &[d]);
        assert!(world.classes.held().contains(&of_d));
        let (merged, _) = world.merge(c, d);
        assert_eq!(merged.pairs, vec![(of_c, of_d)]);
        assert!(!world.classes.lend_ref(c).below().contains(&of_d));
        assert!(!world.classes.held().contains(&of_d), "it waits on a class it holds, which is then never decided");
    }

    #[test]
    fn a_constraint_is_held_until_it_is_finished_and_no_longer() {
        let mut world = World::new();
        let (d, _) = world.decided(Shape::Scalar(Scalar::U8));
        let (e, _) = world.decided(Shape::Scalar(Scalar::U8));
        let at = world.enter(d, e);
        let constraint = Constraint::Bound(Bound::Enter { lower: d, upper: e });
        assert_eq!(world.classes.constraints().collect::<Vec<_>>(), [&(constraint, at)]);

        let awake = world.classes.awake();
        assert_eq!(awake.len(), 1);
        for looked in awake {
            world.classes.finish(looked);
        }
        assert_eq!(world.classes.constraints().count(), 0);
        assert!(world.classes.awake().is_empty());
        assert!(!world.classes.constrain(constraint, at), "a constraint finished is recorded no more");
    }

    #[test]
    fn bounds_of_two_kinds_on_one_pair_of_classes_stay_two() {
        let mut world = World::new();
        let a = world.undecided();
        let b = world.undecided();
        let at = world.item("bound");
        let enter = Constraint::Bound(Bound::Enter { lower: a, upper: b });
        let change = Constraint::Bound(Bound::Change { lower: a, upper: b });
        world.classes.constrain(enter, at);
        world.classes.constrain(change, at);
        assert_eq!(world.classes.constraints().cloned().collect::<BTreeSet<_>>(), BTreeSet::from([(enter, at), (change, at)]));
    }

    #[test]
    fn a_class_keeps_every_connection_made_of_it_whichever_merged_it() {
        let mut world = World::new();
        let (a, b, c) = (world.undecided(), world.undecided(), world.undecided());
        let (_, first) = world.merge(a, b);
        let (_, second) = world.merge(b, c);
        // The three are one class already, and this is kept as the others are.
        let (_, third) = world.merge(a, c);
        assert_eq!(world.classes.lend_ref(c).connections(), BTreeSet::from([(a, b, first), (b, c, second), (a, c, third)]));
    }

    #[test]
    fn what_made_a_class_one_made_its_parts_one() {
        let mut world = World::new();
        let (a, b) = (world.undecided(), world.undecided());
        let (x, _) = world.part(a, field("x"), Side::Upper);
        let (y, _) = world.part(b, field("x"), Side::Upper);
        let (merged, at) = world.merge(a, b);
        assert_eq!(merged.pairs, vec![(x, y)]);
        // Whoever merged the two merges the pair, by an item of its own.
        let (_, of_the_parts) = world.merge(x, y);
        assert_eq!(world.classes.lend_ref(y).connections(), BTreeSet::from([(a, b, at), (x, y, of_the_parts)]));
    }

    #[test]
    fn what_a_declaration_writes_stays_external_whatever_it_is_merged_with() {
        let mut world = World::new();
        let root = world.scopes.root();
        let at = world.item("declared");
        let u8_head = Shape::Scalar(Scalar::U8);
        let hole = world.undecided();
        let declared = world.classes.new_decided(root, u8_head.clone(), BTreeSet::from([at]), Origin::External);
        assert!(!world.state(hole).is_external());
        let (merged, _) = world.merge(hole, declared);
        assert_eq!(merged, Merged::default());
        assert!(world.state(hole).is_external());

        let (solved, _) = world.decided(u8_head.clone());
        assert!(!world.state(solved).is_external());
        let declared = world.classes.new_decided(root, u8_head, BTreeSet::from([at]), Origin::External);
        let (merged, _) = world.merge(solved, declared);
        assert_eq!(merged, Merged::default());
        assert!(world.state(solved).is_external());
    }

    #[test]
    fn a_merged_class_belongs_to_the_outer_scope() {
        let mut world = World::new();
        let body = world.scopes.child(world.scopes.root());
        let inner = world.classes.new_undecided(body);
        let outer = world.undecided();
        let (merged, _) = world.merge(inner, outer);
        assert_eq!(merged, Merged::default());
        assert_eq!(world.classes.lend_ref(inner).get_class().scope, world.scopes.root());
    }
}

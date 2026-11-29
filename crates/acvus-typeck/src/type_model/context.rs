//! What the values of the type system name entries of.

use std::collections::HashMap;

use acvus_utils::{Astr, LocalFactory, LocalVec};

acvus_utils::declare_unordered_local_id!(pub NameSetId);

/// The tables whose entries the values of the type system name.
///
/// An entry is added and never changed. A set of names that is entered
/// twice is one entry: two sets have one id exactly when they hold the same
/// names.
///
/// The names of a set are kept in the order `Astr` has. That is the order
/// of the interner, which says nothing of the names: what it gives is that
/// a set has its names in one order wherever it is asked for.
pub struct Context {
    /// Each set, as its names in their order, each once.
    name_sets: LocalVec<NameSetId, Box<[Astr]>>,
    name_set_ids: HashMap<Box<[Astr]>, NameSetId>,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            name_sets: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            name_set_ids: HashMap::new(),
        }
    }
}

impl Context {
    /// The set of `names`: the fields of a record, the variants of an enum.
    /// Neither the order the names are given in nor how often one is given
    /// is part of the set.
    pub fn name_set<I>(&mut self, names: I) -> NameSetId
    where
        I: IntoIterator<Item = Astr>,
    {
        let mut names: Vec<Astr> = names.into_iter().collect();
        names.sort();
        names.dedup();
        let names: Box<[Astr]> = names.into();
        if let Some(id) = self.name_set_ids.get(&names) {
            return *id;
        }
        let id = self.name_sets.push(names.clone());
        self.name_set_ids.insert(names, id);
        id
    }

    /// The names of `set`, each once, in their order.
    pub fn names(&self, set: NameSetId) -> &[Astr] {
        &self.name_sets[set]
    }

    /// The set of the names that are in `a` or in `b`.
    pub fn union(&mut self, a: NameSetId, b: NameSetId) -> NameSetId {
        if a == b {
            return a;
        }
        let names: Vec<Astr> = self.names(a).iter().chain(self.names(b)).copied().collect();
        self.name_set(names)
    }
}

#[cfg(test)]
mod tests {
    use acvus_utils::Interner;

    use super::*;

    #[test]
    fn a_set_of_names_is_the_same_set_in_any_order_and_with_any_repeats() {
        let interner = Interner::new();
        let (a, b) = (interner.intern("a"), interner.intern("b"));
        let mut context = Context::default();

        let set = context.name_set([a, b]);

        assert_eq!(context.name_set([b, a, b]), set);
        assert_ne!(context.name_set([a]), set);
        assert_eq!(context.names(set).len(), 2);
    }

    #[test]
    fn the_union_of_two_sets_holds_the_names_of_both() {
        let interner = Interner::new();
        let [a, b, c] = ["a", "b", "c"].map(|name| interner.intern(name));
        let mut context = Context::default();
        let (ab, bc) = (context.name_set([a, b]), context.name_set([b, c]));

        let union = context.union(ab, bc);

        assert_eq!(union, context.name_set([a, b, c]));
        assert_eq!(context.union(bc, ab), union);
        assert_eq!(context.union(ab, ab), ab);
    }
}

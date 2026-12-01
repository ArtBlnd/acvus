//! What the constructors and domains of the Acvus type system name: sets of
//! names, lexical scopes, and brands.

use std::collections::HashMap;

use acvus_utils::{Astr, LocalFactory, LocalVec};

acvus_utils::declare_unordered_local_id!(pub NameSetId);
acvus_utils::declare_unordered_local_id!(pub BrandId);

/// A lexical scope of the program, named by whoever builds the graph.
///
/// The scopes are the program's, not the type model's: the model makes none
/// and keeps no meaning of one. It is told which scope each is directly
/// within ([`Context::declare_scope`]), and asks two things of them: whether
/// one is within another, and which is the innermost that two are within.
///
/// That is the level of level-based generalization, on a tree: a class is of
/// the innermost scope all of its vertices are written in, and what a lambda
/// generalizes is what is of its body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScopeId(pub u32);

#[derive(Debug, Clone, Copy)]
struct ScopeEntry {
    parent: Option<ScopeId>,
    depth: u32,
}

/// The tables whose entries the values of the Acvus type system name.
///
/// Every table is strictly append-only: entries are added and never modified.
pub struct Context {
    name_sets: LocalVec<NameSetId, Box<[Astr]>>,
    name_set_ids: HashMap<Box<[Astr]>, NameSetId>,
    /// Each scope that was declared, with the scope it is directly within.
    scopes: HashMap<ScopeId, ScopeEntry>,
    brands: LocalVec<BrandId, ScopeId>,
}

impl Default for Context {
    fn default() -> Self {
        Self {
            name_sets: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            name_set_ids: HashMap::new(),
            scopes: HashMap::new(),
            brands: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
        }
    }
}

impl Context {
    // -- Name sets -----------------------------------------------------------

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

    pub fn names(&self, set: NameSetId) -> &[Astr] {
        &self.name_sets[set]
    }

    pub fn union(&mut self, a: NameSetId, b: NameSetId) -> NameSetId {
        if a == b {
            return a;
        }
        let names: Vec<Astr> = self.names(a).iter().chain(self.names(b)).copied().collect();
        self.name_set(names)
    }

    pub fn is_subset(&self, sub: NameSetId, sup: NameSetId) -> bool {
        if sub == sup {
            return true;
        }
        let (sub_names, sup_names) = (self.names(sub), self.names(sup));
        if sub_names.len() > sup_names.len() {
            return false;
        }
        let mut sup_idx = 0;
        for name in sub_names {
            while sup_idx < sup_names.len() && sup_names[sup_idx] < *name {
                sup_idx += 1;
            }
            if sup_idx >= sup_names.len() || sup_names[sup_idx] != *name {
                return false;
            }
            sup_idx += 1;
        }
        true
    }

    // -- Lexical scopes and brands -------------------------------------------

    /// Tells that `scope` is a scope of the program: directly within
    /// `parent`, or the outermost one when it is within none. A scope is
    /// declared before a vertex is written in it.
    ///
    /// # Panics
    /// `scope` is declared already; `parent` is not declared; or there is an
    /// outermost scope already, so two scopes would be within no common one.
    pub fn declare_scope(&mut self, scope: ScopeId, parent: Option<ScopeId>) {
        let depth = match parent {
            Some(parent) => self.scope_entry(parent).depth + 1,
            None => {
                assert!(
                    self.scopes.is_empty(),
                    "{scope:?} is declared within no scope, and is not the first"
                );
                0
            }
        };
        let declared = self.scopes.insert(scope, ScopeEntry { parent, depth });
        assert!(declared.is_none(), "{scope:?} is declared twice");
    }

    /// Whether `scope` was declared.
    pub fn is_scope(&self, scope: ScopeId) -> bool {
        self.scopes.contains_key(&scope)
    }

    fn scope_entry(&self, scope: ScopeId) -> ScopeEntry {
        let Some(entry) = self.scopes.get(&scope) else {
            panic!("{scope:?} is used and was not declared");
        };
        *entry
    }

    /// The scope `scope` is directly within, which a scope that is not the
    /// outermost has.
    fn outer_of(&self, scope: ScopeId) -> ScopeId {
        self.scope_entry(scope)
            .parent
            .expect("a scope that is deeper than another is within a scope")
    }

    /// The innermost scope both `a` and `b` are within.
    pub fn scope_lca(&self, mut a: ScopeId, mut b: ScopeId) -> ScopeId {
        while self.scope_entry(a).depth > self.scope_entry(b).depth {
            a = self.outer_of(a);
        }
        while self.scope_entry(b).depth > self.scope_entry(a).depth {
            b = self.outer_of(b);
        }
        while a != b {
            a = self.outer_of(a);
            b = self.outer_of(b);
        }
        a
    }

    /// Whether `inner` is `outer` or within it.
    pub fn scope_contains(&self, outer: ScopeId, mut inner: ScopeId) -> bool {
        let target_depth = self.scope_entry(outer).depth;
        if self.scope_entry(inner).depth < target_depth {
            return false;
        }
        while self.scope_entry(inner).depth > target_depth {
            inner = self.outer_of(inner);
        }
        inner == outer
    }

    pub fn fresh_brand(&mut self, scope: ScopeId) -> BrandId {
        // A brand is of a scope that is declared.
        self.scope_entry(scope);
        self.brands.push(scope)
    }

    pub fn brand_scope(&self, brand: BrandId) -> ScopeId {
        self.brands[brand]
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
        assert!(context.is_subset(ab, union));
        assert!(context.is_subset(bc, union));
        assert!(!context.is_subset(union, ab));
    }

    #[test]
    fn scope_lca_and_containment_follow_the_scope_tree() {
        let mut context = Context::default();
        let [root, left, right, deep] = [0, 1, 2, 3].map(ScopeId);
        context.declare_scope(root, None);
        context.declare_scope(left, Some(root));
        context.declare_scope(right, Some(root));
        context.declare_scope(deep, Some(left));

        assert_eq!(context.scope_lca(deep, right), root);
        assert_eq!(context.scope_lca(deep, left), left);
        assert!(context.scope_contains(root, deep));
        assert!(context.scope_contains(left, deep));
        assert!(!context.scope_contains(deep, left));
        assert!(!context.scope_contains(right, deep));
        assert!(context.is_scope(deep) && !context.is_scope(ScopeId(4)));
    }

    #[test]
    #[should_panic(expected = "is used and was not declared")]
    fn a_scope_that_was_not_declared_is_not_asked_about() {
        let mut context = Context::default();
        context.declare_scope(ScopeId(0), None);

        context.scope_lca(ScopeId(0), ScopeId(7));
    }

    #[test]
    #[should_panic(expected = "is declared twice")]
    fn a_scope_is_declared_once() {
        let mut context = Context::default();
        context.declare_scope(ScopeId(0), None);
        context.declare_scope(ScopeId(1), Some(ScopeId(0)));

        context.declare_scope(ScopeId(1), Some(ScopeId(0)));
    }

    #[test]
    #[should_panic(expected = "is declared within no scope, and is not the first")]
    fn there_is_one_outermost_scope() {
        let mut context = Context::default();
        context.declare_scope(ScopeId(0), None);

        context.declare_scope(ScopeId(1), None);
    }
}

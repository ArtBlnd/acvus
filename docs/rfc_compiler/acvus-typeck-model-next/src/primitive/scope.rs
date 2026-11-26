//! Lexical scopes and existential brand ownership (`T6`).

use super::{BrandId, ScopeId};
use crate::store::id::Arena;

/// Tree of nested lexical scopes and the existential brands created in them.
#[derive(Clone, Debug)]
pub struct Scopes {
    parents: Arena<ScopeId, Option<ScopeId>>,
    depths: Arena<ScopeId, u32>,
    brands: Arena<BrandId, ScopeId>,
    root: ScopeId,
}

impl Default for Scopes {
    fn default() -> Self {
        Self::new()
    }
}

impl Scopes {
    pub fn new() -> Self {
        let mut parents = Arena::new();
        let mut depths = Arena::new();
        let root = parents.push(None);
        let root_d = depths.push(0);
        debug_assert_eq!(root, root_d);
        Self {
            parents,
            depths,
            brands: Arena::new(),
            root,
        }
    }

    pub fn root(&self) -> ScopeId {
        self.root
    }

    pub fn scope_count(&self) -> usize {
        self.parents.len()
    }

    pub fn brand_count(&self) -> usize {
        self.brands.len()
    }

    pub fn child(&mut self, parent: ScopeId) -> ScopeId {
        let d = *self.depths.get(parent) + 1;
        let id = self.parents.push(Some(parent));
        let d_id = self.depths.push(d);
        debug_assert_eq!(id, d_id);
        id
    }

    pub fn parent(&self, scope: ScopeId) -> Option<ScopeId> {
        *self.parents.get(scope)
    }

    /// Mints a fresh existential brand owned by `creation_scope` (`T6-1`).
    pub fn new_brand(&mut self, creation_scope: ScopeId) -> BrandId {
        self.brands.push(creation_scope)
    }

    /// Returns the lexical scope in which `brand` was created.
    pub fn brand_scope(&self, brand: BrandId) -> ScopeId {
        *self.brands.get(brand)
    }

    /// Returns whether `inner` equals `enclosing` or is nested inside `enclosing`
    /// at any depth.
    pub fn lies_within(&self, mut inner: ScopeId, enclosing: ScopeId) -> bool {
        let target_depth = *self.depths.get(enclosing);
        while *self.depths.get(inner) > target_depth {
            let Some(p) = *self.parents.get(inner) else {
                return false;
            };
            inner = p;
        }
        inner == enclosing
    }

    /// Returns the innermost lexical scope enclosing both `a` and `b`
    /// ($a \sqcup_{\mathrm{scope}} b$, `T6-3`) without heap allocation.
    pub fn outer(&self, mut a: ScopeId, mut b: ScopeId) -> ScopeId {
        if a == b {
            return a;
        }
        let mut da = *self.depths.get(a);
        let mut db = *self.depths.get(b);
        while da > db {
            a = self.parents.get(a).expect("non-root scope has parent");
            da -= 1;
        }
        while db > da {
            b = self.parents.get(b).expect("non-root scope has parent");
            db -= 1;
        }
        while a != b {
            a = self.parents.get(a).expect("common root exists");
            b = self.parents.get(b).expect("common root exists");
        }
        a
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_join_and_brand_visibility() {
        let mut scopes = Scopes::new();
        let root = scopes.root();
        let inner_a = scopes.child(root);
        let inner_b = scopes.child(root);
        let nested = scopes.child(inner_a);

        assert_eq!(scopes.outer(inner_a, nested), inner_a);
        assert_eq!(scopes.outer(inner_a, inner_b), root);

        let outer_brand = scopes.new_brand(inner_a);
        let inner_brand = scopes.new_brand(nested);

        assert!(scopes.lies_within(nested, scopes.brand_scope(outer_brand)));
        assert!(!scopes.lies_within(inner_a, scopes.brand_scope(inner_brand)));
    }
}

//! Append-only tables and immutable declaration tables named by values of the
//! Acvus type system.

use std::collections::HashMap;

use acvus_utils::{Astr, LocalFactory, LocalVec};

use super::{Applied, ApplySpec, Candidate, CastingTable, ErrorRecord, Step, TypeError};
use crate::Stage;

acvus_utils::declare_unordered_local_id!(pub NameSetId);
acvus_utils::declare_unordered_local_id!(pub ScopeId);
acvus_utils::declare_unordered_local_id!(pub BrandId);
acvus_utils::declare_unordered_local_id!(pub SigId);
acvus_utils::declare_unordered_local_id!(pub ApplySpecId);
acvus_utils::declare_unordered_local_id!(pub AdjustmentId);
acvus_utils::declare_unordered_local_id!(pub AppliedId);
acvus_utils::declare_unordered_local_id!(pub ErrorId);

#[derive(Debug, Clone, Copy)]
struct ScopeEntry {
    parent: Option<ScopeId>,
    depth: u32,
}

/// The tables whose entries the values of the Acvus type system name.
///
/// Every mutable table is strictly append-only (entries are added and never
/// modified), and [`CastingTable`] is immutable for the lifetime of solving.
pub struct Context {
    castings: CastingTable,
    name_sets: LocalVec<NameSetId, Box<[Astr]>>,
    name_set_ids: HashMap<Box<[Astr]>, NameSetId>,
    scopes: LocalVec<ScopeId, ScopeEntry>,
    root_scope: ScopeId,
    brands: LocalVec<BrandId, ScopeId>,
    signatures: LocalVec<SigId, Box<[Candidate]>>,
    apply_specs: LocalVec<ApplySpecId, ApplySpec>,
    adjustments: LocalVec<AdjustmentId, Box<[Step]>>,
    adjustment_ids: HashMap<Box<[Step]>, AdjustmentId>,
    applied: LocalVec<AppliedId, Applied>,
    errors: LocalVec<ErrorId, ErrorRecord>,
}

impl Default for Context {
    fn default() -> Self {
        Self::with_castings(CastingTable::default())
    }
}

impl Context {
    /// Creates a new context with an immutable [`CastingTable`].
    pub fn with_castings(castings: CastingTable) -> Self {
        let mut scopes: LocalVec<ScopeId, ScopeEntry> =
            LocalFactory::new().build_vec(|| unreachable!("the factory has allocated no id"));
        let root_scope = scopes.push(ScopeEntry {
            parent: None,
            depth: 0,
        });
        Self {
            castings,
            name_sets: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            name_set_ids: HashMap::new(),
            scopes,
            root_scope,
            brands: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            signatures: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            apply_specs: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            adjustments: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            adjustment_ids: HashMap::new(),
            applied: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            errors: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
        }
    }

    /// The immutable casting table for this solving session.
    pub fn castings(&self) -> &CastingTable {
        &self.castings
    }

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

    pub fn root_scope(&self) -> ScopeId {
        self.root_scope
    }

    pub fn child_scope(&mut self, parent: ScopeId) -> ScopeId {
        let depth = self.scopes[parent].depth + 1;
        self.scopes.push(ScopeEntry {
            parent: Some(parent),
            depth,
        })
    }

    pub fn scope_lca(&self, mut a: ScopeId, mut b: ScopeId) -> ScopeId {
        while self.scopes[a].depth > self.scopes[b].depth {
            a = self.scopes[a].parent.expect("depth > 0 implies parent");
        }
        while self.scopes[b].depth > self.scopes[a].depth {
            b = self.scopes[b].parent.expect("depth > 0 implies parent");
        }
        while a != b {
            a = self.scopes[a].parent.expect("shared root");
            b = self.scopes[b].parent.expect("shared root");
        }
        a
    }

    pub fn scope_contains(&self, outer: ScopeId, mut inner: ScopeId) -> bool {
        let target_depth = self.scopes[outer].depth;
        if self.scopes[inner].depth < target_depth {
            return false;
        }
        while self.scopes[inner].depth > target_depth {
            inner = self.scopes[inner].parent.expect("depth > target_depth");
        }
        inner == outer
    }

    pub fn fresh_brand(&mut self, scope: ScopeId) -> BrandId {
        self.brands.push(scope)
    }

    pub fn brand_scope(&self, brand: BrandId) -> ScopeId {
        self.brands[brand]
    }

    // -- Signatures and apply specs ------------------------------------------

    /// Stores a candidate signature set (single declaration, overload set, or
    /// generalized lambda) and returns its `Copy` [`SigId`].
    pub fn add_candidates<I>(&mut self, candidates: I) -> SigId
    where
        I: IntoIterator<Item = Candidate>,
    {
        self.signatures.push(candidates.into_iter().collect())
    }

    /// The candidates belonging to `id`.
    pub fn candidates(&self, id: SigId) -> &[Candidate] {
        &self.signatures[id]
    }

    /// Stores an application's arguments and return target, returning its
    /// `Copy` [`ApplySpecId`].
    pub fn add_apply_spec(&mut self, spec: ApplySpec) -> ApplySpecId {
        self.apply_specs.push(spec)
    }

    /// The application specification for `id`.
    pub fn apply_spec(&self, id: ApplySpecId) -> &ApplySpec {
        &self.apply_specs[id]
    }

    // -- Adjustments, applications, and errors -------------------------------

    pub fn intern_adjustment<I>(&mut self, steps: I) -> AdjustmentId
    where
        I: IntoIterator<Item = Step>,
    {
        let steps: Box<[Step]> = steps.into_iter().collect();
        if let Some(id) = self.adjustment_ids.get(&steps) {
            return *id;
        }
        let id = self.adjustments.push(steps.clone());
        self.adjustment_ids.insert(steps, id);
        id
    }

    pub fn adjustment(&self, id: AdjustmentId) -> &[Step] {
        &self.adjustments[id]
    }

    pub fn record_applied(&mut self, applied: Applied) -> AppliedId {
        self.applied.push(applied)
    }

    pub fn applied(&self, id: AppliedId) -> &Applied {
        &self.applied[id]
    }

    pub fn record_error(&mut self, stage: Stage, kind: TypeError) -> ErrorId {
        self.errors.push(ErrorRecord { stage, kind })
    }

    pub fn merge_errors(&mut self, stage: Stage, errors: &[ErrorId]) -> ErrorId {
        let mut flat: Vec<ErrorId> = Vec::new();
        let mut stack: Vec<ErrorId> = errors.to_vec();
        while let Some(id) = stack.pop() {
            match &self.errors[id].kind {
                TypeError::Merged(children) => stack.extend(children.iter().copied()),
                _ => {
                    if !flat.contains(&id) {
                        flat.push(id);
                    }
                }
            }
        }
        match flat.as_slice() {
            [only] => *only,
            _ => self.record_error(stage, TypeError::Merged(flat.into())),
        }
    }

    pub fn error(&self, id: ErrorId) -> &ErrorRecord {
        &self.errors[id]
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
        let root = context.root_scope();
        let left = context.child_scope(root);
        let right = context.child_scope(root);
        let deep = context.child_scope(left);

        assert_eq!(context.scope_lca(deep, right), root);
        assert_eq!(context.scope_lca(deep, left), left);
        assert!(context.scope_contains(root, deep));
        assert!(context.scope_contains(left, deep));
        assert!(!context.scope_contains(deep, left));
        assert!(!context.scope_contains(right, deep));
    }
}

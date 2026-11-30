//! Append-only tables and immutable declaration tables named by values of the
//! Acvus type system.

use std::collections::HashMap;

use acvus_utils::{Astr, LocalFactory, LocalVec};

use super::{
    Applied, ApplySpec, Candidate, CastingTable, ErrorRecord, OpenConstraint, Step, TypeError,
};
use crate::{ClassId, Stage};

acvus_utils::declare_unordered_local_id!(pub NameSetId);
acvus_utils::declare_unordered_local_id!(pub BrandId);
acvus_utils::declare_unordered_local_id!(pub SigId);
acvus_utils::declare_unordered_local_id!(pub ApplySpecId);
acvus_utils::declare_unordered_local_id!(pub OpenId);
acvus_utils::declare_unordered_local_id!(pub AdjustmentId);
acvus_utils::declare_unordered_local_id!(pub AppliedId);
acvus_utils::declare_unordered_local_id!(pub ErrorId);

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
/// Every mutable table is strictly append-only (entries are added and never
/// modified), and [`CastingTable`] is immutable for the lifetime of solving.
pub struct Context {
    castings: CastingTable,
    name_sets: LocalVec<NameSetId, Box<[Astr]>>,
    name_set_ids: HashMap<Box<[Astr]>, NameSetId>,
    /// Each scope that was declared, with the scope it is directly within.
    scopes: HashMap<ScopeId, ScopeEntry>,
    /// For each scope that is the body of a lambda, the vertex of the lambda.
    lambdas: HashMap<ScopeId, ClassId>,
    brands: LocalVec<BrandId, ScopeId>,
    signatures: LocalVec<SigId, Box<[Candidate]>>,
    apply_specs: LocalVec<ApplySpecId, ApplySpec>,
    /// What each vertex whose instance was made with constraints open holds
    /// open.
    open: LocalVec<OpenId, Box<[OpenConstraint]>>,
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
        Self {
            castings,
            name_sets: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            name_set_ids: HashMap::new(),
            scopes: HashMap::new(),
            lambdas: HashMap::new(),
            brands: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            signatures: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            apply_specs: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            open: LocalFactory::new().build_vec(|| unreachable!("the factory has allocated no id")),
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

    /// Tells that `scope` is the body of the lambda whose vertex is `lambda`.
    ///
    /// Which scope is whose body is the program's to say: a lambda generalizes
    /// what is of its body, and a function type that is the body of no scope
    /// generalizes nothing.
    ///
    /// # Panics
    /// `scope` is not declared, or is the body of a lambda already.
    pub fn declare_lambda(&mut self, scope: ScopeId, lambda: ClassId) {
        self.scope_entry(scope);
        let declared = self.lambdas.insert(scope, lambda);
        assert!(declared.is_none(), "{scope:?} is the body of two lambdas");
    }

    /// The vertex of the lambda whose body `scope` is, if it is one.
    pub fn lambda_of(&self, scope: ScopeId) -> Option<ClassId> {
        self.lambdas.get(&scope).copied()
    }

    /// The scope `scope` is directly within, if it is not the outermost.
    pub fn scope_outside(&self, scope: ScopeId) -> Option<ScopeId> {
        self.scope_entry(scope).parent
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

    /// Stores what a vertex holds open, for its signature to name.
    pub fn add_open<I>(&mut self, constraints: I) -> OpenId
    where
        I: IntoIterator<Item = OpenConstraint>,
    {
        self.open.push(constraints.into_iter().collect())
    }

    /// What the vertex whose signature names `id` holds open.
    pub fn open(&self, id: OpenId) -> &[OpenConstraint] {
        &self.open[id]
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

    #[test]
    #[should_panic(expected = "is the body of two lambdas")]
    fn a_scope_is_the_body_of_one_lambda() {
        let mut solver = crate::Solver::<crate::type_model::Acvus>::default();
        let scope = ScopeId(0);
        let [first, second] =
            [(); 2].map(|()| solver.domain(crate::type_model::Domain::hole(scope)));
        let mut context = Context::default();
        context.declare_scope(scope, None);
        context.declare_lambda(scope, first);
        assert_eq!(context.lambda_of(scope), Some(first));

        context.declare_lambda(scope, second);
    }
}

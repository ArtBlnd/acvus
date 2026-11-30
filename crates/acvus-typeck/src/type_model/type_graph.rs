//! Ergonomic facade pairing [`Solver<Acvus>`] and [`Context`] for AST-to-graph
//! lowering and MIR lowering queries.
//!
//! Adds zero runtime overhead over calling [`Solver`] and [`Context`] directly:
//! every method maps to the minimal underlying primitives while maintaining
//! canonical name-set part ordering and structured lowerer views.

use std::collections::{HashMap, HashSet};

use acvus_utils::{Astr, QualifiedRef};

use super::{
    Acvus, AdaptPolicy, BrandId, Candidate, CandidateId, CastingTable, Context, Domain,
    ErrorRecord, Exact, Indexed, Instance, IntRange, Mutability, NameSetId, Quotient, Scalar,
    ScopeId, SigId, Step, TypeHead,
};
use crate::{ClassId, Solver};

/// A lowerer-facing view of a solved graph vertex returned by
/// [`TypeGraph::resolve`].
#[derive(Debug)]
pub enum Resolved<'a> {
    /// The vertex resolved to a monotype constructor head and its child parts.
    Type {
        head: TypeHead,
        parts: &'a [ClassId],
    },
    /// The vertex resolved to a boundary transformation sequence.
    /// `cast_type_args` holds instantiated type arguments for every
    /// [`Step::Casting`] in `steps`, in order.
    Adjustment {
        steps: &'a [Step],
        cast_type_args: &'a [ClassId],
    },
    /// The vertex resolved to a candidate signature application.
    Applied {
        candidate: CandidateId,
        /// Candidate's own instantiated type arguments.
        type_args: &'a [ClassId],
        /// Per-argument transformation steps, in argument order.
        adjustments: Vec<&'a [Step]>,
        /// Instantiated type arguments for every [`Step::Casting`] across
        /// `adjustments`, in order.
        cast_type_args: &'a [ClassId],
    },
    /// The vertex failed with a detailed [`ErrorRecord`].
    Error(&'a ErrorRecord),
    /// The vertex has no quotient yet (e.g., an unconstrained hole or
    /// unspecialized lambda parameter).
    Undecided,
}

/// Ergonomic Acvus type-checking session pairing [`Solver<Acvus>`] with its
/// [`Context`].
///
/// It keeps, of the scopes, what it needs to put below a lambda what the
/// lambda's signature waits for: which scopes are directly within each, and
/// which vertices that are asked for something are written in each. A vertex
/// that is written as a rule is given its instance as it is made. One that
/// values are only put below is given its own when the first is: so it keeps
/// which vertices have theirs.
#[derive(Default)]
pub struct TypeGraph {
    solver: Solver<Acvus>,
    context: Context,
    /// For each scope, the scopes declared directly within it.
    scopes_within: HashMap<ScopeId, Vec<ScopeId>>,
    /// For each scope, the application, adaptation and detachment vertices
    /// written in it.
    tasks_in: HashMap<ScopeId, Vec<ClassId>>,
    /// The vertices that were given their instance.
    instantiated: HashSet<ClassId>,
    /// The scopes that are the body of a lambda.
    bodies: HashSet<ScopeId>,
}

impl TypeGraph {
    /// Creates a new graph with an immutable [`CastingTable`].
    pub fn with_castings(castings: CastingTable) -> Self {
        Self {
            context: Context::with_castings(castings),
            ..Self::default()
        }
    }

    pub fn solver(&self) -> &Solver<Acvus> {
        &self.solver
    }

    pub fn solver_mut(&mut self) -> &mut Solver<Acvus> {
        &mut self.solver
    }

    pub fn context(&self) -> &Context {
        &self.context
    }

    pub fn context_mut(&mut self) -> &mut Context {
        &mut self.context
    }

    // -- Scopes & brands -----------------------------------------------------

    /// Tells that `scope` is a scope of the program, directly within
    /// `parent`: see [`Context::declare_scope`].
    pub fn declare_scope(&mut self, scope: ScopeId, parent: Option<ScopeId>) {
        self.context.declare_scope(scope, parent);
        if let Some(parent) = parent {
            self.scopes_within.entry(parent).or_default().push(scope);
        }
    }

    /// Gives `vertex` the instance it is written as.
    fn instance(&mut self, vertex: ClassId, instance: Instance) {
        let is_first = self.instantiated.insert(vertex);
        assert!(is_first, "{vertex:?} is given an instance twice");
        self.solver.instance(vertex, instance);
    }

    /// `vertex`, which is asked for something, is written in `scope`.
    fn task(&mut self, scope: ScopeId, vertex: ClassId) -> ClassId {
        self.tasks_in.entry(scope).or_default().push(vertex);
        vertex
    }

    /// `scope`, which a vertex is about to be written in.
    ///
    /// # Panics
    /// `scope` was not declared.
    fn declared_scope(&self, scope: ScopeId) -> ScopeId {
        assert!(
            self.context.is_scope(scope),
            "a vertex is written in {scope:?}, which was not declared"
        );
        scope
    }

    pub fn fresh_brand(&mut self, scope: ScopeId) -> BrandId {
        self.context.fresh_brand(scope)
    }

    // -- Domain vertices -----------------------------------------------------
    //
    // Every vertex is made with the lexical scope it is written in.

    /// Unconstrained type hole.
    pub fn hole(&mut self, scope: ScopeId) -> ClassId {
        self.solver.domain(Domain::hole(self.declared_scope(scope)))
    }

    /// A parameter of the lambda whose body `scope` is.
    pub fn parameter(&mut self, scope: ScopeId) -> ClassId {
        self.solver
            .domain(Domain::parameter(self.declared_scope(scope)))
    }

    /// Unsuffixed integer literal constrained to representable integer scalars.
    pub fn integer_literal(&mut self, scope: ScopeId, value: i128) -> ClassId {
        self.integer_range(scope, IntRange::for_signed(value))
    }

    /// Unsuffixed integer literal with an explicit [`IntRange`].
    pub fn integer_range(&mut self, scope: ScopeId, range: IntRange) -> ClassId {
        self.solver
            .domain(Domain::integer(range, self.declared_scope(scope)))
    }

    /// Unsuffixed floating-point literal (`f32` or `f64`, defaulting to `f64`).
    pub fn float_literal(&mut self, scope: ScopeId) -> ClassId {
        self.solver
            .domain(Domain::float(self.declared_scope(scope)))
    }

    /// Brand position visible in `scope`.
    pub fn brand_slot(&mut self, scope: ScopeId) -> ClassId {
        self.solver
            .domain(Domain::brand(self.declared_scope(scope)))
    }

    // -- Concrete type constructors ------------------------------------------

    pub fn type_head(&mut self, head: TypeHead, parts: Vec<ClassId>) -> ClassId {
        self.solver.value(Quotient::Type(head), parts)
    }

    pub fn bottom(&mut self) -> ClassId {
        self.type_head(TypeHead::Bottom, Vec::new())
    }

    pub fn scalar(&mut self, scalar: Scalar) -> ClassId {
        self.type_head(TypeHead::Exact(Exact::Scalar(scalar)), Vec::new())
    }

    pub fn brand(&mut self, brand: BrandId) -> ClassId {
        self.type_head(TypeHead::Exact(Exact::Brand(brand)), Vec::new())
    }

    pub fn reference(&mut self, mutability: Mutability, target: ClassId) -> ClassId {
        self.type_head(TypeHead::Indexed(Indexed::Ref(mutability)), vec![target])
    }

    pub fn tuple<I>(&mut self, elements: I) -> ClassId
    where
        I: IntoIterator<Item = ClassId>,
    {
        let parts: Vec<ClassId> = elements.into_iter().collect();
        self.type_head(TypeHead::Exact(Exact::Tuple(parts.len())), parts)
    }

    pub fn array(&mut self, len: usize, element: ClassId) -> ClassId {
        self.type_head(TypeHead::Exact(Exact::Array(len)), vec![element])
    }

    pub fn slice(&mut self, element: ClassId) -> ClassId {
        self.type_head(TypeHead::Exact(Exact::Slice), vec![element])
    }

    pub fn option(&mut self, inner: ClassId) -> ClassId {
        self.type_head(TypeHead::Exact(Exact::Option), vec![inner])
    }

    pub fn result(&mut self, ok: ClassId, err: ClassId) -> ClassId {
        self.type_head(TypeHead::Exact(Exact::Result), vec![ok, err])
    }

    pub fn fn_type<I>(&mut self, params: I, ret: ClassId) -> ClassId
    where
        I: IntoIterator<Item = ClassId>,
    {
        let mut parts: Vec<ClassId> = params.into_iter().collect();
        let arity = parts.len();
        parts.push(ret);
        self.type_head(TypeHead::Exact(Exact::Fn(arity)), parts)
    }

    /// A lambda whose body is `body`: its type is a function type, and what
    /// is of `body` is what it generalizes.
    ///
    /// It is made once its body is written. Every application, adaptation
    /// and detachment written in the body, or in a scope within it, is put
    /// below it: a lambda's signature takes what those hold open, so it is
    /// asked for after they have answered. A call of the lambda from within
    /// its own body is not one of them: it is not an application, but the
    /// lambda's own parameters and result.
    ///
    /// It costs the scopes within `body` and the vertices put below.
    ///
    /// # Panics
    /// `body` is the body of a lambda already.
    pub fn lambda<I>(&mut self, body: ScopeId, params: I, ret: ClassId) -> ClassId
    where
        I: IntoIterator<Item = ClassId>,
    {
        let body = self.declared_scope(body);
        let is_first = self.bodies.insert(body);
        assert!(is_first, "{body:?} is the body of two lambdas");
        let vertex = self.fn_type(params, ret);
        self.instance(vertex, Instance::lambda(body));

        let mut scopes = vec![body];
        while let Some(scope) = scopes.pop() {
            for task in self.tasks_in.get(&scope).into_iter().flatten() {
                self.solver.flow(*task, vertex);
            }
            scopes.extend(self.scopes_within.get(&scope).into_iter().flatten());
        }
        vertex
    }

    pub fn struct_ty<I>(&mut self, name: QualifiedRef, type_args: I) -> ClassId
    where
        I: IntoIterator<Item = ClassId>,
    {
        self.type_head(
            TypeHead::Exact(Exact::Struct(name)),
            type_args.into_iter().collect(),
        )
    }

    pub fn extern_ty<I>(&mut self, name: QualifiedRef, args: I) -> ClassId
    where
        I: IntoIterator<Item = ClassId>,
    {
        self.type_head(
            TypeHead::Exact(Exact::Extern(name)),
            args.into_iter().collect(),
        )
    }

    pub fn error(&mut self, inner: ClassId) -> ClassId {
        self.type_head(TypeHead::Exact(Exact::Error), vec![inner])
    }

    /// Record type `{ name: ty, ... }`. Automatically sorts fields into
    /// canonical [`NameSetId`] order and unifies any duplicate field names.
    pub fn object<I>(&mut self, fields: I) -> ClassId
    where
        I: IntoIterator<Item = (Astr, ClassId)>,
    {
        let (set, parts) = self.build_named_parts(fields);
        self.type_head(TypeHead::Indexed(Indexed::Object(set)), parts)
    }

    /// Enum type `Name::{ Variant(payload), ... }` in canonical order.
    pub fn enum_ty<I>(&mut self, name: QualifiedRef, variants: I) -> ClassId
    where
        I: IntoIterator<Item = (Astr, ClassId)>,
    {
        let (set, parts) = self.build_named_parts(variants);
        self.type_head(TypeHead::Indexed(Indexed::Enum(name, set)), parts)
    }

    /// Named-variant `Error` type in canonical order.
    pub fn error_variants<I>(&mut self, variants: I) -> ClassId
    where
        I: IntoIterator<Item = (Astr, ClassId)>,
    {
        let (set, parts) = self.build_named_parts(variants);
        self.type_head(TypeHead::Indexed(Indexed::ErrorVariants(set)), parts)
    }

    fn build_named_parts<I>(&mut self, entries: I) -> (NameSetId, Vec<ClassId>)
    where
        I: IntoIterator<Item = (Astr, ClassId)>,
    {
        let mut pairs: Vec<(Astr, ClassId)> = entries.into_iter().collect();
        pairs.sort_by_key(|(name, _)| *name);
        let mut names: Vec<Astr> = Vec::with_capacity(pairs.len());
        let mut parts: Vec<ClassId> = Vec::with_capacity(pairs.len());
        for (name, class) in pairs {
            if names.last() == Some(&name) {
                let prev = *parts.last().expect("aligned with names");
                self.solver.same(prev, class);
            } else {
                names.push(name);
                parts.push(class);
            }
        }
        let set = self.context.name_set(names);
        (set, parts)
    }

    // -- Relations, signatures, and transformation vertices ------------------

    pub fn same(&mut self, a: ClassId, b: ClassId) {
        self.solver.same(a, b);
    }

    /// Puts `lower` below `upper`: see [`Solver::flow`]. A vertex that is
    /// written as no rule is a place from the first class put below it:
    /// what is below is one type with it.
    pub fn flow(&mut self, lower: ClassId, upper: ClassId) {
        if !self.instantiated.contains(&upper) {
            self.instance(upper, Instance::place());
        }
        self.solver.flow(lower, upper);
    }

    /// Registers a declared signature or overload set as a graph node.
    pub fn declared<I>(&mut self, candidates: I) -> ClassId
    where
        I: IntoIterator<Item = Candidate>,
    {
        let sig_id = self.context.add_candidates(candidates);
        self.solver.domain(Domain::Declared(sig_id))
    }

    /// Registers candidates in [`Context`] without creating a node (useful for
    /// [`super::WhereRequirement::Apply`]).
    pub fn register_candidates<I>(&mut self, candidates: I) -> SigId
    where
        I: IntoIterator<Item = Candidate>,
    {
        self.context.add_candidates(candidates)
    }

    /// Source-driven boundary adaptation (`flow(src, node)`): use when `src`
    /// settles first (e.g., `?` error wrapping, `x.f` deref, value-driven
    /// coercions/castings).
    pub fn adapt(
        &mut self,
        scope: ScopeId,
        src: ClassId,
        dst: ClassId,
        policy: AdaptPolicy,
    ) -> ClassId {
        let scope = self.declared_scope(scope);
        let node = self.solver.domain(Domain::Decision);
        self.instance(node, Instance::adapt(scope, src, dst, policy));
        self.solver.flow(src, node);
        self.task(scope, node)
    }

    /// Target-driven boundary adaptation (`flow(dst, node)`): use when `dst`
    /// carries an expected type (e.g., `let y: u8 = 0;`) so `src` receives
    /// upper-bound inference without waiting for `src`'s numeric default.
    pub fn adapt_to(
        &mut self,
        scope: ScopeId,
        src: ClassId,
        dst: ClassId,
        policy: AdaptPolicy,
    ) -> ClassId {
        let scope = self.declared_scope(scope);
        let node = self.solver.domain(Domain::Decision);
        self.instance(node, Instance::adapt(scope, src, dst, policy));
        self.solver.flow(dst, node);
        self.task(scope, node)
    }

    /// Single-node one-way detachment (`as _`): settles `src` (including
    /// numeric defaults) before forwarding its type to the returned class.
    pub fn detach(&mut self, scope: ScopeId, src: ClassId) -> ClassId {
        let node = self
            .solver
            .domain(Domain::Detach(self.declared_scope(scope)));
        self.instance(node, Instance::detach());
        self.solver.flow(src, node);
        self.task(scope, node)
    }

    /// Applies a signature/overload node `sig_node` to `args`, returning
    /// `(apply_vertex, result_class)`. Both are of `scope`.
    pub fn apply<I>(&mut self, scope: ScopeId, sig_node: ClassId, args: I) -> (ClassId, ClassId)
    where
        I: IntoIterator<Item = (ClassId, AdaptPolicy)>,
    {
        let ret = self.hole(scope);
        let node = self.apply_into(scope, [sig_node], args, ret);
        (node, ret)
    }

    /// Applies one or more signature nodes (`sig_nodes`, all placed below the
    /// returned vertex) to `args`, binding the result to `ret`.
    pub fn apply_into<S, A>(
        &mut self,
        scope: ScopeId,
        sig_nodes: S,
        args: A,
        ret: ClassId,
    ) -> ClassId
    where
        S: IntoIterator<Item = ClassId>,
        A: IntoIterator<Item = (ClassId, AdaptPolicy)>,
    {
        let scope = self.declared_scope(scope);
        let node = self.solver.domain(Domain::Decision);
        self.instance(node, Instance::apply(scope, args, ret));
        for sig in sig_nodes {
            self.solver.flow(sig, node);
        }
        self.task(scope, node)
    }

    // -- Solving & lowerer queries -------------------------------------------

    /// Solves the constraint graph to fixpoint. Can be called incrementally.
    pub fn solve(&mut self) {
        self.solver.solve(&mut self.context);
    }

    /// Canonical representative of `id`'s equivalence class.
    pub fn find(&mut self, id: ClassId) -> ClassId {
        self.solver.find(id)
    }

    /// Lowerer-facing resolution query for any graph vertex.
    pub fn resolve(&mut self, id: ClassId) -> Resolved<'_> {
        let Some((quotient, parts)) = self.solver.quotient(id) else {
            return Resolved::Undecided;
        };
        match *quotient {
            Quotient::Type(head) => Resolved::Type { head, parts },
            Quotient::Adjustment(adj_id) => Resolved::Adjustment {
                steps: self.context.adjustment(adj_id),
                cast_type_args: parts,
            },
            Quotient::Applied(app_id) => {
                let applied = self.context.applied(app_id);
                let (type_args, cast_type_args) = parts.split_at(applied.type_arg_count);
                let adjustments: Vec<&[Step]> = applied
                    .adjustments
                    .iter()
                    .map(|adj| self.context.adjustment(*adj))
                    .collect();
                Resolved::Applied {
                    candidate: applied.candidate,
                    type_args,
                    adjustments,
                    cast_type_args,
                }
            }
            Quotient::Error(err_id) => Resolved::Error(self.context.error(err_id)),
        }
    }

    /// Convenience helper for looking up a named field/variant part of a solved
    /// `Object`, `Enum`, or `ErrorVariants` class.
    pub fn named_part(&mut self, id: ClassId, name: Astr) -> Option<ClassId> {
        let (Quotient::Type(head), parts) = self.solver.quotient(id)? else {
            return None;
        };
        let index = head.named_part_index(name, &self.context)?;
        parts.get(index).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "is the body of two lambdas")]
    fn a_scope_is_the_body_of_one_lambda() {
        let mut graph = TypeGraph::default();
        let body = ScopeId(0);
        graph.declare_scope(body, None);
        let unit = graph.scalar(Scalar::Unit);
        graph.lambda(body, [], unit);

        graph.lambda(body, [], unit);
    }
}

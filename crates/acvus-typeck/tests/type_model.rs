//! End-to-end tests for the Acvus `TypeModel`: type algebra, brands, domains,
//! stepwise `&&&&T` deref/autoref/coercion/casting, immutable `CastingTable`
//! chains, overload selection, single-node `as _` detachment, `?` error
//! wrapping, lambda `where`-clause lifting via `Read::waiting`, detailed
//! `TypeError` records, and layout/performance checks.

use std::mem::size_of;

use acvus_typeck::type_model::{
    Acvus, AdaptPolicy, Candidate, CandidateId, CastDecl, CastingTable, Coercion, Context, Domain,
    Exact, Indexed, Instance, IntRange, MismatchReason, Mutability, Quotient, Resolved, Scalar,
    ScopeId, SelectionFailure, Signature, Step, Template, TypeDomain, TypeError, TypeGraph,
    TypeHead, WhereOrigin, WhereRequirement,
};
use acvus_typeck::{ClassId, Node, Solver};
use acvus_utils::{Interner, QualifiedRef};

// -- Graph builder helpers (pure primitives, zero dummy nodes) ---------------

fn signed(solver: &mut Solver<Acvus>, id: ClassId) -> ClassId {
    solver.signature(id, Signature::Value(id));
    id
}

fn ty(solver: &mut Solver<Acvus>, head: TypeHead, parts: &[ClassId]) -> ClassId {
    let id = solver.value(Quotient::Type(head), parts.to_vec());
    signed(solver, id)
}

fn scalar(solver: &mut Solver<Acvus>, s: Scalar) -> ClassId {
    ty(solver, TypeHead::Exact(Exact::Scalar(s)), &[])
}

fn ref_of(solver: &mut Solver<Acvus>, m: Mutability, inner: ClassId) -> ClassId {
    ty(solver, TypeHead::Indexed(Indexed::Ref(m)), &[inner])
}

// Every vertex is made with the lexical scope it is written in. The scopes
// are the program's: whoever builds the graph names them and says which is
// within which.

/// Declares the outermost scope of a program.
fn root_scope(ctx: &mut Context) -> ScopeId {
    let root = ScopeId(0);
    ctx.declare_scope(root, None);
    root
}

/// Declares the scope named `id` of a graph: directly within `parent`, or the
/// outermost.
fn graph_scope(g: &mut TypeGraph, id: u32, parent: Option<ScopeId>) -> ScopeId {
    let scope = ScopeId(id);
    g.declare_scope(scope, parent);
    scope
}

/// Declares the scope named `id`, directly within `parent`.
fn child_scope(ctx: &mut Context, id: u32, parent: ScopeId) -> ScopeId {
    let scope = ScopeId(id);
    ctx.declare_scope(scope, Some(parent));
    scope
}

fn hole(solver: &mut Solver<Acvus>, scope: ScopeId) -> ClassId {
    let id = solver.domain(Domain::hole(scope));
    signed(solver, id)
}

fn param(solver: &mut Solver<Acvus>, scope: ScopeId) -> ClassId {
    let id = solver.domain(Domain::parameter(scope));
    signed(solver, id)
}

fn int_lit(solver: &mut Solver<Acvus>, scope: ScopeId, value: i128) -> ClassId {
    let id = solver.domain(Domain::integer(IntRange::for_signed(value), scope));
    signed(solver, id)
}

fn adapt(
    solver: &mut Solver<Acvus>,
    scope: ScopeId,
    src: ClassId,
    dst: ClassId,
    policy: AdaptPolicy,
) -> ClassId {
    let node = solver.domain(Domain::Decision);
    solver.instance(node, Instance::adapt(scope, src, dst, policy));
    solver.flow(src, node);
    solver.flow(dst, node);
    signed(solver, node)
}

fn detach(solver: &mut Solver<Acvus>, scope: ScopeId, src: ClassId) -> ClassId {
    let node = solver.domain(Domain::Detach(scope));
    solver.instance(node, Instance::detach());
    solver.flow(src, node);
    signed(solver, node)
}

fn apply(
    solver: &mut Solver<Acvus>,
    scope: ScopeId,
    sig_node: ClassId,
    args: &[(ClassId, AdaptPolicy)],
) -> (ClassId, ClassId) {
    let ret = hole(solver, scope);
    let node = solver.domain(Domain::Decision);
    solver.instance(node, Instance::apply(scope, args.iter().copied(), ret));
    solver.flow(sig_node, node);
    (signed(solver, node), ret)
}

fn declared(ctx: &mut Context, solver: &mut Solver<Acvus>, candidates: Vec<Candidate>) -> ClassId {
    let sig_id = ctx.add_candidates(candidates);
    let id = solver.domain(Domain::Declared(sig_id));
    signed(solver, id)
}

fn quotient_type(solver: &mut Solver<Acvus>, id: ClassId) -> Option<TypeHead> {
    solver.quotient(id).and_then(|(q, _)| q.as_type())
}

fn quotient_part(solver: &mut Solver<Acvus>, id: ClassId, idx: usize) -> ClassId {
    let (_, parts) = solver.quotient(id).expect("class has quotient");
    parts[idx]
}

fn quotient_error<'c>(
    solver: &mut Solver<Acvus>,
    context: &'c Context,
    id: ClassId,
) -> &'c TypeError {
    let (Quotient::Error(err_id), _) = solver.quotient(id).expect("class has error quotient")
    else {
        panic!("expected error quotient, got {:?}", solver.quotient(id));
    };
    &context.error(*err_id).kind
}

fn quotient_steps<'c>(solver: &mut Solver<Acvus>, context: &'c Context, id: ClassId) -> &'c [Step] {
    let (Quotient::Adjustment(adj_id), _) =
        solver.quotient(id).expect("class has adjustment quotient")
    else {
        panic!(
            "expected adjustment quotient, got {:?}",
            solver.quotient(id)
        );
    };
    context.adjustment(*adj_id)
}

// ============================================================================
// 0. Layout & compactness invariants
// ============================================================================

#[test]
fn hot_path_types_are_compact_and_copy() {
    fn assert_copy<T: Copy>() {}
    assert_copy::<Domain>();
    assert_copy::<Quotient>();
    assert_copy::<Signature>();
    assert_copy::<WhereOrigin>();

    assert!(
        size_of::<Quotient>() <= 24,
        "Quotient grew to {} bytes",
        size_of::<Quotient>()
    );
    assert!(
        size_of::<Domain>() <= 20,
        "Domain grew to {} bytes",
        size_of::<Domain>()
    );
    assert!(
        size_of::<Signature>() <= 8,
        "Signature grew to {} bytes",
        size_of::<Signature>()
    );
    assert!(
        size_of::<Node<Acvus>>() <= 24,
        "Node<Acvus> grew to {} bytes",
        size_of::<Node<Acvus>>()
    );
}

// ============================================================================
// 1. Type algebra, name-set part merging, domains, brands, and error merging
// ============================================================================

#[test]
fn object_and_enum_joins_align_parts_by_name_and_absorb_bottom() {
    let interner = Interner::new();
    let [a, b, c] = ["a", "b", "c"].map(|n| interner.intern(n));
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let ab = ctx.name_set([a, b]);
    let bc = ctx.name_set([b, c]);
    let u8_a = scalar(&mut solver, Scalar::U8);
    let u16_b = scalar(&mut solver, Scalar::U16);
    let b_hole = hole(&mut solver, root);
    let str_c = scalar(&mut solver, Scalar::Str);

    let obj1 = ty(
        &mut solver,
        TypeHead::Indexed(Indexed::Object(ab)),
        &[u8_a, u16_b],
    );
    let obj2 = ty(
        &mut solver,
        TypeHead::Indexed(Indexed::Object(bc)),
        &[b_hole, str_c],
    );
    let never = ty(&mut solver, TypeHead::Bottom, &[]);

    // The three flow into one place: it is their join.
    let joined = hole(&mut solver, root);
    solver.instance(joined, Instance::place());
    for value in [obj1, obj2, never] {
        solver.flow(value, joined);
    }
    solver.solve(&mut ctx);

    let abc = ctx.name_set([a, b, c]);
    assert_eq!(
        quotient_type(&mut solver, joined),
        Some(TypeHead::Indexed(Indexed::Object(abc)))
    );
    assert_eq!(
        quotient_type(&mut solver, b_hole),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U16)))
    );
    assert_eq!(solver.find(b_hole), solver.find(u16_b));
}

#[test]
fn brand_visibility_allows_outer_brand_inside_and_rejects_escaping_inner_brand() {
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let inner = child_scope(&mut ctx, 1, root);
    let outer_brand = ctx.fresh_brand(root);
    let inner_brand = ctx.fresh_brand(inner);

    let mut solver = Solver::<Acvus>::default();

    let inner_slot = solver.domain(Domain::brand(inner));
    let outer_b = ty(&mut solver, TypeHead::Exact(Exact::Brand(outer_brand)), &[]);
    solver.same(inner_slot, outer_b);

    let outer_slot = solver.domain(Domain::brand(root));
    let inner_slot_2 = solver.domain(Domain::brand(inner));
    let inner_b = ty(&mut solver, TypeHead::Exact(Exact::Brand(inner_brand)), &[]);
    solver.same(outer_slot, inner_slot_2);
    solver.same(inner_slot_2, inner_b);

    solver.solve(&mut ctx);

    assert_eq!(
        quotient_type(&mut solver, inner_slot),
        Some(TypeHead::Exact(Exact::Brand(outer_brand)))
    );
    match quotient_error(&mut solver, &ctx, outer_slot) {
        TypeError::DomainViolation { domains, found, .. } => {
            assert_eq!(domains.len(), 2);
            assert_eq!(
                found.as_ref().map(|f| f.head),
                Some(TypeHead::Exact(Exact::Brand(inner_brand)))
            );
        }
        other => panic!("expected DomainViolation, got {other:?}"),
    }
}

#[test]
fn merging_two_independent_error_classes_preserves_both_errors() {
    let mut ctx = Context::default();
    let mut solver = Solver::<Acvus>::default();

    let e1 = scalar(&mut solver, Scalar::U8);
    let s1 = scalar(&mut solver, Scalar::Str);
    solver.same(e1, s1);

    let e2 = scalar(&mut solver, Scalar::Bool);
    let s2 = scalar(&mut solver, Scalar::F64);
    solver.same(e2, s2);

    solver.solve(&mut ctx);
    let err1 = solver.quotient(e1).unwrap().0.as_error().unwrap();
    let err2 = solver.quotient(e2).unwrap().0.as_error().unwrap();
    assert_ne!(err1, err2);

    solver.same(e1, e2);
    solver.solve(&mut ctx);

    match quotient_error(&mut solver, &ctx, e1) {
        TypeError::Merged(ids) => {
            assert_eq!(ids.len(), 2);
            assert!(ids.contains(&err1) && ids.contains(&err2));
        }
        other => panic!("expected Merged error, got {other:?}"),
    }
}

// ============================================================================
// 2. Stepwise `&&&&T` peeling (`Pending` wakeup per layer) + Autoref + Coercion
// ============================================================================

#[test]
fn nested_references_peel_incrementally_one_layer_at_a_time_until_target_head() {
    let interner = Interner::new();
    let vec_name = QualifiedRef::root(interner.intern("Vec"));
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let take_vec = declared(
        &mut ctx,
        &mut solver,
        vec![Candidate {
            id: CandidateId(1),
            name: Some(QualifiedRef::root(interner.intern("take_vec"))),
            type_params: vec![TypeDomain::Any; 1].into(),
            params: Box::new([Template::head(
                TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
                [Template::head(
                    TypeHead::Exact(Exact::Struct(vec_name)),
                    [Template::Param(0)],
                )],
            )]),
            ret: Template::Param(0),
            where_clauses: Box::new([]),
        }],
    );

    let layer0 = hole(&mut solver, root);
    let (applied_node, ret) = apply(
        &mut solver,
        root,
        take_vec,
        &[(layer0, AdaptPolicy::ADJUST)],
    );

    solver.solve(&mut ctx);
    assert!(solver.quotient(applied_node).is_none());

    let layer1 = hole(&mut solver, root);
    let r0 = ref_of(&mut solver, Mutability::Shared, layer1);
    solver.same(layer0, r0);
    solver.solve(&mut ctx);
    assert!(solver.quotient(applied_node).is_none());

    let layer2 = hole(&mut solver, root);
    let r1 = ref_of(&mut solver, Mutability::Shared, layer2);
    solver.same(layer1, r1);
    solver.solve(&mut ctx);
    assert!(solver.quotient(applied_node).is_none());

    let u8_ty = scalar(&mut solver, Scalar::U8);
    let vec_u8 = ty(
        &mut solver,
        TypeHead::Exact(Exact::Struct(vec_name)),
        &[u8_ty],
    );
    let layer3 = ref_of(&mut solver, Mutability::Shared, vec_u8);
    let r2 = ref_of(&mut solver, Mutability::Shared, layer3);
    solver.same(layer2, r2);
    solver.solve(&mut ctx);

    let (Quotient::Applied(applied_id), parts) = solver.quotient(applied_node).unwrap() else {
        panic!(
            "expected Applied quotient, got {:?}",
            solver.quotient(applied_node)
        );
    };
    let applied = ctx.applied(*applied_id);
    assert_eq!(applied.candidate, CandidateId(1));
    assert_eq!(
        ctx.adjustment(applied.adjustments[0]),
        &[Step::Deref, Step::Deref, Step::Deref]
    );
    assert_eq!(parts.len(), 1);
    assert_eq!(
        quotient_type(&mut solver, ret),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );
}

#[test]
fn autoref_and_coercion_select_mut_or_shared_reference_for_receiver_adjustment() {
    let interner = Interner::new();
    let vec_name = QualifiedRef::root(interner.intern("Vec"));
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let push = declared(
        &mut ctx,
        &mut solver,
        vec![Candidate {
            id: CandidateId(10),
            name: Some(QualifiedRef::root(interner.intern("push"))),
            type_params: vec![TypeDomain::Any; 1].into(),
            params: Box::new([
                Template::head(
                    TypeHead::Indexed(Indexed::Ref(Mutability::Mut)),
                    [Template::head(
                        TypeHead::Exact(Exact::Struct(vec_name)),
                        [Template::Param(0)],
                    )],
                ),
                Template::Param(0),
            ]),
            ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::Unit))),
            where_clauses: Box::new([]),
        }],
    );

    let len = declared(
        &mut ctx,
        &mut solver,
        vec![Candidate {
            id: CandidateId(11),
            name: Some(QualifiedRef::root(interner.intern("len"))),
            type_params: vec![TypeDomain::Any; 1].into(),
            params: Box::new([Template::head(
                TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
                [Template::head(
                    TypeHead::Exact(Exact::Struct(vec_name)),
                    [Template::Param(0)],
                )],
            )]),
            ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::Usize))),
            where_clauses: Box::new([]),
        }],
    );

    let elem = hole(&mut solver, root);
    let v = ty(
        &mut solver,
        TypeHead::Exact(Exact::Struct(vec_name)),
        &[elem],
    );
    let zero = scalar(&mut solver, Scalar::U8);

    let (push_node, _) = apply(
        &mut solver,
        root,
        push,
        &[(v, AdaptPolicy::ADJUST), (zero, AdaptPolicy::CAST)],
    );
    let (len_owned_node, len_ret) = apply(&mut solver, root, len, &[(v, AdaptPolicy::ADJUST)]);
    let mut_ref_v = ref_of(&mut solver, Mutability::Mut, v);
    let (len_mut_node, _) = apply(&mut solver, root, len, &[(mut_ref_v, AdaptPolicy::ADJUST)]);

    solver.solve(&mut ctx);

    assert_eq!(
        quotient_type(&mut solver, elem),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );
    assert_eq!(
        quotient_type(&mut solver, len_ret),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::Usize)))
    );

    let (Quotient::Applied(push_id), _) = solver.quotient(push_node).unwrap() else {
        panic!("expected Applied");
    };
    assert_eq!(
        ctx.adjustment(ctx.applied(*push_id).adjustments[0]),
        &[Step::Autoref(Mutability::Mut)]
    );

    let (Quotient::Applied(len_owned_id), _) = solver.quotient(len_owned_node).unwrap() else {
        panic!("expected Applied");
    };
    assert_eq!(
        ctx.adjustment(ctx.applied(*len_owned_id).adjustments[0]),
        &[Step::Autoref(Mutability::Shared)]
    );

    let (Quotient::Applied(len_mut_id), _) = solver.quotient(len_mut_node).unwrap() else {
        panic!("expected Applied");
    };
    assert_eq!(
        ctx.adjustment(ctx.applied(*len_mut_id).adjustments[0]),
        &[Step::Coercion(Coercion::MutToShared)]
    );
}

#[test]
fn cyclic_reference_deref_terminates_with_error_without_looping() {
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let x = hole(&mut solver, root);
    let rx = ref_of(&mut solver, Mutability::Shared, x);
    solver.same(x, rx);

    let dst = scalar(&mut solver, Scalar::U8);
    let node = adapt(&mut solver, root, x, dst, AdaptPolicy::DEREF);

    solver.solve(&mut ctx);

    assert!(matches!(
        quotient_error(&mut solver, &ctx, node),
        TypeError::AdjustmentFailed { .. }
    ));
}

// ============================================================================
// 3. Immutable `CastingTable`: single, leading coercion, deep deref, chained, ambiguous
// ============================================================================

#[test]
fn declared_casting_bridges_vec_to_slice_with_deref_coercion_and_chaining() {
    let interner = Interner::new();
    let vec_name = QualifiedRef::root(interner.intern("Vec"));
    let buf_name = QualifiedRef::root(interner.intern("Buf"));
    let as_vec_name = QualifiedRef::root(interner.intern("as_vec"));
    let as_slice_name = QualifiedRef::root(interner.intern("as_slice"));

    let mut table = CastingTable::builder();
    let cast_as_vec = table.add(CastDecl {
        name: as_vec_name,
        type_params: 1,
        from: Template::head(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            [Template::head(
                TypeHead::Exact(Exact::Struct(buf_name)),
                [Template::Param(0)],
            )],
        ),
        to: Template::head(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            [Template::head(
                TypeHead::Exact(Exact::Struct(vec_name)),
                [Template::Param(0)],
            )],
        ),
    });
    let cast_as_slice = table.add(CastDecl {
        name: as_slice_name,
        type_params: 1,
        from: Template::head(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            [Template::head(
                TypeHead::Exact(Exact::Struct(vec_name)),
                [Template::Param(0)],
            )],
        ),
        to: Template::head(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            [Template::head(
                TypeHead::Exact(Exact::Slice),
                [Template::Param(0)],
            )],
        ),
    });

    let mut ctx = Context::with_castings(table.build());
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let first = declared(
        &mut ctx,
        &mut solver,
        vec![Candidate {
            id: CandidateId(20),
            name: Some(QualifiedRef::root(interner.intern("first"))),
            type_params: vec![TypeDomain::Any; 1].into(),
            params: Box::new([Template::head(
                TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
                [Template::head(
                    TypeHead::Exact(Exact::Slice),
                    [Template::Param(0)],
                )],
            )]),
            ret: Template::Param(0),
            where_clauses: Box::new([]),
        }],
    );

    let u8_ty = scalar(&mut solver, Scalar::U8);
    let vec_u8 = ty(
        &mut solver,
        TypeHead::Exact(Exact::Struct(vec_name)),
        &[u8_ty],
    );
    let mut_vec = ref_of(&mut solver, Mutability::Mut, vec_u8);
    let (node_a, ret_a) = apply(&mut solver, root, first, &[(mut_vec, AdaptPolicy::CAST)]);

    let i32_ty = scalar(&mut solver, Scalar::I32);
    let buf_i32 = ty(
        &mut solver,
        TypeHead::Exact(Exact::Struct(buf_name)),
        &[i32_ty],
    );
    let r1 = ref_of(&mut solver, Mutability::Shared, buf_i32);
    let r2 = ref_of(&mut solver, Mutability::Shared, r1);
    let r3 = ref_of(&mut solver, Mutability::Shared, r2);
    let (node_b, ret_b) = apply(&mut solver, root, first, &[(r3, AdaptPolicy::ADJUST)]);

    solver.solve(&mut ctx);

    assert_eq!(
        quotient_type(&mut solver, ret_a),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );
    let (Quotient::Applied(app_a), _) = solver.quotient(node_a).unwrap() else {
        panic!("expected Applied");
    };
    assert_eq!(
        ctx.adjustment(ctx.applied(*app_a).adjustments[0]),
        &[
            Step::Coercion(Coercion::MutToShared),
            Step::Casting {
                cast: cast_as_slice,
                type_args: 1,
            },
        ]
    );

    assert_eq!(
        quotient_type(&mut solver, ret_b),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::I32)))
    );
    let (Quotient::Applied(app_b), _) = solver.quotient(node_b).unwrap() else {
        panic!("expected Applied");
    };
    assert_eq!(
        ctx.adjustment(ctx.applied(*app_b).adjustments[0]),
        &[
            Step::Deref,
            Step::Deref,
            Step::Casting {
                cast: cast_as_vec,
                type_args: 1,
            },
            Step::Casting {
                cast: cast_as_slice,
                type_args: 1,
            },
        ]
    );
}

#[test]
fn ambiguous_casting_paths_are_rejected_with_full_attempt_evidence() {
    let interner = Interner::new();
    let [a_name, b_name, c_name, d_name] =
        ["A", "B", "C", "D"].map(|n| QualifiedRef::root(interner.intern(n)));

    let mut table = CastingTable::builder();
    let leaf = |name| Template::leaf(TypeHead::Exact(Exact::Struct(name)));
    table.add(CastDecl {
        name: QualifiedRef::root(interner.intern("a_to_b")),
        type_params: 0,
        from: leaf(a_name),
        to: leaf(b_name),
    });
    table.add(CastDecl {
        name: QualifiedRef::root(interner.intern("b_to_c")),
        type_params: 0,
        from: leaf(b_name),
        to: leaf(c_name),
    });
    table.add(CastDecl {
        name: QualifiedRef::root(interner.intern("a_to_d")),
        type_params: 0,
        from: leaf(a_name),
        to: leaf(d_name),
    });
    table.add(CastDecl {
        name: QualifiedRef::root(interner.intern("d_to_c")),
        type_params: 0,
        from: leaf(d_name),
        to: leaf(c_name),
    });

    let mut ctx = Context::with_castings(table.build());
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let src = ty(&mut solver, TypeHead::Exact(Exact::Struct(a_name)), &[]);
    let dst = ty(&mut solver, TypeHead::Exact(Exact::Struct(c_name)), &[]);
    let node = adapt(&mut solver, root, src, dst, AdaptPolicy::CAST);

    solver.solve(&mut ctx);

    match quotient_error(&mut solver, &ctx, node) {
        TypeError::AdjustmentFailed { attempts, .. } => {
            assert_eq!(
                attempts.len(),
                2,
                "both ambiguous casting paths are recorded"
            );
        }
        other => panic!("expected AdjustmentFailed, got {other:?}"),
    }
}

// ============================================================================
// 4. Single-node `as _` (`Detach`): blocks reverse upper-bound propagation
// ============================================================================

#[test]
fn as_underscore_detaches_literal_so_it_falls_back_to_i32_instead_of_taking_u8_upper_bound() {
    let interner = Interner::new();
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let f = declared(
        &mut ctx,
        &mut solver,
        vec![Candidate {
            id: CandidateId(30),
            name: Some(QualifiedRef::root(interner.intern("f"))),
            type_params: vec![TypeDomain::Any; 0].into(),
            params: Box::new([Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::U8)))]),
            ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::Unit))),
            where_clauses: Box::new([]),
        }],
    );

    // Direct: `let x_direct = 0; f(x_direct);` -> `x_direct == u8`, succeeds.
    let x_direct = int_lit(&mut solver, root, 0);
    let (direct_call, _) = apply(&mut solver, root, f, &[(x_direct, AdaptPolicy::CAST)]);

    // Detached: `let x_detached = 0; f(x_detached as _);` -> `x_detached == i32`, call fails.
    let x_detached = int_lit(&mut solver, root, 0);
    let detached = detach(&mut solver, root, x_detached);
    let (detached_call, _) = apply(&mut solver, root, f, &[(detached, AdaptPolicy::CAST)]);

    solver.solve(&mut ctx);

    assert_eq!(
        quotient_type(&mut solver, x_direct),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );
    assert!(matches!(
        solver.quotient(direct_call),
        Some((Quotient::Applied(_), _))
    ));

    assert_eq!(
        quotient_type(&mut solver, x_detached),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::I32)))
    );
    assert_eq!(
        quotient_type(&mut solver, detached),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::I32)))
    );
    assert!(matches!(
        quotient_error(&mut solver, &ctx, detached_call),
        TypeError::CandidateFailed {
            reason: SelectionFailure::NoMatchingCandidate,
            ..
        }
    ));
}

#[test]
fn as_underscore_enables_casting_after_upstream_variable_settles() {
    let interner = Interner::new();
    let vec_name = QualifiedRef::root(interner.intern("Vec"));
    let mut table = CastingTable::builder();
    let cast_as_slice = table.add(CastDecl {
        name: QualifiedRef::root(interner.intern("as_slice")),
        type_params: 1,
        from: Template::head(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            [Template::head(
                TypeHead::Exact(Exact::Struct(vec_name)),
                [Template::Param(0)],
            )],
        ),
        to: Template::head(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            [Template::head(
                TypeHead::Exact(Exact::Slice),
                [Template::Param(0)],
            )],
        ),
    });

    let mut ctx = Context::with_castings(table.build());
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let h = declared(
        &mut ctx,
        &mut solver,
        vec![Candidate {
            id: CandidateId(70),
            name: Some(QualifiedRef::root(interner.intern("h"))),
            type_params: vec![TypeDomain::Any; 0].into(),
            params: Box::new([Template::head(
                TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
                [Template::head(
                    TypeHead::Exact(Exact::Struct(vec_name)),
                    [Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::U8)))],
                )],
            )]),
            ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::Unit))),
            where_clauses: Box::new([]),
        }],
    );
    let g = declared(
        &mut ctx,
        &mut solver,
        vec![Candidate {
            id: CandidateId(71),
            name: Some(QualifiedRef::root(interner.intern("g"))),
            type_params: vec![TypeDomain::Any; 0].into(),
            params: Box::new([Template::head(
                TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
                [Template::head(
                    TypeHead::Exact(Exact::Slice),
                    [Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::U8)))],
                )],
            )]),
            ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::Unit))),
            where_clauses: Box::new([]),
        }],
    );

    let a = hole(&mut solver, root);
    let ref_a1 = ref_of(&mut solver, Mutability::Shared, a);
    let ref_a2 = ref_of(&mut solver, Mutability::Shared, a);
    let (_h_call, _) = apply(&mut solver, root, h, &[(ref_a1, AdaptPolicy::EXACT)]);
    let detached_ref_a = detach(&mut solver, root, ref_a2);
    let (g_call, _) = apply(&mut solver, root, g, &[(detached_ref_a, AdaptPolicy::CAST)]);

    solver.solve(&mut ctx);

    assert_eq!(
        quotient_type(&mut solver, a),
        Some(TypeHead::Exact(Exact::Struct(vec_name)))
    );
    let (Quotient::Applied(g_id), _) = solver.quotient(g_call).unwrap() else {
        panic!(
            "expected Applied on g(&a as _), got {:?}",
            solver.quotient(g_call)
        );
    };
    assert_eq!(
        ctx.adjustment(ctx.applied(*g_id).adjustments[0]),
        &[Step::Casting {
            cast: cast_as_slice,
            type_args: 1,
        }]
    );
}

// ============================================================================
// 5. Overload selection (grade priority + numeric default tie-breaking)
// ============================================================================

#[test]
fn overload_selection_prefers_higher_grade_and_breaks_literal_ties_with_i32() {
    let interner = Interner::new();
    let vec_name = QualifiedRef::root(interner.intern("Vec"));

    let mut table = CastingTable::builder();
    table.add(CastDecl {
        name: QualifiedRef::root(interner.intern("as_slice")),
        type_params: 1,
        from: Template::head(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            [Template::head(
                TypeHead::Exact(Exact::Struct(vec_name)),
                [Template::Param(0)],
            )],
        ),
        to: Template::head(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            [Template::head(
                TypeHead::Exact(Exact::Slice),
                [Template::Param(0)],
            )],
        ),
    });

    let mut ctx = Context::with_castings(table.build());
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let inspect = declared(
        &mut ctx,
        &mut solver,
        vec![
            Candidate {
                id: CandidateId(40),
                name: Some(QualifiedRef::root(interner.intern("inspect_slice"))),
                type_params: vec![TypeDomain::Any; 1].into(),
                params: Box::new([Template::head(
                    TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
                    [Template::head(
                        TypeHead::Exact(Exact::Slice),
                        [Template::Param(0)],
                    )],
                )]),
                ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::Unit))),
                where_clauses: Box::new([]),
            },
            Candidate {
                id: CandidateId(41),
                name: Some(QualifiedRef::root(interner.intern("inspect_vec"))),
                type_params: vec![TypeDomain::Any; 1].into(),
                params: Box::new([Template::head(
                    TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
                    [Template::head(
                        TypeHead::Exact(Exact::Struct(vec_name)),
                        [Template::Param(0)],
                    )],
                )]),
                ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::Unit))),
                where_clauses: Box::new([]),
            },
        ],
    );

    let u8_ty = scalar(&mut solver, Scalar::U8);
    let vec_u8 = ty(
        &mut solver,
        TypeHead::Exact(Exact::Struct(vec_name)),
        &[u8_ty],
    );
    let ref_vec = ref_of(&mut solver, Mutability::Shared, vec_u8);
    let (inspect_call, _) = apply(&mut solver, root, inspect, &[(ref_vec, AdaptPolicy::CAST)]);

    let add = declared(
        &mut ctx,
        &mut solver,
        vec![
            Candidate {
                id: CandidateId(50),
                name: Some(QualifiedRef::root(interner.intern("add_u8"))),
                type_params: vec![TypeDomain::Any; 0].into(),
                params: Box::new([
                    Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::U8))),
                    Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::U8))),
                ]),
                ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::U8))),
                where_clauses: Box::new([]),
            },
            Candidate {
                id: CandidateId(51),
                name: Some(QualifiedRef::root(interner.intern("add_i32"))),
                type_params: vec![TypeDomain::Any; 0].into(),
                params: Box::new([
                    Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::I32))),
                    Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::I32))),
                ]),
                ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::I32))),
                where_clauses: Box::new([]),
            },
        ],
    );

    let lit1 = int_lit(&mut solver, root, 1);
    let lit2 = int_lit(&mut solver, root, 2);
    let (add_lits_call, add_lits_ret) = apply(
        &mut solver,
        root,
        add,
        &[(lit1, AdaptPolicy::CAST), (lit2, AdaptPolicy::CAST)],
    );

    let lit3 = int_lit(&mut solver, root, 1);
    let two_u8 = scalar(&mut solver, Scalar::U8);
    let (add_u8_call, add_u8_ret) = apply(
        &mut solver,
        root,
        add,
        &[(lit3, AdaptPolicy::CAST), (two_u8, AdaptPolicy::CAST)],
    );

    solver.solve(&mut ctx);

    let (Quotient::Applied(insp_id), _) = solver.quotient(inspect_call).unwrap() else {
        panic!("expected Applied");
    };
    assert_eq!(ctx.applied(*insp_id).candidate, CandidateId(41));

    let (Quotient::Applied(lits_id), _) = solver.quotient(add_lits_call).unwrap() else {
        panic!("expected Applied");
    };
    assert_eq!(ctx.applied(*lits_id).candidate, CandidateId(51));
    assert_eq!(
        quotient_type(&mut solver, add_lits_ret),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::I32)))
    );

    let (Quotient::Applied(u8_id), _) = solver.quotient(add_u8_call).unwrap() else {
        panic!("expected Applied");
    };
    assert_eq!(ctx.applied(*u8_id).candidate, CandidateId(50));
    assert_eq!(
        quotient_type(&mut solver, lit3),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );
    assert_eq!(
        quotient_type(&mut solver, add_u8_ret),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );
}

// ============================================================================
// 6. Lambda `|x, y| x + y` lifts `where add(x, y)` via `Read::waiting`
// ============================================================================

#[test]
fn lambda_generalizes_body_constraints_into_where_clauses_with_causal_error_chain() {
    let interner = Interner::new();
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let plus = declared(
        &mut ctx,
        &mut solver,
        vec![
            Candidate {
                id: CandidateId(60),
                name: Some(QualifiedRef::root(interner.intern("add_u8"))),
                type_params: vec![TypeDomain::Any; 0].into(),
                params: Box::new([
                    Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::U8))),
                    Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::U8))),
                ]),
                ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::U8))),
                where_clauses: Box::new([]),
            },
            Candidate {
                id: CandidateId(61),
                name: Some(QualifiedRef::root(interner.intern("add_i32"))),
                type_params: vec![TypeDomain::Any; 0].into(),
                params: Box::new([
                    Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::I32))),
                    Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::I32))),
                ]),
                ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::I32))),
                where_clauses: Box::new([]),
            },
        ],
    );

    let body = child_scope(&mut ctx, 1, root);
    let x = param(&mut solver, body);
    let y = param(&mut solver, body);
    let (first, z) = apply(
        &mut solver,
        body,
        plus,
        &[(x, AdaptPolicy::CAST), (y, AdaptPolicy::CAST)],
    );
    let (second, out) = apply(
        &mut solver,
        body,
        plus,
        &[(z, AdaptPolicy::CAST), (y, AdaptPolicy::CAST)],
    );
    let lambda = ty(&mut solver, TypeHead::Exact(Exact::Fn(2)), &[x, y, out]);
    solver.instance(lambda, Instance::lambda(body));
    solver.flow(plus, lambda);
    // What the body calls is below the lambda: its signature takes what
    // those hold open.
    solver.flow(first, lambda);
    solver.flow(second, lambda);

    let [a1, a2] = [
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::U8),
    ];
    let (use_u8, ret_u8) = apply(
        &mut solver,
        root,
        lambda,
        &[(a1, AdaptPolicy::CAST), (a2, AdaptPolicy::CAST)],
    );

    let [b1, b2] = [
        scalar(&mut solver, Scalar::I32),
        scalar(&mut solver, Scalar::I32),
    ];
    let (use_i32, ret_i32) = apply(
        &mut solver,
        root,
        lambda,
        &[(b1, AdaptPolicy::CAST), (b2, AdaptPolicy::CAST)],
    );

    let [s1, s2] = [
        scalar(&mut solver, Scalar::Str),
        scalar(&mut solver, Scalar::Str),
    ];
    let (use_str, ret_str) = apply(
        &mut solver,
        root,
        lambda,
        &[(s1, AdaptPolicy::CAST), (s2, AdaptPolicy::CAST)],
    );

    solver.solve(&mut ctx);

    assert!(matches!(
        solver.quotient(use_u8),
        Some((Quotient::Applied(_), _))
    ));
    assert_eq!(
        quotient_type(&mut solver, ret_u8),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );

    assert!(matches!(
        solver.quotient(use_i32),
        Some((Quotient::Applied(_), _))
    ));
    assert_eq!(
        quotient_type(&mut solver, ret_i32),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::I32)))
    );

    assert!(solver.quotient(x).is_none());
    assert!(solver.quotient(y).is_none());

    match quotient_error(&mut solver, &ctx, use_str) {
        TypeError::WhereUnsatisfied {
            instantiated_args,
            cause,
            ..
        } => {
            assert_eq!(instantiated_args.len(), 2);
            match &ctx.error(*cause).kind {
                TypeError::CandidateFailed {
                    reason, candidates, ..
                } => {
                    assert_eq!(*reason, SelectionFailure::NoMatchingCandidate);
                    assert_eq!(candidates.len(), 2);
                }
                other => panic!("expected inner CandidateFailed, got {other:?}"),
            }
        }
        other => panic!("expected WhereUnsatisfied, got {other:?}"),
    }
    assert!(solver.quotient(ret_str).unwrap().0.as_error().is_some());
}

#[test]
fn lambda_with_captured_variable_shares_capture_across_uses() {
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let last_inner = hole(&mut solver, root);
    let last = ty(&mut solver, TypeHead::Exact(Exact::Option), &[last_inner]);
    let body = child_scope(&mut ctx, 1, root);
    let x = param(&mut solver, body);
    let some_x = ty(&mut solver, TypeHead::Exact(Exact::Option), &[x]);
    let write = adapt(&mut solver, body, some_x, last, AdaptPolicy::COERCE);
    let unit = scalar(&mut solver, Scalar::Unit);
    let rem = ty(&mut solver, TypeHead::Exact(Exact::Fn(1)), &[x, unit]);
    // What the body writes is below the lambda: its signature takes what
    // that holds open.
    solver.instance(rem, Instance::lambda(body));
    solver.flow(write, rem);

    let one_u8 = scalar(&mut solver, Scalar::U8);
    let (use1, _) = apply(&mut solver, root, rem, &[(one_u8, AdaptPolicy::CAST)]);
    solver.solve(&mut ctx);

    assert!(matches!(
        solver.quotient(use1),
        Some((Quotient::Applied(_), _))
    ));
    assert_eq!(
        quotient_type(&mut solver, last_inner),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );

    let a_str = scalar(&mut solver, Scalar::Str);
    let (use2, _) = apply(&mut solver, root, rem, &[(a_str, AdaptPolicy::CAST)]);
    solver.solve(&mut ctx);

    // `x` is one class with what `last` holds: the body puts it there as it
    // is, whatever it comes to. So the lambda takes a `u8`, and the use with
    // a `str` matches no candidate.
    assert!(matches!(
        quotient_error(&mut solver, &ctx, use2),
        TypeError::CandidateFailed {
            reason: SelectionFailure::NoMatchingCandidate,
            ..
        }
    ));
    assert_eq!(
        quotient_type(&mut solver, last_inner),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );
}

// ============================================================================
// 7. `?` Error wrapping (`AdaptPolicy::ERROR_WRAP`), coercions, and scale test
// ============================================================================

#[test]
fn error_wrapping_maps_nominal_types_into_error_variants_and_anonymous_types_into_error() {
    let interner = Interner::new();
    let io_err = QualifiedRef::root(interner.intern("IoErr"));
    let parse_err = QualifiedRef::root(interner.intern("ParseErr"));
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    // Each `?` wraps into a class of its own, and those flow into the one
    // place of the error: it is their join.
    let dst_named = hole(&mut solver, root);
    solver.instance(dst_named, Instance::place());
    let [wrapped_io, wrapped_parse] = [(); 2].map(|()| hole(&mut solver, root));
    solver.flow(wrapped_io, dst_named);
    solver.flow(wrapped_parse, dst_named);
    let e_io = ty(&mut solver, TypeHead::Exact(Exact::Struct(io_err)), &[]);
    let e_parse = ty(
        &mut solver,
        TypeHead::Indexed(Indexed::Enum(parse_err, ctx.name_set([]))),
        &[],
    );
    let wrap_io = adapt(&mut solver, root, e_io, wrapped_io, AdaptPolicy::ERROR_WRAP);
    let wrap_parse = adapt(
        &mut solver,
        root,
        e_parse,
        wrapped_parse,
        AdaptPolicy::ERROR_WRAP,
    );

    let dst_anon = hole(&mut solver, root);
    let e_i32 = scalar(&mut solver, Scalar::I32);
    let wrap_anon = adapt(&mut solver, root, e_i32, dst_anon, AdaptPolicy::ERROR_WRAP);

    let e_never = ty(&mut solver, TypeHead::Bottom, &[]);
    let wrap_never = adapt(
        &mut solver,
        root,
        e_never,
        dst_named,
        AdaptPolicy::ERROR_WRAP,
    );

    let e_unknown = hole(&mut solver, root);
    let dst_unknown = hole(&mut solver, root);
    let wrap_unknown = adapt(
        &mut solver,
        root,
        e_unknown,
        dst_unknown,
        AdaptPolicy::ERROR_WRAP,
    );

    solver.solve(&mut ctx);

    let expected_set = ctx.name_set([io_err.name, parse_err.name]);
    assert_eq!(
        quotient_type(&mut solver, dst_named),
        Some(TypeHead::Indexed(Indexed::ErrorVariants(expected_set)))
    );
    assert_eq!(
        quotient_steps(&mut solver, &ctx, wrap_io),
        &[Step::WrapErrorVariant(io_err.name)]
    );
    assert_eq!(
        quotient_steps(&mut solver, &ctx, wrap_parse),
        &[Step::WrapErrorVariant(parse_err.name)]
    );

    assert_eq!(
        quotient_type(&mut solver, dst_anon),
        Some(TypeHead::Exact(Exact::Error))
    );
    let anon_inner = quotient_part(&mut solver, dst_anon, 0);
    assert_eq!(solver.find(anon_inner), solver.find(e_i32));
    assert_eq!(
        quotient_steps(&mut solver, &ctx, wrap_anon),
        &[Step::WrapAnonymousError]
    );

    assert_eq!(
        quotient_steps(&mut solver, &ctx, wrap_never),
        &[Step::Coercion(Coercion::Never)]
    );

    match quotient_error(&mut solver, &ctx, wrap_unknown) {
        TypeError::AdjustmentFailed { attempts, .. } => {
            assert!(matches!(
                attempts[0].outcome,
                acvus_typeck::type_model::AttemptOutcome::Rejected(MismatchReason::UndecidedSource)
            ));
        }
        other => panic!("expected AdjustmentFailed(UndecidedSource), got {other:?}"),
    }
}

#[test]
fn array_reference_coerces_to_slice_reference_and_propagates_element_type() {
    let interner = Interner::new();
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let fill = declared(
        &mut ctx,
        &mut solver,
        vec![Candidate {
            id: CandidateId(80),
            name: Some(QualifiedRef::root(interner.intern("fill"))),
            type_params: vec![TypeDomain::Any; 0].into(),
            params: Box::new([Template::head(
                TypeHead::Indexed(Indexed::Ref(Mutability::Mut)),
                [Template::head(
                    TypeHead::Exact(Exact::Slice),
                    [Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::U8)))],
                )],
            )]),
            ret: Template::leaf(TypeHead::Exact(Exact::Scalar(Scalar::Unit))),
            where_clauses: Box::new([]),
        }],
    );

    let elem = int_lit(&mut solver, root, 0);
    let arr = ty(&mut solver, TypeHead::Exact(Exact::Array(4)), &[elem]);
    let mut_arr = ref_of(&mut solver, Mutability::Mut, arr);
    let (call_node, _) = apply(&mut solver, root, fill, &[(mut_arr, AdaptPolicy::COERCE)]);

    solver.solve(&mut ctx);

    assert_eq!(
        quotient_type(&mut solver, elem),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );
    let (Quotient::Applied(app_id), _) = solver.quotient(call_node).unwrap() else {
        panic!("expected Applied");
    };
    assert_eq!(
        ctx.adjustment(ctx.applied(*app_id).adjustments[0]),
        &[Step::Coercion(Coercion::ArrayToSlice(Mutability::Mut))]
    );
}

#[test]
fn object_narrowing_enum_widening_and_literal_domain_errors_are_recorded_precisely() {
    let interner = Interner::new();
    let [a, b, x, y] = ["a", "b", "X", "Y"].map(|n| interner.intern(n));
    let color = QualifiedRef::root(interner.intern("Color"));
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    let ab = ctx.name_set([a, b]);
    let only_a = ctx.name_set([a]);
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let str_ty = scalar(&mut solver, Scalar::Str);
    let a_dst_field = hole(&mut solver, root);
    let src_obj = ty(
        &mut solver,
        TypeHead::Indexed(Indexed::Object(ab)),
        &[u8_ty, str_ty],
    );
    let dst_obj = ty(
        &mut solver,
        TypeHead::Indexed(Indexed::Object(only_a)),
        &[a_dst_field],
    );
    let narrow_node = adapt(&mut solver, root, src_obj, dst_obj, AdaptPolicy::COERCE);

    let only_x = ctx.name_set([x]);
    let xy = ctx.name_set([x, y]);
    let x_dst_payload = hole(&mut solver, root);
    let bool_ty = scalar(&mut solver, Scalar::Bool);
    let src_enum = ty(
        &mut solver,
        TypeHead::Indexed(Indexed::Enum(color, only_x)),
        &[u8_ty],
    );
    let dst_enum = ty(
        &mut solver,
        TypeHead::Indexed(Indexed::Enum(color, xy)),
        &[x_dst_payload, bool_ty],
    );
    let widen_node = adapt(&mut solver, root, src_enum, dst_enum, AdaptPolicy::COERCE);

    let huge_lit = solver.domain(Domain::integer(
        IntRange::for_unsigned(u64::MAX as u128),
        root,
    ));
    let bad_lit = int_lit(&mut solver, root, 42);
    solver.same(bad_lit, str_ty);

    solver.solve(&mut ctx);

    assert_eq!(
        quotient_steps(&mut solver, &ctx, narrow_node),
        &[Step::Coercion(Coercion::ObjectNarrow)]
    );
    assert_eq!(
        quotient_type(&mut solver, a_dst_field),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );

    assert_eq!(
        quotient_steps(&mut solver, &ctx, widen_node),
        &[Step::Coercion(Coercion::EnumWiden)]
    );
    assert_eq!(
        quotient_type(&mut solver, x_dst_payload),
        Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
    );

    assert!(matches!(
        quotient_error(&mut solver, &ctx, huge_lit),
        TypeError::Undecided { .. }
    ));
    assert!(matches!(
        quotient_error(&mut solver, &ctx, bad_lit),
        TypeError::DomainViolation { .. }
    ));
}

#[test]
fn thousand_overloaded_casted_applications_solve_linearly() {
    let interner = Interner::new();
    let vec_name = QualifiedRef::root(interner.intern("Vec"));
    let mut table = CastingTable::builder();
    table.add(CastDecl {
        name: QualifiedRef::root(interner.intern("as_slice")),
        type_params: 1,
        from: Template::head(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            [Template::head(
                TypeHead::Exact(Exact::Struct(vec_name)),
                [Template::Param(0)],
            )],
        ),
        to: Template::head(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            [Template::head(
                TypeHead::Exact(Exact::Slice),
                [Template::Param(0)],
            )],
        ),
    });

    let mut ctx = Context::with_castings(table.build());
    let root = root_scope(&mut ctx);
    let mut solver = Solver::<Acvus>::default();

    // 10 overloads (9 scalars + generic `&[T] -> T`).
    let mut candidates = Vec::new();
    let scalars = [
        Scalar::I8,
        Scalar::I16,
        Scalar::I32,
        Scalar::I64,
        Scalar::U8,
        Scalar::U16,
        Scalar::U32,
        Scalar::U64,
        Scalar::Bool,
    ];
    for (idx, s) in scalars.into_iter().enumerate() {
        candidates.push(Candidate {
            id: CandidateId(100 + idx as u32),
            name: None,
            type_params: vec![TypeDomain::Any; 0].into(),
            params: Box::new([Template::leaf(TypeHead::Exact(Exact::Scalar(s)))]),
            ret: Template::leaf(TypeHead::Exact(Exact::Scalar(s))),
            where_clauses: Box::new([]),
        });
    }
    candidates.push(Candidate {
        id: CandidateId(200),
        name: None,
        type_params: vec![TypeDomain::Any; 1].into(),
        params: Box::new([Template::head(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            [Template::head(
                TypeHead::Exact(Exact::Slice),
                [Template::Param(0)],
            )],
        )]),
        ret: Template::Param(0),
        where_clauses: Box::new([]),
    });

    let overloaded = declared(&mut ctx, &mut solver, candidates);
    let mut rets = Vec::with_capacity(1000);
    for _ in 0..1000 {
        let u8_ty = scalar(&mut solver, Scalar::U8);
        let vec_u8 = ty(
            &mut solver,
            TypeHead::Exact(Exact::Struct(vec_name)),
            &[u8_ty],
        );
        let r1 = ref_of(&mut solver, Mutability::Shared, vec_u8);
        let r2 = ref_of(&mut solver, Mutability::Shared, r1);
        let (_, ret) = apply(&mut solver, root, overloaded, &[(r2, AdaptPolicy::ADJUST)]);
        rets.push(ret);
    }

    solver.solve(&mut ctx);

    for ret in rets {
        assert_eq!(
            quotient_type(&mut solver, ret),
            Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
        );
    }
}

// ============================================================================
// 8. Ergonomic `TypeGraph` AST-to-graph & lowerer `Resolved` scenarios
// ============================================================================

#[test]
fn type_graph_solves_captured_literal_lambda_and_option_write_lambda() {
    let interner = Interner::new();
    let mut g = TypeGraph::default();
    let root = graph_scope(&mut g, 0, None);

    // Scenario 1:
    //   let x = 0;
    //   let f = |y| x + y;
    //   f(0u8);
    let plus = g.declared([
        Candidate::new(
            CandidateId(300),
            0,
            [Template::scalar(Scalar::U8), Template::scalar(Scalar::U8)],
            Template::scalar(Scalar::U8),
        )
        .with_name(QualifiedRef::root(interner.intern("add_u8"))),
        Candidate::new(
            CandidateId(301),
            0,
            [Template::scalar(Scalar::I32), Template::scalar(Scalar::I32)],
            Template::scalar(Scalar::I32),
        )
        .with_name(QualifiedRef::root(interner.intern("add_i32"))),
    ]);

    let x1 = g.integer_literal(root, 0);
    let body1 = graph_scope(&mut g, 1, Some(root));
    let y1 = g.parameter(body1);
    let (_, sum1) = g.apply(
        body1,
        plus,
        [(x1, AdaptPolicy::CAST), (y1, AdaptPolicy::CAST)],
    );
    let f1 = g.lambda(body1, [y1], sum1);
    g.flow(plus, f1);

    let arg_u8 = g.scalar(Scalar::U8);
    let (call1, ret1) = g.apply(root, f1, [(arg_u8, AdaptPolicy::CAST)]);

    // Scenario 2:
    //   let x = None;
    //   let f = |y| x = Some(y);
    //   f(0);
    let x2_inner = g.hole(root);
    let x2 = g.option(x2_inner);
    let body2 = graph_scope(&mut g, 2, Some(root));
    let y2 = g.parameter(body2);
    let some_y2 = g.option(y2);
    let _write2 = g.adapt(body2, some_y2, x2, AdaptPolicy::COERCE);
    let unit2 = g.scalar(Scalar::Unit);
    let f2 = g.lambda(body2, [y2], unit2);

    let lit0 = g.integer_literal(root, 0);
    let (call2, ret2) = g.apply(root, f2, [(lit0, AdaptPolicy::CAST)]);

    g.solve();

    // Verify Scenario 1 via lowerer `resolve`:
    assert!(matches!(
        g.resolve(x1),
        Resolved::Type {
            head: TypeHead::Exact(Exact::Scalar(Scalar::U8)),
            ..
        }
    ));
    assert!(matches!(
        g.resolve(ret1),
        Resolved::Type {
            head: TypeHead::Exact(Exact::Scalar(Scalar::U8)),
            ..
        }
    ));
    assert!(matches!(g.resolve(call1), Resolved::Applied { .. }));
    assert!(matches!(g.resolve(y1), Resolved::Undecided));

    // Verify Scenario 2 via lowerer `resolve`:
    assert!(matches!(
        g.resolve(x2_inner),
        Resolved::Type {
            head: TypeHead::Exact(Exact::Scalar(Scalar::I32)),
            ..
        }
    ));
    assert!(matches!(
        g.resolve(lit0),
        Resolved::Type {
            head: TypeHead::Exact(Exact::Scalar(Scalar::I32)),
            ..
        }
    ));
    assert!(matches!(
        g.resolve(ret2),
        Resolved::Type {
            head: TypeHead::Exact(Exact::Scalar(Scalar::Unit)),
            ..
        }
    ));
    assert!(matches!(g.resolve(call2), Resolved::Applied { .. }));
    // `y` is put into `x` as it is: the two are one class.
    assert_eq!(g.find(y2), g.find(x2_inner));
}

#[test]
fn type_graph_handles_target_driven_adapt_unsorted_objects_and_applied_type_arg_split() {
    let interner = Interner::new();
    let vec_name = QualifiedRef::root(interner.intern("Vec"));
    let [a, b, c] = ["a", "b", "c"].map(|n| interner.intern(n));

    let mut table = CastingTable::builder();
    let cast_as_slice = table.add(CastDecl {
        name: QualifiedRef::root(interner.intern("as_slice")),
        type_params: 1,
        from: Template::reference(
            Mutability::Shared,
            Template::struct_ty(vec_name, [Template::param(0)]),
        ),
        to: Template::reference(Mutability::Shared, Template::slice(Template::param(0))),
    });

    let mut g = TypeGraph::with_castings(table.build());
    let root = graph_scope(&mut g, 0, None);

    // 1. `let x = 0; let y: u8 = x;` -> `x == u8`.
    let lit = g.integer_literal(root, 0);
    let target_u8 = g.scalar(Scalar::U8);
    let adapt_node = g.adapt(root, lit, target_u8, AdaptPolicy::CAST);

    // 2. Unsorted object fields: `{ b: u16, a: u8 }` joined with `{ c: str, a: hole }`.
    let u8_ty = g.scalar(Scalar::U8);
    let u16_ty = g.scalar(Scalar::U16);
    let str_ty = g.scalar(Scalar::Str);
    let a_hole = g.hole(root);
    let obj1 = g.object([(b, u16_ty), (a, u8_ty)]);
    let obj2 = g.object([(c, str_ty), (a, a_hole)]);
    let joined = g.hole(root);
    g.flow(obj1, joined);
    g.flow(obj2, joined);

    // 3. Lowerer `Resolved::Applied` splits candidate `type_args` from `cast_type_args`.
    let first = g.declared([Candidate::new(
        CandidateId(400),
        1,
        [Template::reference(
            Mutability::Shared,
            Template::slice(Template::param(0)),
        )],
        Template::param(0),
    )]);
    let vec_u16 = g.struct_ty(vec_name, [u16_ty]);
    let ref_vec = g.reference(Mutability::Shared, vec_u16);
    let (first_call, first_ret) = g.apply(root, first, [(ref_vec, AdaptPolicy::CAST)]);

    g.solve();

    assert!(matches!(
        g.resolve(lit),
        Resolved::Type {
            head: TypeHead::Exact(Exact::Scalar(Scalar::U8)),
            ..
        }
    ));
    assert!(matches!(
        g.resolve(adapt_node),
        Resolved::Adjustment { steps: &[], .. }
    ));

    let a_part = g.named_part(joined, a).expect("field `a` exists");
    assert_eq!(g.find(a_part), g.find(u8_ty));
    assert_eq!(g.find(a_hole), g.find(u8_ty));

    let (cand_arg, cast_arg) = match g.resolve(first_call) {
        Resolved::Applied {
            candidate,
            type_args,
            adjustments,
            cast_type_args,
        } => {
            assert_eq!(candidate, CandidateId(400));
            assert_eq!(
                adjustments,
                vec![
                    &[Step::Casting {
                        cast: cast_as_slice,
                        type_args: 1,
                    }][..]
                ]
            );
            assert_eq!(type_args.len(), 1);
            assert_eq!(cast_type_args.len(), 1);
            (type_args[0], cast_type_args[0])
        }
        other => panic!("expected Resolved::Applied, got {other:?}"),
    };
    assert_eq!(g.find(cand_arg), g.find(u16_ty));
    assert_eq!(g.find(cast_arg), g.find(u16_ty));
    assert_eq!(g.find(first_ret), g.find(u16_ty));
}

// ============================================================================
// 9. What a lambda leaves open is required of each use of it
// ============================================================================

/// `add(u8, u8) -> u8` and `add(i32, i32) -> i32`, registered without a
/// vertex: what a `where` clause names.
fn add_of_u8_and_i32(g: &mut TypeGraph, first_id: u32) -> acvus_typeck::type_model::SigId {
    let of = |id: u32, scalar: Scalar| {
        Candidate::new(
            CandidateId(id),
            0,
            [Template::scalar(scalar), Template::scalar(scalar)],
            Template::scalar(scalar),
        )
    };
    g.register_candidates([of(first_id, Scalar::U8), of(first_id + 1, Scalar::I32)])
}

/// `fn double<T>(t: T) -> T where add(T, T) -> T`, `let f = |x| double(x);`,
/// `f(1u8); f("a");`.
///
/// `double` is taken at once, whatever `x` is. What it requires is required
/// of `x`, a parameter of `f`: so it is left open in the body, is a
/// requirement of `f`, and each use of `f` is held to it.
#[test]
fn what_a_lambda_calls_requires_of_its_parameter_is_required_of_each_use_of_the_lambda() {
    let mut g = TypeGraph::default();
    let root = graph_scope(&mut g, 0, None);
    let add = add_of_u8_and_i32(&mut g, 500);
    let requires_add = WhereRequirement::Apply {
        label: None,
        candidates: Box::new([add]),
        args: Box::new([
            (Template::param(0), AdaptPolicy::CAST),
            (Template::param(0), AdaptPolicy::CAST),
        ]),
        ret: Template::param(0),
    };
    let double = g.declared([Candidate::new(
        CandidateId(510),
        1,
        [Template::param(0)],
        Template::param(0),
    )
    .with_where([requires_add])]);

    let body = graph_scope(&mut g, 1, Some(root));
    let x = g.parameter(body);
    let (_, doubled) = g.apply(body, double, [(x, AdaptPolicy::CAST)]);
    let f = g.lambda(body, [x], doubled);
    g.flow(double, f);

    let one = g.scalar(Scalar::U8);
    let a = g.scalar(Scalar::Str);
    let (of_u8, ret_u8) = g.apply(root, f, [(one, AdaptPolicy::CAST)]);
    let (of_str, ret_str) = g.apply(root, f, [(a, AdaptPolicy::CAST)]);

    g.solve();

    assert!(matches!(g.resolve(of_u8), Resolved::Applied { .. }));
    assert!(matches!(
        g.resolve(ret_u8),
        Resolved::Type {
            head: TypeHead::Exact(Exact::Scalar(Scalar::U8)),
            ..
        }
    ));

    let cause = match g.resolve(of_str) {
        Resolved::Error(record) => match &record.kind {
            TypeError::WhereUnsatisfied { cause, .. } => *cause,
            other => panic!("expected WhereUnsatisfied, got {other:?}"),
        },
        other => panic!("`f(\"a\")` is refused, got {other:?}"),
    };
    assert!(matches!(
        &g.context().error(cause).kind,
        TypeError::CandidateFailed {
            reason: SelectionFailure::NoMatchingCandidate,
            ..
        }
    ));
    assert!(matches!(g.resolve(ret_str), Resolved::Error(_)));
    assert!(matches!(g.resolve(x), Resolved::Undecided));
}

// ============================================================================
// 10. Every class is of the scope it is written in
// ============================================================================

/// `let last; let f = |x| ...; f(1u8); f("a");`, where `x` and `last` are
/// one class.
///
/// A class is of the innermost scope all of its vertices are written in. So
/// `x` is of the scope `last` is written in, and is a parameter of `f` no
/// more: `f` takes one type, and the two uses meet in `last`.
#[test]
fn a_parameter_that_is_one_with_a_class_written_outside_its_lambda_is_not_generalized() {
    let mut g = TypeGraph::default();
    let root = graph_scope(&mut g, 0, None);
    let last = g.hole(root);
    let body = graph_scope(&mut g, 1, Some(root));
    let x = g.parameter(body);
    g.same(x, last);
    let unit = g.scalar(Scalar::Unit);
    let f = g.lambda(body, [x], unit);

    let one = g.scalar(Scalar::U8);
    let a = g.scalar(Scalar::Str);
    g.apply(root, f, [(one, AdaptPolicy::EXACT)]);
    g.apply(root, f, [(a, AdaptPolicy::EXACT)]);

    g.solve();

    assert!(matches!(
        g.resolve(last),
        Resolved::Error(record) if matches!(record.kind, TypeError::ConstructorConflict { .. })
    ));
}

/// A place written in the outer scope is one class with a brand place of an
/// inner scope. The class is of the outer scope, where a brand made in the
/// inner scope is not visible.
#[test]
fn a_brand_place_that_is_one_with_a_class_written_further_out_takes_the_brands_visible_there() {
    let mut ctx = Context::default();
    let root = root_scope(&mut ctx);
    let inner = child_scope(&mut ctx, 1, root);
    let inner_brand = ctx.fresh_brand(inner);
    let mut solver = Solver::<Acvus>::default();

    let outer_place = hole(&mut solver, root);
    let inner_place = solver.domain(Domain::brand(inner));
    let brand = ty(&mut solver, TypeHead::Exact(Exact::Brand(inner_brand)), &[]);
    solver.same(outer_place, inner_place);
    solver.same(inner_place, brand);

    solver.solve(&mut ctx);

    assert!(matches!(
        quotient_error(&mut solver, &ctx, outer_place),
        TypeError::DomainViolation { .. }
    ));
}

/// A vertex is written in a scope that was declared.
#[test]
#[should_panic(expected = "which was not declared")]
fn a_vertex_is_not_written_in_a_scope_that_was_not_declared() {
    let mut g = TypeGraph::default();
    graph_scope(&mut g, 0, None);

    g.hole(ScopeId(9));
}

// ============================================================================
// 11. A lambda generalizes what is of its body, and nothing else
// ============================================================================

/// `add(u8, u8) -> u8` and `add(i32, i32) -> i32`, as a vertex.
fn add_node(ctx: &mut Context, solver: &mut Solver<Acvus>, first_id: u32) -> ClassId {
    let of = |id: u32, scalar: Scalar| {
        Candidate::new(
            CandidateId(id),
            0,
            [Template::scalar(scalar), Template::scalar(scalar)],
            Template::scalar(scalar),
        )
    };
    declared(
        ctx,
        solver,
        vec![of(first_id, Scalar::U8), of(first_id + 1, Scalar::I32)],
    )
}

/// `let inc = |x| x + 1; inc(1u8); inc(1i32);`.
///
/// The literal is written in the body, so it is the lambda's own: each use
/// has one of its own, as it has an `x` of its own.
#[test]
fn a_literal_in_the_body_of_a_lambda_is_each_use_s_own() {
    for u8_first in [true, false] {
        let mut ctx = Context::default();
        let root = root_scope(&mut ctx);
        let mut solver = Solver::<Acvus>::default();
        let add = add_node(&mut ctx, &mut solver, 600);

        let body = child_scope(&mut ctx, 1, root);
        let x = param(&mut solver, body);
        let one = int_lit(&mut solver, body, 1);
        let (in_body, sum) = apply(
            &mut solver,
            body,
            add,
            &[(x, AdaptPolicy::CAST), (one, AdaptPolicy::CAST)],
        );
        let inc = ty(&mut solver, TypeHead::Exact(Exact::Fn(1)), &[x, sum]);
        solver.instance(inc, Instance::lambda(body));
        solver.flow(in_body, inc);

        let of_u8 = scalar(&mut solver, Scalar::U8);
        let of_i32 = scalar(&mut solver, Scalar::I32);
        let (first, second) = if u8_first {
            (of_u8, of_i32)
        } else {
            (of_i32, of_u8)
        };
        let (use_first, ret_first) = apply(&mut solver, root, inc, &[(first, AdaptPolicy::CAST)]);
        let (use_second, ret_second) =
            apply(&mut solver, root, inc, &[(second, AdaptPolicy::CAST)]);

        solver.solve(&mut ctx);

        for (used, ret, given) in [
            (use_first, ret_first, first),
            (use_second, ret_second, second),
        ] {
            assert!(matches!(
                solver.quotient(used),
                Some((Quotient::Applied(_), _))
            ));
            assert_eq!(
                quotient_type(&mut solver, ret),
                quotient_type(&mut solver, given)
            );
        }
        assert_eq!(
            quotient_type(&mut solver, of_u8),
            Some(TypeHead::Exact(Exact::Scalar(Scalar::U8)))
        );
        assert_eq!(
            quotient_type(&mut solver, of_i32),
            Some(TypeHead::Exact(Exact::Scalar(Scalar::I32)))
        );
    }
}

/// `let mut last; let rem = |x| last = x; rem(1u8); rem("a");`.
///
/// `last` is written outside the lambda, so it is captured, whatever is
/// known of it: there is one `last` for every use, and the two uses meet in
/// it. A `u8` and a `str` are no one type, so the program is refused.
///
/// Where the refusal is put is not this rule's: it is in `last`, or in the
/// argument of the use that came to `last` second.
#[test]
fn what_a_lambda_writes_outside_its_body_is_one_class_for_every_use() {
    let mut g = TypeGraph::default();
    let root = graph_scope(&mut g, 0, None);
    let last = g.hole(root);
    let body = graph_scope(&mut g, 1, Some(root));
    let x = g.parameter(body);
    g.adapt(body, x, last, AdaptPolicy::COERCE);
    let unit = g.scalar(Scalar::Unit);
    let rem = g.lambda(body, [x], unit);

    let one = g.scalar(Scalar::U8);
    let a = g.scalar(Scalar::Str);
    g.apply(root, rem, [(one, AdaptPolicy::CAST)]);
    g.apply(root, rem, [(a, AdaptPolicy::CAST)]);

    g.solve();

    let is_conflict = [last, one, a].map(|class| {
        matches!(
            g.resolve(class),
            Resolved::Error(record) if matches!(record.kind, TypeError::ConstructorConflict { .. })
        )
    });
    assert!(is_conflict.contains(&true), "{is_conflict:?}");
    assert!(!matches!(g.resolve(last), Resolved::Undecided));
    assert!(matches!(g.resolve(x), Resolved::Undecided));
}

/// `fn eq<T>(T, T) -> bool`, `let f = |x| eq(x, 1); f(2u8); f("a");`.
///
/// `x` is one class with the literal, and the lambda generalizes it. What
/// each use has of its own in its place is an integer literal still: so a
/// `u8` is taken, and a `str` is refused where it is given.
#[test]
fn what_a_use_has_of_its_own_keeps_the_domain_of_what_the_lambda_generalized() {
    let mut g = TypeGraph::default();
    let root = graph_scope(&mut g, 0, None);
    let eq = g.declared([Candidate::new(
        CandidateId(700),
        1,
        [Template::param(0), Template::param(0)],
        Template::scalar(Scalar::Bool),
    )]);

    let body = graph_scope(&mut g, 1, Some(root));
    let x = g.parameter(body);
    let one = g.integer_literal(body, 1);
    let (_, same) = g.apply(
        body,
        eq,
        [(x, AdaptPolicy::EXACT), (one, AdaptPolicy::EXACT)],
    );
    let f = g.lambda(body, [x], same);

    let two = g.scalar(Scalar::U8);
    let a = g.scalar(Scalar::Str);
    let (of_u8, _) = g.apply(root, f, [(two, AdaptPolicy::EXACT)]);
    g.apply(root, f, [(a, AdaptPolicy::EXACT)]);

    g.solve();

    assert!(matches!(g.resolve(of_u8), Resolved::Applied { .. }));
    assert!(matches!(
        g.resolve(two),
        Resolved::Type {
            head: TypeHead::Exact(Exact::Scalar(Scalar::U8)),
            ..
        }
    ));
    assert!(matches!(
        g.resolve(a),
        Resolved::Error(record) if matches!(record.kind, TypeError::DomainViolation { .. })
    ));
}

/// `let h; h = 0u8;`, written with nothing but a bound: a value that is put
/// below a vertex of which nothing else is asked flows into it, and the two
/// are one type. Any vertex may have a class put below it.
#[test]
fn a_place_is_the_join_of_the_values_put_below_it_and_each_keeps_its_class() {
    let mut g = TypeGraph::default();
    let root = graph_scope(&mut g, 0, None);
    let value = g.scalar(Scalar::U8);
    let other = g.scalar(Scalar::U8);
    let place = g.hole(root);

    g.flow(value, place);
    g.flow(other, place);
    g.solve();

    assert_ne!(g.find(place), g.find(value));
    assert_ne!(g.find(place), g.find(other));
    assert!(matches!(
        g.resolve(place),
        Resolved::Type {
            head: TypeHead::Exact(Exact::Scalar(Scalar::U8)),
            ..
        }
    ));
}

/// Whether `id` is a `u8`.
fn is_u8(g: &mut TypeGraph, id: ClassId) -> bool {
    matches!(
        g.resolve(id),
        Resolved::Type {
            head: TypeHead::Exact(Exact::Scalar(Scalar::U8)),
            ..
        }
    )
}

/// `let a; a = 0u8;`, and later that `0u8` is made one class with another
/// `u8` that enters a place of its own. The vertex of `a = 0u8` is asked
/// again, as the rule it was written as: it is the adjustment it was, and is
/// not made one with its source.
#[test]
fn a_vertex_that_has_its_decision_is_asked_again_as_the_rule_it_was_written_as() {
    let mut g = TypeGraph::default();
    let root = graph_scope(&mut g, 0, None);
    let a = g.hole(root);
    let zero = g.scalar(Scalar::U8);
    let done = g.adapt(root, zero, a, AdaptPolicy::COERCE);
    g.solve();
    assert!(matches!(
        g.resolve(done),
        Resolved::Adjustment { steps: [], .. }
    ));

    let other = g.scalar(Scalar::U8);
    let b = g.hole(root);
    g.adapt(root, other, b, AdaptPolicy::COERCE);
    g.solve();
    g.same(zero, other);
    g.solve();

    assert!(matches!(
        g.resolve(done),
        Resolved::Adjustment { steps: [], .. }
    ));
    assert_ne!(g.find(done), g.find(zero));
    assert!(is_u8(&mut g, a));
    assert!(is_u8(&mut g, b));
}

/// `let s: str = 0u8;` fails. That `0u8` is later made one class with
/// another `u8`: the failure is the vertex's and the place's, and the `u8`s
/// are `u8` still.
#[test]
fn a_vertex_that_failed_is_asked_again_as_the_rule_it_was_written_as() {
    let mut g = TypeGraph::default();
    let root = graph_scope(&mut g, 0, None);
    let zero = g.scalar(Scalar::U8);
    let s = g.scalar(Scalar::Str);
    let failed = g.adapt(root, zero, s, AdaptPolicy::COERCE);
    g.solve();
    assert!(matches!(g.resolve(failed), Resolved::Error(_)));

    let other = g.scalar(Scalar::U8);
    let b = g.hole(root);
    g.adapt(root, other, b, AdaptPolicy::COERCE);
    g.solve();
    g.same(zero, other);
    g.solve();

    assert!(matches!(g.resolve(failed), Resolved::Error(_)));
    assert!(is_u8(&mut g, zero));
    assert!(is_u8(&mut g, other));
    assert!(is_u8(&mut g, b));
}

/// `let a; let b; a = b; b = a; a = 0u8;`: each assignment is its own
/// adjustment, and both variables are `u8`.
#[test]
fn variables_assigned_to_one_another_are_one_type_and_each_assignment_is_its_adjustment() {
    let mut g = TypeGraph::default();
    let root = graph_scope(&mut g, 0, None);
    let [a, b] = [(); 2].map(|()| g.hole(root));
    let zero = g.scalar(Scalar::U8);
    let assignments = [
        g.adapt(root, b, a, AdaptPolicy::COERCE),
        g.adapt(root, a, b, AdaptPolicy::COERCE),
        g.adapt(root, zero, a, AdaptPolicy::COERCE),
    ];
    g.solve();

    assert!(is_u8(&mut g, a));
    assert!(is_u8(&mut g, b));
    for assignment in assignments {
        assert!(matches!(
            g.resolve(assignment),
            Resolved::Adjustment { steps: [], .. }
        ));
    }
}

/// `let f = |x| g(x);` for `g(u8)`, used with a `u8` and with a `str`. What
/// the body asks of `x` is asked of each use about the graph in which that
/// use's argument is `x`: the `str` is refused, in whichever order the two
/// uses are made.
#[test]
fn what_a_use_takes_on_is_asked_once_what_the_use_says_is_in_the_graph() {
    for str_first in [false, true] {
        let mut g = TypeGraph::default();
        let root = graph_scope(&mut g, 0, None);
        let body = graph_scope(&mut g, 1, Some(root));
        let x = g.parameter(body);
        let taker = g.declared([Candidate::new(
            CandidateId(1),
            0,
            [Template::scalar(Scalar::U8)],
            Template::scalar(Scalar::Unit),
        )]);
        let (_, ret) = g.apply(body, taker, [(x, AdaptPolicy::CAST)]);
        let f = g.lambda(body, [x], ret);
        let (a, b) = (g.scalar(Scalar::U8), g.scalar(Scalar::Str));
        let order = if str_first { [b, a] } else { [a, b] };
        let uses = order.map(|arg| g.apply(root, f, [(arg, AdaptPolicy::CAST)]).0);
        g.solve();

        let [of_u8, of_str] = if str_first { [uses[1], uses[0]] } else { uses };
        assert!(matches!(g.resolve(of_u8), Resolved::Applied { .. }));
        let Resolved::Error(record) = g.resolve(of_str) else {
            panic!("the use with a `str` is refused");
        };
        assert!(matches!(record.kind, TypeError::WhereUnsatisfied { .. }));
        assert!(matches!(g.resolve(x), Resolved::Undecided));
    }
}

/// `if c { 0u8 } else { 1 }`: a literal that enters a place with a `u8` is a
/// `u8`. It takes no default before it is asked what it enters.
#[test]
fn a_literal_that_enters_a_place_with_a_typed_value_is_that_type() {
    let mut g = TypeGraph::default();
    let root = graph_scope(&mut g, 0, None);
    let zero = g.scalar(Scalar::U8);
    let one = g.integer_literal(root, 1);
    let place = g.hole(root);
    g.flow(zero, place);
    g.flow(one, place);
    g.solve();

    assert!(is_u8(&mut g, place));
    assert!(is_u8(&mut g, one));
}

/// `if c { &mut x } else { &y }`, for `x: u8`: the place is a `&` to the one
/// thing both refer to, the `&mut` enters it as a `&`, and the value that is
/// a `&mut` is a `&mut` still. In whichever order the two are written.
#[test]
fn a_unique_and_a_shared_reference_enter_one_place_as_shared_in_either_order() {
    for mut_first in [true, false] {
        let mut g = TypeGraph::default();
        let root = graph_scope(&mut g, 0, None);
        let (x, y) = (g.scalar(Scalar::U8), g.hole(root));
        let unique = g.reference(Mutability::Mut, x);
        let shared = g.reference(Mutability::Shared, y);
        let place = g.hole(root);
        let order = if mut_first {
            [unique, shared]
        } else {
            [shared, unique]
        };
        let entries = order.map(|value| {
            g.flow(value, place);
            g.adapt(root, value, place, AdaptPolicy::COERCE)
        });
        g.solve();

        let [of_unique, of_shared] = if mut_first {
            entries
        } else {
            [entries[1], entries[0]]
        };
        let shared_ref = TypeHead::Indexed(Indexed::Ref(Mutability::Shared));
        let unique_ref = TypeHead::Indexed(Indexed::Ref(Mutability::Mut));
        assert!(matches!(g.resolve(place), Resolved::Type { head, .. } if head == shared_ref));
        assert!(matches!(g.resolve(unique), Resolved::Type { head, .. } if head == unique_ref));
        assert!(matches!(
            g.resolve(of_unique),
            Resolved::Adjustment {
                steps: [Step::Coercion(Coercion::MutToShared)],
                ..
            }
        ));
        assert!(matches!(
            g.resolve(of_shared),
            Resolved::Adjustment { steps: [], .. }
        ));
        assert!(is_u8(&mut g, y));
    }
}

/// A place is a `u8`, of the value put below it. A `str` is put below it
/// later: the place is not another type, it fails to be one.
#[test]
fn a_place_that_has_its_type_fails_when_another_type_is_put_below_it() {
    let mut g = TypeGraph::default();
    let root = graph_scope(&mut g, 0, None);
    let (value, other) = (g.scalar(Scalar::U8), g.scalar(Scalar::Str));
    let place = g.hole(root);
    g.flow(value, place);
    g.solve();
    assert!(is_u8(&mut g, place));

    g.flow(other, place);
    g.solve();
    assert!(matches!(g.resolve(place), Resolved::Error(_)));
    assert!(is_u8(&mut g, value));
}

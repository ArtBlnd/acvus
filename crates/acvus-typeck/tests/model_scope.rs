//! A brand does not leave the scope it is made in.
//!
//! A brand is a type like any other: where one is made is known to whoever
//! builds the graph, which puts it there as a value. Nothing of it is special
//! to a candidate, a copy or a join.
//!
//! What holds it to its scope is an instance at each place that has a scope.
//! The instance names the place, reads the type the place has come to through
//! every part, and refuses a brand made in a scope the place is not within.
//! Whether one scope is within another is not the model's to say: it asks.

mod draw;

use acvus_typeck::type_model::{BrandId, Context, Mutability, Refusal, Scalar, ScopeId, Types};
use acvus_typeck::{ClassId, Solver};
use draw::{
    body, brand, call, call_in, declared, identity, identity_in, lambda, place, read, reference,
    refusals, scalar, variable,
};

const ROOT: ScopeId = ScopeId(0);
const BLOCK: ScopeId = ScopeId(1);
const INNER: ScopeId = ScopeId(2);

/// `{ ROOT  { BLOCK  { INNER } } }`
fn scopes() -> Context {
    let mut context = Context::default();
    context.declare_scope(ROOT, None);
    context.declare_scope(BLOCK, Some(ROOT));
    context.declare_scope(INNER, Some(BLOCK));
    context
}

/// `let name = Branded;` in `scope`: the place, and the brand.
fn branded(
    solver: &mut Solver<Types>,
    context: &mut Context,
    scope: ScopeId,
) -> (ClassId, BrandId) {
    let made = context.fresh_brand(scope);
    let value = brand(solver, made);
    let name = place(solver, scope);
    identity(solver, name, value);
    (name, made)
}

#[test]
fn a_brand_is_used_within_the_scope_it_is_made_in() {
    // `let x = Branded;  { f(&x); }` with `f(&T) -> T`
    let (mut solver, mut context) = (Solver::<Types>::default(), scopes());
    let (x, made) = branded(&mut solver, &mut context, ROOT);
    let t = variable(&mut solver);
    let parameter = reference(&mut solver, Mutability::Shared, t);
    let f = declared(&mut solver, &[parameter], t);
    let borrowed = reference(&mut solver, Mutability::Shared, x);
    let of_x = call(&mut solver, &[f], &[borrowed]);

    solver.solve(&mut context);

    assert_eq!(read(&mut solver, of_x), format!("Exact(Brand({made:?}))"));
    assert!(refusals(&mut solver, x).is_empty());
}

#[test]
fn a_place_further_in_holds_a_brand_made_further_out() {
    // `let x = Branded;  { let y = x; }`
    let (mut solver, mut context) = (Solver::<Types>::default(), scopes());
    let (x, made) = branded(&mut solver, &mut context, ROOT);
    let y = place(&mut solver, BLOCK);
    identity(&mut solver, y, x);

    solver.solve(&mut context);

    assert_eq!(read(&mut solver, y), format!("Exact(Brand({made:?}))"));
}

#[test]
fn a_place_further_out_does_not_hold_a_brand_made_further_in() {
    // `let outer;  { let b = Branded;  outer = b; }`
    let (mut solver, mut context) = (Solver::<Types>::default(), scopes());
    let outer = place(&mut solver, ROOT);
    let (b, made) = branded(&mut solver, &mut context, BLOCK);
    identity(&mut solver, outer, b);

    solver.solve(&mut context);

    let escapes = Refusal::Escapes {
        brand: made,
        scope: ROOT,
    };
    assert_eq!(refusals(&mut solver, outer), [escapes]);
}

#[test]
fn a_brand_does_not_leave_inside_another_type_either() {
    // `let outer;  { let b = Branded;  outer = &b; }`
    let (mut solver, mut context) = (Solver::<Types>::default(), scopes());
    let outer = place(&mut solver, ROOT);
    let (b, made) = branded(&mut solver, &mut context, BLOCK);
    let borrowed = reference(&mut solver, Mutability::Shared, b);
    identity(&mut solver, outer, borrowed);

    solver.solve(&mut context);

    let escapes = Refusal::Escapes {
        brand: made,
        scope: ROOT,
    };
    assert_eq!(refusals(&mut solver, outer), [escapes]);
    assert_eq!(
        read(&mut solver, b),
        format!("Exact(Brand({made:?}))"),
        "where it is made, it is what it was"
    );
}

#[test]
fn what_holds_no_brand_goes_where_it_likes() {
    // `let x;  { x = (1u8, "s"); }`
    let (mut solver, mut context) = (Solver::<Types>::default(), scopes());
    let x = place(&mut solver, ROOT);
    let parts = vec![
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::Str),
    ];
    let pair = solver.value(acvus_typeck::type_model::Exact::Tuple(2).into(), parts);
    identity(&mut solver, x, pair);

    solver.solve(&mut context);

    assert!(refusals(&mut solver, x).is_empty());
}

#[test]
fn a_brand_goes_through_what_is_declared_outside_its_scope() {
    // `id(T) -> T` and `let f = |x| x;` at the root;
    // `{ let b = Branded;  let r = id(b);  let s = f(b); }`
    let (mut solver, mut context) = (Solver::<Types>::default(), scopes());
    let t = variable(&mut solver);
    let id = declared(&mut solver, &[t], t);
    let x = variable(&mut solver);
    let f = body(&mut solver);
    lambda(&mut solver, f, &[x], x);
    let (b, made) = branded(&mut solver, &mut context, BLOCK);
    let (r, s) = (place(&mut solver, BLOCK), place(&mut solver, BLOCK));
    let of_id = call(&mut solver, &[id], &[b]);
    let of_f = call(&mut solver, &[f], &[b]);
    identity(&mut solver, r, of_id);
    identity(&mut solver, s, of_f);

    solver.solve(&mut context);

    assert_eq!(read(&mut solver, r), format!("Exact(Brand({made:?}))"));
    assert_eq!(read(&mut solver, s), format!("Exact(Brand({made:?}))"));
    assert_eq!(read(&mut solver, t), "_");
    assert_eq!(read(&mut solver, x), "_");
}

#[test]
fn a_brand_a_lambda_puts_in_a_place_outside_does_not_get_there() {
    // `let outer;  let f = |x| { outer = x };  { let b = Branded;  f(b); }`
    let (mut solver, mut context) = (Solver::<Types>::default(), scopes());
    let outer = place(&mut solver, ROOT);
    let x = variable(&mut solver);
    let f = body(&mut solver);
    identity_in(&mut solver, f, outer, x);
    lambda(&mut solver, f, &[x], x);
    let (b, made) = branded(&mut solver, &mut context, BLOCK);
    call(&mut solver, &[f], &[b]);

    solver.solve(&mut context);

    let escapes = Refusal::Escapes {
        brand: made,
        scope: ROOT,
    };
    assert_eq!(refusals(&mut solver, outer), [escapes]);
}

#[test]
fn a_brand_from_two_scopes_in_is_refused_at_each_place_it_is_not_within() {
    // `let a;  { let m;  { let b = Branded;  m = b;  a = m; } }`
    let (mut solver, mut context) = (Solver::<Types>::default(), scopes());
    let (a, m) = (place(&mut solver, ROOT), place(&mut solver, BLOCK));
    let (b, made) = branded(&mut solver, &mut context, INNER);
    identity(&mut solver, m, b);
    identity(&mut solver, a, m);

    solver.solve(&mut context);

    let of = |scope| Refusal::Escapes { brand: made, scope };
    assert_eq!(refusals(&mut solver, a), [of(ROOT), of(BLOCK)]);
}

#[test]
fn two_brands_are_two_types() {
    // `{ let a = Branded;  let b = Branded;  a = b; }`
    let (mut solver, mut context) = (Solver::<Types>::default(), scopes());
    let (a, _) = branded(&mut solver, &mut context, BLOCK);
    let (b, _) = branded(&mut solver, &mut context, BLOCK);
    identity(&mut solver, a, b);

    solver.solve(&mut context);

    assert_eq!(read(&mut solver, a), r#"refused["Mismatch"]"#);
}

#[test]
fn a_call_written_in_a_lambda_takes_a_brand_as_any_other_type() {
    // `id(T) -> T`;  `let g = |z| id(z);  { let b = Branded;  let r = g(b); }`
    let (mut solver, mut context) = (Solver::<Types>::default(), scopes());
    let t = variable(&mut solver);
    let id = declared(&mut solver, &[t], t);
    let z = variable(&mut solver);
    let g = body(&mut solver);
    let of_z = call_in(&mut solver, g, &[id], &[z]);
    lambda(&mut solver, g, &[z], of_z);
    let (b, made) = branded(&mut solver, &mut context, BLOCK);
    let r = place(&mut solver, BLOCK);
    let of_b = call(&mut solver, &[g], &[b]);
    identity(&mut solver, r, of_b);

    solver.solve(&mut context);

    assert_eq!(read(&mut solver, r), format!("Exact(Brand({made:?}))"));
    assert_eq!(read(&mut solver, z), "_");
}

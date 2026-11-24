//! A fact that can still change is read once it cannot (G2): that a
//! vertex has no written head, that its class has no constructor, that
//! it is a scheme vertex and no type vertex, that a closure cannot be
//! instantiated. Each test here is a program in which one of them was
//! read too soon, or by one kind of rule and not by another — and the
//! declarations that were let through.

use acvus_typeck_next::{Cause, Report, check, check_with};

/// Passes under the order written and under others.
fn passes(src: &str) -> Report {
    for order in 1..=8 {
        let report = check_with(src, Some(order)).unwrap_or_else(|error| panic!("{error}\n{src}"));
        assert!(report.passes(), "expected to pass under order {order}:\n{src}\n{:#?}", report.rejections);
    }
    let report = check(src).unwrap_or_else(|error| panic!("{error}\n{src}"));
    assert!(report.passes(), "expected to pass:\n{src}\n{:#?}", report.rejections);
    report
}

/// The rejections of the program — cause and place — under the order
/// written and under others.
fn rejected(src: &str, expected: &[(Cause, &str)]) -> Report {
    let read = |report: &Report| {
        assert_eq!(report.rejections.len(), expected.len(), "{src}\n{:#?}", report.rejections);
        for (cause, at) in expected {
            let found = report.rejections.iter().any(|r| r.cause == *cause && r.at.iter().any(|site| site.contains(at)));
            assert!(found, "no {cause:?} at `{at}`:\n{src}\n{:#?}", report.rejections);
        }
    };
    for order in 1..=8 {
        read(&check_with(src, Some(order)).unwrap_or_else(|error| panic!("{error}\n{src}")));
    }
    let report = check(src).unwrap_or_else(|error| panic!("{error}\n{src}"));
    read(&report);
    report
}

// ---- S8 reads two decisions ---------------------------------------------------

#[test]
fn s8_two_arguments_that_share_a_type_parameter_below_mut_do_not_wait_for_each_other() {
    let swap = "extern fn swap<T>(&mut T, &mut T);";
    for call in ["swap(&mut a, &mut b);", "a.swap(&mut b);"] {
        let report = passes(&format!("{swap} let mut a = 1u8; let mut b = 2u8; {call}"));
        assert_eq!((report.types["a"].as_str(), report.types["b"].as_str()), ("u8", "u8"), "{call}");
    }
    passes(&format!("{swap} let f = |x, y| swap(&mut x, &mut y); f(1u8, 2u8);"));
    passes("fn sw<T>(a: &mut T, b: &mut T) {} let mut a = 1u8; let mut b = 2u8; sw(&mut a, &mut b);");
    let report =
        passes("extern fn pick<T>(&mut T, &mut T) -> &mut T; let mut a = 1u8; let mut b = 2u8; let r = pick(&mut a, &mut b);");
    assert_eq!(report.types["r"], "&mut u8");
    // B1-1 is settled with the grade (B8-2) and S8 follows it.
    passes("extern fn fill(&mut [u8]); let mut a = [0; 4]; fill(&mut a);");
    passes("extern fn sum(Option<&[u8]>) -> u8; let a = [0u8; 4]; let s = sum(Some(&a));");
}

// ---- §1.2: whether the target has a written head --------------------------------

#[test]
fn a_literal_in_a_field_is_connected_after_the_field_is_made_one_with_the_parameter() {
    let inc = "extern fn inc(&mut u8);";
    assert_eq!(passes(&format!("{inc} let mut r = {{a: 1}}; inc(&mut r.a);")).types["r"], "{a: u8}");
    assert_eq!(passes(&format!("{inc} let mut p = {{x: 0, y: 0}}; inc(&mut p.x);")).types["p"], "{x: u8, y: i32}");
    assert_eq!(passes(&format!("{inc} let mut r = {{a: 1}}; let p = &mut r.a; inc(p);")).types["r"], "{a: u8}");
    assert_eq!(passes(&format!("{inc} let mut r = {{a: {{b: 1}}}}; inc(&mut r.a.b);")).types["r"], "{a: {b: u8}}");
}

// ---- P4, P5: what an instance can record on ---------------------------------------

#[test]
fn p4_a_closure_that_calls_a_function_of_the_group_records_on_its_shared_vertices() {
    let report = passes("fn f(p: _) -> u8 { let g = |x| f(x); g(1u8) }");
    assert_eq!(report.signatures["f"], "f(u8) -> u8");
    let report = passes(
        "extern type Vec<T>; extern fn each<T>(&Vec<T>, Fn(&T)); extern fn add(u8, u8) -> u8;
         struct Tree { kids: Vec<Tree> }
         impl Tree { fn walk(self: &Tree, d: _) -> _ {
             let step = |k, e| k.walk(e); each(&self.kids, |k| step(k, d + 1)); } }",
    );
    assert_eq!(report.signatures["walk"], "walk(&Tree, u8) -> ()");
}

#[test]
fn p4_a_closure_no_call_can_instantiate_records_on_nothing() {
    rejected(
        "extern fn f(u8) -> u8; extern fn f(u16) -> u16; let b; let d; d = f(b); d = |n| b = n;",
        &[(Cause::NoAlternative, "f(b)")],
    );
}

// ---- B6: the reference an adjustment adds ------------------------------------------

#[test]
fn b6_the_target_of_an_added_reference_is_a_type_vertex() {
    for call in ["f.call()", "call(&mut f)"] {
        let report = passes(&format!("extern fn call(&mut Fn(u8) -> u8) -> u8; let f = |x| x; let r = {call};"));
        assert_eq!(report.types["f"], "Fn(u8) -> u8", "{call}");
    }
    // The receiver is one vertex with one type from then on.
    for call in ["f.call()", "call(&f)"] {
        let src = format!("extern fn call(&Fn(u8) -> u8) -> u8; let f = |x| x; let r = {call}; let a = f(true);");
        rejected(&src, &[(Cause::NotAssignable, call)]);
    }
    // A receiver that stays as it is stays a scheme.
    passes("extern fn show<T>(T) -> u8; let f = |x| x; let r = f.show(); let a = f(1u8); let b = f(true);");
}

// ---- T3: the payload of a variant ---------------------------------------------------

#[test]
fn t3_a_payload_has_its_declared_type_in_a_pattern_as_in_a_value() {
    let e = "enum E { A(u8), B }";
    rejected(
        &format!("{e} fn f(e: _) -> _ {{ match e {{ E::A(n) => n, E::B => true }} }} let r = f(E::A(1));"),
        &[(Cause::HeadConflict, "match e { E::A(n) => n, E::B => true }")],
    );
    rejected(
        &format!("{e} extern fn want(u16); let e; match e {{ E::A(n) => want(n), E::B => () }};"),
        &[(Cause::NotAssignable, "want(n)")],
    );
    let report = passes(&format!("{e} fn f(e: _) -> _ {{ match e {{ E::A(n) => n, E::B => 0 }} }} let r = f(E::A(1));"));
    assert_eq!(report.signatures["f"], "f(E) -> u8");
}

// ---- T6: brands ----------------------------------------------------------------------

#[test]
fn t6_a_brand_is_declared_and_belongs_to_the_scope_of_its_call() {
    let handle = "extern type Handle<; B>; extern fn open<; B>(u8) -> Handle<; B>;";
    rejected(
        &format!("{handle} struct S {{ h: Handle<; B> }} let s; {{ let h = open(1); s = S::{{ h: h }}; }};"),
        &[(Cause::Declaration, "struct S")],
    );
    let conversion = "extern type Handle<; B>; extern conv fn lock<; B>(u8) -> Handle<; B>;
         extern fn keep<; B>(Handle<; B>) -> Handle<; B>;";
    rejected(&format!("{conversion} let x = 1u8; let y; {{ y = keep(x); }};"), &[(Cause::Domain, "keep(x)")]);
    passes(&format!("{conversion} let x = 1u8; {{ let y = keep(x); }};"));
}

// ---- P10, P7-1, R1 ---------------------------------------------------------------------

#[test]
fn p10_a_requirement_checked_once_is_rejected_at_each_call_that_has_it() {
    rejected(
        "extern fn show(&bool) -> String; extern fn pr<T>(T) where show(&T) -> String; pr(1u8); pr(2u8);",
        &[(Cause::Requirement, "pr(1u8)"), (Cause::Requirement, "pr(2u8)")],
    );
}

#[test]
fn p7_a_call_on_a_rigid_type_fails_for_want_of_a_where_signature() {
    rejected(
        "extern fn show(&u8) -> String; extern fn show(&bool) -> String;
         fn f0<T>(p: T, q: u8) -> String { show(&p) }",
        &[(Cause::Requirement, "show(&p)")],
    );
}

// ---- declarations ------------------------------------------------------------------------

#[test]
fn p7_an_underscore_is_not_decided_to_a_type_the_declaration_does_not_declare() {
    let group = "fn f0(p: _, q: u8) -> _ { f1(p, q) } fn f1<T>(p: T, q: u8) -> _ { f0(p, q) }";
    rejected(group, &[(Cause::Declaration, "fn f0(p: _, q: u8) -> _")]);
    // Once, at the declaration, with or without a call.
    rejected(&format!("{group} let r = f0(1u8, 2u8);"), &[(Cause::Declaration, "fn f0(p: _, q: u8) -> _")]);
}

#[test]
fn p9_and_t3_hold_of_what_a_declaration_writes() {
    rejected(
        "extern fn show(&u8) -> String; extern fn pr<T>(T) where show(_) -> String;",
        &[(Cause::Declaration, "extern fn pr<T>(T)")],
    );
    rejected("extern fn f(Error{A(u8), A(u16)});", &[(Cause::Declaration, "extern fn f(Error{A(u8), A(u16)})")]);
}

// ---- P1-1 ---------------------------------------------------------------------------------

#[test]
fn p1_a_lambda_is_connected_once_its_target_is_known_to_be_a_type_vertex_or_not() {
    // `p` and the join are made one vertex (S9-1) before the lambda is
    // connected to it: nothing is recorded and taken back.
    for body in ["if c { p } else { |x| x }", "if c { |x| x } else { p }", "let g = |x| x; if c { p } else { g }"] {
        let report = passes(&format!("fn pick(c: bool, p: _) -> _ {{ {body} }} let f = pick(true, |y| y); let r = f(1u8);"));
        assert_eq!(report.signatures["pick"], "pick<X1>(bool, Fn(X1) -> X1) -> Fn(X1) -> X1", "{body}");
        assert_eq!(report.types["r"], "u8");
    }
}

#[test]
fn p1_closures_of_two_arities_make_two_heads_of_the_type_vertex() {
    rejected(
        "let a = |x| x; let b = |x, y| x; let v; v = &a; v = &b;",
        &[(Cause::HeadConflict, "v.Target")],
    );
}

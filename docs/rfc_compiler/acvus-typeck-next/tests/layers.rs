//! One layer or several. What holds of a lambda holds of a lambda inside
//! a lambda, what holds of a reference of a reference to a reference, and
//! what holds of a closure of a closure that calls it; what is written
//! directly means what it means after one `let`. Each test here holds a
//! rule to a depth, or to a shape, it was once not read at.

use acvus_typeck_next::{Cause, Report, check, check_with};

fn run(src: &str) -> Report {
    check(src).unwrap_or_else(|error| panic!("{error}\n{src}"))
}

/// Passes under the order written and under others.
fn passes(src: &str) -> Report {
    for order in 1..=8 {
        let report = check_with(src, Some(order)).unwrap_or_else(|error| panic!("{error}\n{src}"));
        assert!(report.passes(), "expected to pass under order {order}:\n{src}\n{:#?}", report.rejections);
    }
    let report = run(src);
    assert!(report.passes(), "expected to pass:\n{src}\n{:#?}", report.rejections);
    report
}

/// The one rejection of the program, under the order written and under
/// others: its cause and the places it names.
fn rejected(src: &str, cause: Cause, at: &[&str]) -> Report {
    let read = |report: &Report| {
        let [rejection] = &report.rejections[..] else {
            panic!("expected one rejection:\n{src}\n{:#?}", report.rejections);
        };
        assert_eq!(rejection.cause, cause, "{rejection}");
        for name in at {
            assert!(rejection.at.iter().any(|site| site.contains(name)), "`{name}` is not in: {rejection}");
        }
    };
    for order in 1..=8 {
        read(&check_with(src, Some(order)).unwrap_or_else(|error| panic!("{error}\n{src}")));
    }
    let report = run(src);
    read(&report);
    report
}

macro_rules! VEC {
    () => {
        "extern type Vec<T>; extern fn Vec::new<T>() -> Vec<T>; \
         extern fn push<T>(&mut Vec<T>, T); extern fn first<T>(&Vec<T>) -> T;"
    };
}

// ---- P4: a captured vertex waits for every call that can reach it -------------

#[test]
fn p4_a_capture_waits_for_the_closures_that_call_its_closure() {
    // `b` calls `a`, which writes `s`: both calls of `b` write one `s`.
    rejected(
        "let mut s; let a = |x| s = x; let b = |y| a(y); b(1u8); b(true);",
        Cause::HeadConflict,
        &["s"],
    );
    // `a` is passed to a parameter and instantiated there (P1-2).
    rejected(
        "let mut s; let a = |x| s = x; let ap = |f, y| f(y); ap(a, 1u8); ap(a, true);",
        Cause::HeadConflict,
        &["s"],
    );
    let report = passes("let mut s; let a = |x| s = x; let b = |y| a(y); b(1u8); b(2); let r = s;");
    assert_eq!(report.types["r"], "u8");
}

// ---- P1-1: the head `Fn` of a callee ----------------------------------------------

#[test]
fn p1_a_callee_has_its_head_where_its_vertex_is_however_deep_the_call() {
    let report = passes(
        "extern fn add(u8, u8) -> u8;
         fn curry(f: _) -> _ { |a| |b| f(a, b) }
         let cadd = curry(|a, b| a + b); let r = cadd(1)(2);",
    );
    assert_eq!(report.signatures["curry"], "curry<X1, X2, X3>(Fn(X1, X2) -> X3) -> Fn(X1) -> Fn(X2) -> X3");
    assert_eq!(report.types["r"], "u8");
    let report = passes("fn app(n: _) -> _ { |f| |x| n(f) }");
    assert_eq!(report.signatures["app"], "app<X1, X2, X3>(Fn(X1) -> X2) -> Fn(X1) -> Fn(X3) -> X2");
}

#[test]
fn p1_a_vertex_made_one_with_a_type_vertex_is_a_callee_as_it_is() {
    for (decl, signature) in [
        ("fn h(p: _) -> _ { let f = p; f(1u8) }", "h<X1>(Fn(u8) -> X1) -> X1"),
        ("fn h(p: _) -> _ { match p { f => f(1u8) } }", "h<X1>(Fn(u8) -> X1) -> X1"),
        ("fn h(r: {f: _}) -> _ { let g = r.f; g(1u8) }", "h<X1>({f: Fn(u8) -> X1}) -> X1"),
        ("fn h(p: &_) -> _ { let f = *p; f(1u8) }", "h<X1>(&Fn(u8) -> X1) -> X1"),
        (
            "fn h(c: bool, f: _, g: _) -> _ { let h = if c { f } else { g }; h(1u8) }",
            "h<X1>(bool, Fn(u8) -> X1, Fn(u8) -> X1) -> X1",
        ),
    ] {
        assert_eq!(passes(decl).signatures["h"], signature, "{decl}");
    }
    let report = passes(concat!(VEC!(), " let mut v = Vec::new(); let h = v.first(); h(1u8);"));
    assert_eq!(report.types["v"], "Vec<Fn(u8) -> !>");
    let report = passes(concat!(VEC!(), " let mut v = Vec::new(); (v.first())(1u8);"));
    assert_eq!(report.types["v"], "Vec<Fn(u8) -> !>");
    // Calls of two arities write two heads on the one vertex.
    rejected("fn h(p: _) -> _ { let f = p; f(1u8); f(2u8, 3u8) }", Cause::HeadConflict, &["f"]);
}

#[test]
fn p1_a_lambda_passed_to_a_join_that_is_one_with_a_type_vertex_is_rejected() {
    // `p`, a `_`, has no lower bound and the join has it for one: the two
    // are one vertex (S9-1(b)), a type vertex. The lambda was passed to the
    // join, a scheme vertex, as a general lower bound (B3-1, B8-1); the
    // range of a type vertex is the types (P1, T5), so the vertex is
    // rejected for the scheme below it (S6 stage 1). The same where the
    // type vertex is a pattern's child or the result of a signature.
    rejected("fn pick(c: bool, p: _) -> _ { if c { p } else { |x| x } }", Cause::Domain, &["p of pick"]);
    rejected("fn h(p: _) -> u8 { let mut q = p; q = |x| x; 1u8 }", Cause::Domain, &["p of h"]);
    rejected(
        "fn orelse(o: Option<_>) -> _ { match o { Some(f) => f, None => |x| x } }",
        Cause::Domain,
        &["o of orelse.Payload"],
    );
    rejected(
        concat!(VEC!(), " context c: bool; let mut v = Vec::new(); let f = if @c { v.first() } else { |x| x };"),
        Cause::Domain,
        &["v.first()"],
    );
    // Passed to the `_` itself, the lambda is passed to a type vertex: it
    // has the head `Fn` (P1-1, the sixteenth row of the table).
    let report = passes("fn id() -> _ { |x| x }");
    assert_eq!(report.signatures["id"], "id<X1>() -> Fn(X1) -> X1");
}

// ---- G3 ----------------------------------------------------------------------------

#[test]
fn g3_a_lambda_applied_to_what_it_returned_passes_under_any_order() {
    let report = passes(
        "let app = |n| |f| |x| n(f)(x); let k = |f| |x| x;
         let a = app(k); let b = app(a); let r = b(1u8)(2u8);",
    );
    assert_eq!(report.types["r"], "u8");
}

#[test]
fn g3_a_type_parameter_two_arguments_share_conflicts_at_the_parameter() {
    let decls = "extern type Vec<T>; extern fn mk8() -> Vec<u8>; extern fn mkb() -> Vec<bool>;
         extern fn same<T>(&Vec<T>, &Vec<T>) -> T;";
    let call = "let a = mk8(); let b = mkb(); let r = same(&a, &b);";
    let at = ["parameter 0 of same.Target.TypeParam(0)"];
    rejected(&format!("{decls} {call}"), Cause::HeadConflict, &at);
    // A conversion does not change which argument is read first.
    rejected(&format!("{decls} extern conv fn widen(&Vec<bool>) -> &Vec<u8>; {call}"), Cause::HeadConflict, &at);
}

// ---- B7, P5 ------------------------------------------------------------------------

#[test]
fn p5_a_call_is_shared_with_the_candidate_b7_resolves_it_to() {
    let report = passes(
        "struct A { n: u8 } struct B { a: A }
         impl A { fn get(self: &A) -> u8 { self.n } }
         impl B { fn get(self: &B) -> _ { self.a.get() } }
         let b = B::{ a: A::{ n: 1 } }; let r = b.get();",
    );
    assert_eq!(report.types["r"], "u8");
    let report = passes("fn f(x: u8) -> _ { f(true) } fn f(x: bool) -> u16 { 1u16 } let r = f(1u8);");
    assert_eq!(report.types["r"], "u16");
}

#[test]
fn b7_the_decision_is_read_where_identity_and_coercion_part() {
    for call in ["extern fn f(&u8) -> u8; extern fn f(&mut u8) -> bool; let mut x = 1u8; let r = f(&mut x);",
        "extern fn f(Option<&u8>) -> u8; extern fn f(Option<&mut u8>) -> bool; let mut x = 1u8; let r = f(Some(&mut x));"]
    {
        assert_eq!(passes(call).types["r"], "bool", "{call}");
    }
}

// ---- P10, P8, P7-1 -------------------------------------------------------------------

#[test]
fn p10_a_requirement_is_checked_of_the_decided_types() {
    passes(
        "extern fn show(&u8) -> String; extern fn show(&i32) -> String;
         extern fn pr<T>(T) where show(&T) -> String; pr(1);",
    );
    let report = passes(
        "extern fn show(&u8) -> String; extern fn show(&u16) -> String;
         extern fn pr<T>(T) where show(&T) -> String; extern fn want(u8); let x = 1; pr(x); want(x);",
    );
    assert_eq!(report.types["x"], "u8");
    let report = passes(
        "extern fn show(&u8) -> String; extern fn show(&i32) -> String;
         struct S<T> { x: T } where show(&T) -> String; let s = S::{ x: 1 };",
    );
    assert_eq!(report.types["s"], "S<i32>");
    let report = passes(
        "extern type A; extern fn show(&A); extern fn show(&u8);
         extern fn pr<T>(&T) where show(&T); extern fn want(&A); let x; want(&x); pr(&x);",
    );
    assert_eq!(report.types["x"], "A");
    rejected(
        "extern fn show(&u8) -> String; extern fn show(&i32) -> String;
         extern fn pr<T>(T) where show(&T) -> String; pr(true);",
        Cause::Requirement,
        &["pr(true)"],
    );
}

#[test]
fn p8_an_impl_repeats_a_requirement_by_name_and_argument_types() {
    passes(
        "extern fn show(&u8) -> String; struct S<T> { x: T } where show(&T) -> String;
         impl<T> S<T> where show(&T) { fn get(self: &S<T>) -> u8 { 1u8 } }",
    );
}

#[test]
fn p7_1_a_where_signature_is_a_candidate_among_the_visible_signatures_of_its_name() {
    // P7-1: no signature but the `where` signatures writes the type
    // parameter of the declaration. A declared function that takes any
    // type is a candidate of its name as everywhere (§1.3), and two
    // candidates of the highest grade at every argument are none (B7-3).
    let decl = "extern fn show<U>(&U) -> String;";
    rejected(
        &format!("{decl} fn f<T>(x: T) -> String where show(&T) -> String {{ show(&x) }}"),
        Cause::Requirement,
        &["show(&x)"],
    );
    passes("extern fn show(&u8) -> String; fn f<T>(x: T) -> String where show(&T) -> String { show(&x) }");
    passes("fn wrap<T>(x: T) -> Option<T> { Some(x) }");
}

// ---- B6 --------------------------------------------------------------------------------

#[test]
fn b6_a_field_is_reached_through_every_layer_of_reference() {
    let report = passes("let r = {n: 1u8}; let p = &r; let q = &p; let a = q.n;");
    assert_eq!((report.types["q"].as_str(), report.types["a"].as_str()), ("&&{n: u8}", "u8"));
    passes("let r = {n: 1u8}; let a = (&&r).n;");
    passes("fn f(q: &&{n: u8}) -> u8 { q.n }");
    passes("let r = {n: 1u8}; let p = &r; let q = &p; let s = &q; let a: u8 = s.n;");
}

#[test]
fn b6_a_receiver_stands_as_it_is_against_a_type_parameter() {
    let report = passes("extern fn show<T>(T) -> String; let x = 1u8; let s = x.show();");
    assert_eq!(report.types["s"], "String");
    let report = passes("extern fn max<T>(T, T) -> T; let a = 1u8; let m = a.max(2);");
    assert_eq!(report.types["m"], "u8");
}

// ---- B3-1, §1.2 ------------------------------------------------------------------------

#[test]
fn b3_a_reference_to_a_value_is_one_to_a_place_the_value_is_passed_to() {
    passes("extern fn each(&Fn(u8) -> u8); each(&(|x| x));");
    let report = passes("extern fn each(&Fn(u8) -> u8); let f = |x| x; each(&f);");
    assert_eq!(report.types["f"], "Fn(u8) -> u8");
}

#[test]
fn b3_a_value_is_passed_through_a_dereference_as_to_a_field_of_it() {
    for write in ["*m = {n: 3};", "m.n = 3;", "(*m).n = 3;"] {
        let report = passes(&format!("let r = {{n: 1u8}}; let m = &r; {write}"));
        assert_eq!(report.types["r"], "{n: u8}", "{write}");
    }
    // The place gets both records as lower bounds: its field has no join.
    for write in ["*m = {n: true};", "m.n = true;", "(*m).n = true;"] {
        rejected(&format!("let r = {{n: 1u8}}; let m = &r; {write}"), Cause::HeadConflict, &["Field(\"n\")"]);
    }
}

#[test]
fn a_wildcard_at_the_top_of_a_pattern_is_the_target_itself() {
    let decls = "extern type Vec<T>; extern fn len(&str) -> u32; extern fn len<T>(&Vec<T>) -> u32;";
    for bind in ["let g = f;", "let _ = f;", "let t = match f { _ => 1u8 };", "let t = match f { g => 1u8 };"] {
        let report = passes(&format!("{decls} let f = |x| x.len(); {bind} let n = f(\"s\");"));
        assert_eq!(report.types["n"], "u32", "{bind}");
    }
}

#[test]
fn a_variant_is_one_of_an_enum_or_of_option_and_result() {
    let report = passes("extern fn peek() -> Option<u8>; let peek = 1u8; let y: u8 = peek;");
    assert_eq!(report.types["peek"], "u8");
}

// ---- P6, P7: declarations -------------------------------------------------------------

#[test]
fn p6_a_declaration_is_written_in_full() {
    rejected("enum E { A(_) }", Cause::Declaration, &["enum E"]);
    rejected("extern type Vec<T>; extern fn mk() -> Vec;", Cause::Declaration, &["extern fn mk() -> Vec"]);
    rejected("extern type Vec<T>; struct S { v: Vec<u8, u8> }", Cause::Declaration, &["struct S"]);
    rejected("extern type Vec<T>; context c: Vec;", Cause::Declaration, &["context c"]);
}

// ---- one meaning at several depths -------------------------------------------------------

/// Programs that say one thing at different depths, or directly and
/// through a `let`. One group has one verdict, one cause and one type of
/// `r`, under the order written and under others.
const SAME: &[(&str, &[&str])] = &[
    (
        "a lambda, one to three layers deep",
        &[
            "let k = |a| a; let r = k(1u8);",
            "let k = |a| |b| a; let r = k(1u8)(true);",
            "let k = |a| |b| |c| a; let r = k(1u8)(true)(\"s\");",
            "let k = |a| |b| |c| a; let k1 = k(1u8); let k2 = k1(true); let r = k2(\"s\");",
        ],
    ),
    (
        "a parameter called from one to three layers down",
        &[
            "fn c(f: _) -> _ { f(1u8) } let r = c(|a| a);",
            "fn c(f: _) -> _ { |a| f(a) } let r = c(|a| a)(1u8);",
            "fn c(f: _) -> _ { |a| |b| f(a) } let r = c(|a| a)(1u8)(true);",
            "let c = |f| f(1u8); let r = c(|a| a);",
            "let c = |f| |a| f(a); let r = c(|a| a)(1u8);",
            "let c = |f| |a| |b| f(a); let r = c(|a| a)(1u8)(true);",
            "let c = |f| |a| |b| f(a); let c1 = c(|a| a); let c2 = c1(1u8); let r = c2(true);",
        ],
    ),
    (
        "a lambda applied to its own result, one to three layers deep",
        &[
            "let app = |n| |f| n(f); let k = |f| |x| x; let a = app(k); let b = app(a); let r = b(1u8)(2u8);",
            "let app = |n| |f| |x| n(f)(x); let k = |f| |x| x; let a = app(k); let r = a(1u8)(2u8);",
            "let app = |n| |f| |x| n(f)(x); let k = |f| |x| x; let a = app(k); let b = app(a); let r = b(1u8)(2u8);",
            "let app = |n| |f| |x| n(f)(x); let k = |f| |x| x; let a = app(k); let b = app(a); let d = app(b); let r = d(1u8)(2u8);",
        ],
    ),
    (
        "a captured place written at two types through one to three closures",
        &[
            "let mut s; let a = |x| s = x; a(1u8); a(true);",
            "let mut s; let a = |x| s = x; let b = |y| a(y); b(1u8); b(true);",
            "let mut s; let a = |x| s = x; let b = |y| a(y); let c = |z| b(z); c(1u8); c(true);",
            "let mut s; let a = |x| s = x; let ap = |f, y| f(y); ap(a, 1u8); ap(a, true);",
            "let mut s; let a = |x| s = x; let ap = |f, y| f(y); let ap2 = |g, z| ap(g, z); ap2(a, 1u8); ap2(a, true);",
            "let mut s; let mk = || |x| s = x; let f = mk(); f(1u8); f(true);",
        ],
    ),
    (
        "a captured place written at one type through one to three closures",
        &[
            "let mut s; let a = |x| s = x; a(1u8); a(2); let r: u8 = s;",
            "let mut s; let a = |x| s = x; let b = |y| a(y); b(1u8); b(2); let r: u8 = s;",
            "let mut s; let a = |x| s = x; let b = |y| a(y); let c = |z| b(z); c(1u8); c(2); let r: u8 = s;",
            "let mut s; let a = |x| s = x; let ap = |f, y| f(y); ap(a, 1u8); ap(a, 2); let r: u8 = s;",
        ],
    ),
    (
        "a field behind one to three references",
        &[
            "let v = {n: 1u8}; let r = v.n;",
            "let v = {n: 1u8}; let r = (&v).n;",
            "let v = {n: 1u8}; let r = (&&v).n;",
            "let v = {n: 1u8}; let r = (&&&v).n;",
            "let v = {n: 1u8}; let p = &v; let r = p.n;",
            "let v = {n: 1u8}; let p = &v; let q = &p; let r = q.n;",
            "let v = {n: 1u8}; let p = &v; let q = &p; let s = &q; let r = s.n;",
            "fn f(q: &&{n: u8}) -> u8 { q.n } let v = {n: 1u8}; let r = f(&&v);",
            "let f = |q| q.n; let v = {n: 1u8}; let r = f(&&v);",
        ],
    ),
    (
        "a field written behind one or two references, in three forms",
        &[
            "let mut v = {n: 1u8}; v.n = 3; let r = v.n;",
            "let v = {n: 1u8}; let m = &v; m.n = 3; let r = v.n;",
            "let v = {n: 1u8}; let m = &v; (*m).n = 3; let r = v.n;",
            "let v = {n: 1u8}; let m = &v; *m = {n: 3}; let r = v.n;",
            "let v = {n: 1u8}; let m = &v; let t = {n: 3}; *m = t; let r = v.n;",
            "let v = {n: 1u8}; let m = &v; let q = &m; q.n = 3; let r = v.n;",
        ],
    ),
    (
        "a callee that is a parameter, called directly or after a let",
        &[
            "fn h(p: _) -> _ { p(1u8) } let r = h(|x| x);",
            "fn h(p: _) -> _ { let f = p; f(1u8) } let r = h(|x| x);",
            "fn h(p: _) -> _ { let f = p; let g = f; g(1u8) } let r = h(|x| x);",
            "fn h(p: _) -> _ { match p { f => f(1u8) } } let r = h(|x| x);",
            "fn h(p: &_) -> _ { (*p)(1u8) } let r = h(&(|x| x));",
            "fn h(p: &_) -> _ { let f = *p; f(1u8) } let r = h(&(|x| x));",
            "fn h(p: {f: _}) -> _ { (p.f)(1u8) } let r = h({f: |x| x});",
            "fn h(p: {f: _}) -> _ { let g = p.f; g(1u8) } let r = h({f: |x| x});",
            "let h = |p| { let f = p; f(1u8) }; let r = h(|x| x);",
        ],
    ),
    (
        "a callee out of a container, called directly or after a let",
        &[
            concat!(VEC!(), " let mut v = Vec::new(); v.push(|x| x); let r = (v.first())(1u8);"),
            concat!(VEC!(), " let mut v = Vec::new(); v.push(|x| x); let h = v.first(); let r = h(1u8);"),
            concat!(VEC!(), " let mut v = Vec::new(); v.push(|x| x); let h: _ = v.first(); let r = h(1u8);"),
            concat!(VEC!(), " let mut v = Vec::new(); let g = |x| x; v.push(g); let h = v.first(); let k = h; let r = k(1u8);"),
        ],
    ),
    (
        "a reference to a value or to a place holding it",
        &[
            "extern fn each(&Fn(u8) -> u8) -> u8; let r = each(&(|x| x));",
            "extern fn each(&Fn(u8) -> u8) -> u8; let f = |x| x; let r = each(&f);",
            "extern fn each(&Fn(u8) -> u8) -> u8; let r = each(&{ |x| x });",
            "context c: bool; extern fn each(&Fn(u8) -> u8) -> u8; let r = each(&(if @c { |x| x } else { |y| y }));",
        ],
    ),
    (
        "a function of any type, as a call or as a method",
        &[
            "extern fn show<T>(T) -> u8; let x = true; let r = show(x);",
            "extern fn show<T>(T) -> u8; let x = true; let r = x.show();",
            "extern fn show<T>(T) -> u8; let r = true.show();",
            "extern fn show<T>(T) -> u8; let f = |x| x.show(); let r = f(true);",
        ],
    ),
    (
        "a requirement of a type decided by a default or an upper bound",
        &[
            "extern fn show(&u8) -> u8; extern fn show(&i32) -> u8; extern fn pr<T>(T) -> u8 where show(&T) -> u8; let r = pr(1);",
            "extern fn show(&u8) -> u8; extern fn show(&i32) -> u8; extern fn pr<T>(T) -> u8 where show(&T) -> u8; let x = 1; let r = pr(x);",
            "extern fn show(&u8) -> u8; extern fn show(&i32) -> u8; extern fn pr<T>(T) -> u8 where show(&T) -> u8; extern fn want(u8); let x = 1; let r = pr(x); want(x);",
            "extern fn show(&u8) -> u8; extern fn show(&i32) -> u8; extern fn pr<T>(T) -> u8 where show(&T) -> u8; let r = pr(1u8);",
        ],
    ),
    (
        "a scheme bound by a pattern at the top",
        &[
            "extern type Vec<T>; extern fn len(&str) -> u8; extern fn len<T>(&Vec<T>) -> u8; let f = |x| x.len(); let g = f; let r = f(\"s\");",
            "extern type Vec<T>; extern fn len(&str) -> u8; extern fn len<T>(&Vec<T>) -> u8; let f = |x| x.len(); let _ = f; let r = f(\"s\");",
            "extern type Vec<T>; extern fn len(&str) -> u8; extern fn len<T>(&Vec<T>) -> u8; let f = |x| x.len(); let t = match f { _ => 1u8 }; let r = f(\"s\");",
            "extern type Vec<T>; extern fn len(&str) -> u8; extern fn len<T>(&Vec<T>) -> u8; let f = |x| x.len(); let t = match f { g => 1u8 }; let r = f(\"s\");",
        ],
    ),
    (
        "an overload told apart by a reference, at the root or below",
        &[
            "extern fn f(&u8) -> u8; extern fn f(&mut u8) -> bool; let mut x = 1u8; let r = f(&mut x);",
            "extern fn f(Option<&u8>) -> u8; extern fn f(Option<&mut u8>) -> bool; let mut x = 1u8; let r = f(Some(&mut x));",
            "extern fn f((&u8, u8)) -> u8; extern fn f((&mut u8, u8)) -> bool; let mut x = 1u8; let r = f((&mut x, 2u8));",
            "extern fn f(Option<&u8>) -> u8; extern fn f(Option<&mut u8>) -> bool; let mut x = 1u8; let o = Some(&mut x); let r = f(o);",
        ],
    ),
];

#[test]
fn one_meaning_has_one_verdict_at_any_depth() {
    for (meaning, shapes) in SAME {
        let read = |src: &str, order: Option<u64>| {
            let report = check_with(src, order).unwrap_or_else(|error| panic!("{error}\n{src}"));
            let mut causes: Vec<Cause> = report.rejections.iter().map(|r| r.cause).collect();
            causes.sort_by_key(|cause| format!("{cause:?}"));
            (report.passes(), causes, report.types.get("r").cloned())
        };
        let first = read(shapes[0], None);
        for shape in *shapes {
            for order in [None, Some(1), Some(2), Some(3)] {
                assert_eq!(read(shape, order), first, "{meaning}, under order {order:?}:\n{}\n{shape}", shapes[0]);
            }
        }
    }
}

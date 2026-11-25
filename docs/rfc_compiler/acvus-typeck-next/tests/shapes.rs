//! A rule is about vertices and relations, not about the shape of the
//! text that makes them. Each test here holds a rule to a shape it was
//! once not read in: a variable for a lambda literal, a method call for a
//! function call, a tuple or wildcard pattern for a name, a `return` in a
//! branch for one at the top.

use acvus_typeck_next::{Cause, Report, check};

fn run(src: &str) -> Report {
    check(src).unwrap_or_else(|error| panic!("{error}\n{src}"))
}

fn passes(src: &str) -> Report {
    let report = run(src);
    assert!(report.passes(), "expected to pass:\n{src}\n{:#?}", report.rejections);
    report
}

/// The one rejection of the program: its cause and the places it names.
fn rejected(src: &str, cause: Cause, at: &[&str]) -> Report {
    let report = run(src);
    let [rejection] = &report.rejections[..] else {
        panic!("expected one rejection:\n{src}\n{:#?}", report.rejections);
    };
    assert_eq!(rejection.cause, cause, "{rejection}");
    for name in at {
        assert!(rejection.at.iter().any(|site| site.contains(name)), "`{name}` is not in: {rejection}");
    }
    report
}

macro_rules! VEC {
    () => {
        "extern type Vec<T>; extern fn Vec::new<T>() -> Vec<T>; \
         extern fn push<T>(&mut Vec<T>, T); extern fn first<T>(&Vec<T>) -> T;"
    };
}
const VEC: &str = VEC!();

// ---- B4 --------------------------------------------------------------------

#[test]
fn b4_as_feeds_every_depth_also_a_child_shared_by_a_merge() {
    let decls = "extern type Vec<T>; extern fn g<T>(&mut Vec<T>) -> T; context a: Vec<u16>;";
    let report = passes(&format!("{decls} let r = g(&mut (@a as _));"));
    assert_eq!(report.types["r"], "u16");
    rejected(
        &format!("{decls} let r: u8 = g(&mut (@a as _));"),
        Cause::NotAssignable,
        &["let r: u8 = g(&mut (@a as _));"],
    );
}

// ---- B6, P5 ----------------------------------------------------------------

#[test]
fn b6_a_method_call_into_its_own_group_shares_as_the_function_call_does() {
    let method = "struct P { x: u8 } extern fn add(u8, u8) -> u8;
         impl P { fn f(self: &P, n: _) -> u8 { add(n, 1u8); self.f(true) } }";
    let function = "struct P { x: u8 } extern fn add(u8, u8) -> u8;
         impl P { fn f(self: &P, n: _) -> u8 { add(n, 1u8); f(self, true) } }";
    for src in [method, function] {
        rejected(src, Cause::NotAssignable, &["add(n, 1u8)"]);
    }
}

#[test]
fn p5_calls_between_the_closures_of_a_recursive_group_share_the_callee() {
    // `a` and `b` call each other: both calls of `b` are one `b`.
    rejected(
        "let a = |x| { b(x); b((x, x)); x }; let b = |y| { a(0u8); y }; a(0u8);",
        Cause::HeadConflict,
        &["y"],
    );
    // The calls are in the part of each body that is not generalized.
    rejected(
        "let f = |x| { g(); x }; let g = || { f(1u8); f(true); }; g();",
        Cause::HeadConflict,
        &["x"],
    );
    // No group: each call of `id` is its own instance.
    let report = passes("let id = |x| x; let two = |y| (id(y), id((y, y))); let r = two(1u8);");
    assert_eq!(report.types["r"], "(u8, (u8, u8))");
}

// ---- §1.2, B3-1: the written type of a `let` ---------------------------------

#[test]
fn a_let_annotation_writes_the_target_whatever_the_pattern() {
    let report = passes("let (a, b): (u8, bool) = (1, true); let _: u8 = 2; let c: u8 = 3;");
    assert_eq!((report.types["a"].as_str(), report.types["b"].as_str()), ("u8", "bool"));
    for src in ["let (a, b): (u8, bool) = (true, 1u8);", "let _: u8 = true;", "let a: u8 = true;"] {
        rejected(src, Cause::NotAssignable, &[src]);
    }
}

// ---- B3-2: `return` ---------------------------------------------------------

#[test]
fn b3_a_return_has_the_result_bottom_wherever_it_stands() {
    passes(
        "context c: bool;
         fn top() -> u8 { return 1u8; }
         fn one_branch() -> u8 { if @c { return 1u8; } else { 2u8 } }
         fn both_branches() -> u8 { if @c { return 1u8; } else { return 2u8; } }
         fn as_statement() -> u8 { if @c { return 1u8; } else { return 2u8; }; }
         fn after_statements() -> u8 { let x = 1u8; return x; }",
    );
    rejected("fn f() -> u8 { return true; }", Cause::NotAssignable, &["return true;"]);
    rejected("context c: bool; fn f() -> u8 { if @c { return 1u8; } else { true } }", Cause::NotAssignable, &["fn f() -> u8"]);
}

#[test]
fn b3_a_returned_value_is_generalized_as_a_last_expression_is() {
    for body in ["x", "return x;", "let y = x; return y;"] {
        let report = passes(&format!("fn f(x: _) -> _ {{ {body} }} let a = f(1u8); let b = f(true);"));
        assert_eq!(report.signatures["f"], "f<X1>(X1) -> X1", "{body}");
    }
    for body in ["if c { a } else { b }", "if c { return a; } else { return b; }", "if c { return a; } else { }; b"] {
        let report = passes(&format!("fn pick(c: bool, a: _, b: _) -> _ {{ {body} }} let r = pick(true, 1u8, 2);"));
        assert_eq!(report.signatures["pick"], "pick<X1>(bool, X1, X1) -> X1", "{body}");
        assert_eq!(report.types["r"], "u8");
    }
}

// ---- P1-1 --------------------------------------------------------------------

#[test]
fn p1_a_scheme_passed_to_a_type_vertex_is_read_from_the_argument_not_its_text() {
    let literal = format!("{VEC} let mut v = Vec::new(); v.push(|x| x); let f = v.first(); let r = f(1u8);");
    let variable =
        format!("{VEC} let mut v = Vec::new(); let g = |x| x; v.push(g); let f = v.first(); let r = f(1u8);");
    let join = format!(
        "{VEC} context c: bool; let mut v = Vec::new(); v.push(if @c {{ |x| x }} else {{ |y| y }});
         let f = v.first(); let r = f(1u8);"
    );
    let block = format!("{VEC} let mut v = Vec::new(); v.push({{ let g = |x| x; g }}); let f = v.first(); let r = f(1u8);");
    for src in [literal, variable, join, block] {
        let report = passes(&src);
        assert_eq!(report.types["v"], "Vec<Fn(u8) -> u8>", "{src}");
        assert_eq!(report.types["r"], "u8");
    }
}

#[test]
fn p1_a_type_vertex_used_as_a_callee_has_the_head_fn_wherever_it_is() {
    let report = passes(
        "fn plain(f: _, x: u8) -> _ { f(x) }
         fn behind_a_reference(f: &_, x: u8) -> _ { (*f)(x) }",
    );
    assert_eq!(report.signatures["plain"], "plain<X1>(Fn(u8) -> X1, u8) -> X1");
    assert_eq!(report.signatures["behind_a_reference"], "behind_a_reference<X1>(&Fn(u8) -> X1, u8) -> X1");
    let report = passes("let r; let y = (r.f)(1u8);");
    assert_eq!(report.types["r"], "{f: Fn(u8) -> !}");
    let report = passes(&format!("{VEC} let mut v = Vec::new(); let h: _ = v.first(); h(1u8);"));
    assert_eq!(report.types["h"], "Fn(u8) -> !");
}

// ---- §1.2: a name at the top of a pattern is a local binding ------------------

#[test]
fn a_match_arm_binds_a_scheme_vertex_as_let_does() {
    for src in [
        "let f = |a| a; let g = f; let r = (g(1u8), g(true));",
        "let f = |a| a; let r = match f { g => (g(1u8), g(true)) };",
    ] {
        assert_eq!(passes(src).types["r"], "(u8, bool)", "{src}");
    }
}

// ---- P7 ----------------------------------------------------------------------

#[test]
fn p7_a_group_is_found_by_calls_not_by_names() {
    // The variable `b` in `a` is no call of the function `b`.
    let report = passes("fn a(x: _) -> _ { let b = 1u8; b } fn b(y: _) -> _ { a(1u8); a(true); y }");
    assert_eq!(report.signatures["a"], "a<X1>(X1) -> u8");
    assert_eq!(report.signatures["b"], "b<X1>(X1) -> X1");
}

#[test]
fn p7_a_new_type_parameter_is_none_of_the_declared_ones() {
    let report = passes("fn f<X1>(a: X1, b: _) -> u8 { 1u8 } let r = f(1u8, true);");
    assert_eq!(report.signatures["f"], "f<X1, X2>(X1, X2) -> u8");
}

#[test]
fn p7_a_vertex_that_comes_to_stage_three_without_a_domain_becomes_a_type_parameter() {
    // Lower bounds that join to `!` are as none (T2-1, S6): the result of
    // a body that never gives a value is generalized, in whichever shape
    // the body is written.
    for body in ["loop {}", "loop {};", "return loop {};"] {
        let report = passes(&format!("fn f() -> _ {{ {body} }} let a: u8 = f(); let b: bool = f();"));
        assert_eq!(report.signatures["f"], "f<X1>() -> X1", "{body}");
    }
    let report = passes(
        "extern type Box<T>; extern fn wrap<T>(T) -> Box<T>;
         fn f() -> _ { wrap(loop {}) } let b: Box<u8> = f();",
    );
    assert_eq!(report.signatures["f"], "f<X1>() -> Box<X1>");
    // A `!` beside a value in one join leaves the value's type.
    for none in ["loop {}", "panic()", "{ return loop {}; }"] {
        let report = passes(&format!(
            "extern fn panic() -> !;
             fn unwrap(o: Option<_>) -> _ {{ match o {{ Some(v) => v, None => {none} }} }}
             let r = unwrap(Some(1u8)); let s = unwrap(Some(true));"
        ));
        assert_eq!(report.signatures["unwrap"], "unwrap<X1>(Option<X1>) -> X1", "{none}");
        assert_eq!((report.types["r"].as_str(), report.types["s"].as_str()), ("u8", "bool"));
    }
    // A domain is not generalized: it gives its default.
    assert_eq!(passes("fn lit() -> _ { 1 }").signatures["lit"], "lit() -> i32");
}

// ---- P6, T3: declarations -----------------------------------------------------

#[test]
fn a_struct_value_has_exactly_the_declared_fields() {
    passes("struct P { x: u8 } let p = P::{ x: 1 };");
    for value in ["P::{ x: 1, y: 2 }", "P::{ }"] {
        rejected(&format!("struct P {{ x: u8 }} let p = {value};"), Cause::NoAlternative, &[value]);
    }
}

#[test]
fn t3_a_variant_name_is_one_variant() {
    // T3 makes the two one variant with one payload position; R1 has no
    // rejection of the declaration.
    passes("enum E { A, A(u8) }");
}

// ---- P9, P10 -----------------------------------------------------------------

#[test]
fn p10_a_requirement_is_a_name_and_argument_types() {
    // The result type a requirement is written with is not compared, and
    // the same name and argument types are checked once (G1).
    let report = passes(
        "extern type A; extern fn mk() -> A; extern type Box<T>;
         extern fn show<T, R>(&T) -> R where show(&T) -> Box<R>;
         let r = show(&mk());",
    );
    assert_eq!(report.types["r"], "!");
    passes(
        "extern type A; extern fn mk() -> A; extern fn show(&A) -> u16;
         fn f<T>(x: &T) -> u8 where show(&T) -> u8 { 1u8 } let r = f(&mk());",
    );
}

#[test]
fn p9_a_requirement_of_an_impl_is_held_to_the_impl() {
    passes("extern fn show(&u8); struct S<T> { x: T } impl<T> S<T> where show(&T) { fn make() -> u8 { 1u8 } }");
}

// ---- R1 ----------------------------------------------------------------------

#[test]
fn r1_a_rigid_type_deep_in_an_argument_is_an_ordinary_mismatch() {
    // P7-1: the `where` signatures are the candidates for the rigid type
    // itself — `T`, `&T`, `&mut T` (P9-1).
    rejected("extern fn g(u8); fn f<T>(x: T) { g(x) }", Cause::Requirement, &["g(x)"]);
    rejected("extern fn g(&u8); fn f<T>(x: &T) { g(x) }", Cause::Requirement, &["g(x)"]);
    let nested = "extern type Vec<T>; extern fn g(&Vec<u8>); fn f<T>(v: &Vec<T>) { g(v) }";
    rejected(nested, Cause::NotAssignable, &["g(v)"]);
}

// ---- one meaning in several shapes -------------------------------------------

/// Programs that say one thing in different shapes: a literal or a
/// variable, directly or through a reference, a field, a pattern, a
/// container, a `match` arm; as the last expression or by `return`; as a
/// function call or a method call. One group has one verdict, one cause
/// and one type of `r`.
const SAME: &[(&str, &[&str])] = &[
    (
        "a mismatched value, however it reaches the parameter",
        &[
            "extern fn want(u8) -> u8; let r = want(true);",
            "extern fn want(u8) -> u8; let x = true; let r = want(x);",
            "extern fn want(u8) -> u8; let x = true; let p = &x; let r = want(*p);",
            "extern fn want(u8) -> u8; let p = {n: true}; let r = want(p.n);",
            "extern fn want(u8) -> u8; let (x, _) = (true, 1u8); let r = want(x);",
            "extern fn want(u8) -> u8; let r = match true { x => want(x) };",
            "extern fn want(u8) -> u8; let r = match Some(true) { Some(x) => want(x), None => 0 };",
            concat!(VEC!(), " extern fn want(u8) -> u8; let mut v = Vec::new(); v.push(true); let r = want(v.first());"),
            concat!(VEC!(), " extern fn want(u8) -> u8; let mut v = Vec::new(); push(&mut v, true); let r = want(first(&v));"),
        ],
    ),
    (
        "a literal, however it reaches the parameter",
        &[
            "extern fn want(u8) -> u8; let r = want(1);",
            "extern fn want(u8) -> u8; let x = 1; let r = want(x);",
            "extern fn want(u8) -> u8; let x = 1; let p = &x; let r = want(*p);",
            "extern fn want(u8) -> u8; let p = {n: 1}; let r = want(p.n);",
            "extern fn want(u8) -> u8; let (x, _) = (1, true); let r = want(x);",
            "extern fn want(u8) -> u8; let r = match 1 { x => want(x) };",
            "extern fn want(u8) -> u8; let r = match Some(1) { Some(x) => want(x), None => 0 };",
            concat!(VEC!(), " extern fn want(u8) -> u8; let mut v = Vec::new(); v.push(1); let r = want(v.first());"),
            concat!(VEC!(), " extern fn want(u8) -> u8; let mut v = Vec::new(); push(&mut v, 1); let r = want(first(&v));"),
        ],
    ),
    (
        "a mismatched result, as the last expression or returned",
        &[
            "fn f() -> u8 { true }",
            "fn f() -> u8 { return true; }",
        ],
    ),
    (
        "a generalized result, as the last expression or returned",
        &[
            "fn f(x: _) -> _ { (x, x) } let r = f(1u8);",
            "fn f(x: _) -> _ { return (x, x); } let r = f(1u8);",
            "fn f(x: _) -> _ { let p = (x, x); return p; } let r = f(1u8);",
        ],
    ),
    (
        "a closure called at a type its result is not, however it is reached",
        &[
            "let f = |x| x; let r: u8 = f(true);",
            "let f = |x| x; let g = f; let r: u8 = g(true);",
            "let f = |x| x; let (g, _) = (f, 1u8); let r: u8 = g(true);",
            "let f = |x| x; let r: u8 = match f { g => g(true) };",
            "let f = |x| x; let p = {call: f}; let r: u8 = (p.call)(true);",
            concat!(VEC!(), " let mut v = Vec::new(); v.push(|x| x); let r: u8 = (v.first())(true);"),
            concat!(VEC!(), " let f = |x| x; let mut v = Vec::new(); v.push(f); let g = v.first(); let r: u8 = g(true);"),
        ],
    ),
    (
        "a closure, however it is reached",
        &[
            "let f = |x| x; let r = f(1u8);",
            "let f = |x| x; let g = f; let r = g(1u8);",
            "let f = |x| x; let (g, _) = (f, 1u8); let r = g(1u8);",
            "let f = |x| x; let r = match f { g => g(1u8) };",
            "let f = |x| x; let p = {call: f}; let r = (p.call)(1u8);",
            concat!(VEC!(), " let mut v = Vec::new(); v.push(|x| x); let r = (v.first())(1u8);"),
            concat!(VEC!(), " let f = |x| x; let mut v = Vec::new(); v.push(f); let g = v.first(); let r = g(1u8);"),
        ],
    ),
    (
        "a written type, whatever the pattern",
        &[
            "let r: u8 = true;",
            "let (r, _): (u8, bool) = (true, true);",
            "let (_, r): (bool, u8) = (true, true);",
            "let r: u8 = match true { x => x };",
        ],
    ),
    (
        "two element types, by a function call or a method call",
        &[
            concat!(VEC!(), " let mut v = Vec::new(); push(&mut v, 1u8); push(&mut v, true);"),
            concat!(VEC!(), " let mut v = Vec::new(); v.push(1u8); v.push(true);"),
            concat!(VEC!(), " let mut v = Vec::new(); let p = &mut v; p.push(1u8); push(p, true);"),
        ],
    ),
    (
        "a method's result, by a method call or a function call",
        &[
            "struct P { x: u8 } impl P { fn get(self: &P) -> u8 { self.x } } let p = P::{ x: 1 }; let r: bool = p.get();",
            "struct P { x: u8 } impl P { fn get(self: &P) -> u8 { self.x } } let p = P::{ x: 1 }; let r: bool = get(&p);",
        ],
    ),
    (
        "a method, by a method call or a function call",
        &[
            "struct P { x: u8 } impl P { fn get(self: &P) -> u8 { self.x } } let p = P::{ x: 1 }; let r = p.get();",
            "struct P { x: u8 } impl P { fn get(self: &P) -> u8 { self.x } } let p = P::{ x: 1 }; let r = get(&p);",
            "struct P { x: u8 } impl P { fn get(self: &P) -> u8 { self.x } } let p = P::{ x: 1 }; let q = &p; let r = q.get();",
        ],
    ),
];

#[test]
fn one_meaning_has_one_verdict_whatever_its_shape() {
    for (meaning, shapes) in SAME {
        let read = |src: &str| {
            let report = run(src);
            let mut causes: Vec<Cause> = report.rejections.iter().map(|r| r.cause).collect();
            causes.sort_by_key(|cause| format!("{cause:?}"));
            (report.passes(), causes, report.types.get("r").cloned())
        };
        let first = read(shapes[0]);
        for shape in &shapes[1..] {
            assert_eq!(read(shape), first, "{meaning}:\n{}\n{shape}", shapes[0]);
        }
    }
}

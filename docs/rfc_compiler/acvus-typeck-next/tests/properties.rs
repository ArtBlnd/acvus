//! The global invariants of §2.2 as properties over programs.
//!
//! G3: the verdict, the types and every rejection's place and inputs are
//! the same under any order of the statements of a block and any order of
//! taking the steps whose dependencies are settled.
//! G2: no property is settled twice and no rule chooses twice.

use acvus_typeck_next::{Report, check, check_with};

const DECLS: &str = "
extern type Vec<T>;
extern fn Vec::new<T>() -> Vec<T>;
extern fn push<T>(&mut Vec<T>, T);
extern fn first<T>(&mut Vec<T>) -> T;
extern conv fn as_slice<T>(&Vec<T>) -> &[T];
extern fn g(&[u8]);
extern fn h(&Vec<u8>);
extern fn id<T>(T) -> T;
extern fn add(u8, u8) -> u8;
extern fn add(u16, u16) -> u16;
extern fn len(&Vec<u8>) -> u32;
extern fn len(&[u8]) -> u32;
extern fn peel<T>(&Option<T>) -> T;
extern fn pick(&mut u8) -> u8;
extern fn pick(&u8) -> u16;
extern type Handle<; B>;
extern fn open<; B>(u8) -> Handle<; B>;
extern fn fill(&mut [u8]);
extern fn make() -> Vec<u8>;
extern type Point;
extern conv fn point({f: u8}) -> Point;
extern fn want(Point);
extern type Callback;
extern conv fn boxed(Fn(u8) -> u8) -> Callback;
extern fn call(Callback);
extern fn mkb() -> Vec<bool>;
extern fn same<T>(&Vec<T>, &Vec<T>) -> T;
extern conv fn widen(&Vec<bool>) -> &Vec<u8>;
context c: bool;
";

/// Statements over the variables `a`, `b`, `d`, `e`, each of which is
/// declared once before them.
const POOL: [&str; 79] = [
    "a = 1u8;",
    "a = 2u16;",
    "a = 3;",
    "b = a;",
    "d = b;",
    "a = d;",
    "b = Some(a);",
    "d = Some(b);",
    "e = Vec::new();",
    "e.push(a);",
    "e.push(1u8);",
    "b = e.first();",
    "g(&e);",
    "h(&e);",
    "g(&e as _);",
    "d = id(a);",
    "b = a + 1;",
    "d = a + b;",
    "d = len(&e);",
    "a = if @c { b } else { d };",
    "b = &a;",
    "d = &mut a;",
    "b = if @c { &mut a } else { &d };",
    "d = (a, b);",
    "b = |x| x;",
    "d = b(a);",
    "b = |x| a = x;",
    "d = peel(&b);",
    "e = [a; 2];",
    "a = b.f;",
    "d = pick(&mut a);",
    "d = pick(&a);",
    "b = d?;",
    "d = {f: a, g: b};",
    "e = if @c { Some(a) } else { None };",
    "{ let h = open(1); d = Some(h); };",
    "b = |x| e.push(x);",
    "b(a);",
    "d = a as _;",
    "fill(&mut e);",
    "a = Some(a as _);",
    "b = b.first();",
    "d = b(b);",
    "a = [0; 4];",
    // A target connection before, and after, the merge that gives its
    // target a written head.
    "e = make();",
    "e.push(1);",
    "e.push(2u16);",
    "push(&mut e, a);",
    "push(&mut e, 3);",
    "h(&e);",
    "a = match b { Some(x) => x, None => a };",
    "d = match e { Some(y) => y, _ => 1u8 };",
    "d = while @c { a = b; };",
    // A coercion before a declared conversion (B2-2).
    "want(d);",
    "want({f: a, g: b});",
    "call(b);",
    "call(|x| x);",
    // Closures that call one another (P5), whichever is placed first.
    "b = |x| { d(x); x };",
    "d = |y| b(y);",
    "d = |y| { b(y); b((y, y)); y };",
    // `as _` below the root (B4), a closure through a container and
    // through a `match` arm (P1-1, §1.2), a written type on a pattern.
    "d = first(&mut (e as _));",
    "e.push(b);",
    "d = (e.first())(a);",
    "d = match b { f => f(a) };",
    "{ let (p, q): (u8, _) = (a, b); d = q; };",
    // A lambda three layers deep, applied to what it returned.
    "b = |n| |f| |x| n(f)(x);",
    "d = |f| |x| x;",
    "a = b(d);",
    "d = b(a);",
    "e = a(1u8)(2u8);",
    // One type parameter that two arguments share, beside a conversion.
    "d = mkb();",
    "a = same(&e, &d);",
    "a = same(&d, &e);",
    // A closure reached through a parameter, a value behind two
    // references, a reference to a value, a write through a reference,
    // a method of any type.
    "d = |f, y| f(y);",
    "d(b, a);",
    "d = (&&a).f;",
    "b = &(|x| x);",
    "*b = a;",
    "d = a.id();",
];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: usize) -> usize {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as usize) % below
    }
}

fn program(seed: u64) -> String {
    let mut rng = Lcg(seed);
    let count = 2 + rng.next(5);
    let statements: Vec<&str> = (0..count).map(|_| POOL[rng.next(POOL.len())]).collect();
    format!("{DECLS}let a; let b; let d; let e;\n{}", statements.join("\n"))
}

/// What G3 says stays the same; closure and brand numbers are names the
/// order of creation gives, not part of a type.
fn observed(report: &Report) -> (bool, Vec<String>, Vec<String>) {
    let strip = |text: &str| {
        let mut out = String::new();
        let mut rest = text;
        while let Some(at) = rest.find('#') {
            out.push_str(&rest[..at]);
            rest = rest[at + 1..].trim_start_matches(|c: char| c.is_ascii_digit());
        }
        out + rest
    };
    let signatures = report.signatures.iter().map(|(name, sig)| format!("fn {name}: {}", strip(sig)));
    let types = report.types.iter().map(|(name, ty)| format!("{name}: {}", strip(ty))).chain(signatures).collect();
    let rejections = report.rejections.iter().map(|r| strip(&r.to_string())).collect();
    (report.passes(), types, rejections)
}

/// A check that stops at a broken invariant (an `assert!` of the model)
/// says which program broke it.
fn checked(src: &str, order: Option<u64>) -> Report {
    let outcome = std::panic::catch_unwind(|| check_with(src, order));
    match outcome {
        Ok(report) => report.unwrap_or_else(|e| panic!("{e}\n{src}")),
        Err(_) => panic!("the check stopped under order {order:?}:\n{src}"),
    }
}

fn assert_order_independent(src: &str, orders: u64) {
    let base = checked(src, None);
    assert!(base.most_settled <= 1, "G2: something was settled {} times\n{src}", base.most_settled);
    for order in 1..=orders {
        let other = checked(src, Some(order));
        assert!(other.most_settled <= 1, "G2 under order {order}\n{src}");
        assert_eq!(observed(&base), observed(&other), "G3 under order {order}\n{src}");
    }
}

#[test]
fn generated_programs_do_not_depend_on_the_order() {
    // `ACVUS_PROPERTY_PROGRAMS` widens the search, and
    // `ACVUS_PROPERTY_FIRST` moves where it starts.
    let number = |name: &str| std::env::var(name).ok().and_then(|n| n.parse::<u64>().ok());
    let first = number("ACVUS_PROPERTY_FIRST").unwrap_or(0);
    let programs = number("ACVUS_PROPERTY_PROGRAMS").unwrap_or(400);
    for seed in first..first + programs {
        assert_order_independent(&program(seed), 12);
    }
}

/// The programs of §8, as `tests/section8.rs` writes them.
const TABLE: [&str; 12] = [
    "context x: u8; context y: u8; let r = if @c { &mut @x } else { &@y };",
    "extern fn make() -> Vec<u8>; let x = if @c { Vec::new() } else { make() };",
    "let mut a = [0; 4]; fill(&mut a);",
    "context p: (Vec<u8>, u16); let (x, _) = @p; g(&x);",
    "let a; g(&a); h(&a);",
    "let a; h(&a); g(&a as _);",
    "let mut x; x = Some(x as _);",
    "let x; x = peel(&x);",
    "let x; x = &x; x.f;",
    "let mut hs = Vec::new(); let add = |h| hs.push(h); add(|x| x + 1u8); let h = hs.first(); h(2u8);",
    "let mk = |k| |x| (k, x); let f = mk(1u8); let a = f(2u16); let b = f(true);",
    "let mut last = None; let rem = |x| last = Some(x); rem(1u8); rem(1u16);",
];

#[test]
fn the_programs_of_the_table_do_not_depend_on_the_order() {
    for program in TABLE {
        assert_order_independent(&format!("{DECLS}{program}"), 64);
    }
    for program in [
        "extern fn clone<T>(&T) -> T; let x; x = x.clone();",
        "extern fn sub(u8, u8) -> u8; fn f(n: u8) -> Result<u8, _> { let v = f(n - 1)?; Ok(v) }",
        "fn id() -> _ { |x| x }",
        "let w = |g| g(g); w(w);",
        "struct Holder<T> { r: &mut T } impl<T> Holder<T> { fn set(self: &mut Holder<T>, x: T) { self.r = &x; } }",
        "extern type Vec<T>; extern fn push<T>(&mut Vec<T>, T); context v: Vec<u8>; let a; push(&mut @v, a);",
        "extern type Vec<T>; extern fn push<T>(&mut Vec<T>, T); extern fn make() -> Vec<u8>; let mut v = make(); v.push(1);",
    ] {
        assert_order_independent(program, 64);
    }
}

/// Programs the wider search once found to depend on the order.
const FOUND: [&str; 27] = [
    // The conversion of `{f: a, g: b}` was judged under S9-2 over the
    // settled constructors only, so `a` read as open or as `Option`
    // according to whether its class had been settled yet.
    "let a; let b; let d; let e;
     d = id(a); b = |x| e.push(x); e = [a; 2]; want({f: a, g: b}); d = Some(b);",
    // Whether a vertex is a type vertex was asked of the name it was
    // created under, so a field merged with `a` asked for a type or did
    // not according to which of the two the merge kept.
    "let a; let b; let d; let e;
     d = b(a); want({f: a, g: b}); b = a; d = pick(&mut a);",
    // The parameter and result vertices of a callee were named after the
    // call of it that was read first.
    "let a; let b; let d; let e;
     d = b(b); b(a); a = Some(a as _); d = peel(&b); d = b; b = Some(a);",
    // `x`, with the head `Fn`, passed to the shared `x` of its own
    // closure: the connection was not read as one that may place a call,
    // and S8 after it was, though nothing under it can be a scheme — so
    // `x` was decided or waited for itself by which came first.
    "let a; let b; let d; let e;
     e = make(); b = |x| { d(x); x }; a = if @c { b } else { d }; b(a);",
    // Every rule that could place a call within a closure was read as
    // able to merge the parameters of every instance there was, so what
    // waited for what followed which instances had been made by then.
    "let a; let b; let d; let e;
     b = |x| e.push(x); b = |x| a = x; d = b(b); d = match e { Some(y) => y, _ => 1u8 };
     d = pick(&a); d = while @c { a = b; };",
    // A connection that waited for its target read its argument's
    // constructor without waiting for it, so `a` was a scheme or not by
    // whether `f(a)` had been connected yet.
    "let a; let b; let d; let e;
     h(&e); d = match b { f => f(a) }; d = |y| { b(y); b((y, y)); y }; push(&mut e, a); b = |x| { d(x); x };",
    // A call within a group shown already was not read as recording on
    // the instance it shares, so `x` was decided before or after the
    // second call of `b` gave it `(y, y)`.
    "let a; let b; let d; let e;
     call(b); b = |x| { d(x); x }; d = |y| { b(y); b((y, y)); y };",
    "let a; let b; let d; let e;
     a = if @c { b } else { d }; e.push(1u8); b = a; d = |y| { b(y); b((y, y)); y };
     d = |y| { b(y); b((y, y)); y }; e = if @c { Some(a) } else { None };",
    "let a; let b; let d; let e;
     d = pick(&a); d = a + b; a = if @c { b } else { d }; b = a + 1; b = |x| { d(x); x };
     d = |y| { b(y); b((y, y)); y };",
    // Where a constructor was settled at a stall, the connections that
    // read it were made at once, without waiting for the rules that
    // could still write a head on their target: `d = q` saw the head
    // `Fn` on `d` or did not by its place among them.
    "let a; let b; let d; let e;
     b = if @c { &mut a } else { &d }; want(d); d = |y| b(y); d = b(a); h(&e);
     { let (p, q): (u8, _) = (a, b); d = q; };",
    "let a; let b; let d; let e;
     d = |y| { b(y); b((y, y)); y }; d = a + b; d = |y| b(y); a = Some(a as _);
     { let (p, q): (u8, _) = (a, b); d = q; }; b = if @c { &mut a } else { &d };",
    // Two lambdas of different arities passed to one type vertex: the
    // first to be connected wrote its head `Fn`, and the other was held
    // against it.
    "let a; let b; let d; let e;
     d = |y| { b(y); b((y, y)); y }; fill(&mut e); a = same(&d, &e); e.push(1); d = |f, y| f(y);",
    // A callee made one with a type vertex only at a stall: the closure
    // that calls it was instantiated before or after its class was read
    // as having no constructor.
    "let a; let b; let d; let e;
     a = same(&e, &d); b = d?; d = |y| b(y);",
    "let a; let b; let d; let e;
     d = first(&mut (e as _)); b = e.first(); call(b); d = id(a); b = |x| { d(x); x };",
    "let a; let b; let d; let e;
     d = b(b); d = |f, y| f(y); b = a + 1; a = if @c { b } else { d }; d = (&&a).f; b = |x| a = x;",
    // The arity of a scheme was read off the lambda of its class met
    // first.
    "let a; let b; let d; let e;
     b = |x| x; a = if @c { b } else { d }; d = |f, y| f(y); e = [a; 2]; a = b(d);",
    // A vertex made a type vertex by S9-1 after a lambda was passed to
    // it was rejected as a type holding a scheme, and what else read the
    // lambda's class saw a scheme or did not by which came first.
    "let a; let b; let d; let e;
     d = Some(b); b = e.first(); a = b.f; b = d?; b = |x| a = x;",
    // The head `Fn` such a vertex gets named the lambda that was met
    // first as its only source.
    "let a; let b; let d; let e;
     b = |x| x; e = Vec::new(); d = Some(b); b = e.first(); b = |x| a = x; push(&mut e, 3);",
    // A value connected to such a vertex before S9-1 made it stayed a
    // general lower bound of a vertex with a written head, and one
    // connected after was held against the head.
    "let a; let b; let d; let e;
     d = |f| |x| x; b = d?; want({f: a, g: b}); d = {f: a, g: b}; a = 3; d = b;",
    "let a; let b; let d; let e;
     b = Some(a); a = d; a = if @c { b } else { d }; b = |x| { d(x); x }; b = d?;",
    // Three lambdas passed to one type vertex: the written head named
    // the first of each arity as its source, and of two heads that
    // differ the one written first was the one read.
    "let a; let b; let d; let e;
     b = if @c { &mut a } else { &d }; d = match b { f => f(a) }; d = |y| { b(y); b((y, y)); y };
     e = a(1u8)(2u8); d = |f, y| f(y); d = a as _;",
    // A vertex on a cycle that closed later: decided before the cycle
    // closed it was rejected for its lower bounds, decided after it was
    // not. S6 now decides it the same either way.
    "let a; let b; let d; let e;
     b = |x| a = x; d = &mut a; d = |f, y| f(y); a = b(d); *b = a;",
    // The same of the types: what S8 had unfolded along the cycle by the
    // time it closed.
    "let a; let b; let d; let e;
     b = &a; want({f: a, g: b}); d = Some(b); d(b, a); b = if @c { &mut a } else { &d }; a = 1u8;",
    // `e` merged with a `Vec` and with a slice: of its two written heads
    // the one merged first was read as its head.
    "let a; let b; let d; let e;
     e = a(1u8)(2u8); push(&mut e, a); fill(&mut e);",
    // The grade of `&mut a` did not say it could merge `a`, which the
    // conversion after it does: `a` was decided before or after.
    "let a; let b; let d; let e;
     d = &mut a; e = a(1u8)(2u8); b = a; a = same(&e, &d); d = |f, y| f(y); a = b(d);",
    // Every class a rule could record on was read as one it could unite
    // with every other, so which closure could come to `a` followed
    // which children there were by then.
    "let a; let b; let d; let e;
     want({f: a, g: b}); a = if @c { b } else { d }; d = b(a); b = e.first(); b = |x| a = x; d = pick(&mut a);",
    // `y`, a parameter and so a type vertex, was read as able to hold a
    // closure once its target had a head `Fn`: the rule that passes it
    // on came to be one that could record on `b`'s result, late.
    "let a; let b; let d; let e;
     *b = a; a = b(d); d = |f, y| f(y); d(b, a); want({f: a, g: b});",
];

/// The same over the declarations of the third audit.
const FOUND_STATEMENTS: [&str; 6] = [
    // A connection of what is no scheme waited to learn whether its
    // target stays a scheme vertex, or did not, by whether the closure
    // that writes `a` had been instantiated.
    "each(&e, |m6| a = *m6); b = match @o { Some(n7) => n7, None => a }; b = E::A(a);",
    // The result of `(a, d) as _` was read as able to hold the closure
    // that captures `a`.
    "d = open(1); b = (|n6| n6) as _; d = |n4| |n5| (n4, n5, a); b = (*e.peek())(a); b = a; b = (a, d) as _;",
    // One requirement that two calls have, each as its own declaration
    // writes it: both were rejected for the text of the call checked first.
    "d = show(&b); set(&mut d, E::B); d = open(1); b = Some(a); pr(a);",
    // A scheme by its class whose decision failed: the connection that
    // asks for its arity waited for nothing and was never made.
    "d = b; b = (|n6| n6) as _; b = d.peek(); b.f = 1u8;",
    "b(d); d = b as _; d = rd(&a); b = mkc(1);",
    // The same as the last of `FOUND`, with `n3` for `y`.
    "a = d; b = (*e.peek())(a); b(d); d = |n3| b(n3); pr(a);",
];

/// One more of them, with the same cause as the two before it in `FOUND`.
/// Two closures that call each other are each put under an `Fn` head
/// whose parameter is that head again, and every unfolding of it places
/// them once more: the program takes some thousand steps, so it is read
/// under fewer orders.
const FOUND_LONG: &str = "let a; let b; let d; let e;
     d = |y| b(y); b(a); d = |y| { b(y); b((y, y)); y }; g(&e); a = if @c { b } else { d }; b(a);";

#[test]
fn the_programs_once_found_to_depend_on_the_order_do_not() {
    for program in FOUND {
        assert_order_independent(&format!("{DECLS}{program}"), 64);
    }
    assert_order_independent(&format!("{DECLS}{FOUND_LONG}"), 4);
    for program in FOUND_STATEMENTS {
        assert_order_independent(&format!("{STATEMENT_DECLS}let a; let b; let d; let e;\n{program}"), 64);
    }
}

/// G1: a type that returns itself through `as _` — `T = Fn(a) -> T'`
/// with `T'` fed by `T` — was unfolded pair by pair without end.
#[test]
fn a_cycle_through_as_ends() {
    let program = "let a; let b; let d; let e;
        d = (&&a).f; d = first(&mut (e as _)); e = Vec::new(); d = (e.first())(a); a = 1u8;";
    assert_order_independent(&format!("{DECLS}{program}"), 16);
    assert!(!check(&format!("{DECLS}{program}")).expect("parses").passes());
}

#[test]
fn the_generated_programs_cover_both_verdicts() {
    let verdicts: Vec<bool> =
        (0..400).map(|seed| check(&program(seed)).expect("parses").passes()).collect();
    let passing = verdicts.iter().filter(|v| **v).count();
    assert!(passing > 40 && passing < 360, "{passing} of 400 pass");
}

// ---- the pools of the third audit ------------------------------------------------

/// Declarations for `STATEMENTS`: generic functions, requirements,
/// conversions, methods of a struct, functions with `_`.
const STATEMENT_DECLS: &str = "\
    extern type Vec<T>; \
    extern fn Vec::new<T>() -> Vec<T>; \
    extern fn push<T>(&mut Vec<T>, T); \
    extern fn first<T>(&Vec<T>) -> T; \
    extern fn get<T>(&Vec<T>, u32) -> Option<&T>; \
    extern conv fn as_slice<T>(&Vec<T>) -> &[T]; \
    extern fn sum(&[u8]) -> u8; \
    extern fn len<T>(&[T]) -> u32; \
    extern fn len(&str) -> u32; \
    extern fn add(u8, u8) -> u8; \
    extern fn add(u16, u16) -> u16; \
    extern fn eq(u8, u8) -> bool; \
    extern fn inc(&mut u8); \
    extern fn rd(&u8) -> u8; \
    extern fn set<T>(&mut T, T); \
    extern fn take<T>(&mut Option<T>) -> Option<T>; \
    extern fn show(&u8) -> String; \
    extern fn show(&bool) -> String; \
    extern fn show<U>(&Option<U>) -> String where show(&U) -> String; \
    extern fn pr<T>(T) where show(&T) -> String; \
    enum E { A(u8), B } \
    enum Er { Bad } \
    extern fn parse(&str) -> Result<u8, Er>; \
    extern fn chk(u8) -> Result<u8, u16>; \
    extern type Handle<; B>; \
    extern fn open<; B>(u8) -> Handle<; B>; \
    extern fn close<; B>(Handle<; B>); \
    extern fn map<T, U>(Option<T>, Fn(T) -> U) -> Option<U>; \
    extern fn each<T>(&Vec<T>, Fn(&T)); \
    struct P { x: u8, y: u8 } \
    impl P { fn new() -> P { P::{ x: 0, y: 0 } } \
    fn total(self: &P) -> u8 { self.x + self.y } \
    fn setx(self: &mut P, v: u8) { self.x = v; } } \
    struct W<T> { v: T } \
    impl<T> W<T> { fn peek(self: &W<T>) -> &T { &self.v } \
    fn put(self: &mut W<T>, v: T) { self.v = v; } \
    fn into(self: W<T>) -> T { self.v } } \
    fn idf(x: _) -> _ { x } \
    fn wrap(x: _) -> _ { Some(x) } \
    fn mkc(k: u8) -> _ { |x| x + k } \
    fn app(f: _, x: _) -> _ { f(x) } \
    context c: bool; \
    context o: Option<u8>; \
";

/// Statements over `a`, `b`, `d`, `e`, of which a program takes two to
/// six, each once.
const STATEMENTS: [&str; 107] = [
    "a = 1;",
    "a = 2u8;",
    "a = true;",
    "b = a;",
    "d = b;",
    "a = d;",
    "e = (a, b);",
    "b = Some(a);",
    "d = None;",
    "e = Vec::new();",
    "e.push(a);",
    "e.push(1);",
    "b = e.first();",
    "d = sum(&e);",
    "d = len(&e);",
    "d = len(&e as _);",
    "b = e.get(0);",
    "d = a + b;",
    "b = a + 1;",
    "d = a == 1;",
    "inc(&mut a);",
    "d = rd(&a);",
    "set(&mut a, b);",
    "set(&mut b, Some(a));",
    "d = take(&mut b);",
    "pr(a);",
    "pr(b);",
    "pr(Some(a));",
    "d = a.show();",
    "d = show(&b);",
    "b = E::A(a);",
    "d = E::B;",
    "a = match b { E::A(m1) => m1, E::B => 0 };",
    "d = if @c { E::A(1) } else { E::B };",
    "set(&mut d, E::B);",
    "b = parse(\"1\");",
    "a = b?;",
    "a = chk(a)?;",
    "d = match b { Ok(m2) => m2, Err(m3) => 0 };",
    "b = Ok(a);",
    "b = Err(a);",
    "d = open(1);",
    "close(d);",
    "{ let h1 = open(2); b = Some(h1); };",
    "{ let h2 = open(3); close(h2); };",
    "b = |h3| close(h3);",
    "b(d);",
    "b = map(d, |m4| m4 + 1);",
    "d = map(@o, |m5| (m5, a));",
    "each(&e, |m6| a = *m6);",
    "each(&e, |m7| b = rd(m7));",
    "d = P::new();",
    "a = d.total();",
    "d.setx(a);",
    "b = &d;",
    "a = b.total();",
    "b = &mut d;",
    "b.setx(1);",
    "d = W::{ v: a };",
    "b = d.peek();",
    "d.put(a);",
    "a = d.into();",
    "e = W::{ v: |m8| m8 };",
    "b = (*e.peek())(a);",
    "b = idf(a);",
    "d = idf(|m9| m9);",
    "b = d(a);",
    "d = wrap(a);",
    "b = mkc(1);",
    "a = b(2);",
    "d = app(b, a);",
    "d = app(|n1| (n1, a), 1u8);",
    "b = |n2| a = n2;",
    "b(1u8);",
    "b(d);",
    "d = |n3| b(n3);",
    "d = |n4| |n5| (n4, n5, a);",
    "e = d(1u8)(true);",
    "b = {f: a, g: d};",
    "a = b.f;",
    "b.f = 1u8;",
    "inc(&mut b.f);",
    "d = &b.f;",
    "e = {f: 1};",
    "inc(&mut e.f);",
    "b = &a;",
    "d = &mut a;",
    "*d = 1u8;",
    "a = *b;",
    "b = if @c { &mut a } else { &d };",
    "d = &&a;",
    "a = **d;",
    "d = a as _;",
    "b = (a, d) as _;",
    "e = Some(a as _);",
    "d = b as _;",
    "b = (|n6| n6) as _;",
    "b = match @o { Some(n7) => n7, None => a };",
    "d = match e { (n8, n9) => n8 };",
    "a = match d { Some(p1) => p1, None => 1 };",
    "d = [a; 2];",
    "b = sum(&d);",
    "d = loop { a = 1u8; };",
    "d = while @c { a = b; };",
    "e = |p2, p3| set(p2, p3);",
    "e(&mut a, b);",
    "e(&mut d, 1u8);",
];

/// Declarations for the generated functions.
const FUNCTION_DECLS: &str = "\
    extern type Vec<T>; \
    extern fn Vec::new<T>() -> Vec<T>; \
    extern fn push<T>(&mut Vec<T>, T); \
    extern fn first<T>(&Vec<T>) -> T; \
    extern conv fn as_slice<T>(&Vec<T>) -> &[T]; \
    extern fn sum(&[u8]) -> u8; \
    extern fn add(u8, u8) -> u8; \
    extern fn add(u16, u16) -> u16; \
    extern fn sub(u8, u8) -> u8; \
    extern fn eq(u8, u8) -> bool; \
    extern fn inc(&mut u8); \
    extern fn show(&u8) -> String; \
    extern fn show(&bool) -> String; \
    extern fn show<U>(&Option<U>) -> String where show(&U) -> String; \
    enum Er { Bad } \
    enum Fr { Worse } \
    extern fn parse(&str) -> Result<u8, Er>; \
    extern fn chk(u8) -> Result<u8, Fr>; \
    extern fn raw(u8) -> Result<u8, u16>; \
    context c: bool; \
    struct W<T> { v: T } \
";

/// Signatures of functions `f0`..`f3` over the parameters `p` and `q`:
/// with `_`, with type parameters, with requirements.
const SIGNATURES: [&str; 16] = [
    "(p: _, q: _) -> _",
    "(p: u8, q: _) -> _",
    "(p: _, q: u8) -> _",
    "(p: u8, q: u8) -> _",
    "(p: _, q: _) -> Result<u8, _>",
    "(p: u8, q: u8) -> Result<u8, _>",
    "(p: &_, q: _) -> _",
    "(p: Option<_>, q: _) -> _",
    "(p: _, q: _) -> Option<_>",
    "<T>(p: T, q: u8) -> _",
    "<T>(p: T, q: T) -> _ where show(&T) -> String",
    "<T>(p: &T, q: _) -> _ where show(&T) -> String",
    "(p: u8, q: u8) -> u8",
    "(p: Fn(u8) -> _, q: u8) -> _",
    "(p: &mut _, q: _)",
    "(p: _, q: _) -> (_, _)",
];

/// Bodies for them; `F0`..`F3` stand for the functions of the program,
/// so that they call one another and themselves.
const BODIES: [&str; 45] = [
    "p",
    "q",
    "(p, q)",
    "p + q",
    "p + 1",
    "if p == q { p } else { q }",
    "if @c { p } else { q }",
    "Some(p)",
    "None",
    "|x| (x, p)",
    "|x| x + p",
    "|x| q",
    "p(q)",
    "p(1u8)",
    "*p",
    "show(&p)",
    "p.show()",
    "show(p)",
    "F0(p, q)",
    "F1(q, p)",
    "F2(p, p)",
    "F3(q, 1u8)",
    "if @c { p } else { F0(p, q) }",
    "if @c { q } else { F1(p, q) }",
    "if p == 0 { 1 } else { F2(p - 1, q) }",
    "{ let v = F0(p, q)?; Ok(v) }",
    "{ let v = F1(p, q)?; Ok(v) }",
    "{ let v = parse(\"1\")?; Ok(v) }",
    "{ let v = chk(p)?; let w = F2(v, q)?; Ok(w) }",
    "{ let v = raw(p)?; Ok(v) }",
    "Ok(p)",
    "Ok(F3(p, q)?)",
    "{ let g = |x| F0(x, q); g(p) }",
    "{ let g = F1(p, q); g }",
    "{ let g = |x| x; (g(p), g(q)) }",
    "{ *p = q; }",
    "{ inc(p); }",
    "{ let mut v = Vec::new(); v.push(p); v }",
    "{ let mut v = Vec::new(); v.push(p); v.push(q); sum(&v) }",
    "loop {}",
    "{ return p; }",
    "{ if @c { return p; } else { }; q }",
    "match p { Some(x) => x, None => q }",
    "W::{ v: p }",
    "{ let w = W::{ v: p }; w }",
];

/// Calls of them from the script.
const CALLS: [&str; 10] = [
    "let r0 = F0(1u8, 2u8);",
    "let r1 = F1(1, 2);",
    "let r2 = F2(true, 1u8);",
    "let r3 = F3(1u8, |x| x);",
    "let r4 = F0(&1u8, 2);",
    "let r5 = F1(Some(1u8), 2u8);",
    "let r6 = F2(|x| x, 1u8);",
    "let r7 = F3(1u8, 1u8)(2u8);",
    "let mut m = 1; F0(&mut m, 2u8);",
    "let r8 = F1(F2(1u8, 2u8), 3u8);",
];

/// `count` of `0..below`, each once.
fn sample(rng: &mut Lcg, below: usize, count: usize) -> Vec<usize> {
    let mut left: Vec<usize> = (0..below).collect();
    (0..count.min(below)).map(|_| left.swap_remove(rng.next(left.len()))).collect()
}

fn statement_program(seed: u64) -> String {
    let mut rng = Lcg(seed);
    let count = 2 + rng.next(5);
    let statements: Vec<&str> = sample(&mut rng, STATEMENTS.len(), count).into_iter().map(|i| STATEMENTS[i]).collect();
    format!("{STATEMENT_DECLS}let a; let b; let d; let e;\n{}", statements.join("\n"))
}

fn function_program(seed: u64) -> String {
    let mut rng = Lcg(seed);
    let count = 1 + rng.next(4);
    let mut text = String::new();
    for i in 0..count {
        let (sig, body) = (SIGNATURES[rng.next(SIGNATURES.len())], BODIES[rng.next(BODIES.len())]);
        let body = if body.starts_with('{') { body.to_string() } else { format!("{{ {body} }}") };
        text.push_str(&format!("fn f{i}{sig} {body}\n"));
    }
    let calls = rng.next(3);
    for i in sample(&mut rng, CALLS.len(), calls) {
        text.push_str(CALLS[i]);
        text.push('\n');
    }
    for k in 0..4 {
        text = text.replace(&format!("F{k}"), &format!("f{}", k % count));
    }
    format!("{FUNCTION_DECLS}{text}")
}

fn range() -> std::ops::Range<u64> {
    let number = |name: &str| std::env::var(name).ok().and_then(|n| n.parse::<u64>().ok());
    let first = number("ACVUS_PROPERTY_FIRST").unwrap_or(0);
    first..first + number("ACVUS_PROPERTY_PROGRAMS").unwrap_or(400)
}

#[test]
fn generated_statements_of_the_audit_do_not_depend_on_the_order() {
    for seed in range() {
        assert_order_independent(&statement_program(seed), 8);
    }
}

#[test]
fn generated_functions_do_not_depend_on_the_order() {
    for seed in range() {
        assert_order_independent(&function_program(seed), 8);
    }
}

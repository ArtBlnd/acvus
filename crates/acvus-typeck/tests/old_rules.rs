//! The programs of the rules list the model before this one was held to, as
//! far as this model has what to draw them with, each beside what that list
//! expected.
//!
//! Three give something else, and are held to what they give:
//!
//! - `6`, `61`: a literal that is one class with a parameter, or is chosen
//!   with one, takes its default where it is written, and the parameter is
//!   that type. The old list had each use decide it. This is a rule that was
//!   changed.
//! - `63`: a written type that a call does not give is of the class that is
//!   refused. Whoever draws a written type makes it a vertex of its own, so
//!   nothing else that names the type is of that class.
//!
//! What the old list has and this does not draw: a function that is a value
//! (passed, returned, stored, called through a parameter), `as _`, a join that
//! each use of a lambda makes for itself, and which vertex each type of a
//! conflict came from.

use acvus_typeck::ClassId;
use acvus_typeck::type_model::{
    Constructor, Exact, Indexed, IntRange, Mutability, Scalar, ScopeId, Typing,
};
use acvus_utils::{Interner, QualifiedRef};

fn sc(t: &mut Typing, s: Scalar) -> ClassId {
    t.value(Exact::Scalar(s), Vec::new())
}
fn lit(t: &mut Typing) -> ClassId {
    t.integer(IntRange::for_signed(1))
}
fn rf(t: &mut Typing, m: Mutability, of: ClassId) -> ClassId {
    t.value(Indexed::Ref(m), vec![of])
}
fn f1(t: &mut Typing, p: Scalar, r: Scalar) -> ClassId {
    let (p, r) = (sc(t, p), sc(t, r));
    t.candidate(&[p], r)
}
fn op2(t: &mut Typing, of: Scalar) -> ClassId {
    let ty = sc(t, of);
    t.candidate(&[ty, ty], ty)
}
fn show(t: &mut Typing, id: ClassId) -> String {
    let Some((v, parts)) = t.quotient(id) else {
        return "_".into();
    };
    let Some(c) = v.constructor() else {
        return format!(
            "REFUSED{:?}",
            v.refusals()
                .iter()
                .map(|r| format!("{r:?}")
                    .split(['(', ' ', '{'])
                    .next()
                    .unwrap()
                    .to_string())
                .collect::<Vec<_>>()
        );
    };
    let parts = parts.to_vec();
    let parts: Vec<String> = parts.into_iter().map(|p| show(t, p)).collect();
    match c {
        Constructor::Exact(Exact::Scalar(s)) => format!("{s:?}").to_lowercase(),
        Constructor::Indexed(Indexed::Ref(Mutability::Shared)) => format!("&{}", parts[0]),
        Constructor::Indexed(Indexed::Ref(Mutability::Mut)) => format!("&mut {}", parts[0]),
        Constructor::Exact(Exact::Struct(_)) => format!("Vec<{}>", parts.join(",")),
        Constructor::Exact(Exact::Brand(_)) => "brand".into(),
        other => format!("{other:?}<{}>", parts.join(",")),
    }
}
/// Holds one program to what it gives now, and prints it beside what the old
/// list expected of it.
fn row(n: &str, program: &str, expected: &str, got: String) {
    // The programs that are known to give something else than the old list
    // expected, with what they give: see the head of this file.
    let now = match n {
        "63" => r#"r=REFUSED["Mismatch"]"#,
        "61" => r#"acc=i32 arg=REFUSED["NotWanted"]"#,
        "6" => r#"i32, i32 (arg u8: REFUSED["NotWanted"])"#,
        _ => expected,
    };
    let verdict = if got == expected { "same" } else { "differs" };
    println!("{n:>3} | {verdict:7} | {program:62} | old: {expected:22} | now: {got}");
    assert_eq!(got, now, "{n}: {program}");
}

#[test]
fn old_rules() {
    use Scalar::{I32, I64, Str, U8, U64};
    // 2
    {
        let mut t = Typing::default();
        let adds = [op2(&mut t, U8), op2(&mut t, I32)];
        let take = f1(&mut t, U8, Scalar::Unit);
        let z = lit(&mut t);
        let (y, a) = (t.variable(), lit(&mut t));
        let f = t.candidate_class();
        t.apply_in(f, &adds, &[a, a]);
        t.candidate_of(f, &[y], y);
        let r = t.apply(&[f], &[z]);
        t.apply(&[take], &[r]);
        t.solve();
        row(
            "2",
            "let z = 0; f = |y| {a=1; a+a; y}; r = f(z); take_u8(r)",
            "z=u8",
            format!("z={}", show(&mut t, z)),
        );
    }
    // identity lambda applied to a literal whose result is written
    {
        let mut t = Typing::default();
        let x = t.variable();
        let f = t.candidate_class();
        t.candidate_of(f, &[x], x);
        let one = lit(&mut t);
        let r = t.apply(&[f], &[one]);
        let w = sc(&mut t, U8);
        t.identity(r, w);
        t.solve();
        row(
            "2'",
            "let f = |x| x; let r: u8 = f(1)",
            "r=u8 1=u8",
            format!("r={} 1={}", show(&mut t, w), show(&mut t, one)),
        );
    }
    // 21
    {
        let mut t = Typing::default();
        let (a, b, c, d) = (
            sc(&mut t, I32),
            sc(&mut t, I64),
            sc(&mut t, U8),
            sc(&mut t, U64),
        );
        let u = sc(&mut t, Scalar::Unit);
        let hs = [t.candidate(&[a, b], u), t.candidate(&[c, d], u)];
        let n = lit(&mut t);
        let big = t.integer(IntRange::for_signed(9223372036854775807));
        t.apply(&hs, &[n, big]);
        t.solve();
        row(
            "21",
            "let n = 1; h(n, 9223372036854775807)  h(i32,i64)/h(u8,u64)",
            "n=i32 big=i64",
            format!("n={} big={}", show(&mut t, n), show(&mut t, big)),
        );
    }
    // 23
    {
        let mut t = Typing::default();
        let adds = [op2(&mut t, U8), op2(&mut t, I32)];
        let (one, two) = (lit(&mut t), lit(&mut t));
        let sum = t.apply(&adds, &[one, two]);
        let y = sc(&mut t, U8);
        t.identity(sum, y);
        t.solve();
        row(
            "23",
            "let y: u8 = 1 + 2",
            "y=u8 1=u8",
            format!("y={} 1={}", show(&mut t, y), show(&mut t, one)),
        );
    }
    // 24
    {
        let mut t = Typing::default();
        let only_str = f1(&mut t, Str, Scalar::Unit);
        let take = f1(&mut t, U8, Scalar::Unit);
        let x = sc(&mut t, U8);
        let y = t.variable();
        let f = t.candidate_class();
        t.apply_in(f, &[only_str], &[y]);
        t.candidate_of(f, &[y], x);
        let two = sc(&mut t, U8);
        let r = t.apply(&[f], &[two]);
        t.apply(&[take], &[x]);
        t.solve();
        row(
            "24",
            "let x = 1u8; f = |y| {only_str(y); x}; f(2u8); take_u8(x)",
            "x=u8 arg refused",
            format!(
                "x={} arg {}",
                show(&mut t, x),
                if show(&mut t, two).starts_with("REFUSED") {
                    "refused"
                } else {
                    "accepted"
                }
            ),
        );
        let _ = r;
    }
    // 25
    {
        let mut t = Typing::default();
        let only_str = f1(&mut t, Str, Scalar::Unit);
        let (tv, ret) = (t.variable(), sc(&mut t, U8));
        let chk = t.candidate_class();
        let unit = sc(&mut t, Scalar::Unit);
        t.require(chk, &[only_str], &[tv], unit);
        t.candidate_of(chk, &[tv], ret);
        let (a, b) = (sc(&mut t, U8), sc(&mut t, Str));
        let (ra, rb) = (t.apply(&[chk], &[a]), t.apply(&[chk], &[b]));
        t.solve();
        row(
            "25",
            "fn chk<T>(t: T) -> u8 where only_str(t); chk(1u8); chk(\"a\")",
            "u8 refused, str ok, ret=u8",
            format!(
                "u8 {}, str {}, ret={}",
                if show(&mut t, ra).starts_with("REFUSED") || show(&mut t, a).starts_with("REFUSED")
                {
                    "refused"
                } else {
                    "ok"
                },
                if show(&mut t, rb).starts_with("REFUSED") {
                    "refused"
                } else {
                    "ok"
                },
                show(&mut t, rb)
            ),
        );
        let _ = ra;
    }
    // 27
    {
        let mut t = Typing::default();
        let adds = [op2(&mut t, U8), op2(&mut t, I32)];
        let i = sc(&mut t, U8);
        let one = lit(&mut t);
        let sum = t.apply(&adds, &[i, one]);
        t.identity(i, sum);
        t.solve();
        row(
            "27",
            "let mut i = 0u8; i = i + 1",
            "i=u8 1=u8",
            format!("i={} 1={}", show(&mut t, i), show(&mut t, one)),
        );
    }
    // 28
    {
        let mut t = Typing::default();
        let tv = t.variable();
        let id = t.candidate(&[tv], tv);
        let v = sc(&mut t, U8);
        let r = t.apply(&[id], &[v]);
        t.identity(v, r);
        t.solve();
        row(
            "28",
            "let mut v = 0u8; v = id(v)",
            "v=u8",
            format!("v={}", show(&mut t, v)),
        );
    }
    // 29
    {
        let mut t = Typing::default();
        let last = t.unknown();
        let y = t.variable();
        let f = t.candidate_class();
        t.identity_in(f, last, y);
        let unit = sc(&mut t, Scalar::Unit);
        t.candidate_of(f, &[y], unit);
        let a = sc(&mut t, U8);
        t.apply(&[f], &[a]);
        t.solve();
        row(
            "29",
            "let last; f = |y| { last = y; }; f(1u8)",
            "last=u8",
            format!("last={}", show(&mut t, last)),
        );
    }
    // 30, 31
    {
        let mut t = Typing::default();
        let f = f1(&mut t, U8, Scalar::Unit);
        let u = sc(&mut t, Scalar::Unit);
        let (p, q) = (sc(&mut t, U8), sc(&mut t, Str));
        let ks = [t.candidate(&[p, p], u), t.candidate(&[q, q], u)];
        let (a, b, c) = (t.unknown(), t.unknown(), t.unknown());
        t.apply(&ks, &[b, c]);
        t.apply(&ks, &[a, b]);
        t.apply(&[f], &[a]);
        t.solve();
        row(
            "31",
            "let a; let b; let c; f(a); k(a, b); k(b, c)",
            "a=u8 b=u8 c=u8",
            format!(
                "a={} b={} c={}",
                show(&mut t, a),
                show(&mut t, b),
                show(&mut t, c)
            ),
        );
    }
    // 33
    {
        let mut t = Typing::default();
        let take = f1(&mut t, U8, Scalar::Unit);
        let a = lit(&mut t);
        t.apply(&[take], &[a]);
        t.solve();
        row(
            "33",
            "let a = 1; { take_u8(a); }",
            "a=u8",
            format!("a={}", show(&mut t, a)),
        );
    }
    // 34
    {
        let mut t = Typing::default();
        let (m, s) = (sc(&mut t, U8), sc(&mut t, U8));
        let (pm, ps) = (
            rf(&mut t, Mutability::Mut, m),
            rf(&mut t, Mutability::Shared, s),
        );
        let u = sc(&mut t, Scalar::Unit);
        let (f, g) = (t.candidate(&[pm], u), t.candidate(&[ps], u));
        let a = t.unknown();
        t.apply(&[f], &[a]);
        t.apply(&[g], &[a]);
        t.solve();
        row(
            "34",
            "let a; f(a); g(a)   f(&mut u8), g(&u8)",
            "refused",
            if show(&mut t, a).starts_with("REFUSED") {
                "refused".into()
            } else {
                show(&mut t, a)
            },
        );
    }
    // 42
    {
        let mut t = Typing::default();
        t.scope(ScopeId(0), None);
        t.scope(ScopeId(1), Some(ScopeId(0)));
        let (b, _) = t.brand(ScopeId(1));
        let u = sc(&mut t, Scalar::Unit);
        let f = t.candidate(&[b], u);
        let a = t.unknown();
        t.within(a, ScopeId(0));
        t.apply(&[f], &[a]);
        t.solve();
        row(
            "42",
            "let a; { f(a); }   f(<a brand of the block>)",
            "refused",
            if show(&mut t, a).starts_with("REFUSED") {
                "refused".into()
            } else {
                show(&mut t, a)
            },
        );
    }
    // 58, 60
    for (n, second, expected) in [("58", Str, "refused"), ("60", U8, "Vec<u8>")] {
        let interner = Interner::new();
        let mut t = Typing::default();
        let vec = QualifiedRef::root(interner.intern("Vec"));
        let e = t.variable();
        let made = t.value(Exact::Struct(vec), vec![e]);
        let new = t.candidate(&[], made);
        let e2 = t.variable();
        let v2 = t.value(Exact::Struct(vec), vec![e2]);
        let p = rf(&mut t, Mutability::Mut, v2);
        let u = sc(&mut t, Scalar::Unit);
        let push = t.candidate(&[p, e2], u);
        let v = t.apply(&[new], &[]);
        let (x1, x2) = (sc(&mut t, U8), sc(&mut t, second));
        let (r1, r2) = (
            rf(&mut t, Mutability::Mut, v),
            rf(&mut t, Mutability::Mut, v),
        );
        t.apply(&[push], &[r1, x1]);
        t.apply(&[push], &[r2, x2]);
        t.solve();
        let got = show(&mut t, v);
        let any_refused = [v, x1, x2]
            .iter()
            .any(|id| show(&mut t, *id).contains("REFUSED"));
        row(
            n,
            if second == Str {
                "let v = Vec::new(); push(&mut v, 1u8); push(&mut v, \"s\")"
            } else {
                "let v = Vec::new(); push(&mut v, 1u8); push(&mut v, 2u8)"
            },
            expected,
            if any_refused { "refused".into() } else { got },
        );
    }
    // 59
    {
        let results: std::collections::HashSet<String> = (0..60)
            .map(|_| {
                let interner = Interner::new();
                let mut t = Typing::default();
                let vec = QualifiedRef::root(interner.intern("Vec"));
                let e = t.variable();
                let made = t.value(Exact::Struct(vec), vec![e]);
                let new = t.candidate(&[], made);
                let e2 = t.variable();
                let v2 = t.value(Exact::Struct(vec), vec![e2]);
                let p = rf(&mut t, Mutability::Mut, v2);
                let u = sc(&mut t, Scalar::Unit);
                let push = t.candidate(&[p, e2], u);
                let v = t.apply(&[new], &[]);
                let (x1, x2) = (sc(&mut t, U8), sc(&mut t, Str));
                let (r1, r2) = (
                    rf(&mut t, Mutability::Mut, v),
                    rf(&mut t, Mutability::Mut, v),
                );
                t.apply(&[push], &[r1, x1]);
                t.apply(&[push], &[r2, x2]);
                t.solve();
                format!(
                    "{} {} {}",
                    show(&mut t, v),
                    show(&mut t, x1),
                    show(&mut t, x2)
                )
            })
            .collect();
        row(
            "59",
            "the same, built 60 times",
            "1 result",
            format!(
                "{} result{}",
                results.len(),
                if results.len() == 1 { "" } else { "s" }
            ),
        );
        println!("      {results:?}");
    }
    // 63
    {
        let mut t = Typing::default();
        let tv = t.variable();
        let id = t.candidate(&[tv], tv);
        let s = sc(&mut t, Str);
        let r = sc(&mut t, U8);
        let of = t.apply(&[id], &[s]);
        t.identity(of, r);
        t.solve();
        row(
            "63",
            "let r: u8 = id(\"s\")",
            "r=u8, the call refused",
            format!("r={}", show(&mut t, r)),
        );
    }
    // 61
    {
        let mut t = Typing::default();
        let adds = [op2(&mut t, U8), op2(&mut t, I32)];
        let acc = lit(&mut t);
        let y = t.variable();
        let f = t.candidate_class();
        let sum = t.apply_in(f, &adds, &[acc, y]);
        t.identity_in(f, acc, sum);
        let unit = sc(&mut t, Scalar::Unit);
        t.candidate_of(f, &[y], unit);
        let a = sc(&mut t, U8);
        t.apply(&[f], &[a]);
        t.solve();
        row(
            "61",
            "let acc = 0; f = |y| { acc = acc + y; }; f(1u8)",
            "acc=u8",
            format!("acc={} arg={}", show(&mut t, acc), show(&mut t, a)),
        );
    }
    // 6
    {
        let mut t = Typing::default();
        let adds = [op2(&mut t, U8), op2(&mut t, I32)];
        let (x, one) = (t.variable(), lit(&mut t));
        let f = t.candidate_class();
        let sum = t.apply_in(f, &adds, &[x, one]);
        t.candidate_of(f, &[x], sum);
        let (a, b) = (sc(&mut t, U8), sc(&mut t, I32));
        let (ra, rb) = (t.apply(&[f], &[a]), t.apply(&[f], &[b]));
        t.solve();
        row(
            "6",
            "let f = |x| x + 1; f(1u8); f(1i32)",
            "u8, i32",
            format!(
                "{}, {} (arg u8: {})",
                show(&mut t, ra),
                show(&mut t, rb),
                show(&mut t, a)
            ),
        );
    }
}

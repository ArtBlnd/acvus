//! The numbered rules of the definition, each sentence from program text:
//! E1–E2, G1–G4, T1–T6, S1–S9, B1–B8, P1–P10, R1. A test is named by the
//! rule it reads; the rows of §8 are in `section8.rs`.

use acvus_typeck_next::{Cause, Report, check, check_with};

fn run(src: &str) -> Report {
    check(src).unwrap_or_else(|error| panic!("{error}\n{src}"))
}

fn passes(src: &str) -> Report {
    let report = run(src);
    assert!(report.passes(), "expected to pass:\n{src}\n{:#?}", report.rejections);
    report
}

/// The causes and first places of the rejections, in order.
fn rejections(src: &str) -> Vec<(Cause, String)> {
    let report = run(src);
    report
        .rejections
        .iter()
        .map(|r| (r.cause, r.at.iter().next().map_or(String::new(), |s| s.to_string())))
        .collect()
}

fn one(cause: Cause, at: &str) -> Vec<(Cause, String)> {
    vec![(cause, at.to_string())]
}

/// The program is rejected exactly once, with `cause`, at a place whose
/// names include each of `at`, for causes that include each of `because`.
fn rejected(src: &str, cause: Cause, at: &[&str], because: &[&str]) -> Report {
    let report = run(src);
    let [rejection] = &report.rejections[..] else {
        panic!("expected one rejection:\n{src}\n{:#?}", report.rejections);
    };
    assert_eq!(rejection.cause, cause, "{src}\n{rejection}");
    for name in at {
        assert!(rejection.at.iter().any(|site| site.contains(name)), "`{name}` is not a place of: {rejection}\n{src}");
    }
    for name in because {
        assert!(rejection.because.iter().any(|site| site.contains(name)), "`{name}` is not a cause of: {rejection}\n{src}");
    }
    report
}

/// The types of the named variables, in the order asked.
fn types(report: &Report, names: &[&str]) -> Vec<String> {
    names.iter().map(|name| report.types[*name].clone()).collect()
}

/// G3: the program under the order written and under eight others gives
/// one verdict, the same rejections, and the same types (a set of
/// closures is named by numbers the order gives, and is left out).
fn under_every_order(src: &str) -> Report {
    let stable = |report: &Report| -> Vec<(String, String)> {
        let named = report.types.iter().filter(|(_, ty)| !ty.contains("closure"));
        named.map(|(name, ty)| (name.clone(), ty.clone())).collect()
    };
    let base = run(src);
    for order in 1..=8 {
        let other = check_with(src, Some(order)).unwrap_or_else(|error| panic!("{error}\n{src}"));
        assert_eq!(base.rejections, other.rejections, "G3 under order {order}:\n{src}");
        assert_eq!(stable(&base), stable(&other), "G3 under order {order}:\n{src}");
        // G2: nothing is settled twice.
        assert!(other.most_settled <= 1, "G2 under order {order}:\n{src}");
    }
    assert!(base.most_settled <= 1, "G2:\n{src}");
    base
}

const SHOW: &str = "extern type A; extern fn show(&A) -> String; context a: A;";
const ARITH: &str = "extern fn eq(u8, u8) -> bool; extern fn sub(u8, u8) -> u8; extern fn mul(u8, u8) -> u8;";

// ---- T5: domains and default types ----------------------------------------

#[test]
fn t5_a_literal_without_a_suffix_takes_the_default_of_its_domain() {
    let report = passes("let a = 1; let b = 1.5; let c: u8 = 2;");
    assert_eq!(report.types["a"], "i32");
    assert_eq!(report.types["b"], "f64");
    assert_eq!(report.types["c"], "u8");
}

#[test]
fn t5_an_upper_bound_outside_the_domain_is_not_a_valid_upper_bound() {
    // S6 stage 2: of the upper bounds, none is in the literal's domain.
    assert_eq!(rejections("let c: u8 = 300;"), one(Cause::UpperNotUnique, "300"));
    assert_eq!(rejections("let c: bool = 3;"), one(Cause::UpperNotUnique, "3"));
}

// ---- B5: `e?` ---------------------------------------------------------------

#[test]
fn b5_a_named_error_becomes_a_variant_of_error() {
    let report = passes(
        "enum MyErr { Bad } extern fn g() -> Result<u8, MyErr>;
         fn f() -> Result<u8, _> { let v = g()?; Ok(v) }",
    );
    assert_eq!(report.signatures["f"], "f() -> Result<u8, Error{MyErr(MyErr)}>");
    assert_eq!(report.types["f::v"], "u8");
}

#[test]
fn b5_an_anonymous_error_becomes_an_unnamed_error() {
    let report = passes(
        "extern fn mk() -> Result<u8, u16>;
         let s = |u| { let v = mk()?; Ok(v) }; let r = s(());",
    );
    assert_eq!(report.types["r"], "Result<u8, Error<u16>>");
}

#[test]
fn b5_a_variant_error_is_passed_on_as_itself() {
    let report = passes(
        "extern fn mk() -> Result<u8, Error{Io(u8)}>;
         fn f() -> Result<bool, _> { mk()?; Ok(true) }",
    );
    assert_eq!(report.signatures["f"], "f() -> Result<bool, Error{Io(u8)}>");
}

#[test]
fn b5_two_named_errors_join_as_variants() {
    let report = passes(
        "enum E1 { A } enum E2 { B }
         extern fn g1() -> Result<u8, E1>; extern fn g2() -> Result<u8, E2>;
         fn f() -> Result<u8, _> { g1()?; g2()?; Ok(1) }",
    );
    assert_eq!(report.signatures["f"], "f() -> Result<u8, Error{E1(E1), E2(E2)}>");
}

// ---- B6: receivers and fields ---------------------------------------------

#[test]
fn b6_the_receiver_takes_the_first_adjustment_that_holds() {
    let report = passes(
        "extern type Vec<T>; extern fn len(&Vec<u8>) -> u32; extern fn take(Vec<u8>) -> u8;
         extern fn clear(&mut Vec<u8>);
         context v: Vec<u8>;
         let a = @v.len(); let b = @v.take(); @v.clear();",
    );
    assert_eq!(report.types["a"], "u32");
    assert_eq!(report.types["b"], "u8");
}

#[test]
fn b6_a_method_no_adjustment_reaches_is_rejected_at_the_call() {
    let src = "extern type Vec<T>; extern fn len(&Vec<u8>) -> u32; let n = 1u8.len();";
    assert_eq!(rejections(src), one(Cause::NotAssignable, "1u8.len()"));
    let src = "extern type Vec<T>; extern fn len(Vec<u8>) -> u32; let n = 1u8.len();";
    assert_eq!(rejections(src), one(Cause::NoAlternative, "1u8.len()"));
}

#[test]
fn b6_a_field_is_reached_through_references() {
    let report = passes("context r: &&{f: u8, g: bool}; let x = @r.f; let y = @r.g;");
    assert_eq!(report.types["x"], "u8");
    assert_eq!(report.types["y"], "bool");
    assert_eq!(rejections("context r: &{f: u8}; let y = @r.h;"), one(Cause::NotAssignable, "@r.h"));
}

#[test]
fn b6_a_field_of_an_undecided_value_asks_for_a_record() {
    let report = passes("let r; let x = r.f; r = {f: 1u8, g: true};");
    assert_eq!(report.types["x"], "u8");
}

// ---- B7: candidates ---------------------------------------------------------

#[test]
fn b7_the_candidate_some_extension_of_the_argument_fits_is_chosen() {
    let report = passes(
        "extern fn add(u8, u8) -> u8; extern fn add(u16, u16) -> u16;
         let x = add(1u8, 2); let y = add(3, 4u16);",
    );
    assert_eq!(report.types["x"], "u8");
    assert_eq!(report.types["y"], "u16");
}

#[test]
fn b7_several_candidates_of_one_grade_are_rejected_with_all_of_them() {
    // Neither literal has a constructor: each takes what the two
    // candidates write at its place as upper bounds, and is decided with
    // them. `u8` and `u16` are two, and the default type of the literal is
    // neither: each literal is rejected, for both candidates.
    let src = "extern fn add(u8, u8) -> u8; extern fn add(u16, u16) -> u16; let y = add(1, 2);";
    let report = run(src);
    let at: Vec<&str> = report.rejections.iter().flat_map(|r| r.at.iter().map(|s| &**s)).collect();
    assert_eq!(at, ["1", "2"]);
    for rejection in &report.rejections {
        assert_eq!(rejection.cause, Cause::UpperNotUnique);
        assert_eq!(rejection.because.len(), 2);
    }
}

#[test]
fn b7_an_exact_candidate_is_preferred_to_one_reached_by_conversion() {
    let report = passes(
        "extern type Vec<T>; extern conv fn as_slice<T>(&Vec<T>) -> &[T];
         extern fn len(&Vec<u8>) -> u32; extern fn len(&[u8]) -> u8;
         context v: Vec<u8>; context s: &[u8];
         let a = len(&@v); let b = len(@s);",
    );
    assert_eq!(report.types["a"], "u32");
    assert_eq!(report.types["b"], "u8");
}

#[test]
fn b7_an_exact_candidate_is_preferred_to_one_reached_by_coercion() {
    let report = passes(
        "extern fn pick(&mut u8) -> u8; extern fn pick(&u8) -> u16;
         context x: u8; let a = pick(&mut @x); let b = pick(&@x);",
    );
    assert_eq!(report.types["a"], "u8");
    assert_eq!(report.types["b"], "u16");
}

// ---- B1, B2, B8: the call boundary ----------------------------------------

#[test]
fn b1_an_enum_value_coerces_to_more_variants_and_a_record_to_fewer_fields() {
    let report = passes(
        "enum E { A(u8), B } extern fn take(E); context c: bool;
         let e = if @c { E::A(1) } else { E::B }; take(E::B);
         fn f(r: {a: u8}) {} f({a: 1, b: 2});",
    );
    assert_eq!(report.types["e"], "E{A, B}");
    assert_eq!(rejections("fn f(r: {a: u8}) {} f({b: 2});"), one(Cause::NotAssignable, "f({b: 2})"));
}

#[test]
fn b2_two_conversion_paths_are_rejected_with_the_conversions() {
    let src = "extern type Vec<T>; extern conv fn as_slice<T>(&Vec<T>) -> &[T];
         extern conv fn view<T>(&Vec<T>) -> &[T]; extern fn g(&[u8]);
         context v: Vec<u8>; g(&@v);";
    let report = run(src);
    let [rejection] = &report.rejections[..] else {
        panic!("{:#?}", report.rejections);
    };
    assert_eq!(rejection.cause, Cause::NotAssignable);
    assert!(rejection.because.iter().any(|s| s.contains("as_slice")));
    assert!(rejection.because.iter().any(|s| s.contains("view")));
}

#[test]
fn b2_conversions_compose_along_the_one_simple_path() {
    passes(
        "extern type A; extern type B; extern type C;
         extern conv fn ab(A) -> B; extern conv fn bc(B) -> C; extern fn want(C);
         context a: A; want(@a);",
    );
}

#[test]
fn b2_each_coercion_of_b1_may_come_once_before_the_conversions() {
    // B1-1: `(&mut T) -> &T`, then `as_slice`.
    passes(
        "extern type Vec<T>; extern conv fn as_slice<T>(&Vec<T>) -> &[T]; extern fn sum(&[u8]) -> u8;
         context v: Vec<u8>; let s = sum(&mut @v);",
    );
    // B1-2: an enum value to all the variants, which the conversion takes.
    passes(
        "enum E { A(u8), B } extern type T; extern conv fn to_t(E) -> T; extern fn want(T);
         want(E::B); want(E::A(1));",
    );
    // B1-2: a variant `Error` to more variants.
    passes(
        "extern conv fn fold(Error{A(u8), B(bool)}) -> u8; extern fn want(u8);
         context e: Error{A(u8)}; want(@e);",
    );
    // B1-2: a record to fewer fields.
    passes(
        "extern type T; extern conv fn pt({x: u8}) -> T; extern fn want(T);
         want({x: 1, y: true});",
    );
    // B1-3: a scheme to the `Fn` the conversion takes.
    passes(
        "extern type Cb; extern conv fn boxed(Fn(u8) -> u8) -> Cb; extern fn run(Cb);
         extern fn add(u8, u8) -> u8; run(|x| x + 1); let f = |y| y; run(f);",
    );
}

#[test]
fn b2_the_paths_are_counted_over_the_coercions_too() {
    // Two subsets of the fields, each the parameter of a conversion.
    let two = "extern type T; extern conv fn px({x: u8}) -> T; extern conv fn py({y: bool}) -> T;
         extern fn want(T); want({x: 1u8, y: true});";
    let report = run(two);
    let [rejection] = &report.rejections[..] else {
        panic!("{:#?}", report.rejections);
    };
    assert_eq!(rejection.cause, Cause::NotAssignable);
    assert!(rejection.because.iter().any(|s| s.contains("px")) && rejection.because.iter().any(|s| s.contains("py")));
    // A closure of two parameters is no `Fn` of one.
    let arity = "extern type Cb; extern conv fn boxed(Fn(u8) -> u8) -> Cb; extern fn run(Cb); run(|x, y| x);";
    assert_eq!(rejections(arity), one(Cause::NotAssignable, "run(|x, y| x)"));
}

#[test]
fn b2_a_path_may_take_one_conversion_at_two_types() {
    // `Box<Box<u8>>`, `Box<u8>`, `u8`: no type twice, one declaration twice.
    passes(
        "extern type Box<T>; extern conv fn unbox<T>(Box<T>) -> T; extern fn want(u8);
         context b: Box<Box<u8>>; want(@b);",
    );
    // Conversions that lead round are followed until a type comes again.
    passes(
        "extern type A; extern type B; extern type C;
         extern conv fn ab(A) -> B; extern conv fn ba(B) -> A; extern conv fn bc(B) -> C;
         extern fn want(C); context a: A; want(@a);",
    );
}

#[test]
fn b8_a_conversion_does_not_apply_below_the_argument_root() {
    let src = "extern type Vec<T>; extern conv fn as_slice<T>(&Vec<T>) -> &[T];
         extern fn g(Option<&[u8]>); context v: Vec<u8>; g(Some(&@v));";
    assert!(!run(src).passes());
}

// ---- §1.2: target connection ----------------------------------------------

const PUSH: &str = "extern type Vec<T>; extern fn Vec::new<T>() -> Vec<T>;
    extern fn make() -> Vec<u8>; extern fn push<T>(&mut Vec<T>, T);";

#[test]
fn b8_1_an_argument_at_a_type_parameter_is_a_general_lower_bound_of_it() {
    // B8-1: `T` of `push` is a parameter without a written head, and the
    // argument is its general lower bound, whatever `T` is made one with.
    // A literal, or a variable with no bound of its own, is one vertex
    // with it (S9-1).
    passes(&format!("{PUSH} context v: Vec<u8>; push(&mut @v, 1);"));
    passes(&format!("{PUSH} let mut v = make(); v.push(1);"));
    passes(&format!("{PUSH} let mut v: Vec<u8> = Vec::new(); v.push(1);"));
    let report = passes(&format!("{PUSH} context v: Vec<u8>; let a; push(&mut @v, a);"));
    assert_eq!(report.types["a"], "u8");
    assert_eq!(
        rejections(&format!("{PUSH} context v: Vec<u8>; push(&mut @v, 1u16);")),
        one(Cause::HeadConflict, "context v: Vec<u8>;.TypeParam(0) ≡ parameter 0 of push.Target.TypeParam(0)")
    );
}

// ---- B3: branches and loops -------------------------------------------------

#[test]
fn b3_the_branches_of_a_match_join_and_its_patterns_take_the_matched_value() {
    let report = passes(
        "enum E { A(u8), B } context o: Option<u16>; context e: E;
         let a = match @o { Some(x) => x, None => 0 };
         let b = match @e { E::A(n) => n, E::B => 1u8 };",
    );
    assert_eq!((report.types["a"].as_str(), report.types["b"].as_str()), ("u16", "u8"));
    let other = "enum E { A(u8), B } context e: E; let c = match @e { Some(k) => k, _ => 2u8 };";
    assert_eq!(rejections(other), one(Cause::NotAssignable, "@e"));
}

#[test]
fn b3_a_loop_condition_is_a_bool_and_a_loop_without_exit_has_no_value() {
    let report = passes(
        "extern fn lt(u8, u8) -> bool; extern fn add(u8, u8) -> u8;
         let i = 0u8; let w = while i < 3u8 { i = i + 1u8; }; let n: u8 = loop { i = i + 1u8; };",
    );
    assert_eq!((report.types["w"].as_str(), report.types["n"].as_str()), ("()", "u8"));
    assert_eq!(rejections("let i = 0u8; while i { };"), one(Cause::NotAssignable, "i"));
}

// ---- P3–P5: schemes ---------------------------------------------------------

#[test]
fn p3_each_call_of_a_scheme_instantiates_it() {
    let report = passes("let f = |x| x; let a = f(1u8); let b = f(true);");
    assert_eq!(report.types["a"], "u8");
    assert_eq!(report.types["b"], "bool");
}

#[test]
fn p2_a_lambda_never_called_still_solves_what_is_not_generalized() {
    let src = "context c: bool; let x = 1u8; let f = |y| { x = true; y };";
    assert_eq!(rejections(src).first().map(|r| r.0), Some(Cause::HeadConflict));
}

#[test]
fn p5_a_closure_that_reaches_itself_shares_its_instance() {
    let report = passes(&format!(
        "{ARITH} let fact; fact = |n| if n == 0u8 {{ 1u8 }} else {{ n * fact(n - 1u8) }};
         let r = fact(3u8);"
    ));
    assert_eq!(report.types["r"], "u8");
    let report = passes(&format!(
        "{ARITH} let ev; let od;
         ev = |n| if n == 0u8 {{ true }} else {{ od(n - 1u8) }};
         od = |n| if n == 0u8 {{ false }} else {{ ev(n - 1u8) }};
         let r = ev(4u8);"
    ));
    assert_eq!(report.types["r"], "bool");
}

#[test]
fn p4_a_call_blocks_what_the_closures_it_can_instantiate_capture() {
    // `h(2u8)` cannot instantiate the closure of `add`, which never
    // reaches `h`: `hs` is decided, converted, and `h` is what it holds.
    let stored = "extern type Vec<T>; extern fn Vec::new<T>() -> Vec<T>; extern fn push<T>(&mut Vec<T>, T);
         extern conv fn as_slice<T>(&Vec<T>) -> &[T]; extern fn first<U>(&[U]) -> U;
         extern fn add(u8, u8) -> u8;
         let mut hs = Vec::new(); let add = |h| hs.push(h); add(|x| x + 1u8);
         let h = hs.first(); h(2u8);";
    assert_eq!(passes(stored).types["h"], "Fn(u8) -> u8");
    // `f` can come to hold the closure of `rem` — the assignment is still
    // to be connected — so `f(1u8)` keeps `last` undecided until it does.
    let late = "let mut last = None; let rem = |x| last = Some(x); let f; f(1u8); f = rem;";
    assert_eq!(passes(late).types["last"], "Option<u8>");
}

// ---- P6–P10: declarations ---------------------------------------------------

#[test]
fn p6_the_fields_of_a_struct_are_reached_inside_its_own_impl_only() {
    let decls = "struct H<T> { r: &mut T, n: u8 }
         impl<T> H<T> { fn n(self: &H<T>) -> u8 { self.n } fn get(self: &H<T>) -> _ { self.r } }";
    let report = passes(decls);
    assert_eq!(report.signatures["get"], "get<T>(&H<T>) -> &mut T");
    assert_eq!(
        rejections(&format!("{decls} fn out<T>(h: &H<T>) -> u8 {{ h.n }}")),
        one(Cause::NotAssignable, "h.n")
    );
}

#[test]
fn b2_a_declaration_on_a_chain_that_deepens_a_type_is_no_conversion() {
    // B2 names the declarations a conversion is made of; R1 has no
    // rejection for one that is none of them.
    let deepening = "extern type Vec<T>; extern conv fn wrap<T>(&Vec<T>) -> &Vec<Vec<T>>;";
    assert!(rejections(deepening).is_empty());
    let used = format!("{deepening} extern fn want(&Vec<Vec<u8>>); context v: Vec<u8>; want(&@v);");
    assert!(rejections(&used).contains(&(Cause::NotAssignable, "want(&@v)".to_string())));
    // A chain that comes back to the same type deepens nothing.
    passes("extern type A; extern type B<T>; extern conv fn ab<T>(B<T>) -> A; extern conv fn ba(A) -> B<B<A>>;");
}

#[test]
fn s9_a_candidate_strictly_above_the_others_on_what_is_settled_is_chosen() {
    // `x` is both an argument and the result: its constructor waits for
    // the choice. The first argument alone puts one candidate above.
    let report = passes(
        "extern type Vec<T>; extern conv fn as_slice<T>(&Vec<T>) -> &[T];
         extern fn two(&Vec<u8>, u8) -> u8; extern fn two(&[u8], u8) -> u16;
         context v: Vec<u8>; let x; x = two(&@v, x);",
    );
    assert_eq!(report.types["x"], "u8");
    let tied = "extern fn two(u8, u8) -> u8; extern fn two(u16, u16) -> u16; let x; x = two(x, x);";
    assert_eq!(rejections(tied).first().map(|r| r.0), Some(Cause::Deadlock));
}

#[test]
fn p7_a_declared_brand_parameter_stays_in_the_substituted_signature() {
    let report = passes(
        "extern type Handle<; B>; extern fn open<; B>(u8) -> Handle<; B>;
         fn same<B>(h: Handle<; B>) -> _ { h }
         let a = open(1); let b = same(a);",
    );
    assert_eq!(report.signatures["same"], "same<B>(Handle<; B>) -> Handle<; B>");
    // T6: a brand a call makes inside the body does not reach the result.
    let leak = "extern type Handle<; B>; extern fn open<; B>(u8) -> Handle<; B>; fn leak() -> _ { open(1) }";
    assert_eq!(rejections(leak).first().map(|r| r.0), Some(Cause::Domain));
}

#[test]
fn p7_an_underscore_at_a_brand_position_is_decided_by_the_body_alone() {
    let decls = "extern type Handle<; B>; extern fn open<; B>(u8) -> Handle<; B>;
         extern fn same_brand<C>(Handle<; C>, Handle<; C>);";
    // S8 merges the brand vertex with the declared brand parameter.
    let report = passes(&format!(
        "{decls} fn same<B>(h: Handle<; B>) -> Handle<; _> {{ h }}
         fn both<B>(h: Handle<; _>, k: Handle<; B>) {{ same_brand(h, k); }}
         let a = open(1); let b = same(a); both(a, b);"
    ));
    assert_eq!(report.signatures["same"], "same<B>(Handle<; B>) -> Handle<; B>");
    assert_eq!(report.signatures["both"], "both<B>(Handle<; B>, Handle<; B>) -> ()");
    // P7-3: a vertex with a domain takes the default of the domain, and
    // the domain of a brand vertex has none (T5).
    let open_brand = format!("{decls} fn pass(h: Handle<; _>) -> Handle<; _> {{ h }}");
    assert_eq!(rejections(&open_brand).first().map(|r| r.0), Some(Cause::Domain));
    // T6: a brand a call in the body makes is not in the domain of a
    // vertex of the signature.
    let leak = format!("{decls} fn leak() -> Handle<; _> {{ open(1) }}");
    assert_eq!(rejections(&leak).first().map(|r| r.0), Some(Cause::Domain));
    // P6-1 holds at a brand position as well.
    let boundary = format!("{decls} extern fn f(Handle<; _>);");
    assert_eq!(rejections(&boundary), one(Cause::Declaration, "extern fn f(Handle<; _>)"));
}

#[test]
fn p6_an_underscore_in_a_boundary_declaration_is_rejected_there() {
    let all = rejections("extern fn f(_); context k: _; struct S { x: _ }");
    assert_eq!(all.len(), 3);
    assert!(all.iter().all(|(cause, _)| *cause == Cause::Declaration));
}

#[test]
fn p7_an_underscore_is_replaced_by_what_the_body_alone_decides() {
    let report = passes(
        "extern fn add(u8, u8) -> u8;
         fn inc(x: _) -> _ { x + 1u8 }
         fn id2(x: _) -> _ { x }
         fn lit() -> _ { 1 }
         let a = inc(1); let b = id2(true); let c = id2(2u16);",
    );
    assert_eq!(report.signatures["inc"], "inc(u8) -> u8");
    assert_eq!(report.signatures["id2"], "id2<X1>(X1) -> X1");
    assert_eq!(report.signatures["lit"], "lit() -> i32");
    assert_eq!((report.types["b"].as_str(), report.types["c"].as_str()), ("bool", "u16"));
}

#[test]
fn p7_a_recursive_group_is_solved_together_and_shares_its_vertices() {
    let report = passes(&format!(
        "{ARITH}
         fn even(n: u8) -> _ {{ if n == 0u8 {{ true }} else {{ odd(n - 1u8) }} }}
         fn odd(n: u8) -> _ {{ if n == 0u8 {{ false }} else {{ even(n - 1u8) }} }}
         let r = even(4u8);"
    ));
    assert_eq!(report.signatures["even"], "even(u8) -> bool");
    assert_eq!(report.types["r"], "bool");
}

#[test]
fn p7_a_type_parameter_is_rigid_inside_its_body() {
    assert_eq!(rejections("fn f<T>(x: T) -> u8 { x }"), one(Cause::NotAssignable, "fn f<T>(x: T) -> u8"));
    passes("fn f<T>(x: T) -> T { x } let a = f(1u8);");
}

#[test]
fn p8_an_impl_repeats_the_requirements_of_its_struct() {
    let decls = "extern type A; extern fn show(&A) -> String; struct S<T> { x: T } where show(&T) -> String;";
    assert_eq!(
        rejections(&format!("{decls} impl<T> S<T> {{ fn m(self: &S<T>) {{}} }}")),
        one(Cause::Declaration, "impl<T> S<T>")
    );
    passes(&format!("{decls} impl<T> S<T> where show(&T) -> String {{ fn m(self: &S<T>) {{}} }}"));
}

#[test]
fn p9_a_requirement_of_another_form_is_rejected_at_the_declaration() {
    let nested = "extern type Vec<T>; extern fn f<T>(T) where g(Vec<T>);";
    assert_eq!(rejections(nested).first().map(|r| r.0), Some(Cause::Declaration));
    let unbound = "extern fn f<T, U>(T) where g(U);";
    assert_eq!(rejections(unbound).first().map(|r| r.0), Some(Cause::Declaration));
    passes("extern fn f<T>(T) where g(&T), h(&mut T, u8) -> T;");
}

#[test]
fn p10_a_requirement_is_checked_as_a_call_at_each_call() {
    passes(&format!("{SHOW} extern fn print<T>(T) where show(&T) -> String; print(@a);"));
    assert_eq!(
        rejections(&format!("{SHOW} extern fn print<T>(T) where show(&T) -> String; print(1u8);")),
        one(Cause::Requirement, "print(1u8)")
    );
}

#[test]
fn p10_creating_a_struct_value_checks_the_requirements_of_the_struct() {
    let decls = format!("{SHOW} struct Boxed<T> {{ v: T }} where show(&T) -> String;");
    let report = passes(&format!("{decls} let b = Boxed::{{ v: @a }};"));
    assert_eq!(report.types["b"], "Boxed<A>");
    assert_eq!(
        rejections(&format!("{decls} let c = Boxed::{{ v: 1u8 }};")),
        one(Cause::Requirement, "Boxed::{ v: 1u8 }")
    );
}

#[test]
fn p10_requirements_are_checked_transitively() {
    let decls = format!(
        "{SHOW} extern fn describe<T>(&T) -> String where show(&T) -> String;
         extern fn print<T>(T) where describe(&T) -> String;"
    );
    passes(&format!("{decls} print(@a);"));
    assert_eq!(rejections(&format!("{decls} print(true);")), one(Cause::Requirement, "print(true)"));
}

#[test]
fn p7_inside_a_body_the_where_signatures_are_the_candidates_for_a_rigid_type() {
    passes(&format!("{SHOW} fn twice<T>(x: T) -> String where show(&T) -> String {{ show(&x) }}"));
    assert_eq!(
        rejections(&format!("{SHOW} fn bad<T>(x: T) -> String {{ show(&x) }}")),
        one(Cause::Requirement, "show(&x)")
    );
}

// ---- G1: finite types, read to their leaves ----------------------------------

#[test]
fn g1_a_type_is_compared_to_its_leaves_however_deep() {
    let nest = |leaf: &str| format!("{}{leaf}{}", "Option<".repeat(40), ">".repeat(40));
    let program = |param: &str| {
        format!(
            "extern type W<T>; extern conv fn inner<T>(&W<T>) -> &[T]; extern fn g(&[{param}]);
             context w: W<{}>; let y = @w; g(&y);",
            nest("u8")
        )
    };
    let report = passes(&program(&nest("u8")));
    assert_eq!(report.types["y"], format!("W<{}>", nest("u8")));
    assert_eq!(rejections(&program(&nest("u16"))), one(Cause::NotAssignable, "g(&y)"));
}

// ---- R1: several rejections -------------------------------------------------

#[test]
fn r1_each_failed_rule_is_rejected_where_it_failed() {
    let src = "extern fn want(u8); let a = if true { 1u8 } else { true }; want(1u16); let b: u8 = 300;";
    let found: Vec<Cause> = rejections(src).into_iter().map(|r| r.0).collect();
    assert_eq!(found.len(), 3);
    for cause in [Cause::HeadConflict, Cause::NotAssignable, Cause::UpperNotUnique] {
        assert!(found.contains(&cause), "{cause:?} is missing from {found:?}");
    }
}

// ==== The rules in the order of the definition ==================================

const TWO: &str = "extern fn f(u8) -> u8; extern fn f(u16) -> u16;";
const HANDLE: &str = "extern type Handle<; B>; extern fn open<; B>(u8) -> Handle<; B>;";
const SLICE: &str = "extern type Vec<T>; extern conv fn as_slice<T>(&Vec<T>) -> &[T];";
const BAD: &str = "let a = if true { 1u8 } else { true };";

// ---- §1: the definitions ---------------------------------------------------------

#[test]
fn def_1_1_each_constructor_of_the_list_is_a_semilattice_of_its_own() {
    // Each `struct`, external type and `enum`; each number of parameters
    // of `Fn`; each scalar; each length of tuple and array (`t2_2`); each
    // brand (`t6_2`); the two kinds of `Error` (`t3`).
    for (decls, a, b) in [
        ("struct A1 { x: u8 } struct A2 { x: u8 } context a: A1; context b: A2;", "@a", "@b"),
        ("extern type X1; extern type X2; context a: X1; context b: X2;", "@a", "@b"),
        ("enum E1 { V } enum E2 { V }", "E1::V", "E2::V"),
        ("context a: Fn(u8) -> u8; context b: Fn(u8, u8) -> u8;", "@a", "@b"),
        ("", "1u8", "1u16"),
        ("", "()", "true"),
    ] {
        let join = format!("if @c {{ {a} }} else {{ {b} }}");
        rejected(&format!("{decls} context c: bool; let x = {join};"), Cause::HeadConflict, &[&join], &[&join]);
    }
    rejected(
        "context a: str; context b: String; context c: bool; let x = if @c { &@a } else { &@b };",
        Cause::HeadConflict,
        &["if @c { &@a } else { &@b }.Target"],
        &[],
    );
}

#[test]
fn def_1_2_a_scheme_vertex_may_hold_a_scheme_and_a_type_vertex_holds_a_type() {
    // Scheme vertices: a local binding, a join of branches, the result
    // of a lambda body.
    let report = passes(
        "context c: bool; let f = |x| x; let g = if @c { f } else { f }; let mk = |u| |y| y; let h = mk(());
         let a = (g(1u8), g(true)); let b = (h(1u8), h(true));",
    );
    assert_eq!(types(&report, &["a", "b"]), ["(u8, bool)", "(u8, bool)"]);
    // Type vertices: a written type position, the parameter of a lambda,
    // a child vertex — each holds one `Fn` (P1).
    for (decl, at) in [
        ("let h: _ = |x| x;", "parameter 0 of the callee h"),
        ("let t = (|x| x, 1u8); let (h, n) = t;", "parameter 0 of the callee h"),
    ] {
        rejected(&format!("{decl} let a = h(1u8); let b = h(true);"), Cause::HeadConflict, &[at], &["h(1u8)", "h(true)"]);
        assert_eq!(passes(&format!("{decl} let a = h(1u8); let b = h(2u8);")).types["h"], "Fn(u8) -> u8");
    }
    rejected(
        "let ap = |h| (h(1u8), h(true)); let r = ap(|x| x);",
        Cause::HeadConflict,
        &["parameter 0 of the callee h"],
        &["h(1u8)", "h(true)"],
    );
}

#[test]
fn def_1_3_an_operator_application_is_a_call_of_the_operators_name() {
    let add = "extern fn add(u8, u8) -> u8; extern fn add(u16, u16) -> u16;";
    let report = passes(&format!("{add} let z = 1u8 + 2; let w = 3 + 4u16; let v = add(5u8, 6);"));
    assert_eq!(types(&report, &["z", "w", "v"]), ["u8", "u16", "u8"]);
    for call in ["1 + 2", "add(1, 2)"] {
        let report = run(&format!("{add} let z = {call};"));
        let found: Vec<(Cause, &str)> =
            report.rejections.iter().flat_map(|r| r.at.iter().map(|s| (r.cause, &**s))).collect();
        assert_eq!(found, [(Cause::UpperNotUnique, "1"), (Cause::UpperNotUnique, "2")], "{call}");
    }
}

// ---- E1, E2 -------------------------------------------------------------------

#[test]
fn e1_borrows_initialization_and_exhaustiveness_are_not_checked() {
    // A write through `&`, a variable read before it is given a value, a
    // `match` that leaves a variant out: none is a matter of the rules.
    let report = passes(
        "enum E { A, B } context r: &u8; context e: E;
         *@r = 2u8; let x; let y = x; x = 1u8; let n = match @e { E::A => 1u8 };",
    );
    assert_eq!(types(&report, &["x", "y", "n"]), ["u8", "u8", "u8"]);
}

#[test]
fn e1_a_reference_type_says_exclusive_or_shared_and_nothing_else() {
    let report = passes("context m: &mut u8; context s: &u8; let a = @m; let b = @s; let c = *@m; let d = *@s;");
    assert_eq!(types(&report, &["a", "b", "c", "d"]), ["&mut u8", "&u8", "u8", "u8"]);
}

#[test]
fn e2_a_program_the_rules_do_not_determine_is_rejected_though_it_has_one_solution() {
    // Only `f(u8)` gives a `u8`, but B7-1 does not read the upper bound of
    // the result: the literal fits both candidates, takes `u8` and `u16`
    // as the upper bounds they offer, and its default type is neither.
    for (call, at) in [("f(1)", "1"), ("1.f()", "1 ≡ the place of 1")] {
        let src = format!("{TWO} let x: u8 = {call};");
        rejected(&src, Cause::UpperNotUnique, &[at], &["extern fn f(u8) -> u8", "extern fn f(u16) -> u16"]);
    }
}

// ---- G1–G4 --------------------------------------------------------------------

#[test]
fn g1_requirements_conversions_and_instances_come_to_an_end() {
    // P10: two requirements that ask for each other are each checked once.
    passes("extern fn lp<T>(T) where lp2(T); extern fn lp2<T>(T) where lp(T); lp(1u8);");
    // P5: a closure that reaches itself is not instantiated again.
    let report = passes("let f; f = |x| f(x); let a = f(1u8); let b = f(true);");
    assert_eq!(types(&report, &["a", "b"]), ["!", "!"]);
    // B2-2: conversions that lead round end where a type comes again.
    rejected(
        "extern type A; extern type B; extern type C; extern conv fn ab(A) -> B; extern conv fn ba(B) -> A;
         extern fn want(C); context a: A; want(@a);",
        Cause::NotAssignable,
        &["want(@a)"],
        &[],
    );
}

#[test]
fn g2_nothing_is_settled_twice_and_no_decision_is_taken_back() {
    // The literal is not decided `i32` and then `u8`: it is decided once,
    // when its upper bound is.
    let report = under_every_order("let x = 1; let y = x; let z: u8 = y;");
    assert_eq!(types(&report, &["x", "y", "z"]), ["u8", "u8", "u8"]);
    for src in [
        "extern fn f(u8) -> u8; extern fn f(u16) -> u16; let a; let r = f(a); a = 1u16;",
        "let mut last = None; let rem = |x| last = Some(x); rem(1u8);",
        "let a; let b; a = b; b = a; a = 1u8;",
    ] {
        assert!(under_every_order(src).passes(), "{src}");
    }
}

#[test]
fn g3_the_order_of_statements_and_of_steps_changes_nothing() {
    // One body written in two orders.
    let first = under_every_order("let x; x = 1u8; let y = x;");
    let second = under_every_order("let x; let y = x; x = 1u8;");
    assert_eq!(first.types, second.types);
    let first = under_every_order("let x; x = 1u8; x = true;");
    let second = under_every_order("let x; x = true; x = 1u8;");
    assert_eq!(first.rejections, second.rejections);
    // The place and the causes of each of several rejections.
    for src in [
        "extern fn want(u8); let a = if true { 1u8 } else { true }; want(1u16); let b: u8 = 300;",
        "let x; let y; x = Some(y); y = Some(x);",
        "extern fn g(u8); extern fn h(u16); let a; g(a); h(a); let s = a.f;",
        "extern fn clone<T>(&T) -> T; let x; x = x.clone();",
    ] {
        assert!(!under_every_order(src).passes(), "{src}");
    }
}

#[test]
fn g4_an_alternative_records_nothing_before_it_is_the_one() {
    // B7: `f(u8)` gives `a` no upper bound while `f(u16)` may be the one.
    let report = under_every_order(&format!("{TWO} let a; let r = f(a); a = 1u16;"));
    assert_eq!(types(&report, &["a", "r"]), ["u16", "u16"]);
    // B6: no reference is put on `v` while it may stand as it is.
    let report = under_every_order(
        "extern type Vec<T>; extern fn len(&Vec<u8>) -> u32; extern fn len(&str) -> u8;
         let v; let n = v.len(); v = \"s\";",
    );
    assert_eq!(types(&report, &["v", "n"]), ["&str", "u8"]);
}

// ---- T1: the index of each constructor ----------------------------------------

#[test]
fn t1_references_join_to_shared_if_either_is_shared() {
    let report = passes(
        "context c: bool; context m: &mut u8; context n: &mut u8; context s: &u8;
         let a = if @c { @m } else { @s }; let b = if @c { @s } else { @m }; let d = if @c { @m } else { @n };",
    );
    assert_eq!(types(&report, &["a", "b", "d"]), ["&u8", "&u8", "&mut u8"]);
}

#[test]
fn t1_records_join_to_the_union_of_their_fields() {
    let report = passes(
        "context c: bool; let r = if @c { {a: 1u8} } else { {a: 2u8, b: true} };
         let s = match @c { _ => {x: 1u8}, _ => {y: 2u16} };",
    );
    assert_eq!(types(&report, &["r", "s"]), ["{a: u8, b: bool}", "{x: u8, y: u16}"]);
}

#[test]
fn t1_enums_and_variant_errors_join_to_the_union_of_their_variants() {
    let report = passes(
        "enum E { A(u8), B } context c: bool; context a: Error{A(u8)}; context b: Error{B(bool)};
         let e = if @c { E::A(1) } else { E::B }; let x = if @c { @a } else { @b };",
    );
    assert_eq!(types(&report, &["e", "x"]), ["E{A, B}", "Error{A(u8), B(bool)}"]);
}

#[test]
fn t1_schemes_join_to_the_union_of_their_closures() {
    let report = passes("context c: bool; let f = if @c { |x| x } else { |y| 1u8 }; let a = f(2u8);");
    assert_eq!(report.types["a"], "u8");
    assert!(["closure{#0, #1}"].contains(&report.types["f"].as_str()), "{}", report.types["f"]);
}

#[test]
fn t1_every_other_constructor_has_the_one_index() {
    let report = passes(
        "context c: bool; let a = if @c { 1u8 } else { 2u8 };
         let b = if @c { (1u8, true) } else { (2u8, false) }; let o = if @c { Some(1u16) } else { None };",
    );
    assert_eq!(types(&report, &["a", "b", "o"]), ["u8", "(u8, bool)", "Option<u16>"]);
}

// ---- T2: the order of heads ---------------------------------------------------

#[test]
fn t2_1_bottom_is_below_every_head() {
    let report = passes(
        "context c: bool; let x = if @c { loop {} } else { 1u8 };
         let y = if @c { loop {} } else { loop {} }; let z: u8 = loop {};",
    );
    assert_eq!(types(&report, &["x", "y", "z"]), ["u8", "!", "u8"]);
}

#[test]
fn t2_2_heads_of_two_constructors_have_no_upper_bound() {
    for (a, b) in [("1u8", "true"), ("(1u8, 2u8)", "(1u8, 2u8, 3u8)"), ("[1u8; 2]", "[1u8; 3]"), ("Some(1u8)", "1u8")] {
        let join = format!("if @c {{ {a} }} else {{ {b} }}");
        rejected(&format!("context c: bool; let x = {join};"), Cause::HeadConflict, &[&join], &[&join]);
    }
}

// ---- T3: variants ---------------------------------------------------------------

#[test]
fn t3_a_variant_of_one_name_has_one_payload_position() {
    // Two values of the variant `A` meet in the one payload vertex.
    rejected(
        "context c: bool; context a: Error{A(u8)}; context v: Error{A(bool)}; let x = if @c { @a } else { @v };",
        Cause::HeadConflict,
        &["Payload(\"A\")"],
        &[],
    );
    let report = passes("enum E { A(u8), B } context c: bool; let e = if @c { E::A(1) } else { E::A(2) };");
    assert_eq!(report.types["e"], "E{A}");
}

#[test]
fn t3_the_unnamed_error_and_the_error_of_variants_are_two_constructors() {
    let join = "if @c { @a } else { @v }";
    let src = format!("context c: bool; context a: Error<u8>; context v: Error{{A(u8)}}; let x = {join};");
    rejected(&src, Cause::HeadConflict, &[join], &[]);
    // B5-1 and B5-3 give the two; one body that raises both has no error type.
    rejected(
        "enum E1 { A } extern fn g1() -> Result<u8, E1>; extern fn g2() -> Result<u8, u16>;
         fn f() -> Result<u8, _> { g1()?; g2()?; Ok(1) }",
        Cause::HeadConflict,
        &["result of f.Payload(\"Err\")"],
        &["g1()?", "g2()?"],
    );
}

// ---- T4: variance ---------------------------------------------------------------

#[test]
fn t4_every_position_of_a_covariant_head_takes_a_coercion() {
    for (from, to) in [
        ("&&mut u8", "&&u8"),
        ("(&mut u8, [&mut u8; 2])", "(&u8, [&u8; 2])"),
        ("&[&mut u8]", "&[&u8]"),
        ("Option<&mut u8>", "Option<&u8>"),
        ("Result<&mut u8, Error<&mut u8>>", "Result<&u8, Error<&u8>>"),
        ("Error{A(&mut u8)}", "Error{A(&u8)}"),
        ("{a: &mut u8}", "{a: &u8}"),
    ] {
        let report = passes(&format!("context v: {from}; let x: {to} = @v;"));
        assert_eq!(report.types["x"], to);
    }
}

#[test]
fn t4_every_position_of_an_invariant_head_makes_the_children_one_vertex() {
    for (decls, from, to, at) in [
        ("", "&mut &mut u8", "&mut &u8", "Target"),
        ("", "Fn(&u8) -> u8", "Fn(&mut u8) -> u8", "Param(0)"),
        ("", "Fn(u8) -> &mut u8", "Fn(u8) -> &u8", "Ret"),
        ("struct W<T> { v: T }", "W<&mut u8>", "W<&u8>", "TypeParam(0)"),
        ("extern type X<T>;", "X<&mut u8>", "X<&u8>", "TypeParam(0)"),
    ] {
        let src = format!("{decls} context v: {from}; let x: {to} = @v;");
        // S8 makes the two children one vertex, which has two written heads.
        rejected(&src, Cause::HeadConflict, &[&format!("x.{at}")], &[&format!("x.{at}")]);
    }
    passes("context v: &mut &u8; let x: &mut &u8 = @v;");
}

// ---- T5: domains ----------------------------------------------------------------

#[test]
fn t5_the_domains_of_one_vertex_intersect_and_an_empty_intersection_is_rejected() {
    rejected("context c: bool; let x = if @c { 1 } else { 1.5 };", Cause::Domain, &["1 ≡ 1.5"], &["1", "1.5"]);
    // Two integer literals: the types that hold both values.
    let report = passes("context c: bool; let x = if @c { 300 } else { 1 }; let y: u16 = x;");
    assert_eq!(report.types["x"], "u16");
    let src = "context c: bool; let x = if @c { 300 } else { 1 }; let y: u8 = x;";
    rejected(src, Cause::UpperNotUnique, &["300"], &["let y: u8 = x;"]);
}

#[test]
fn t5_an_integer_literal_is_of_the_types_that_hold_its_value() {
    let report = passes("let x: u32 = 3000000000; let y: u64 = 3000000000; let z: i64 = 3000000000; let w: u8 = 255;");
    assert_eq!(types(&report, &["x", "y", "z", "w"]), ["u32", "u64", "i64", "u8"]);
    // Stage 3: the default `i32` is not in the domain.
    rejected("let x = 3000000000;", Cause::Domain, &["3000000000"], &["3000000000"]);
    rejected("let x: u8 = 256;", Cause::UpperNotUnique, &["256"], &["let x: u8 = 256;"]);
    // A literal with a fraction is of the floating-point types alone.
    assert_eq!(passes("let x: f32 = 1.5;").types["x"], "f32");
    rejected("let y: u8 = 1.5;", Cause::UpperNotUnique, &["1.5"], &[]);
}

#[test]
fn t5_a_lower_head_outside_the_domain_is_rejected_at_the_vertex() {
    // Stage 1: the join of the lower bounds is `bool`.
    rejected("let x = 1; x = true;", Cause::Domain, &["1 ≡ x"], &["1", "x = true;"]);
}

#[test]
fn t5_a_vertex_without_a_domain_defaults_to_bottom() {
    let report = passes("let a; let b = a;");
    assert_eq!(types(&report, &["a", "b"]), ["!", "!"]);
}

// ---- T6: brands -----------------------------------------------------------------

#[test]
fn t6_1_a_declared_brand_is_new_at_every_call_and_a_type_parameter_at_its_place_is_not() {
    let decls = "extern type Handle<; B>; extern fn open<; B>(u8) -> Handle<; B>;";
    // `read<B>`: `B` is a type parameter that stands at the brand position
    // — a vertex without a head, which the brand of `h` comes to (S8, the
    // position is invariant).
    let report = passes(&format!("{decls} extern fn read<B>(&Handle<; B>) -> u8; let h = open(1u8); let n = read(&h);"));
    assert_eq!(report.types["n"], "u8");
    // `bad<; B>`: `B` is a brand the declaration makes, new at this call
    // as at any (T6-1). The handle passed has another: not assignable.
    rejected(
        &format!("{decls} extern fn bad<; B>(&Handle<; B>) -> u8; let h = open(1u8); let n = bad(&h);"),
        Cause::NotAssignable,
        &["bad(&h)"],
        &[],
    );
}

#[test]
fn t6_1_a_brand_belongs_to_the_scope_of_the_call_that_makes_it() {
    // It is admitted in the scopes inside its own.
    let report = passes(&format!("{HANDLE} let h = open(1); {{ let a = h; }}; {{ let b = h; }};"));
    assert_eq!(report.types["a"], report.types["h"]);
    assert_eq!(report.types["b"], report.types["h"]);
    // The scope of a call in a block is the block.
    rejected(&format!("{HANDLE} let x; {{ x = open(1); }};"), Cause::Domain, &["x.BrandParam(0)"], &["x.BrandParam(0)"]);
    // The scope of a call in a lambda body is the lambda's.
    passes(&format!("{HANDLE} extern fn close<B>(Handle<; B>); let f = |u| {{ let h = open(1); close(h); }}; f(());"));
    rejected(&format!("{HANDLE} let f = |u| open(1); let h = f(());"), Cause::Domain, &["h.BrandParam(0)"], &[]);
}

#[test]
fn t6_1_a_brand_stands_at_a_brand_position_of_an_external_type_alone() {
    // A brand parameter is declared by a `fn`, or by the `impl` block for
    // each of its functions, as a type parameter is.
    for decl in [
        "fn same<B>(h: Handle<; B>) -> Handle<; B> { h }",
        "impl<B> Handle<; B> { fn same(self: Handle<; B>) -> Handle<; B> { self } }",
    ] {
        let report = passes(&format!("{HANDLE} {decl} let h = open(1); let k = h.same();"));
        assert_eq!(report.types["k"], report.types["h"], "{decl}");
    }
    let undeclared = format!("{HANDLE} fn same(h: Handle<; B>) -> Handle<; B> {{ h }}");
    assert!(rejections(&undeclared).contains(&(Cause::Declaration, "fn same(h: Handle<; B>) -> Handle<; B>".to_string())));
}

#[test]
fn t6_2_two_brands_have_no_upper_bound() {
    let two = format!("{HANDLE} context c: bool; let a = open(1); let b = open(2); let x = if @c {{ a }} else {{ b }};");
    rejected(&two, Cause::HeadConflict, &["x.BrandParam(0)"], &[]);
    passes(&format!("{HANDLE} context c: bool; let a = open(1); let x = if @c {{ a }} else {{ a }};"));
}

#[test]
fn t6_3_merged_brand_vertices_admit_the_brands_of_the_scope_that_holds_both() {
    // `x` and `y` are of two blocks; the scope that holds both is the
    // script's, where the brand made in the first block is not visible.
    let apart = format!("{HANDLE} let x; {{ x = open(1); }}; {{ let y = x; }};");
    rejected(&apart, Cause::Domain, &["x.BrandParam(0)", "y.BrandParam(0)"], &["x.BrandParam(0)", "y.BrandParam(0)"]);
    passes(&format!("{HANDLE} {{ let h = open(1); let k = h; {{ let j = k; }} }}"));
}

// ---- S1–S3: relations and the constructor of a class -----------------------------

#[test]
fn s1_vertices_made_one_share_heads_bounds_domains_and_children() {
    // A pattern and the type written for it: the children are shared, and
    // each literal has the written head above it.
    let report = passes("let (a, b): (u8, u16) = (1, 2);");
    assert_eq!(types(&report, &["a", "b"]), ["u8", "u16"]);
    // S9-1 makes `300`, `x` and `y` one vertex, with the literal's domain.
    let report = passes("let x = 300; let y = x; let z: u16 = y;");
    assert_eq!(types(&report, &["x", "y"]), ["u16", "u16"]);
    rejected("let x = 300; let y = x; let z: u8 = y;", Cause::UpperNotUnique, &["300 ≡ x ≡ y"], &["let z: u8 = y;"]);
    // S8 at an invariant position: the child of `x` is the child of both.
    let report = passes(&format!("{PUSH} context c: bool; let x = if @c {{ Vec::new() }} else {{ make() }}; x.push(1);"));
    assert_eq!(report.types["x"], "Vec<u8>");
}

#[test]
fn s2_a_general_lower_bound_shares_the_constructor_and_orders_the_decisions() {
    // S2-1: the class is one whichever way the bounds run.
    let report = passes(&format!("{TWO} let a; let b = a; b = 1u16; let r = f(a); let s = f(b);"));
    assert_eq!(types(&report, &["a", "b", "r", "s"]), ["u16", "u16", "u16", "u16"]);
    // S2-2: the decision of the lower side is below, not the same.
    let report = passes("context m: &mut u8; context s: &u8; context c: bool; let a = @m; let b = if @c { a } else { @s };");
    assert_eq!(types(&report, &["a", "b"]), ["&mut u8", "&u8"]);
}

#[test]
fn s2_a_parameter_upper_bound_and_an_as_edge_share_no_constructor() {
    // `want(a)` decides `a` (stage 2) and gives its class no constructor:
    // the two candidates of `f` are not told apart by constructors. They
    // are by the decision of `a`, which the call then reads (B7-3).
    let report = passes(&format!("{TWO} extern fn want(u8); let a; want(a); let r = f(a);"));
    assert_eq!(types(&report, &["a", "r"]), ["u8", "u8"]);
    // B4: the class of the result gives the operand's nothing — `a` has
    // the upper bounds the candidates offer and no more.
    rejected(
        &format!("{TWO} let a; let b = a as _; b = 1u8; let r = f(a);"),
        Cause::UpperNotUnique,
        &["a"],
        &["extern fn f(u8) -> u8", "extern fn f(u16) -> u16"],
    );
    // — and the operand's decision is a source for the result's.
    let report = passes(&format!("{TWO} let a = 1u16; let b = a as _; let r = f(b);"));
    assert_eq!(report.types["r"], "u16");
}

#[test]
fn s3_1_two_sources_of_constructor_are_a_conflict() {
    // The rule that reads the conflict is absorbed (S4): the one
    // rejection is the vertex's.
    for uses in ["let r = f(a);", "let s = a.f;"] {
        let src = format!("{TWO} let a; {uses} a = 1u16; a = true;");
        rejected(&src, Cause::HeadConflict, &["a"], &["a = 1u16;", "a = true;"]);
    }
}

#[test]
fn s3_2_one_source_is_the_constructor_of_every_vertex_of_the_class() {
    let report = passes(&format!("{TWO} let a; let b = a; let d = b; let r = f(d); a = 1u16;"));
    assert_eq!(types(&report, &["a", "b", "d", "r"]), ["u16", "u16", "u16", "u16"]);
    let report = passes("let r; let q = r; let x = q.f; r = &{f: 1u8};");
    assert_eq!(types(&report, &["q", "x"]), ["&{f: u8}", "u8"]);
}

#[test]
fn s3_2_the_constructor_is_settled_where_the_first_source_arrives() {
    // The class of `a` — `a`, the join, `b`, `n`, `E::B` — has the source
    // `E` from the text, and gets `u8` when S8 connects the payload of `@o`
    // to `n`, after decisions. With a source the constructor depends on
    // nothing (S5-3), so it is `E` for `a` and stays that (G2): the grade
    // of `takes(a)` reads `E` against `u8` and goes to the conversion,
    // which there is none of (B8-2) — though `a` is decided `u8`. The
    // lower bounds of `b` have no join (S6). The same under any order.
    let src = "enum E { A(u8), B } context o: Option<u8>; extern fn takes(u8); let a; let b;
               b = match @o { Some(n) => n, None => a }; b = E::B; takes(a);";
    for order in (1..=16).map(Some).chain([None]) {
        let report = check_with(src, order).unwrap_or_else(|error| panic!("{error}"));
        let mut found: Vec<(Cause, bool)> = report
            .rejections
            .iter()
            .map(|r| (r.cause, r.at.iter().any(|site| site.contains("takes(a)"))))
            .collect();
        found.sort();
        let mut expected = vec![(Cause::HeadConflict, false), (Cause::NotAssignable, true)];
        expected.sort();
        assert_eq!(found, expected, "under order {order:?}:\n{:#?}", report.rejections);
        assert_eq!(report.types["a"], "u8");
    }
}

#[test]
fn s3_3_no_constructor_is_read_once_nothing_is_left_that_may_give_one() {
    // An assignment still to be connected, and an `as _` operand still to
    // be decided, are waited for.
    let report = passes("let r; let x = r.f; r = &{f: 1u8};");
    assert_eq!(types(&report, &["r", "x"]), ["&{f: u8}", "u8"]);
    let report = passes("let a; let b = a as _; let x = b.f; a = &{f: 1u8};");
    assert_eq!(types(&report, &["b", "x"]), ["&{f: u8}", "u8"]);
    // With nothing left, the vertex has none: B6 reads the field of it.
    assert_eq!(passes("let r; let x = r.f;").types["r"], "{f: !}");
    let report = passes("extern type Vec<T>; extern fn take<T>(Vec<T>) -> u8; let v; let n = v.take();");
    assert_eq!(report.types["v"], "Vec<!>");
}

// ---- S4, S5: properties and what they wait for ------------------------------------

#[test]
fn s4_a_failed_input_is_absorbed_without_a_rejection_of_its_own() {
    // What reads a property that failed — the decision of `a`, or of a
    // vertex below one that read it — is absorbed.
    for uses in [
        "let b = a; extern fn want(u16); want(b); let c = (b, 1u8);",
        "extern fn f(u8) -> u8; extern fn f(u16) -> u16; let r = f(a);",
        "let s = a.f;",
        "extern fn len(&u8) -> u8; let n = a.len();",
        "let d = a(1u8);",
    ] {
        let report = rejected(&format!("{BAD} {uses}"), Cause::HeadConflict, &["if true { 1u8 } else { true }"], &[]);
        assert_eq!(report.types["a"], "?", "{uses}");
    }
}

#[test]
fn s4_what_an_absorbed_rule_would_have_recorded_on_is_not_absorbed_with_it() {
    // S4 absorbs a property or rule one of whose input properties failed.
    // The S8 of `a` under `Result<V, x>` reads the decision of `a` and is
    // absorbed; `x` reads no failed property. With nothing recorded on it,
    // its constructor and the `?` rule depend on each other, as in the
    // fourteenth row of the table: a second rejection (B5, S9-3).
    for (uses, error) in [("let t = a?;", "error of a?"), ("let (p, q) = a; let z = p?;", "error of p?")] {
        let report = run(&format!("{BAD} {uses}"));
        let causes: Vec<Cause> = report.rejections.iter().map(|r| r.cause).collect();
        assert_eq!(causes.len(), 2, "{uses}\n{:#?}", report.rejections);
        assert!(causes.contains(&Cause::HeadConflict) && causes.contains(&Cause::Deadlock), "{uses}");
        let deadlock = report.rejections.iter().find(|r| r.cause == Cause::Deadlock).expect("checked");
        assert!(deadlock.at.iter().any(|site| site.contains(error)), "{uses}\n{deadlock}");
    }
}

#[test]
fn s4_3_a_type_is_fully_decided_when_every_vertex_below_it_is() {
    // B2-2 reads the full decision of `&v`: the element is decided by the
    // `push` written after.
    let report = passes(&format!(
        "{SLICE} extern fn Vec::new<T>() -> Vec<T>; extern fn push<T>(&mut Vec<T>, T); extern fn first<U>(&[U]) -> U;
         let v = Vec::new(); let n = first(&v); v.push(1u8);"
    ));
    assert_eq!(types(&report, &["v", "n"]), ["Vec<u8>", "u8"]);
}

#[test]
fn s5_1_a_decision_waits_for_its_lower_bounds_and_reads_upper_bounds_only_without_them() {
    // (a), (b): the assignment written after is a lower bound to wait for.
    let report = passes("let x; let y = x; x = 1u8;");
    assert_eq!(types(&report, &["x", "y"]), ["u8", "u8"]);
    // (c): lower bounds that are `!`, or none, leave the upper bounds.
    let report = passes("extern fn g(u8); let a; g(a); let b = a; let d = loop {}; g(d);");
    assert_eq!(types(&report, &["a", "b", "d"]), ["u8", "u8", "u8"]);
    // S6: a vertex decided by stage 1 does not depend on its upper bounds.
    let report = rejected("extern fn g(u8); let a = 1u16; g(a);", Cause::NotAssignable, &["g(a)"], &["a", "parameter 0 of g"]);
    assert_eq!(report.types["a"], "u16");
}

#[test]
fn s5_2_a_child_vertex_is_decided_after_the_vertex_above_it() {
    let report = passes("context p: (u8, (u16, bool)); let (a, (b, d)) = @p;");
    assert_eq!(types(&report, &["a", "b", "d"]), ["u8", "u16", "bool"]);
    // The S8 of the rejected `p` under the pattern is absorbed (S4). The
    // pattern's own vertex is decided, so `a` and `b` below it are decided
    // too — with nothing recorded on them, to `!` (S6 stage 3).
    let src = "let p = if true { (1u8, 2u8) } else { 3u8 }; let (a, b) = p;";
    let report = rejected(src, Cause::HeadConflict, &["if true { (1u8, 2u8) } else { 3u8 }"], &[]);
    assert_eq!(types(&report, &["p", "a", "b"]), ["?", "!", "!"]);
}

#[test]
fn s5_3_a_constructor_waits_for_the_rules_that_record_through_the_vertex_above() {
    // `x` gets its constructor when S8 connects the first item of `p` to it.
    let report = passes(
        "extern type Vec<T>; extern fn len<T>(&Vec<T>) -> u32; context p: (Vec<u8>, u16);
         let (x, _) = @p; let n = x.len(); let m = len(&x);",
    );
    assert_eq!(types(&report, &["x", "n", "m"]), ["Vec<u8>", "u32", "u32"]);
}

#[test]
fn s5_3_a_class_with_a_source_of_constructor_waits_for_no_rule() {
    // The call records on `x`, and reads the constructor of `x` (S5-5):
    // with the source `1u8` that is no cycle; without it, it is row 13.
    let report = passes("extern fn clone<T>(&T) -> T; let x; x = 1u8; x = x.clone();");
    assert_eq!(report.types["x"], "u8");
    rejected("extern fn clone<T>(&T) -> T; let x; x = x.clone();", Cause::Deadlock, &["x.clone()"], &[]);
}

// ---- S6: the decision of one vertex ------------------------------------------------

#[test]
fn s6_a_written_head_is_the_decision_where_every_lower_bound_is_below_it() {
    // `T` of `cell` is one vertex with the written `&u8`, and has the
    // lower bound `&mut u8`.
    let report =
        passes("extern type Cell<T>; extern fn cell<T>(T) -> Cell<T>; context m: &mut u8; let c: Cell<&u8> = cell(@m);");
    assert_eq!(report.types["c"], "Cell<&u8>");
    // Two written heads on one vertex.
    rejected(
        "context f: Fn(&u8) -> u8; let g: Fn(&mut u8) -> u8 = @f;",
        Cause::HeadConflict,
        &["g.Param(0)"],
        &["context f: Fn(&u8) -> u8;.Param(0)", "g.Param(0)"],
    );
}

#[test]
fn s6_stage_1_the_join_of_the_lower_heads_is_the_decision() {
    let report = passes("context c: bool; context m: &mut u8; context s: &u8; let y; y = @m; y = @s; y = loop {};");
    assert_eq!(report.types["y"], "&u8");
    rejected("let x; x = 1u8; x = true;", Cause::HeadConflict, &["x"], &["x = 1u8;", "x = true;"]);
}

#[test]
fn s6_stage_2_the_one_head_of_the_upper_bounds_is_the_decision() {
    let report = passes("extern fn g(u8); extern fn h(u8); let a; g(a); h(a);");
    assert_eq!(report.types["a"], "u8");
    // The heads are not joined: they are the same head or none.
    for (g, h) in [("u8", "u16"), ("&u8", "&mut u8")] {
        let src = format!("extern fn g({g}); extern fn h({h}); let a; g(a); h(a);");
        rejected(&src, Cause::UpperNotUnique, &["a"], &["g(a)", "h(a)"]);
    }
    // Only the heads of the domain count: the literal is the `u8`, which
    // the other boundary then finds not assignable.
    let report = rejected(
        "extern fn g(u8); extern fn h(bool); let x = 1; g(x); h(x);",
        Cause::NotAssignable,
        &["h(x)"],
        &["parameter 0 of h"],
    );
    assert_eq!(report.types["x"], "u8");
    // Identity alone: no conversion is looked for.
    let report = passes(&format!("{SLICE} extern fn g(&[u8]); let a; g(&a);"));
    assert_eq!(report.types["a"], "[u8]");
}

#[test]
fn s6_stage_3_the_default_of_the_domain_is_the_decision() {
    let report = passes("let a; let x = 1; let y = 1.5;");
    assert_eq!(types(&report, &["a", "x", "y"]), ["!", "i32", "f64"]);
    rejected("let x = 3000000000;", Cause::Domain, &["3000000000"], &["3000000000"]);
}

// ---- S7–S9 --------------------------------------------------------------------------

#[test]
fn s7_a_vertex_of_a_cycle_is_still_judged_by_its_own_bounds() {
    // `d` has the lower bounds `&mut a` and `1u8`, which are all there
    // from the text: they do not come to one head (S6, T2-2). The call
    // `b(d)` then closes `a -> &mut a -> d -> x -> a`, a cycle with a
    // child edge (S7). Two rejections, whichever of the two the solve
    // comes to first: the cycle does not stand in for the judgment of `d`.
    let src = "let a; let b; let d; b = |x| a = x; d = &mut a; d = 1u8; a = b(d);";
    for order in (1..=16).map(Some).chain([None]) {
        let report = check_with(src, order).unwrap_or_else(|error| panic!("{error}"));
        let mut causes: Vec<Cause> = report.rejections.iter().map(|r| r.cause).collect();
        causes.sort();
        let mut expected = vec![Cause::HeadConflict, Cause::Occurs];
        expected.sort();
        assert_eq!(causes, expected, "under order {order:?}:\n{:#?}", report.rejections);
    }
}

#[test]
fn s7_a_cycle_with_a_child_edge_is_rejected_at_its_vertices() {
    rejected("let x; x = (x, 1u8);", Cause::Occurs, &["(x, 1u8).Item(0)"], &["x = (x, 1u8);"]);
    rejected("let x; x = [x; 2];", Cause::Occurs, &["[x; 2].Elem"], &["x = [x; 2];"]);
    rejected("let x; let y; x = Some(y); y = Some(x);", Cause::Occurs, &["Some(x)", "Some(y)"], &["x = Some(y);", "y = Some(x);"]);
    // Height-preserving edges alone make no infinite type.
    let report = passes("let x; x = x; let a; let b; a = b; b = a; a = 1u8;");
    assert_eq!(types(&report, &["x", "a", "b"]), ["!", "u8", "u8"]);
}

#[test]
fn s8_structure_is_propagated_position_by_position_at_every_depth() {
    let report = passes("context p: Option<(u8, &mut u16)>; let q: Option<(u8, &u16)> = @p; let (a, (b, d)) = ((1u8, 2u8), (3u16, (4u32, true)));");
    assert_eq!(types(&report, &["q", "a", "b", "d"]), ["Option<(u8, &u16)>", "(u8, u8)", "u16", "(u32, bool)"]);
    // A child takes its upper bound through the vertex above it.
    let report = passes("let p = (1, (2, 3)); let q: (u8, (u16, u32)) = p;");
    assert_eq!(report.types["p"], "(u8, (u16, u32))");
}

#[test]
fn s8_a_reference_goes_through_the_slice_signature_wherever_it_stands() {
    for (decl, uses) in [
        ("extern fn fill(&mut [u8]);", "fill(&mut a);"),
        ("extern fn fill(&mut [u8]);", "a.fill();"),
        ("extern fn sum(&[u8]) -> u8;", "let r = &mut a; sum(r);"),
        ("extern fn sum(Option<&[u8]>) -> u8;", "sum(Some(&a));"),
        ("extern fn sum((&[u8], u8)) -> u8;", "sum((&a, 1));"),
        ("", "let o: Option<Option<&[u8]>> = Some(Some(&a));"),
    ] {
        let report = passes(&format!("{decl} let mut a = [0; 4]; {uses}"));
        assert_eq!(report.types["a"], "[u8; 4]", "{uses}");
    }
}

#[test]
fn s9_1_vertices_that_wait_for_one_another_as_bounds_are_one_vertex() {
    // (a): lower bounds of each other.
    let report = passes("let a; let b; a = b; b = a; a = 1u8;");
    assert_eq!(types(&report, &["a", "b"]), ["u8", "u8"]);
    // (b): a vertex without lower bounds and the vertex without a written
    // head above it, link after link.
    let report = passes("let x = 1; let y = x; let z = y; let w: u16 = z;");
    assert_eq!(types(&report, &["x", "y", "z", "w"]), ["u16", "u16", "u16", "u16"]);
}

#[test]
fn s9_3_a_component_no_rule_settles_is_rejected() {
    rejected("let x; x = x.f;", Cause::Deadlock, &["x.f"], &["x.f"]);
    rejected(&format!("{TWO} let x; x = f(x);"), Cause::Deadlock, &["f(x)"], &["f(x)"]);
}

// ---- B1: coercions -------------------------------------------------------------------

#[test]
fn b1_1_the_builtin_signatures_hold_at_a_parameter_upper_bound_and_no_other_does() {
    // `(&mut T) -> &T`: at a call, through a `let`, at an assignment, at a
    // receiver that stands as it is.
    let report = passes(
        "context m: &mut u8; extern fn rd(&u8) -> u8;
         let a = rd(@m); let r = @m; let b = rd(r); let s: &u8 = @m; let d = @m.rd();",
    );
    assert_eq!(types(&report, &["a", "b", "s", "d", "r"]), ["u8", "u8", "&u8", "u8", "&mut u8"]);
    // `(!) -> T`.
    passes("extern fn rd(u8) -> u8; let a = rd(loop {}); fn f() -> u8 { return 1u8; } fn g() -> u8 { loop {} }");
    // `(&[T; n]) -> &[T]` and `(&mut [T; n]) -> &mut [T]`.
    let report = passes(
        "let mut a = [0u8; 4]; let r: &[u8] = &a; let m: &mut [u8] = &mut a;
         extern fn sum(&[u8]) -> u8; let s = sum(&a);",
    );
    assert_eq!(types(&report, &["r", "m", "s"]), ["&[u8]", "&mut [u8]", "u8"]);
    // Nothing else: not `&` to `&mut`, not an array to a slice of another
    // kind of reference, of no reference, or of another element.
    for src in [
        "context s: &u8; extern fn wr(&mut u8); wr(@s);",
        "let a = [0u8; 4]; extern fn wr(&mut [u8]); wr(&a);",
        "let a = [0u8; 4]; extern fn wr([u8]); wr(a);",
        "let a = [0u8; 4]; extern fn wr(&[u16]); wr(&a);",
    ] {
        let last = src.rsplit("; ").next().expect("a call").trim_end_matches(';');
        rejected(src, Cause::NotAssignable, &[last], &["parameter 0 of wr"]);
    }
}

#[test]
fn b1_2_an_index_is_coerced_one_way() {
    // More variants of an `Error`, of an `enum`.
    let report = passes(
        "enum E { A(u8), B } extern fn take(E); context e: Error{A(u8)};
         let w: Error{A(u8), B(bool)} = @e; take(E::B); let v = E::A(1); take(v);",
    );
    assert_eq!(types(&report, &["w", "v"]), ["Error{A(u8), B(bool)}", "E{A}"]);
    rejected(
        "context e: Error{A(u8), B(bool)}; let w: Error{A(u8)} = @e;",
        Cause::NotAssignable,
        &["let w: Error{A(u8)} = @e;"],
        &["context e: Error{A(u8), B(bool)};", "w"],
    );
    // Fewer fields of a record; S8 goes on below the fields that are left.
    let report = passes("fn f(r: {a: u8}) {} f({a: 1, b: 2}); let r = {a: 3, b: true}; f(r);");
    assert_eq!(report.types["r"], "{a: u8, b: bool}");
    rejected("fn f(r: {a: u8, b: u8}) {} f({a: 1});", Cause::NotAssignable, &["f({a: 1})"], &["parameter 0 of f", "{a: 1}"]);
    // A scheme under a written scheme head: the closures of `f` are no
    // subset of the one closure written.
    rejected("let f = |x| x; (|y| y) = f;", Cause::NotAssignable, &["(|y| y) = f;"], &["f", "|y| y"]);
}

#[test]
fn b1_3_a_scheme_is_instantiated_for_the_function_type_above_it() {
    let report = passes(
        "extern fn ap(Fn(u8) -> u8) -> u8; extern fn add(u8, u8) -> u8;
         let r = ap(|x| x + 1); let f = |y| y; let s = ap(f); let t = f(true);",
    );
    assert_eq!(types(&report, &["r", "s", "t"]), ["u8", "u8", "bool"]);
    // Below a covariant position as at the root (S8).
    passes("extern fn ap(Option<Fn(u8) -> u8>) -> u8; let r = ap(Some(|x| x));");
    rejected("extern fn ap(Fn(u8) -> u8) -> u8; let r = ap(|x, y| x);", Cause::NotAssignable, &["ap(|x, y| x)"], &["|x, y| x"]);
}

// ---- B2: declared conversions -----------------------------------------------------------

#[test]
fn b2_a_conversion_is_a_declaration_with_a_written_root_and_a_result_bound_by_its_parameter() {
    for decl in [
        "extern conv fn bad<T>(T) -> u8",
        "extern conv fn bad<T, U>(&T) -> U",
        "extern conv fn bad(u8, u8) -> u16",
    ] {
        assert!(rejections(&format!("{decl};")).is_empty(), "{decl}");
    }
    // A declaration that has not the form converts nothing.
    let found = rejections("extern conv fn bad<T, U>(T) -> U; extern fn want(u8); want(true);");
    assert!(found.contains(&(Cause::NotAssignable, "want(true)".to_string())), "{found:?}");
}

#[test]
fn b2_1_a_conversion_applies_to_the_root_of_the_argument_of_any_call() {
    // A `let`, an assignment, a last expression, a `return`.
    let report = passes(&format!(
        "{SLICE} context v: Vec<u8>; let s: &[u8] = &@v; let t: &[u8]; t = &@v;
         fn f(v: &Vec<u8>) -> &[u8] {{ v }} fn g(v: &Vec<u8>) -> &[u8] {{ return v; }}"
    ));
    assert_eq!(types(&report, &["s", "t"]), ["&[u8]", "&[u8]"]);
    // Not to an upper bound S8 propagated to a child.
    let below = format!("{SLICE} context v: Vec<u8>; let x: (&[u8], u8) = (&@v, 1);");
    rejected(&below, Cause::NotAssignable, &["let x: (&[u8], u8) = (&@v, 1);"], &["x"]);
}

#[test]
fn b2_2_a_conversion_is_tried_on_the_full_decision_of_its_argument() {
    // The vertices below `&a as _` are decided by stage 1, from the
    // operand's (B4): they wait for nothing the conversion goes on to
    // record (S6: a vertex decided by stage 1 does not depend on upper
    // bounds). So the argument is decided in full, `&Vec<u8>`, before the
    // conversion is tried, and `widen`, which takes `&Vec<bool>`, is on
    // no path of it: the one path is `as_slice`. An unrelated conversion
    // in the declarations changes nothing, under any order.
    let src = "extern type Vec<T>; extern conv fn as_slice<T>(&Vec<T>) -> &[T];
               extern conv fn widen(&Vec<bool>) -> &Vec<u8>;
               extern fn g(&[u8]); extern fn h(&Vec<u8>);
               let a; h(&a); g(&a as _);";
    for order in (1..=32).map(Some).chain([None]) {
        let report = check_with(src, order).unwrap_or_else(|error| panic!("{error}"));
        assert!(report.passes(), "under order {order:?}:\n{:#?}", report.rejections);
        assert_eq!(report.types["a"], "Vec<u8>");
    }
}

#[test]
fn s5_1_a_call_whose_candidate_is_not_selected_yet_can_record_what_its_conversion_would() {
    // The element of `v` has no lower bound but the literal it is made one
    // with (S9-1): it is decided from its upper bounds, and the one it gets
    // is the `u8` that `as_slice` puts on it (B2-3) once `sum2` is selected
    // (B7) and graded (B8-2). The selection waits for the constructor of
    // `a`, which S8 brings through three patterns; all that while it is a
    // pending rule that can record on the element (S5-1 (a)), and the
    // element is not decided to its default type before.
    let src = "extern type Vec<T>; extern conv fn as_slice<T>(&Vec<T>) -> &[T];
               extern fn Vec::new<T>() -> Vec<T>; extern fn push<T>(&mut Vec<T>, T);
               extern fn sum2(&[u8], u16) -> u8; extern fn sum2(&[u8], bool) -> u8;
               let mut v = Vec::new(); v.push(1);
               let t = (((2u16, 0u8), 0u8), 0u8); let (p, _) = t; let (q, _) = p; let (a, _) = q;
               let s = sum2(&v, a);";
    for order in (1..=16).map(Some).chain([None]) {
        let report = check_with(src, order).unwrap_or_else(|error| panic!("{error}"));
        assert!(report.passes(), "under order {order:?}:\n{:#?}", report.rejections);
        assert_eq!(report.types["v"], "Vec<u8>");
    }
}

#[test]
fn one_pattern_in_parentheses_is_that_pattern() {
    let report = check("let (b) = (1u8); let (c,) = (2u16,);").unwrap_or_else(|error| panic!("{error}"));
    assert!(report.passes(), "{:#?}", report.rejections);
    assert_eq!((report.types["b"].as_str(), report.types["c"].as_str()), ("u8", "u16"));
}

#[test]
fn b1_1_a_reference_to_a_reference_goes_under_a_reference_to_what_it_refers_to() {
    // `(&&T) -> &T`, settled by constructors (B8-2): the argument's target
    // is a reference, and the parameter's target is written with a
    // constructor that is none. Its result meets the parameter again, so
    // as many references are taken off as there are too many; what is left
    // meets the parameter as any argument does — here B1-2 below `&`.
    let report = passes("extern fn f(&{a: u8}) -> u8; let x = {a: 1u8, b: true}; let n = f(&&&&&&&x);");
    assert_eq!(types(&report, &["n", "x"]), ["u8", "{a: u8, b: bool}"]);
    let vec = "extern type Vec<T>; extern conv fn as_slice<T>(&Vec<T>) -> &[T]; extern fn Vec::new<T>() -> Vec<T>;
               extern fn call(&Vec<u8>) -> u8; extern fn put(&mut Vec<u8>) -> u8; extern fn sum(&[u8]) -> u8;";
    for (body, name, ty) in [
        // Each step reads the constructor of one vertex more: `y` has none,
        // and is decided from the parameter (stage 2).
        ("let y; let x = &y; let n = call(&&x);", "y", "Vec<u8>"),
        // To `&` from either kind of inner reference.
        ("let mut v = Vec::new(); let n = call(&&mut &v);", "v", "Vec<u8>"),
        // To `&mut` where every reference is `&mut`.
        ("let mut v = Vec::new(); let n = put(&mut &mut &mut v);", "v", "Vec<u8>"),
        // A declared conversion is tried once no coercion holds (B8-2):
        // after the references are off.
        ("let v = Vec::new(); let n = sum(&&&v);", "v", "Vec<u8>"),
    ] {
        let src = format!("{vec} {body}");
        for order in (1..=16).map(Some).chain([None]) {
            let report = check_with(&src, order).unwrap_or_else(|error| panic!("{error}"));
            assert!(report.passes(), "under order {order:?}:\n{src}\n{:#?}", report.rejections);
            assert_eq!(report.types[name], ty, "{src}");
        }
    }
    // B7-1: a candidate reads the constructor of the argument vertex that
    // corresponds to its parameter's position — below `&&`, what the inner
    // reference refers to. `&&[u8]` is `len(&[u8])`'s and not `len(&Vec<u8>)`'s.
    let report = passes(&format!(
        "{vec} extern fn len(&Vec<u8>) -> u32; extern fn len(&[u8]) -> u8; context s: &[u8]; let e = len(&@s);"
    ));
    assert_eq!(report.types["e"], "u8");
    // The parameter's target has no written constructor: the argument is an
    // exact match as it stands, and exact match comes first (B8).
    let report = passes("extern fn g<U>(&U) -> U; let y = 1u8; let n = g(&&y);");
    assert_eq!(report.types["n"], "&u8");
    // No `&mut` comes out of a shared reference.
    let report = check(&format!("{vec} let v = Vec::new(); let n = put(&mut &v);")).unwrap_or_else(|e| panic!("{e}"));
    assert!(!report.passes());
}

#[test]
fn t3_an_enum_may_hold_itself_in_a_payload() {
    // The type of a value is finite: the head of `L::Cons(L::Nil)` has the
    // variant `Cons` alone, and its payload the variant `Nil` alone. The
    // payload of a variant has the declared type (T3) where something
    // comes to it — a pattern, an argument — and no deeper than that.
    let list = "enum L { Nil, Cons(L) }";
    for order in (1..=8).map(Some).chain([None]) {
        let src = format!(
            "{list} extern fn f(L); let l = L::Cons(L::Cons(L::Nil)); f(l);
             let x = match l {{ L::Nil => 0u8, L::Cons(t) => match t {{ L::Nil => 1u8, L::Cons(u) => 2u8 }} }};"
        );
        let report = check_with(&src, order).unwrap_or_else(|error| panic!("{error}"));
        assert!(report.passes(), "under order {order:?}: {:#?}", report.rejections);
        assert_eq!(types(&report, &["l", "t", "u", "x"]), ["L{Cons}", "L{Cons, Nil}", "L{Cons, Nil}", "u8"]);
    }
    let report = passes(&format!(
        "{list} fn len(l: L) -> u8 {{ match l {{ L::Nil => 0u8, L::Cons(t) => len(t) }} }} let r = len(L::Cons(L::Nil));"
    ));
    assert_eq!(report.types["r"], "u8");
    // Through another type as well.
    passes("extern type Vec<T>; extern fn Vec::new<T>() -> Vec<T>; enum Tree { Leaf(u8), Node(Vec<Tree>) }
            let t = Tree::Node(Vec::new()); let u = Tree::Leaf(1);");
    // The payload is still held to the declared type.
    assert_eq!(rejections(&format!("{list} let l = L::Cons(1u8);")), one(Cause::NotAssignable, "L::Cons(1u8)"));
}

#[test]
fn b2_2_one_coercion_may_come_first_and_the_simple_path_is_the_only_one() {
    let conv = "extern type A; extern type B; extern type C; extern conv fn ab(&A) -> B; extern fn want(B);";
    passes(&format!("{conv} context a: &mut A; want(@a);"));
    // Two coercions are not one.
    rejected(&format!("{conv} context a: &mut &mut A; want(@a);"), Cause::NotAssignable, &["want(@a)"], &["parameter 0 of want"]);
    // Two simple paths: `A -> C` and `A -> B -> C`.
    rejected(
        "extern type A; extern type B; extern type C;
         extern conv fn ab(A) -> B; extern conv fn bc(B) -> C; extern conv fn ac(A) -> C;
         extern fn want(C); context a: A; want(@a);",
        Cause::NotAssignable,
        &["want(@a)"],
        &["extern conv fn ab(A) -> B", "extern conv fn bc(B) -> C", "extern conv fn ac(A) -> C"],
    );
}

#[test]
fn b2_3_the_parameter_is_an_upper_bound_of_the_result_of_the_conversion() {
    // `U` takes its lower bound from the `&[u8]` the conversion gives: at
    // the call, through a `let`, and after B6.
    let report = passes(&format!(
        "{SLICE} extern fn first<U>(&[U]) -> U; context v: Vec<u8>;
         let a = first(&@v); let r = &@v; let b = first(r); let d = @v.first();"
    ));
    assert_eq!(types(&report, &["a", "b", "d"]), ["u8", "u8", "u8"]);
}

// ---- B3, B4 -------------------------------------------------------------------------------

#[test]
fn b3_1_every_place_takes_a_value_as_a_parameter_takes_an_argument() {
    let report = passes(
        "context k: u8; @k = 2; let r = {f: 1u8}; r.f = 2; let p = &mut 1u8; *p = 3;
         let x; x = 4u8; let y: u16 = 5; context c: bool; let j = if @c { 6u8 } else { 7 };",
    );
    assert_eq!(types(&report, &["r", "p", "x", "y", "j"]), ["{f: u8}", "&mut u8", "u8", "u16", "u8"]);
    // A target with a written head is a parameter upper bound (B8-2).
    rejected("context k: u8; @k = true;", Cause::NotAssignable, &["@k = true;"], &["context k: u8;", "true"]);
    rejected("let y: u16 = true;", Cause::NotAssignable, &["let y: u16 = true;"], &["y", "true"]);
    // A target without one takes a general lower bound (B8-1).
    rejected("let r = {f: 1u8}; r.f = true;", Cause::HeadConflict, &["r.f"], &["r.f = true;"]);
    rejected("let p = &mut 1u8; *p = true;", Cause::HeadConflict, &["p.Target"], &["*p = true;"]);
}

#[test]
fn b3_2_a_return_and_the_last_expression_go_to_the_one_result_vertex_of_the_body() {
    // A result vertex with a written head, by either way.
    assert_eq!(
        rejections("fn f() -> u8 { true } fn g() -> u8 { return true; }"),
        [(Cause::NotAssignable, "fn f() -> u8".to_string()), (Cause::NotAssignable, "return true;".to_string())]
    );
    // The result vertex of a lambda: both ways are lower bounds of it.
    let report = passes(
        "let f = |x| { return x; }; let a = f(1u8);
         let g = |c| { if c { return 1u8; } else { }; 2u8 }; let b = g(true);",
    );
    assert_eq!(types(&report, &["a", "b"]), ["u8", "u8"]);
    rejected(
        "let f = |c| { if c { return 1u8; } else { }; true }; let b = f(true);",
        Cause::HeadConflict,
        &["result of |c|"],
        &["return 1u8;"],
    );
}

#[test]
fn b4_the_result_of_as_takes_the_decision_of_the_operand_and_gives_nothing_back() {
    // `b` is no upper bound of `a`: the literal takes its default.
    let report = rejected("let a = 1; let b = a as _; let c: u16 = b;", Cause::NotAssignable, &["let c: u16 = b;"], &["b", "c"]);
    assert_eq!(types(&report, &["a", "b"]), ["i32", "i32"]);
    // At every depth a vertex of its own, with the operand's head.
    let report = passes("let a = (1u8, &mut 2u8); let b = a as _; let c: (u8, &u8) = b;");
    assert_eq!(types(&report, &["a", "b"]), ["(u8, &mut u8)", "(u8, &mut u8)"]);
    // The decision of the operand is waited for, and is a lower head of
    // stage 1 like any other.
    assert_eq!(passes("let a; let b = a as _; a = 1u8;").types["b"], "u8");
    rejected("let a = 1u8; let b = a as _; b = true;", Cause::HeadConflict, &["b"], &["b = true;"]);
}

// ---- B5 -----------------------------------------------------------------------------------

#[test]
fn b5_the_operand_is_coerced_and_not_converted_and_its_value_is_the_expression() {
    let found = rejections(
        "extern type Vec<T>; extern conv fn to_res<T>(Vec<T>) -> Result<T, u8>; context v: Vec<u8>;
         fn f() -> Result<u8, Error<u8>> { let x = @v?; Ok(x) }",
    );
    assert!(found.contains(&(Cause::NotAssignable, "@v?".to_string())), "{found:?}");
    // `V <= e?`, in a `fn`, a lambda and the script.
    let report = passes(
        "extern fn mk() -> Result<u8, u16>; fn f() -> Result<bool, _> { let a = mk()?; Ok(true) }
         let s = |u| { let b = mk()?; Ok(b) }; let d = mk()?;",
    );
    assert_eq!(types(&report, &["f::a", "d"]), ["u8", "u8"]);
}

#[test]
fn b5_1_every_named_type_becomes_the_one_variant_of_its_name() {
    for (decl, name) in [("enum N { Bad }", "N"), ("struct N { c: u8 }", "N"), ("extern type N;", "N")] {
        let report = passes(&format!("{decl} extern fn g() -> Result<u8, {name}>; fn f() -> Result<u8, _> {{ let v = g()?; Ok(v) }}"));
        assert_eq!(report.signatures["f"], "f() -> Result<u8, Error{N(N)}>", "{decl}");
    }
}

#[test]
fn b5_3_every_type_without_a_name_goes_below_the_unnamed_error() {
    for (err, passed) in [("u16", "Error<u16>"), ("(u16, bool)", "Error<(u16, bool)>"), ("Error<u16>", "Error<Error<u16>>"), ("&str", "Error<&str>")] {
        let report = passes(&format!("extern fn g() -> Result<u8, {err}>; fn f() -> Result<bool, _> {{ g()?; Ok(true) }}"));
        assert_eq!(report.signatures["f"], format!("f() -> Result<bool, {passed}>"));
    }
    // The return it is passed to may have the head written.
    passes("extern fn g() -> Result<u8, u16>; fn f() -> Result<bool, Error<u16>> { g()?; Ok(true) }");
    rejected(
        "extern fn g() -> Result<u8, u16>; fn f() -> Result<bool, u16> { g()?; Ok(true) }",
        Cause::NotAssignable,
        &["g()?"],
        &["result of f"],
    );
}

#[test]
fn b5_4_an_error_without_a_constructor_is_rejected() {
    rejected(
        "fn f() -> Result<u8, u16> { let v = Ok(1u8)?; Ok(v) }",
        Cause::NoAlternative,
        &["Ok(1u8)?"],
        &["error of Ok(1u8)?"],
    );
}

// ---- B6: the cells of the table ---------------------------------------------------------------

const LEN: &str = "extern type Vec<T>; extern fn len<T>(&Vec<T>) -> u32;";

#[test]
fn b6_the_receiver_stands_as_it_is_where_its_constructor_is_the_first_parameters() {
    let report = passes(&format!(
        "{LEN} extern fn take<T>(Vec<T>) -> u8; context v: Vec<u8>; context r: &Vec<u8>; context m: &mut Vec<u8>;
         let a = @v.take(); let b = @r.len(); let d = @m.len();"
    ));
    assert_eq!(types(&report, &["a", "b", "d"]), ["u8", "u32", "u32"]);
    // As it is, with no second reference: the one too many is taken off
    // at the boundary (B1-1 `(&&T) -> &T`).
    let report = passes(&format!("{LEN} context v: &&Vec<u8>; let a = @v.len();"));
    assert_eq!(report.types["a"], "u32");
    rejected(
        "extern type Vec<T>; extern fn clear<T>(&mut Vec<T>); context v: &Vec<u8>; @v.clear();",
        Cause::NotAssignable,
        &["@v.clear()"],
        &["context v: &Vec<u8>;", "parameter 0 of clear"],
    );
}

#[test]
fn b6_a_receiver_without_a_constructor_stands_as_it_is_unless_the_first_parameter_is_a_reference() {
    let report = passes("extern type Vec<T>; extern fn take<T>(Vec<T>) -> u8; let v; let n = v.take();");
    assert_eq!(report.types["v"], "Vec<!>");
    // Against `&Vec<T>` it does not: the reference is added.
    let report = passes(&format!("{LEN} let v; let n = v.len();"));
    assert_eq!(report.types["v"], "Vec<!>");
}

#[test]
fn b6_the_added_reference_is_the_head_of_the_first_parameter_and_mut_is_tried_first() {
    let report = passes(
        "extern type Vec<T>; extern fn pick(&mut Vec<u8>) -> u8; extern fn pick(&Vec<u8>) -> u16;
         extern fn only(&Vec<u8>) -> bool; context v: Vec<u8>; let a = @v.pick(); let b = @v.only();",
    );
    assert_eq!(types(&report, &["a", "b"]), ["u8", "bool"]);
    // No alternative is true: every one of them is the cause.
    rejected(
        "extern type Vec<T>; extern fn len(Vec<u8>) -> u32; let n = 1u8.len();",
        Cause::NoAlternative,
        &["1u8.len()"],
        &["extern fn len(Vec<u8>) -> u32"],
    );
}

#[test]
fn b6_after_the_adjustment_the_method_call_is_the_function_call() {
    // The same candidates (B7), the same boundary (B8), the same result.
    let report = passes(&format!(
        "{SLICE} extern fn len(&Vec<u8>) -> u32; extern fn len(&[u8]) -> u8; context v: Vec<u8>; context s: &[u8];
         let a = len(&@v); let b = @v.len(); let d = len(@s); let e = @s.len();"
    ));
    assert_eq!(types(&report, &["a", "b", "d", "e"]), ["u32", "u32", "u8", "u8"]);
    let report = passes("struct S { v: u8 } impl S { fn get(self: &S) -> u8 { self.v } } context s: S; let a = @s.get(); let b = get(&@s);");
    assert_eq!(types(&report, &["a", "b"]), ["u8", "u8"]);
}

#[test]
fn b6_a_field_is_read_of_the_first_vertex_that_is_no_reference() {
    let report = passes(
        "context r: {f: u8}; context p: &{f: u8}; context q: &mut &{f: u8};
         let x = @r.f; let y = @p.f; let z = @q.f; let l = @p; let w = l.f;",
    );
    assert_eq!(types(&report, &["x", "y", "z", "w"]), ["u8", "u8", "u8", "u8"]);
    // Without a constructor the vertex is taken as it is: a record.
    let report = passes("let r; let x = r.f; let y: u8 = x;");
    assert_eq!(report.types["r"], "{f: u8}");
    // What is found there is no record with the field.
    rejected("context r: u8; let x = @r.f;", Cause::NotAssignable, &["@r.f"], &["context r: u8;"]);
    rejected("context p: &u8; let y = @p.f;", Cause::NotAssignable, &["@p.f"], &["context p: &u8;.Target"]);
}

// ---- B7, B8 ---------------------------------------------------------------------------------

#[test]
fn b7_1_a_candidate_reads_constructors_and_domains_at_every_written_position() {
    // The domain of a literal.
    let report = passes(
        "extern fn add(u8, u8) -> u8; extern fn add(f32, f32) -> f32; extern fn wide(u8) -> u8; extern fn wide(u16) -> u16;
         let y = add(1, 2); let z = add(1.5, 2.5); let w = wide(300);",
    );
    assert_eq!(types(&report, &["y", "z", "w"]), ["u8", "f32", "u16"]);
    // A constructor below the root, directly and through a `let`.
    let report = passes(
        "extern fn f(Option<u8>) -> u8; extern fn f(Option<u16>) -> u16;
         let a = f(Some(1u16)); let o = Some(2u8); let b = f(o);",
    );
    assert_eq!(types(&report, &["a", "b"]), ["u16", "u8"]);
}

#[test]
fn b7_2_a_candidate_no_extension_of_the_argument_is_assignable_to_is_false() {
    // Every candidate false: all of them are the cause (R1).
    rejected(
        "extern fn f(u8); extern fn f(u16); extern fn f(bool); f(\"s\");",
        Cause::NoAlternative,
        &["f(\"s\")"],
        &["extern fn f(u8)", "extern fn f(u16)", "extern fn f(bool)"],
    );
    // A candidate of another number of parameters is false.
    let report = passes("extern fn f(u8) -> u8; extern fn f(u8, u8) -> u16; let a = f(1); let b = f(1, 2);");
    assert_eq!(types(&report, &["a", "b"]), ["u8", "u16"]);
    // What is assignable by a coercion or by a conversion is true.
    let report = passes(&format!(
        "{SLICE} extern fn f(&[u8]) -> u8; extern fn f(bool) -> bool; extern fn g(&u8) -> u8; extern fn g(bool) -> bool;
         context v: Vec<u8>; context m: &mut u8; let a = f(&@v); let b = g(@m);"
    ));
    assert_eq!(types(&report, &["a", "b"]), ["u8", "u8"]);
}

#[test]
fn b7_an_argument_without_a_constructor_is_decided_with_what_the_candidates_offer() {
    // Where constructors and domains leave more than one candidate, an
    // argument without a constructor takes what they write at its place as
    // upper bounds, all at once, and is decided with them: where they are
    // not one head, the domain says which — its default type, if that is
    // among them (T5). The call reads that decision and selects.
    let add = "extern fn add(u8, u8) -> u8; extern fn add(i32, i32) -> i32;";
    for (body, name, ty) in [
        ("let z = 1 + 2;", "z", "i32"),
        ("let a = 1; let z = a + 2;", "a", "i32"),
        ("let z = 1 + 2 + 3;", "z", "i32"),
        ("let f = |a, b| a + b; let r = f(1, 2);", "r", "i32"),
        // A constructor at one argument tells the candidates apart.
        ("let z = 1 + 2u8;", "z", "u8"),
    ] {
        let src = format!("{add} {body}");
        for order in (1..=16).map(Some).chain([None]) {
            let report = check_with(&src, order).unwrap_or_else(|error| panic!("{error}"));
            assert!(report.passes(), "under order {order:?}:\n{src}\n{:#?}", report.rejections);
            assert_eq!(report.types[name], ty, "{src}");
        }
    }
    // B7-1: the upper bound of the result is not read. The literals are
    // `i32`, and the result does not go into `u8`.
    assert_eq!(rejections(&format!("{add} let x: u8 = 1 + 2;")), one(Cause::NotAssignable, "let x: u8 = 1 + 2;"));
}

#[test]
fn b7_3_the_candidate_highest_at_every_argument_is_chosen_or_none_is() {
    let two = "extern fn two(&mut u8, &u8) -> u8; extern fn two(&u8, &mut u8) -> u16; context x: u8; context y: u8;";
    assert_eq!(passes(&format!("{two} let a = two(&mut @x, &@y);")).types["a"], "u8");
    // Each candidate is highest at one argument.
    rejected(
        &format!("{two} let a = two(&mut @x, &mut @y);"),
        Cause::NoAlternative,
        &["two(&mut @x, &mut @y)"],
        &["extern fn two(&mut u8, &u8) -> u8", "extern fn two(&u8, &mut u8) -> u16"],
    );
    // The cause is the candidates that are not false, and no other: the
    // upper bounds they offer the literal are what it cannot be decided
    // from.
    let report = run("extern fn f(u8); extern fn f(u16); extern fn f(bool); f(1);");
    let [rejection] = &report.rejections[..] else {
        panic!("{:#?}", report.rejections);
    };
    assert_eq!(rejection.cause, Cause::UpperNotUnique);
    let because: Vec<&str> = rejection.because.iter().map(|s| &**s).collect();
    assert_eq!(because, ["extern fn f(u16)", "extern fn f(u8)"]);
}

#[test]
fn b8_1_an_argument_is_connected_to_a_parameter_without_a_written_head() {
    // `T` takes a general lower bound: a type, or — being a type vertex — a
    // scheme as `Fn` (P1-1).
    let report = passes("extern fn id<T>(T) -> T; let a = id(1u8); let f = id(|x| x); let b = f(2u8);");
    assert_eq!(types(&report, &["a", "f", "b"]), ["u8", "Fn(u8) -> u8", "u8"]);
}

#[test]
fn b8_2_a_written_parameter_is_matched_coerced_to_or_converted_to() {
    let report = passes(&format!(
        "{SLICE} extern fn want(&u8); extern fn sl(&[u8]); context m: &mut u8; context v: Vec<u8>;
         let x = 1; want(&x); want(@m); sl(&@v);"
    ));
    assert_eq!(report.types["x"], "u8");
    // The constructors differ, at the root or below it, and nothing
    // converts: rejected at the call, for the two types.
    rejected("extern fn want(u8); want(1u16);", Cause::NotAssignable, &["want(1u16)"], &["1u16", "parameter 0 of want"]);
    rejected(
        "extern fn want(Option<u8>); want(Some(1u16));",
        Cause::NotAssignable,
        &["want(Some(1u16))"],
        &["Some(1u16)", "parameter 0 of want"],
    );
    // Whether the coercion holds is checked once the argument is decided.
    rejected("context s: &u8; extern fn want(&mut u8); let r = @s; want(r);", Cause::NotAssignable, &["want(r)"], &["r"]);
}

#[test]
fn b8_3_the_result_of_the_signature_is_connected_to_the_call_expression() {
    // To a target without a written head it is a lower bound, and under a
    // written one a parameter upper bound.
    let report = passes("extern fn mk<T>() -> T; extern fn one() -> u8; let x: u16 = mk(); let y = mk(); let z = one();");
    assert_eq!(types(&report, &["x", "y", "z"]), ["u16", "!", "u8"]);
    rejected("extern fn one() -> u8; let x: u16 = one();", Cause::NotAssignable, &["let x: u16 = one();"], &["one()", "x"]);
}

// ---- P1: type vertices hold no scheme --------------------------------------------------------

#[test]
fn p1_1_reads_whether_what_is_passed_is_a_scheme_once_that_is_settled() {
    // `mk(1u8)` is a scheme only once `mk` is instantiated: the class of
    // the call's vertex has no constructor before. The connection of it to
    // a type vertex whose head no text wrote reads that constructor
    // (S5-5), so it is made after — and the target is a vertex with the
    // head `Fn` (P1-1), under any order of steps.
    let vec = "extern type Vec<T>; extern fn Vec::new<T>() -> Vec<T>; extern fn push<T>(&mut Vec<T>, T);";
    for (src, name, ty) in [
        (
            format!("{vec} let mut hs = Vec::new(); let add = |h| hs.push(h); let mk = |k| |x| (k, x); add(mk(1u8));"),
            "hs",
            "Vec<Fn(!) -> (u8, !)>",
        ),
        (
            "extern fn id<T>(T) -> T; let mk = |k| |x| (k, x); let f = id(mk(1u8)); let r = f(true);".to_string(),
            "r",
            "(u8, bool)",
        ),
        ("let mk = |k| |x| (k, x); let h = mk(1u8); let p = (h, 2u8);".to_string(), "p", "(Fn(!) -> (u8, !), u8)"),
    ] {
        for order in (1..=16).map(Some).chain([None]) {
            let report = check_with(&src, order).unwrap_or_else(|error| panic!("{error}"));
            assert!(report.passes(), "under order {order:?}:\n{src}\n{:#?}", report.rejections);
            assert_eq!(report.types[name], ty, "{src}");
        }
    }
}

#[test]
fn p1_1_says_what_the_vertex_is_for_every_connection_to_it() {
    // `d` is the target of `&d`, a child vertex and so a type vertex; no
    // text wrote its head. A lambda is passed to it: it is a vertex with
    // the head `Fn` (P1-1) — for `d = a` too, wherever that is written:
    // `d` is a parameter upper bound of `a` (§1.2), which is decided by it
    // (S6 stage 2).
    for src in [
        "let a; let d; let r = &d; d = a; d = |y| y; let n = d(1u8);",
        "let a; let d; let r = &d; d = |y| y; d = a; let n = d(1u8);",
    ] {
        for order in (1..=12).map(Some).chain([None]) {
            let report = check_with(src, order).unwrap_or_else(|error| panic!("{error}"));
            assert!(report.passes(), "under order {order:?}:\n{src}\n{:#?}", report.rejections);
            assert_eq!(types(&report, &["a", "d", "n"]), ["Fn(u8) -> u8", "Fn(u8) -> u8", "u8"], "{src}");
        }
    }
}

#[test]
fn p1_1_a_type_vertex_without_a_head_that_is_called_or_passed_a_scheme_has_the_head_fn() {
    // Called: the parameter `f` is one `Fn`, whatever is passed.
    let report = passes("let ap = |f, x| f(x); let a = ap(|n| n, 1u8); let b = ap(|t| t, true);");
    assert_eq!(types(&report, &["a", "b"]), ["u8", "bool"]);
    rejected(
        "let ap = |f| (f(1u8), f(true)); let a = ap(|n| n);",
        Cause::HeadConflict,
        &["parameter 0 of the callee f"],
        &["f(1u8)", "f(true)"],
    );
    // Passed a scheme: the child of a tuple, and a declared type parameter.
    let report = passes("let p = (|x| x, 1u8); let (f, n) = p; let a = f(2u8); let b = f(3u8);");
    assert_eq!(types(&report, &["p", "f"]), ["(Fn(u8) -> u8, u8)", "Fn(u8) -> u8"]);
    rejected(
        "let p = (|x| x, 1u8); let (f, n) = p; let a = f(2u8); let b = f(true);",
        Cause::HeadConflict,
        &["p.Item(0).Param(0)"],
        &["f(2u8)", "f(true)"],
    );
}

#[test]
fn p1_1_is_not_of_a_type_vertex_with_a_written_head() {
    // A written `Fn` is called by P1-3: the call of another number of
    // arguments is rejected, and the vertex keeps its head — however the
    // head came to be written on it.
    for (decl, call) in [
        ("context g: Fn(u8) -> u16;", "@g(1, 2)"),
        ("let g: Fn(u8) -> u8 = |x| x;", "g(1, 2)"),
        ("let (g, n): (Fn(u8) -> u8, u8) = (|x| x, 1);", "g(1, 2)"),
    ] {
        rejected(&format!("{decl} let a = {call};"), Cause::NotAssignable, &[call], &[]);
    }
    rejected("fn f(g: Fn(u8) -> u8) -> u8 { g(1, 2) }", Cause::NotAssignable, &["g(1, 2)"], &["g of f"]);
    rejected("fn f(g: &Fn(u8) -> u8) -> u8 { (*g)(1, 2) }", Cause::NotAssignable, &["(*g)(1, 2)"], &["g of f.Target"]);
    // A written head that is no `Fn` is no callee, and stays what it is.
    for (decl, call) in [("context k: u8;", "@k(1)"), ("let k: u8 = 1;", "k(1)"), ("let (k, n): (u8, u8) = (1, 2);", "k(1)")] {
        rejected(&format!("{decl} let a = {call};"), Cause::NoAlternative, &[call], &[]);
    }
    // P7-1: a rigid type parameter is a constructor, and no `Fn`.
    rejected("fn f<T>(x: T) -> u8 { x(1u8) }", Cause::NoAlternative, &["x(1u8)"], &["x of f"]);
}

#[test]
fn p1_2_each_closure_is_instantiated_once_for_a_function_type_above_it() {
    // `g` is instantiated for the `Fn(u8) -> _` of `h`, and stays a scheme.
    let report = passes("let g = |x| x; let add = |h| h(1u8); let a = add(g); let b = g(true);");
    assert_eq!(types(&report, &["a", "b"]), ["u8", "bool"]);
    // Every closure of the set.
    let report = passes(
        "extern fn ap(Fn(u8) -> u8) -> u8; context c: bool; let f = if @c { |x| x } else { |y| 1u8 }; let r = ap(f);",
    );
    assert_eq!(report.types["r"], "u8");
    rejected(
        "extern fn ap(Fn(u8) -> u8) -> u8; context c: bool; let f = if @c { |x| x } else { |y| true }; let r = ap(f);",
        Cause::NotAssignable,
        &["ap(f)"],
        &[],
    );
}

#[test]
fn p1_3_a_callee_with_the_head_fn_is_called_by_its_one_signature() {
    let report = passes("context g: Fn(u8) -> u16; let a = @g(1); let h = @g; let b = h(2);");
    assert_eq!(types(&report, &["a", "h", "b"]), ["u16", "Fn(u8) -> u16", "u16"]);
    rejected("context g: Fn(u8) -> u16; let a = @g(true);", Cause::NotAssignable, &["@g(true)"], &["true"]);
    // It is not instantiated: the second call meets the same parameter.
    let report = rejected("let f: Fn(u8) -> u8 = |x| x; let a = f(1); let b = f(true);", Cause::NotAssignable, &["f(true)"], &["f.Param(0)", "true"]);
    assert_eq!(report.types["a"], "u8");
}

// ---- P2–P5 ---------------------------------------------------------------------------------------

#[test]
fn p2_1_what_is_connected_to_a_parameter_is_generalized() {
    let report = passes("let f = |x| (x, x); let a = f(1u8); let b = f(true);");
    assert_eq!(types(&report, &["a", "b"]), ["(u8, u8)", "(bool, bool)"]);
    // An inner lambda that captures a generalized vertex is generalized:
    // each instance of `mk` makes a closure of its own.
    let report = passes("let mk = |k| |x| (k, x); let f = mk(1u8); let g = mk(true); let a = f(2u16); let b = g(3u16);");
    assert_eq!(types(&report, &["a", "b"]), ["(u8, u16)", "(bool, u16)"]);
}

#[test]
fn p2_2_what_is_not_generalized_exists_once_and_is_solved_without_a_call() {
    let report = passes("let y; let n = 1; let f = |x| { y = 1u8; let m: u16 = n; x };");
    assert_eq!(types(&report, &["y", "n"]), ["u8", "u16"]);
    // Once: every call of `f` leaves it as it is.
    let report = passes("let y; let f = |x| { y = 1u8; x }; let a = f(true); let b = f(2u16);");
    assert_eq!(types(&report, &["y", "a", "b"]), ["u8", "bool", "u16"]);
}

#[test]
fn p3_a_call_instantiates_every_closure_of_the_decided_callee() {
    // Through a `let`: the callee is decided to the set of closures.
    let report = passes("let f = |x| x; let g = f; let a = g(1u8); let b = g(true);");
    assert_eq!(types(&report, &["a", "b"]), ["u8", "bool"]);
    // Each closure of the set: both results come to the call.
    let report = passes("context c: bool; let f = if @c { |x| 1u8 } else { |y| 2u8 }; let a = f(true); let b = f(3u16);");
    assert_eq!(types(&report, &["a", "b"]), ["u8", "u8"]);
    let both = "context c: bool; let f = if @c { |x| 1u8 } else { |y| true }; let a = f(true);";
    rejected(both, Cause::HeadConflict, &["f(true)"], &["f(true)"]);
    // An argument for each parameter.
    rejected("let f = |x, y| x; let a = f(1u8);", Cause::NotAssignable, &["f(1u8)"], &["|x, y| x"]);
}

#[test]
fn p4_a_capture_waits_for_every_call_that_can_instantiate_its_closure() {
    // A call of the closure, a call whose callee is not decided yet, and
    // an `Fn` upper bound (P1-2).
    for uses in ["rem(1u8);", "let f; f(1u8); f = rem;", "extern fn ap(Fn(u8)); ap(rem);"] {
        let report = passes(&format!("let mut last = None; let rem = |x| last = Some(x); {uses}"));
        assert_eq!(report.types["last"], "Option<u8>", "{uses}");
    }
    // No call can: `last` is decided from what there is.
    let report = passes("let mut last = None; let rem = |x| last = Some(x); let seen = last;");
    assert_eq!(report.types["seen"], "Option<!>");
}

#[test]
fn p5_a_call_within_the_group_shares_and_a_call_from_outside_instantiates() {
    // The call of `f` in its own instance shares `n`: one type for it.
    let report = passes("let f; f = |x, n| { f(x, 1u8); n }; let r = f(true, 2u8);");
    assert_eq!(report.types["r"], "u8");
    rejected(
        "let f; f = |x, n| { f(x, 1u8); n }; let r = f(true, 2u16);",
        Cause::HeadConflict,
        &["n"],
        &["f(x, 1u8)", "f(true, 2u16)"],
    );
    // Each call from outside the group is an instance of its own.
    let report = passes("let f; f = |x| { f(x); x }; let a = f(1u8); let b = f(true);");
    assert_eq!(types(&report, &["a", "b"]), ["u8", "bool"]);
    // The same of a `fn` with `_`, in function form and method form.
    for call in ["f(1u8)", "1u8.f()"] {
        let report = passes(&format!("fn f(x: _) -> _ {{ {call}; x }}"));
        assert_eq!(report.signatures["f"], "f(u8) -> u8", "{call}");
    }
    // A `fn` without `_` is called by its declared signature (P7-4).
    passes("fn f<T>(x: T) -> T { f(1u8); x }");
}

// ---- P6–P10 --------------------------------------------------------------------------------------

#[test]
fn p6_1_a_boundary_declaration_writes_every_type_and_no_underscore() {
    assert_eq!(
        rejections("extern fn f(Option<_>) -> u8; enum E { A(_) }"),
        [(Cause::Declaration, "enum E".to_string()), (Cause::Declaration, "extern fn f(Option<_>) -> u8".to_string())]
    );
    // A type parameter is itself, whatever type is declared under its name.
    passes("extern type E<T>; let x = Ok(1u8);");
    let report = passes("extern type T<X>; struct S<T> { v: T } let s = S::{ v: 1u8 };");
    assert_eq!(report.types["s"], "S<u8>");
}

#[test]
fn p6_2_a_struct_is_opaque_and_invariant_in_its_type_parameters() {
    let decls = "struct P<T> { a: T } struct L { next: Option<&L>, v: u8 } struct G { p: P<u8> }";
    let report = passes(&format!("{decls} let p = P::{{ a: 1u8 }}; let q: P<u8> = p;"));
    assert_eq!(report.types["p"], "P<u8>");
    // Outside the struct's own `impl` a field is no field.
    rejected(&format!("{decls} context p: P<u8>; let x = @p.a;"), Cause::NotAssignable, &["@p.a"], &["context p: P<u8>;"]);
    rejected(
        &format!("{decls} impl G {{ fn a(self: &G) -> u8 {{ self.p.a }} }}"),
        Cause::NotAssignable,
        &["self.p.a"],
        &["self.p"],
    );
    passes(&format!("{decls} impl L {{ fn v(self: &L) -> u8 {{ self.v }} }} impl G {{ fn p(self: &G) -> &P<u8> {{ &self.p }} }}"));
    // Invariant: no coercion below.
    rejected(
        &format!("{decls} context p: P<&mut u8>; let q: P<&u8> = @p;"),
        Cause::HeadConflict,
        &["q.TypeParam(0)"],
        &[],
    );
}

#[test]
fn p7_1_a_declared_type_parameter_is_a_constructor_of_its_own_in_the_body() {
    // It is no other type, and no other parameter.
    rejected("fn f<T, U>(x: T, y: U) -> T { y }", Cause::NotAssignable, &["fn f<T, U>(x: T, y: U) -> T"], &["y of f", "result of f"]);
    passes("fn f<T, U>(x: T, y: U) -> (U, T) { (y, x) }");
    // Its candidates are the `where` signatures, for `T`, `&T`, `&mut T`.
    passes(&format!(
        "{SHOW} fn m<T>(x: &mut T) -> String where show(&T) -> String, own(T) -> u8, put(&mut T) {{ put(x); show(x) }}"
    ));
}

#[test]
fn p7_2_a_called_group_is_substituted_before_its_caller_is_solved() {
    // In either order of declaration.
    for decls in ["fn outer(x: _) -> _ { inner(x) } fn inner(y: _) -> _ { (y, 1u8) }", "fn inner(y: _) -> _ { (y, 1u8) } fn outer(x: _) -> _ { inner(x) }"] {
        let report = passes(&format!("{decls} let a = outer(true);"));
        assert_eq!(report.signatures["inner"], "inner<X1>(X1) -> (X1, u8)");
        assert_eq!(report.signatures["outer"], "outer<X1>(X1) -> (X1, u8)");
        assert_eq!(report.types["a"], "(bool, u8)");
    }
}

#[test]
fn p7_3_each_underscore_becomes_a_new_parameter_a_default_or_the_decided_type() {
    let report = passes(
        "fn opt() -> Option<_> { None } fn lp() -> _ { loop {} } fn two(x: _, y: _) -> _ { (y, x) }
         fn k(x: _) { let n = 1; n = x; } fn dec(x: _) -> _ { let y: u8 = x; y }",
    );
    assert_eq!(report.signatures["opt"], "opt<X1>() -> Option<X1>");
    // A lower bound decided `!` is a lower bound: the decided type.
    assert_eq!(report.signatures["lp"], "lp() -> !");
    assert_eq!(report.signatures["two"], "two<X1, X2>(X1, X2) -> (X2, X1)");
    // A vertex with a domain: the default of the domain.
    assert_eq!(report.signatures["k"], "k(i32) -> ()");
    assert_eq!(report.signatures["dec"], "dec(u8) -> u8");
}

#[test]
fn p7_3_a_lower_bound_decided_bottom_is_a_lower_bound() {
    // What a branch that does not come to its end passes is a lower
    // bound decided `!`. The `_` it reaches has a lower bound: it is not
    // generalized, and its decided type is `!` (S6, stages 1 to 3).
    let report = passes(
        "extern fn panic() -> !; extern type Box<T>; extern fn wrap<T>(T) -> Box<T>; context c: bool;
         fn pick(c: bool, a: _, b: _) -> _ { if c { return a; } else { return b; } }
         fn unwrap(o: Option<_>) -> _ { match o { Some(v) => v, None => panic() } }
         fn boxed() -> _ { wrap(loop {}) }
         fn or_stop(x: _) -> _ { if @c { x } else { loop {} } }
         fn back(x: _) -> _ { return x; }",
    );
    assert_eq!(report.signatures["pick"], "pick(bool, !, !) -> !");
    assert_eq!(report.signatures["unwrap"], "unwrap(Option<!>) -> !");
    assert_eq!(report.signatures["boxed"], "boxed() -> Box<!>");
    assert_eq!(report.signatures["or_stop"], "or_stop(!) -> !");
    // A body with no last expression passes what its `return`s pass.
    assert_eq!(report.signatures["back"], "back<X1>(X1) -> X1");
}

#[test]
fn p7_4_a_substituted_function_is_called_by_its_signature_alone() {
    let decls = "fn dec(x: _) -> _ { let y: u8 = x; y } fn idt(x: _) -> _ { x }";
    let report = passes(&format!("{decls} let a = dec(1); let b = idt(true); let d = idt(2u16);"));
    assert_eq!(types(&report, &["a", "b", "d"]), ["u8", "bool", "u16"]);
    // The body is not solved again for the call: the boundary rejects.
    rejected(&format!("{decls} let a = dec(true);"), Cause::NotAssignable, &["dec(true)"], &["parameter 0 of dec", "true"]);
}

#[test]
fn p8_every_impl_of_a_struct_writes_the_requirements_of_the_struct() {
    let decls = "extern type A; extern fn show(&A) -> String; struct S<T> { x: T } where show(&T) -> String;";
    // Under the impl's own name for the parameter, or for the type it is of.
    passes(&format!("{decls} impl<U> S<U> where show(&U) -> String {{ fn m(self: &S<U>) {{}} }}"));
    passes(&format!("{decls} impl S<A> where show(&A) -> String {{ fn m(self: &S<A>) {{}} }}"));
    rejected(&format!("{decls} impl S<A> {{ fn m(self: &S<A>) {{}} }}"), Cause::Declaration, &["impl S<A>"], &["show(&T) -> String"]);
    // Each `impl` block of the struct.
    let two = format!(
        "{decls} impl<T> S<T> where show(&T) -> String {{ fn m(self: &S<T>) {{}} }} impl<T> S<T> {{ fn k(self: &S<T>) {{}} }}"
    );
    assert_eq!(rejections(&two), one(Cause::Declaration, "impl<T> S<T>"));
}

#[test]
fn p9_1_an_argument_type_of_a_requirement_is_a_parameter_a_reference_to_one_or_closed() {
    passes("extern type Vec<T>; extern fn f<T>(T) where g(&T), h(&mut T, u8) -> T, k(T), z(u8, Vec<u8>) -> Option<Vec<T>>;");
    // `_` holds no type parameter (P9-1); an external function writes
    // none (P6-1).
    let decl = "extern fn f<T>(T) where g(&T, _)";
    rejected(&format!("{decl};"), Cause::Declaration, &[decl], &["_"]);
    for req in ["g(Vec<T>)", "g(&&T)", "g(Option<&T>)", "g((T, u8))"] {
        let decl = format!("extern fn f<T>(T) where {req}");
        let src = format!("extern type Vec<T>; {decl};");
        rejected(&src, Cause::Declaration, &[&decl], &[req]);
    }
    rejected("struct S<T> { x: T } where g(Option<T>);", Cause::Declaration, &["struct S<T>"], &["g(Option<T>)"]);
}

#[test]
fn p9_2_the_parameters_a_requirement_names_appear_in_the_parameter_types_of_the_declaration() {
    // At any depth of a parameter type.
    passes("extern type Vec<T>; extern fn f<T>(Vec<Option<T>>) where g(&T);");
    rejected("extern fn f<T, U>(T) where g(U);", Cause::Declaration, &["extern fn f<T, U>(T) where g(U)"], &["g(U)"]);
    // Not the result type.
    rejected("extern fn f<T>() -> T where g(T);", Cause::Declaration, &["extern fn f<T>() -> T where g(T)"], &["g(T)"]);
    // A method: its own parameters, `self` among them; an `impl`: its type.
    passes("struct S<T> { x: T } impl<T> S<T> where g(T) { fn m<U>(self: &S<T>, u: U) where h(U), k(T) {} }");
    rejected(
        "struct S<T> { x: T } impl<T> S<T> { fn m<U>(self: &S<T>) where h(U) {} }",
        Cause::Declaration,
        &["fn m<U>(self: &S<T>) where h(U)"],
        &["h(U)"],
    );
}

#[test]
fn p10_the_same_requirement_is_checked_once_and_rejected_at_each_call_that_has_it() {
    let decls = "extern fn show(&u8) -> String; extern fn print<T>(T) where show(&T) -> String;";
    assert_eq!(
        rejections(&format!("{decls} print(1u8); print(1u8); print(true); print(false);")),
        [(Cause::Requirement, "print(false)".to_string()), (Cause::Requirement, "print(true)".to_string())]
    );
    // The call that checks it is one of B7 and B8: several candidates, a
    // coercion.
    passes(
        "extern fn show(&u8) -> String; extern fn show(&u16) -> String; extern fn rd(&u8) -> u8;
         extern fn print<T>(T) where show(&T) -> String; extern fn peek<T>(T) where rd(T) -> u8;
         print(1u8); print(2u16); context m: &mut u8; peek(@m);",
    );
    // The requirement is over the decided type: the default of the literal.
    rejected(
        "extern fn show(&u8) -> String; extern fn show(&u16) -> String; extern fn print<T>(T) where show(&T) -> String; print(3);",
        Cause::Requirement,
        &["print(3)"],
        &["show(&T) -> String"],
    );
}

#[test]
fn p10_a_method_call_checks_the_requirements_of_its_impl() {
    let decls = format!(
        "{SHOW} struct B<T> {{ v: T }} where show(&T) -> String;
         impl<T> B<T> where show(&T) -> String {{ fn get(self: &B<T>) -> u8 {{ 1 }} }}"
    );
    passes(&format!("{decls} context b: B<A>; let n = @b.get(); let m = get(&@b);"));
    rejected(&format!("{decls} context b: B<u8>; let n = @b.get();"), Cause::Requirement, &["@b.get()"], &["show(&T) -> String"]);
}

// ---- R1: the rows of the table -------------------------------------------------------------------

#[test]
fn r1_row_1_a_head_conflict_is_at_the_vertex_for_its_written_heads_and_all_its_lower_bounds() {
    let report = run("let x; x = 1u8; x = true; x = 2u8;");
    let [rejection] = &report.rejections[..] else {
        panic!("{:#?}", report.rejections);
    };
    assert_eq!(rejection.cause, Cause::HeadConflict);
    assert_eq!(rejection.at.iter().map(|s| &**s).collect::<Vec<_>>(), ["x"]);
    assert_eq!(rejection.because.iter().map(|s| &**s).collect::<Vec<_>>(), ["x = 1u8;", "x = 2u8;", "x = true;"]);
}

#[test]
fn r1_row_2_upper_bounds_that_are_not_one_head_are_at_the_vertex_for_all_of_them() {
    let report = run("extern fn g(u8); extern fn h(u16); extern fn k(u8); let a; g(a); h(a); k(a);");
    let [rejection] = &report.rejections[..] else {
        panic!("{:#?}", report.rejections);
    };
    assert_eq!(rejection.cause, Cause::UpperNotUnique);
    assert_eq!(rejection.at.iter().map(|s| &**s).collect::<Vec<_>>(), ["a"]);
    assert_eq!(rejection.because.iter().map(|s| &**s).collect::<Vec<_>>(), ["g(a)", "h(a)", "k(a)"]);
}

#[test]
fn r1_row_3_a_domain_is_rejected_at_the_vertex_for_what_registered_it_and_what_left_it() {
    // An empty intersection: the two sources.
    rejected("context c: bool; let x = if @c { 1 } else { 1.5 };", Cause::Domain, &["x"], &["1", "1.5"]);
    // A head from outside: the source and the boundary that gave the head.
    rejected("let x = 1; x = true;", Cause::Domain, &["x"], &["1", "x = true;"]);
    rejected(&format!("{HANDLE} let x; {{ x = open(1); }};"), Cause::Domain, &["x.BrandParam(0)"], &["x.BrandParam(0)", "result of open.BrandParam(0)"]);
}

#[test]
fn r1_row_4_no_single_alternative_is_at_the_call_or_expression() {
    // B7: see `b7_2`, `b7_3`. B6: every alternative.
    rejected(
        "extern type Vec<T>; extern fn len(Vec<u8>) -> u32; extern fn len(Vec<u16>) -> u32; let n = true.len();",
        Cause::NoAlternative,
        &["true.len()"],
        &["extern fn len(Vec<u8>) -> u32", "extern fn len(Vec<u16>) -> u32"],
    );
}

#[test]
fn r1_row_5_an_occurs_cycle_is_at_its_vertices_for_its_relations() {
    let report = rejected("let x; x = &x;", Cause::Occurs, &["x", "&x"], &["x = &x;"]);
    assert_eq!(report.types["x"], "?");
}

#[test]
fn r1_row_6_a_deadlock_is_at_the_vertices_and_calls_of_the_component() {
    let report = run(&format!("{TWO} let x; x = f(x);"));
    let [rejection] = &report.rejections[..] else {
        panic!("{:#?}", report.rejections);
    };
    assert_eq!(rejection.cause, Cause::Deadlock);
    // The call, and the vertex whose constructor it waits for. The
    // expression of the call fails with the call: it is not left to be
    // made one with `x` afterwards.
    assert_eq!(rejection.at.iter().map(|s| &**s).collect::<Vec<_>>(), ["f(x)", "x"]);
    assert_eq!(rejection.at, rejection.because);
}

#[test]
fn s4_the_expression_of_a_rejected_call_has_no_type() {
    // A call that is rejected gives its expression nothing. The vertex
    // fails with the call, and is not decided afterwards from what else
    // reaches it — a default, the condition of a `while`, a variable it is
    // assigned to. What reads it fails without a rejection of its own.
    for (src, name) in [
        ("extern fn f(u8) -> u8; extern fn f(bool) -> bool; let r = f(\"s\");", "r"),
        ("let mut i = 0u8; i = i + 1u8;", "i"),
        ("extern fn clone<T>(&T) -> T; let x; x = x.clone();", "x"),
    ] {
        for order in (1..=8).map(Some).chain([None]) {
            let report = check_with(src, order).unwrap_or_else(|error| panic!("{error}"));
            assert_eq!(report.rejections.len(), 1, "under order {order:?}: {src}\n{:#?}", report.rejections);
            assert_eq!(report.types[name], "?", "{src}");
        }
    }
}

#[test]
fn r1_row_7_not_assignable_is_at_the_boundary_for_the_two_types() {
    // A call, an assignment, a return; also where S8 found it below.
    for (src, at, because) in [
        ("extern fn want(u8); want(true);", "want(true)", ["true", "parameter 0 of want"]),
        ("let a: u8 = true;", "let a: u8 = true;", ["true", "a"]),
        ("fn f() -> u8 { return true; }", "return true;", ["true", "result of f"]),
        ("extern fn want(Option<(u8, u8)>); want(Some((1u8, true)));", "want(Some((1u8, true)))", ["Some((1u8, true))", "parameter 0 of want"]),
    ] {
        rejected(src, Cause::NotAssignable, &[at], &because);
    }
    // Several conversion paths: `b2_two_conversion_paths_are_rejected_with_the_conversions`.
}

#[test]
fn r1_row_8_an_unmet_requirement_is_at_the_call_and_in_a_body_at_the_call_on_the_rigid_type() {
    rejected(
        &format!("{SHOW} extern fn print<T>(T) where show(&T) -> String; print(1u8);"),
        Cause::Requirement,
        &["print(1u8)"],
        &["show(&T) -> String"],
    );
    for call in ["show(&x)", "x.show()"] {
        rejected(&format!("{SHOW} fn bad<T>(x: T) -> String {{ {call} }}"), Cause::Requirement, &[call], &[]);
    }
}

#[test]
fn r1_row_9_a_broken_declaration_is_rejected_where_it_is_declared_for_the_item() {
    rejected("struct S { x: _ }", Cause::Declaration, &["struct S { x: _ }"], &["x: _"]);
    rejected("extern fn f(_);", Cause::Declaration, &["extern fn f(_)"], &["_"]);
    rejected("extern fn f<T>(T) where g(&&T);", Cause::Declaration, &["extern fn f<T>(T) where g(&&T)"], &["g(&&T)"]);
}

#[test]
fn r1_one_expression_may_be_a_cause_of_several_rejections() {
    let report = run("extern fn want(u8); extern fn wantb(bool); let a = 1u16; want(a); wantb(a);");
    assert_eq!(report.rejections.len(), 2);
    assert!(report.rejections.iter().all(|r| r.cause == Cause::NotAssignable && r.because.iter().any(|s| &**s == "a")));
    // One boundary, one rejection, however many times it is written.
    assert_eq!(rejections("extern fn want(u8); want(true); want(true);").len(), 1);
}

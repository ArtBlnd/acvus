//! The rules of the definition outside the table of §8, each from program
//! text: B5–B8, P3–P10, T5, R1.

use acvus_typeck_next::{Cause, Report, check};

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
    let src = "extern fn add(u8, u8) -> u8; extern fn add(u16, u16) -> u16; let y = add(1, 2);";
    let report = run(src);
    let [rejection] = &report.rejections[..] else {
        panic!("{:#?}", report.rejections);
    };
    assert_eq!(rejection.cause, Cause::NoAlternative);
    assert_eq!(rejection.because.len(), 2);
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
fn a_target_merged_with_a_written_head_is_a_parameter_upper_bound() {
    // `T` of `push` is one vertex with the `u8` of `v`: the literal is
    // decided by stage 2, and so is a variable with no bound of its own.
    passes(&format!("{PUSH} context v: Vec<u8>; push(&mut @v, 1);"));
    passes(&format!("{PUSH} let mut v = make(); v.push(1);"));
    passes(&format!("{PUSH} let mut v: Vec<u8> = Vec::new(); v.push(1);"));
    let report = passes(&format!("{PUSH} context v: Vec<u8>; let a; push(&mut @v, a);"));
    assert_eq!(report.types["a"], "u8");
    assert_eq!(
        rejections(&format!("{PUSH} context v: Vec<u8>; push(&mut @v, 1u16);")),
        one(Cause::NotAssignable, "push(&mut @v, 1u16)")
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
fn b2_a_conversion_on_a_chain_that_deepens_a_type_is_rejected_where_declared() {
    let deepening = "extern type Vec<T>; extern conv fn wrap<T>(&Vec<T>) -> &Vec<Vec<T>>;";
    assert_eq!(rejections(deepening).first().map(|r| r.0), Some(Cause::Declaration));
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
         fn same<; B>(h: Handle<; B>) -> _ { h }
         let a = open(1); let b = same(a);",
    );
    assert_eq!(report.signatures["same"], "same<; B>(Handle<; B>) -> Handle<; B>");
    // T6: a brand a call makes inside the body does not reach the result.
    let leak = "extern type Handle<; B>; extern fn open<; B>(u8) -> Handle<; B>; fn leak() -> _ { open(1) }";
    assert_eq!(rejections(leak).first().map(|r| r.0), Some(Cause::Domain));
}

#[test]
fn p7_an_underscore_at_a_brand_position_is_decided_by_the_body_alone() {
    let decls = "extern type Handle<; B>; extern fn open<; B>(u8) -> Handle<; B>;
         extern fn same_brand<; C>(Handle<; C>, Handle<; C>);";
    // S8 merges the brand vertex with the declared brand parameter.
    let report = passes(&format!(
        "{decls} fn same<; B>(h: Handle<; B>) -> Handle<; _> {{ h }}
         fn both<; B>(h: Handle<; _>, k: Handle<; B>) {{ same_brand(h, k); }}
         let a = open(1); let b = same(a); both(a, b);"
    ));
    assert_eq!(report.signatures["same"], "same<; B>(Handle<; B>) -> Handle<; B>");
    assert_eq!(report.signatures["both"], "both<; B>(Handle<; B>, Handle<; B>) -> ()");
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

//! §8 of the definition: every row of the table, from program text to the
//! verdict, the types, and the place and cause of each rejection.
//!
//! Where the table leaves a declaration open (the signature of `first`,
//! of `clone`, the struct that holds `self.r`), the test writes one down.

use acvus_typeck_next::{Cause, Report, check};

const VEC: &str = "
extern type Vec<T>;
extern fn Vec::new<T>() -> Vec<T>;
extern conv fn as_slice<T>(&Vec<T>) -> &[T];
";

fn run(src: &str) -> Report {
    check(src).unwrap_or_else(|error| panic!("{error}\n{src}"))
}

fn passes(src: &str) -> Report {
    let report = run(src);
    assert!(report.passes(), "expected to pass:\n{src}\n{:#?}", report.rejections);
    report
}

fn ty<'r>(report: &'r Report, name: &str) -> &'r str {
    report.types.get(name).unwrap_or_else(|| panic!("no variable `{name}`"))
}

/// The program is rejected exactly once, with `cause`, at a place whose
/// names include each of `at`.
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

#[test]
fn row_01_the_lower_bounds_of_a_reference_join() {
    let report = passes(
        "context c: bool; context x: u8; context y: u8;
         let r = if @c { &mut @x } else { &@y };",
    );
    assert_eq!(ty(&report, "r"), "&u8");
}

#[test]
fn row_02_an_invariant_child_of_an_opaque_type_disagrees() {
    let src = "extern type Vec<T>; extern type A;
         extern fn ms() -> Vec<&mut A>; extern fn ss() -> Vec<&A>;
         context c: bool;
         let v = if @c { ms() } else { ss() };";
    // The `if` is decided `Vec`; the element vertices S8 merged carry both
    // written heads.
    let report = rejected(src, Cause::HeadConflict, &["result of ms.TypeParam(0)", "result of ss.TypeParam(0)"]);
    assert_eq!(ty(&report, "v"), "Vec<?>");
}

#[test]
fn row_03_an_undecided_variable_at_an_invariant_position_merges() {
    let report = passes(&format!(
        "{VEC} extern fn make() -> Vec<u8>; context c: bool;
         let x = if @c {{ Vec::new() }} else {{ make() }};"
    ));
    assert_eq!(ty(&report, "x"), "Vec<u8>");
}

#[test]
fn row_04_a_shared_reference_is_not_assignable_to_a_written_field() {
    let src = "struct Holder<T> { r: &mut T }
         impl<T> Holder<T> { fn set(self: &mut Holder<T>, x: T) { self.r = &x; } }";
    let report = rejected(src, Cause::NotAssignable, &["self.r = &x;"]);
    assert!(report.rejections[0].because.iter().any(|site| &**site == "&x"));
}

#[test]
fn row_05_an_array_reference_coerces_to_a_slice_reference() {
    let report = passes("extern fn fill(&mut [u8]); let mut a = [0; 4]; fill(&mut a);");
    assert_eq!(ty(&report, "a"), "[u8; 4]");
}

#[test]
fn row_06_a_destructured_child_waits_for_structure_propagation() {
    let report = passes(&format!(
        "{VEC} context p: (Vec<u8>, u16); extern fn g(&[u8]);
         let (x, _) = @p; g(&x);"
    ));
    assert_eq!(ty(&report, "x"), "Vec<u8>");
}

#[test]
fn row_07_a_declared_conversion_feeds_a_generic_parameter() {
    let report = passes(&format!(
        "{VEC} extern fn first<U>(&[U]) -> U;
         let mut a: Vec<u8>; let n = first(&mut a);"
    ));
    assert_eq!(ty(&report, "n"), "u8");
}

#[test]
fn row_08_a_vertex_decided_by_stage_two_takes_no_conversion() {
    let src = format!("{VEC} extern fn g(&[u8]); extern fn h(&Vec<u8>); let a; g(&a); h(&a);");
    let report = rejected(&src, Cause::UpperNotUnique, &["a"]);
    let because: Vec<&str> = report.rejections[0].because.iter().map(|s| &**s).collect();
    assert_eq!(because, ["g(&a)", "h(&a)"]);
}

#[test]
fn row_09_as_separates_the_local_decision() {
    let report = passes(&format!(
        "{VEC} extern fn g(&[u8]); extern fn h(&Vec<u8>); let a; h(&a); g(&a as _);"
    ));
    assert_eq!(ty(&report, "a"), "Vec<u8>");
}

#[test]
fn row_10_an_infinite_type_through_as_is_rejected_by_the_occurs_check() {
    // x -> (x as _) -> payload -> Some(..) -> x
    rejected(
        "let mut x; x = Some(x as _);",
        Cause::Occurs,
        &["x", "x as _", "parameter 0 of Some", "result of Some"],
    );
}

#[test]
fn row_11_an_infinite_type_through_a_stage_two_upper_bound_is_rejected_by_the_occurs_check() {
    // `T`, the call and `x` are merged (S9-1); then the upper bound
    // `Option<x>` of `x` and the child `x` of `Option<x>` are a cycle.
    let report = rejected(
        "extern fn peel<T>(&Option<T>) -> T; let x; x = peel(&x);",
        Cause::Occurs,
        &["parameter 0 of peel.Target", "peel(&x)"],
    );
    let merged = report.rejections[0].at.iter().find(|site| site.contains("peel(&x)")).expect("checked above");
    assert!(merged.contains("≡ x") && merged.contains("Payload(\"Some\")"), "{merged}");
}

#[test]
fn row_12_a_reference_to_itself_is_rejected_by_the_occurs_check() {
    rejected("let x; x = &x; x.f;", Cause::Occurs, &["x", "&x"]);
}

#[test]
fn row_13_a_call_on_its_own_result_with_no_source_deadlocks() {
    // The constructor of `x` and the call `x.clone()` wait on each other.
    rejected(
        "extern fn clone<T>(&T) -> T; let x; x = x.clone();",
        Cause::Deadlock,
        &["x", "x.clone()"],
    );
}

#[test]
fn row_14_the_error_of_a_single_recursive_try_is_not_determined() {
    let src = "extern fn sub(u8, u8) -> u8;
         fn f(n: u8) -> Result<u8, _> { let v = f(n - 1)?; Ok(v) }";
    rejected(src, Cause::Deadlock, &["error of f(n - 1)?", "f(n - 1)?"]);
}

#[test]
fn row_15_a_lambda_stored_in_a_container_is_monomorphic() {
    let report = passes(&format!(
        "{VEC} extern fn push<T>(&mut Vec<T>, T); extern fn first<T>(&mut Vec<T>) -> T;
         extern fn add(u8, u8) -> u8;
         let mut hs = Vec::new();
         let add = |h| hs.push(h);
         add(|x| x + 1u8);
         let h = hs.first();
         h(2u8);"
    ));
    assert_eq!(ty(&report, "hs"), "Vec<Fn(u8) -> u8>");
    assert_eq!(ty(&report, "h"), "Fn(u8) -> u8");
}

#[test]
fn row_16_a_lambda_result_stays_a_scheme() {
    // Each call of `mk` returns a new polymorphic closure.
    let report = passes("let mk = |k| |x| (k, x); let f = mk(1u8); let a = f(2u16); let b = f(true);");
    assert_eq!(ty(&report, "a"), "(u8, u16)");
    assert_eq!(ty(&report, "b"), "(u8, bool)");
}

#[test]
fn row_16_a_fn_result_is_monomorphic() {
    let report = passes("fn id() -> _ { |x| x }");
    assert_eq!(report.signatures["id"], "id<X1>() -> Fn(X1) -> X1");
}

#[test]
fn row_17_self_application_through_a_value_is_rejected_by_the_occurs_check() {
    // g -> P -> g
    rejected("let w = |g| g(g); w(w);", Cause::Occurs, &["g", "parameter 0 of the callee g"]);
}

#[test]
fn row_18_a_write_to_a_captured_vertex_is_seen_by_every_call() {
    let report = passes("let mut last = None; let rem = |x| last = Some(x); rem(1u8);");
    assert_eq!(ty(&report, "last"), "Option<u8>");
}

#[test]
fn row_18_a_second_call_with_another_type_disagrees_at_the_payload() {
    let src = "let mut last = None; let rem = |x| last = Some(x); rem(1u8); rem(1u16);";
    rejected(src, Cause::HeadConflict, &["last.Payload(\"Some\")"]);
}

#[test]
fn row_19_a_brand_does_not_leave_its_lexical_scope() {
    let src = "extern type Handle<; B>; extern fn open<; B>(u8) -> Handle<; B>;
         let x; { let h = open(1); x = Some(h); }";
    let report = rejected(src, Cause::Domain, &["x.Payload(\"Some\").BrandParam(0)", "result of open"]);
    assert!(ty(&report, "x").starts_with("Option<Handle<; "));
}

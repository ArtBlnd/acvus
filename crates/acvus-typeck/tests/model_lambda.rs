//! A lambda: a candidate whose types are found out by solving what it is
//! written as.
//!
//!     candidate  <  { its parameters, result }
//!
//! It is the candidate a declaration is, but for when it is ready. Its
//! signature waits for the structure of its parameters and its result, which
//! are above it, and what is written in the body is above the parameters: so
//! the body is solved first, and a call, which is instantiated from the
//! signature, after it. What the body leaves without a value when nothing is
//! left to infer is a variable of the candidate, and each call has its own
//! copy of it.

mod draw;

use acvus_typeck::type_model::{Scalar, Types};
use acvus_typeck::{ClassId, Solver};
use draw::{body, call, call_in, declared, hole, lambda, literal, read, scalar, solve, variable};

const U8: &str = "Exact(Scalar(U8))";
const I32: &str = "Exact(Scalar(I32))";
const STR: &str = "Exact(Scalar(Str))";

/// `add(s, s) -> s`
fn add_of(solver: &mut Solver<Types>, of: Scalar) -> ClassId {
    let ty = scalar(solver, of);
    declared(solver, &[ty, ty], ty)
}

/// `add(T, T) -> T`
fn add_of_any(solver: &mut Solver<Types>) -> ClassId {
    let t = variable(solver);
    declared(solver, &[t, t], t)
}

/// `|x| add(x, 1)` over `adds`: the lambda, `x`, and `1`.
fn adds_one(solver: &mut Solver<Types>, adds: &[ClassId]) -> (ClassId, ClassId, ClassId) {
    let (x, one) = (variable(solver), literal(solver));
    let f = body(solver);
    let sum = call_in(solver, f, adds, &[x, one]);
    lambda(solver, f, &[x], sum);
    (f, x, one)
}

#[test]
fn a_parameter_nothing_in_the_body_decides_is_a_variable_and_each_call_has_its_own() {
    // `let f = |x| x;  f(a);  f(b)` with `a: u8`, `b: str`
    let mut solver = Solver::<Types>::default();
    let x = variable(&mut solver);
    let f = body(&mut solver);
    lambda(&mut solver, f, &[x], x);
    let (a, b) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::Str),
    );
    let of_a = call(&mut solver, &[f], &[a]);
    let of_b = call(&mut solver, &[f], &[b]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_a), U8);
    assert_eq!(read(&mut solver, of_b), STR);
    assert_eq!(read(&mut solver, x), "_");
}

#[test]
fn what_a_call_gives_takes_its_default_after_the_lambda_is_ready() {
    // `let f = |x| x;  f(1)`
    let mut solver = Solver::<Types>::default();
    let x = variable(&mut solver);
    let f = body(&mut solver);
    lambda(&mut solver, f, &[x], x);
    let one = literal(&mut solver);
    let of_one = call(&mut solver, &[f], &[one]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_one), I32);
    assert_eq!(read(&mut solver, x), "_");
}

#[test]
fn the_body_is_solved_first_and_a_parameter_it_decides_is_that_type() {
    // `add(u8, u8)`, `add(i32, i32)`;  `let f = |x| add(x, 1);  f(c)`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (f, x, one) = adds_one(&mut solver, &adds);
    let c = hole(&mut solver);
    let of_c = call(&mut solver, &[f], &[c]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, one), I32, "the literal took its default");
    assert_eq!(read(&mut solver, x), I32, "and that left one `add`");
    assert_eq!(read(&mut solver, c), I32);
    assert_eq!(read(&mut solver, of_c), I32);
}

#[test]
fn an_argument_is_to_be_what_the_body_decided_the_parameter_is() {
    // `add(u8, u8)`, `add(i32, i32)`;  `let f = |x| add(x, 1);  f(c)` with `c: u8`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (f, x, _) = adds_one(&mut solver, &adds);
    let c = scalar(&mut solver, Scalar::U8);
    let of_c = call(&mut solver, &[f], &[c]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, c), r#"refused["NotWanted"]"#);
    assert_eq!(
        read(&mut solver, of_c),
        I32,
        "what the call gives is known all the same"
    );
    assert_eq!(read(&mut solver, x), I32, "and the lambda is what it was");
}

#[test]
fn a_parameter_the_only_candidate_decides_is_decided_at_once() {
    // `len(str) -> u8`;  `let f = |x| len(x);  f(a)`
    let mut solver = Solver::<Types>::default();
    let (str_ty, u8_ty) = (
        scalar(&mut solver, Scalar::Str),
        scalar(&mut solver, Scalar::U8),
    );
    let len = declared(&mut solver, &[str_ty], u8_ty);
    let x = variable(&mut solver);
    let f = body(&mut solver);
    let length = call_in(&mut solver, f, &[len], &[x]);
    lambda(&mut solver, f, &[x], length);
    let a = hole(&mut solver);
    let of_a = call(&mut solver, &[f], &[a]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), STR);
    assert_eq!(read(&mut solver, a), STR);
    assert_eq!(read(&mut solver, of_a), U8);
}

#[test]
fn a_parameter_that_is_one_class_with_a_literal_is_what_the_literal_is() {
    // `add(T, T) -> T`;  `let f = |x| add(x, 1);  f(c)`
    let mut solver = Solver::<Types>::default();
    let add = add_of_any(&mut solver);
    let (f, x, one) = adds_one(&mut solver, &[add]);
    let c = hole(&mut solver);
    let of_c = call(&mut solver, &[f], &[c]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, one), I32);
    assert_eq!(read(&mut solver, x), I32);
    assert_eq!(read(&mut solver, of_c), I32);
}

#[test]
fn a_call_is_held_to_what_the_literal_made_the_parameter() {
    // `add(T, T) -> T`;  `let f = |x| add(x, 1);  f(a)` with `a: u8`
    let mut solver = Solver::<Types>::default();
    let add = add_of_any(&mut solver);
    let (f, _, _) = adds_one(&mut solver, &[add]);
    let a = scalar(&mut solver, Scalar::U8);
    call(&mut solver, &[f], &[a]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, a), r#"refused["NotWanted"]"#);
}

#[test]
fn parameters_one_candidate_makes_one_type_are_one_variable() {
    // `add(T, T) -> T`;  `let f = |x, y| add(x, y);  f(a, b);  f(c, d)`
    // with `a: u8`, `c: str`
    let mut solver = Solver::<Types>::default();
    let add = add_of_any(&mut solver);
    let (x, y) = (variable(&mut solver), variable(&mut solver));
    let f = body(&mut solver);
    let sum = call_in(&mut solver, f, &[add], &[x, y]);
    lambda(&mut solver, f, &[x, y], sum);
    let (a, b) = (scalar(&mut solver, Scalar::U8), hole(&mut solver));
    let (c, d) = (scalar(&mut solver, Scalar::Str), hole(&mut solver));
    let of_ab = call(&mut solver, &[f], &[a, b]);
    let of_cd = call(&mut solver, &[f], &[c, d]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_ab), U8);
    assert_eq!(read(&mut solver, b), U8);
    assert_eq!(read(&mut solver, of_cd), STR);
    assert_eq!(read(&mut solver, d), STR);
    assert_eq!(read(&mut solver, x), "_");
}

// -- What is written outside the lambda ---------------------------------------

#[test]
fn a_variable_from_outside_is_decided_as_any_other_and_the_body_by_it() {
    // `add(u8, u8)`, `add(i32, i32)`;  `let acc = 0;  let f = |y| add(acc, y);  f(a)`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (acc, y) = (literal(&mut solver), variable(&mut solver));
    let f = body(&mut solver);
    let sum = call_in(&mut solver, f, &adds, &[acc, y]);
    lambda(&mut solver, f, &[y], sum);
    let a = hole(&mut solver);
    let of_a = call(&mut solver, &[f], &[a]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, acc), I32);
    assert_eq!(read(&mut solver, y), I32);
    assert_eq!(read(&mut solver, of_a), I32);
}

#[test]
fn a_parameter_that_is_one_class_with_a_variable_from_outside_is_what_that_is() {
    // `add(T, T) -> T`;  `let acc = 0;  let f = |y| add(acc, y);  f(a)`
    let mut solver = Solver::<Types>::default();
    let add = add_of_any(&mut solver);
    let (acc, y) = (literal(&mut solver), variable(&mut solver));
    let f = body(&mut solver);
    let sum = call_in(&mut solver, f, &[add], &[acc, y]);
    lambda(&mut solver, f, &[y], sum);
    let a = hole(&mut solver);
    let of_a = call(&mut solver, &[f], &[a]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, acc), I32);
    assert_eq!(read(&mut solver, y), I32);
    assert_eq!(read(&mut solver, of_a), I32);
}

#[test]
fn a_call_is_held_to_what_the_variable_from_outside_is() {
    // `add(T, T) -> T`;  `let acc = 0;  let f = |y| add(acc, y);  f(b)` with `b: u8`
    let mut solver = Solver::<Types>::default();
    let add = add_of_any(&mut solver);
    let (acc, y) = (literal(&mut solver), variable(&mut solver));
    let f = body(&mut solver);
    let sum = call_in(&mut solver, f, &[add], &[acc, y]);
    lambda(&mut solver, f, &[y], sum);
    let b = scalar(&mut solver, Scalar::U8);
    call(&mut solver, &[f], &[b]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, b), r#"refused["NotWanted"]"#);
    assert_eq!(read(&mut solver, acc), I32);
}

#[test]
fn a_parameter_that_is_one_class_with_what_is_outside_is_no_variable() {
    // `add(T, T) -> T`;  `let acc;  let f = |y| add(acc, y);  f(b)` with `b: u8`
    let mut solver = Solver::<Types>::default();
    let add = add_of_any(&mut solver);
    let (acc, y) = (hole(&mut solver), variable(&mut solver));
    let f = body(&mut solver);
    let sum = call_in(&mut solver, f, &[add], &[acc, y]);
    lambda(&mut solver, f, &[y], sum);
    let b = scalar(&mut solver, Scalar::U8);
    let of_b = call(&mut solver, &[f], &[b]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_b), U8);
    assert_eq!(read(&mut solver, acc), U8, "the call said what `acc` is");
    assert_eq!(read(&mut solver, y), U8);
}

#[test]
fn a_call_left_open_with_what_is_outside_decides_it_once_for_every_call() {
    // `add(u8, u8)`, `add(i32, i32)`;  `let acc;  let f = |y| add(acc, y);  f(b)` with `b: u8`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (acc, y) = (hole(&mut solver), variable(&mut solver));
    let f = body(&mut solver);
    let sum = call_in(&mut solver, f, &adds, &[acc, y]);
    lambda(&mut solver, f, &[y], sum);
    let b = scalar(&mut solver, Scalar::U8);
    let of_b = call(&mut solver, &[f], &[b]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_b), U8);
    assert_eq!(read(&mut solver, acc), U8);
    assert_eq!(
        read(&mut solver, y),
        "_",
        "the parameter is a variable still"
    );
}

#[test]
fn what_no_parameter_reaches_is_decided_once_where_it_stands() {
    // `add(u8, u8)`, `add(i32, i32)`;  `let f = |y| { let a = 1; add(a, a); y };  f(b)`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (y, a) = (variable(&mut solver), literal(&mut solver));
    let f = body(&mut solver);
    let sum = call_in(&mut solver, f, &adds, &[a, a]);
    lambda(&mut solver, f, &[y], y);
    let b = scalar(&mut solver, Scalar::U8);
    let of_b = call(&mut solver, &[f], &[b]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, a), I32);
    assert_eq!(read(&mut solver, sum), I32);
    assert_eq!(read(&mut solver, of_b), U8);
}

#[test]
fn a_lambda_that_is_never_called_is_solved_all_the_same() {
    // `add(u8, u8)`, `add(i32, i32)`;  `let f = |x| add(x, 1);`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (_, x, _) = adds_one(&mut solver, &adds);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), I32);
}

#[test]
fn what_a_call_gives_does_not_depend_on_the_run() {
    // `add(u8, u8)`, `add(i32, i32)`;  `let f = |x, y| add(x, y);  f(a, b);  f(1, d)`
    let results: Vec<(String, String)> = (0..50)
        .map(|_| {
            let mut solver = Solver::<Types>::default();
            let adds = [
                add_of(&mut solver, Scalar::U8),
                add_of(&mut solver, Scalar::I32),
            ];
            let (x, y) = (variable(&mut solver), variable(&mut solver));
            let f = body(&mut solver);
            let sum = call_in(&mut solver, f, &adds, &[x, y]);
            lambda(&mut solver, f, &[x, y], sum);
            let (a, b) = (scalar(&mut solver, Scalar::U8), hole(&mut solver));
            let (one, d) = (literal(&mut solver), hole(&mut solver));
            let of_ab = call(&mut solver, &[f], &[a, b]);
            let of_1d = call(&mut solver, &[f], &[one, d]);
            solve(&mut solver);
            (read(&mut solver, of_ab), read(&mut solver, of_1d))
        })
        .collect();

    assert!(
        results.iter().all(|(a, b)| a == U8 && b == I32),
        "{results:?}"
    );
}

#[test]
fn a_call_the_body_cannot_choose_is_chosen_by_each_call_of_the_lambda() {
    // `add(u8, u8)`, `add(i32, i32)`;  `let f = |x, y| add(x, y);`
    // `f(a, b)` with `a: u8`;  `f(c, d)` with `d: i32`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (x, y) = (variable(&mut solver), variable(&mut solver));
    let f = body(&mut solver);
    let sum = call_in(&mut solver, f, &adds, &[x, y]);
    lambda(&mut solver, f, &[x, y], sum);
    let (a, b) = (scalar(&mut solver, Scalar::U8), hole(&mut solver));
    let (c, d) = (hole(&mut solver), scalar(&mut solver, Scalar::I32));
    let of_ab = call(&mut solver, &[f], &[a, b]);
    let of_cd = call(&mut solver, &[f], &[c, d]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_ab), U8);
    assert_eq!(read(&mut solver, b), U8);
    assert_eq!(read(&mut solver, of_cd), I32);
    assert_eq!(read(&mut solver, c), I32);
    assert_eq!(read(&mut solver, x), "_", "nothing in the body is decided");
    assert_eq!(read(&mut solver, sum), "_");
}

#[test]
fn a_call_left_open_is_chosen_once_a_literal_among_its_arguments_takes_its_default() {
    // `add(u8, u8)`, `add(i32, i32)`;  `let f = |x, y| add(x, y);  f(1, b)`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (x, y) = (variable(&mut solver), variable(&mut solver));
    let f = body(&mut solver);
    let sum = call_in(&mut solver, f, &adds, &[x, y]);
    lambda(&mut solver, f, &[x, y], sum);
    let (one, b) = (literal(&mut solver), hole(&mut solver));
    let of_1b = call(&mut solver, &[f], &[one, b]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_1b), I32);
    assert_eq!(read(&mut solver, b), I32);
}

#[test]
fn a_call_left_open_goes_up_through_a_lambda_that_calls_the_lambda() {
    // `let f = |x, y| add(x, y);  let g = |z| f(z, z);  g(a)` with `a: u8`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (x, y) = (variable(&mut solver), variable(&mut solver));
    let f = body(&mut solver);
    let sum = call_in(&mut solver, f, &adds, &[x, y]);
    lambda(&mut solver, f, &[x, y], sum);
    let z = variable(&mut solver);
    let g = body(&mut solver);
    let of_zz = call_in(&mut solver, g, &[f], &[z, z]);
    lambda(&mut solver, g, &[z], of_zz);
    let a = scalar(&mut solver, Scalar::U8);
    let of_a = call(&mut solver, &[g], &[a]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_a), U8);
    assert_eq!(read(&mut solver, z), "_");
}

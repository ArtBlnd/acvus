//! A call: one of the candidates below is applied.
//!
//!     instance  <<  { candidate, .. }           (the instance names the
//!     candidate  <  { its parameters, result }   arguments and the result)
//!
//! A candidate is a signature that is ready from the start. It holds no
//! types: it names the classes its parameters and its result are, and is
//! below them. One of those that has no value is a variable of it.
//!
//! The instance sees the arguments as they are when it is first asked, and
//! again once a literal among them has taken its default. A candidate that is
//! the only one is the one at once; among several it waits for the arguments
//! to leave one.

mod draw;

use acvus_typeck::type_model::{Constructor, Exact, Mutability, Refusal, Scalar, Types};
use acvus_typeck::{ClassId, Solver};
use draw::{call, declared, hole, literal, read, references, refusals, scalar, solve, variable};

const U8: &str = "Exact(Scalar(U8))";
const I32: &str = "Exact(Scalar(I32))";
const STR: &str = "Exact(Scalar(Str))";

/// `add(s, s) -> s`
fn add_of(solver: &mut Solver<Types>, of: Scalar) -> ClassId {
    let ty = scalar(solver, of);
    declared(solver, &[ty, ty], ty)
}

/// `add(T, T) -> T`
fn add_of_any(solver: &mut Solver<Types>) -> (ClassId, ClassId) {
    let t = variable(solver);
    (declared(solver, &[t, t], t), t)
}

#[test]
fn the_only_candidate_decides_the_arguments_at_once() {
    // `add(u8, u8) -> u8`;  `add(1, x)`
    let mut solver = Solver::<Types>::default();
    let add = add_of(&mut solver, Scalar::U8);
    let (one, x) = (literal(&mut solver), hole(&mut solver));
    let sum = call(&mut solver, &[add], &[one, x]);

    solve(&mut solver);

    assert_eq!(
        read(&mut solver, one),
        U8,
        "before it would have taken its default"
    );
    assert_eq!(read(&mut solver, x), U8);
    assert_eq!(read(&mut solver, sum), U8);
}

#[test]
fn among_several_candidates_a_literal_takes_its_default_and_that_leaves_one() {
    // `add(u8, u8) -> u8`, `add(i32, i32) -> i32`;  `add(1, x)`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (one, x) = (literal(&mut solver), hole(&mut solver));
    let sum = call(&mut solver, &adds, &[one, x]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, one), I32);
    assert_eq!(read(&mut solver, x), I32);
    assert_eq!(read(&mut solver, sum), I32);
}

#[test]
fn an_argument_that_is_known_leaves_one_before_a_literal_takes_its_default() {
    // `add(u8, u8) -> u8`, `add(i32, i32) -> i32`;  `add(1, y)` with `y: u8`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (one, y) = (literal(&mut solver), scalar(&mut solver, Scalar::U8));
    let sum = call(&mut solver, &adds, &[one, y]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, one), U8);
    assert_eq!(read(&mut solver, sum), U8);
}

#[test]
fn what_is_chosen_does_not_depend_on_the_order_the_candidates_were_declared_in() {
    let results: Vec<String> = (0..50)
        .map(|run| {
            let mut solver = Solver::<Types>::default();
            let mut adds = [
                add_of(&mut solver, Scalar::U8),
                add_of(&mut solver, Scalar::I32),
            ];
            if run % 2 == 1 {
                adds.reverse();
            }
            let (one, x) = (literal(&mut solver), hole(&mut solver));
            let sum = call(&mut solver, &adds, &[one, x]);
            solve(&mut solver);
            read(&mut solver, sum)
        })
        .collect();

    assert!(results.iter().all(|sum| sum == I32), "{results:?}");
}

#[test]
fn what_no_candidate_takes_the_arguments_of_is_refused() {
    // `add(u8, u8)`, `add(i32, i32)`;  `add("s", x)`
    let mut solver = Solver::<Types>::default();
    let adds = [
        add_of(&mut solver, Scalar::U8),
        add_of(&mut solver, Scalar::I32),
    ];
    let (s, x) = (scalar(&mut solver, Scalar::Str), hole(&mut solver));
    let sum = call(&mut solver, &adds, &[s, x]);

    solve(&mut solver);

    assert_eq!(refusals(&mut solver, sum), [Refusal::NoCandidate]);
    assert_eq!(
        read(&mut solver, s),
        STR,
        "the arguments are what they were"
    );
    assert_eq!(read(&mut solver, x), "_");
}

#[test]
fn what_more_than_one_candidate_takes_the_arguments_of_is_refused() {
    // `add(u8, u8) -> u8`, `add(T, T) -> T`;  `add(a, b)` with `a: u8`, `b: u8`
    let mut solver = Solver::<Types>::default();
    let (generic, _) = add_of_any(&mut solver);
    let adds = [add_of(&mut solver, Scalar::U8), generic];
    let (a, b) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::U8),
    );
    let sum = call(&mut solver, &adds, &[a, b]);

    solve(&mut solver);

    assert_eq!(refusals(&mut solver, sum), [Refusal::Ambiguous]);
}

#[test]
fn an_argument_the_only_candidate_does_not_take_is_refused_and_the_rest_is_decided() {
    // `add(u8, u8)`;  `add("s", x)`
    let mut solver = Solver::<Types>::default();
    let add = add_of(&mut solver, Scalar::U8);
    let (s, x) = (scalar(&mut solver, Scalar::Str), hole(&mut solver));
    let sum = call(&mut solver, &[add], &[s, x]);

    solve(&mut solver);

    let (u8_ty, str_ty) = (
        Constructor::Exact(Exact::Scalar(Scalar::U8)),
        Constructor::Exact(Exact::Scalar(Scalar::Str)),
    );
    let not_wanted = Refusal::NotWanted {
        wanted: u8_ty,
        found: vec![str_ty],
    };
    assert_eq!(refusals(&mut solver, s), [not_wanted]);
    assert_eq!(read(&mut solver, x), U8);
    assert_eq!(read(&mut solver, sum), U8);
}

#[test]
fn what_is_refused_is_not_refused_again_by_what_it_is_given_to() {
    // `add(u8, u8)`, `len(str) -> u8`;  `len(add("s", x))`... the refused `s` given on
    let mut solver = Solver::<Types>::default();
    let add = add_of(&mut solver, Scalar::U8);
    let (str_ty, u8_ty) = (
        scalar(&mut solver, Scalar::Str),
        scalar(&mut solver, Scalar::U8),
    );
    let len = declared(&mut solver, &[str_ty], u8_ty);
    let (s, x) = (scalar(&mut solver, Scalar::Str), hole(&mut solver));
    call(&mut solver, &[add], &[s, x]);
    let length = call(&mut solver, &[len], &[s]);

    solve(&mut solver);

    assert_eq!(
        refusals(&mut solver, s).len(),
        1,
        "one thing did not hold of it"
    );
    assert_eq!(read(&mut solver, length), U8);
}

// -- Variables -----------------------------------------------------------------

#[test]
fn a_variable_of_a_candidate_is_never_decided_and_each_call_has_its_own() {
    // `id(T) -> T`;  `id(a)` with `a: u8`, `id(b)` with `b: str`
    let mut solver = Solver::<Types>::default();
    let t = variable(&mut solver);
    let id = declared(&mut solver, &[t], t);
    let (a, b) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::Str),
    );
    let of_a = call(&mut solver, &[id], &[a]);
    let of_b = call(&mut solver, &[id], &[b]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_a), U8);
    assert_eq!(read(&mut solver, of_b), STR);
    assert_eq!(read(&mut solver, t), "_");
}

#[test]
fn a_variable_named_twice_is_one_type_in_one_call() {
    // `add(T, T) -> T`;  `add(1, y)` with `y: u8`
    let mut solver = Solver::<Types>::default();
    let (add, _) = add_of_any(&mut solver);
    let (one, y) = (literal(&mut solver), scalar(&mut solver, Scalar::U8));
    let sum = call(&mut solver, &[add], &[one, y]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, one), U8);
    assert_eq!(read(&mut solver, sum), U8);
}

#[test]
fn the_copy_of_a_variable_takes_a_default_though_the_variable_takes_none() {
    // `add(T, T) -> T`;  `add(1, 2)`
    let mut solver = Solver::<Types>::default();
    let (add, t) = add_of_any(&mut solver);
    let (one, two) = (literal(&mut solver), literal(&mut solver));
    let sum = call(&mut solver, &[add], &[one, two]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, sum), I32);
    assert_eq!(read(&mut solver, one), I32);
    assert_eq!(read(&mut solver, t), "_");
}

#[test]
fn a_variable_named_twice_is_not_two_types() {
    // `add(T, T) -> T`;  `add(a, b)` with `a: u8`, `b: str`
    let mut solver = Solver::<Types>::default();
    let (add, t) = add_of_any(&mut solver);
    let (a, b) = (
        scalar(&mut solver, Scalar::U8),
        scalar(&mut solver, Scalar::Str),
    );
    let sum = call(&mut solver, &[add], &[a, b]);

    solve(&mut solver);

    let met = vec![
        Constructor::Exact(Exact::Scalar(Scalar::Str)),
        Constructor::Exact(Exact::Scalar(Scalar::U8)),
    ];
    assert_eq!(refusals(&mut solver, sum), [Refusal::Mismatch(met)]);
    assert_eq!(solver.find(a), solver.find(b));
    assert_eq!(
        read(&mut solver, t),
        "_",
        "the variable itself is what it was"
    );
}

#[test]
fn a_candidate_says_the_structure_of_its_arguments_and_names_its_variables_in_it() {
    // `get(&mut T) -> T`;  `get(a)` with `a: &mut u8`, and `get(b)` with `b` unknown
    let mut solver = Solver::<Types>::default();
    let t = variable(&mut solver);
    let parameter = references(&mut solver, &[Mutability::Mut], t)[0];
    let get = declared(&mut solver, &[parameter], t);
    let u8_ty = scalar(&mut solver, Scalar::U8);
    let a = references(&mut solver, &[Mutability::Mut], u8_ty)[0];
    let b = hole(&mut solver);
    let of_a = call(&mut solver, &[get], &[a]);
    let of_b = call(&mut solver, &[get], &[b]);

    solve(&mut solver);

    assert_eq!(read(&mut solver, of_a), U8);
    assert_eq!(read(&mut solver, b), "&mut _");
    assert_eq!(read(&mut solver, of_b), "_");
    assert_eq!(
        read(&mut solver, parameter),
        "&mut _",
        "the candidate is what it was"
    );
}

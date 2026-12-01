//! What a class without a value comes to once nothing is left to infer: a
//! literal takes its default, and a class a hole is of is passed over.

mod draw;

use acvus_typeck::Solver;
use acvus_typeck::type_model::{Scalar, TypeDomain, Types};
use draw::{hole, identity, literal, read, scalar, solve, variable};

const I32: &str = "Exact(Scalar(I32))";

#[test]
fn a_literal_nothing_gives_a_type_is_i32() {
    let mut solver = Solver::<Types>::default();
    let one = literal(&mut solver);

    solve(&mut solver);

    assert_eq!(read(&mut solver, one), I32);
}

#[test]
fn a_float_literal_nothing_gives_a_type_is_f64() {
    let mut solver = Solver::<Types>::default();
    let half = solver.domain(TypeDomain::Float);

    solve(&mut solver);

    assert_eq!(read(&mut solver, half), "Exact(Scalar(F64))");
}

#[test]
fn what_is_one_class_with_a_literal_takes_its_default_with_it() {
    // `let x = 1;`
    let mut solver = Solver::<Types>::default();
    let (one, x) = (literal(&mut solver), variable(&mut solver));
    solver.same(one, x);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), I32);
}

#[test]
fn a_literal_that_is_given_a_type_is_that_type() {
    // `let x: u8 = 1;`, by an identity
    let mut solver = Solver::<Types>::default();
    let one = literal(&mut solver);
    let u8_ty = scalar(&mut solver, Scalar::U8);
    identity(&mut solver, one, u8_ty);

    solve(&mut solver);

    assert_eq!(read(&mut solver, one), "Exact(Scalar(U8))");
}

#[test]
fn a_hole_is_passed_over() {
    // `T`
    let mut solver = Solver::<Types>::default();
    let t = hole(&mut solver);

    solve(&mut solver);

    assert_eq!(read(&mut solver, t), "_");
}

#[test]
fn a_hole_that_is_one_class_with_a_literal_is_what_the_literal_is() {
    // `T` and `1` as one class
    let mut solver = Solver::<Types>::default();
    let (t, one) = (hole(&mut solver), literal(&mut solver));
    solver.same(t, one);

    solve(&mut solver);

    assert_eq!(read(&mut solver, t), I32);
}

#[test]
fn what_nothing_is_known_of_takes_no_default() {
    let mut solver = Solver::<Types>::default();
    let x = variable(&mut solver);

    solve(&mut solver);

    assert_eq!(read(&mut solver, x), "_");
}

#[test]
fn a_literal_that_cannot_be_the_type_it_is_given_is_refused() {
    // `let x: str = 1;`, by an identity
    let mut solver = Solver::<Types>::default();
    let one = literal(&mut solver);
    let str_ty = scalar(&mut solver, Scalar::Str);
    identity(&mut solver, one, str_ty);

    solve(&mut solver);

    assert_eq!(read(&mut solver, one), r#"refused["Literal"]"#);
}

#[test]
fn an_integer_literal_and_a_float_literal_are_not_one_type() {
    let mut solver = Solver::<Types>::default();
    let (one, half) = (literal(&mut solver), solver.domain(TypeDomain::Float));
    solver.same(one, half);

    solve(&mut solver);

    assert_eq!(read(&mut solver, one), r#"refused["Literals"]"#);
}

#[test]
fn what_is_refused_names_everything_that_met_in_any_order_it_came() {
    // `u8`, `str`, `i32` and `u8` again, made one class in each order
    let results: Vec<String> = (0..60)
        .map(|run| {
            let mut solver = Solver::<Types>::default();
            let mut ids = [Scalar::U8, Scalar::Str, Scalar::I32, Scalar::U8]
                .map(|of| scalar(&mut solver, of));
            ids.rotate_left(run % 4);
            if run % 2 == 1 {
                ids.reverse();
            }
            for pair in ids.windows(2) {
                solver.same(pair[0], pair[1]);
            }
            solve(&mut solver);
            let (value, _) = solver.quotient(ids[0]).expect("it is refused");
            format!("{value:?}")
        })
        .collect();

    assert!(
        results.windows(2).all(|pair| pair[0] == pair[1]),
        "{results:?}"
    );
    assert!(results[0].contains("Mismatch"), "{}", results[0]);
    assert!(results[0].contains("I32") && results[0].contains("Str") && results[0].contains("U8"));
}

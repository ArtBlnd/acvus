//! Programs, as graphs, and what solving them comes to.

mod toy;

use acvus_typeck::{ClassId, Solver};
use toy::{
    Bound, Domain, Instance, Toy, Ty, above, call, function, hole, parameter, part, ty, value,
};

/// `fn new<T>() -> Vec<T>`.
fn vec_new(solver: &mut Solver<Toy>) -> ClassId {
    let t = parameter(solver, None);
    let vec = ty(solver, Ty::Vec, &[t]);
    function(solver, &[], vec)
}

/// `fn push<T>(&Vec<T>, T)`.
fn vec_push(solver: &mut Solver<Toy>) -> ClassId {
    let t = parameter(solver, None);
    let vec = ty(solver, Ty::Vec, &[t]);
    let to_vec = ty(solver, Ty::Ref, &[vec]);
    let unit = ty(solver, Ty::Unit, &[]);
    function(solver, &[to_vec, t], unit)
}

/// `fn id<T>(T) -> T`.
fn id(solver: &mut Solver<Toy>) -> ClassId {
    let t = parameter(solver, None);
    function(solver, &[t], t)
}

/// `let v = Vec::new(); v.push(0u8);`: `v` is a `Vec` of a hole when it is
/// made, and the hole is what is pushed.
#[test]
fn a_vector_is_of_what_is_pushed_into_it() {
    let mut solver = Solver::default();
    let (new, push) = (vec_new(&mut solver), vec_push(&mut solver));
    let v = call(&mut solver, new, &[]);
    let zero = ty(&mut solver, Ty::U8, &[]);
    let pushed = call(&mut solver, push, &[v, zero]);

    solver.solve(&mut ());

    assert_eq!(value(&mut solver, v), Some(Ty::Vec));
    let element = part(&mut solver, v, 0);
    assert_eq!(value(&mut solver, element), Some(Ty::U8));
    assert_eq!(solver.find(element), solver.find(zero));
    assert_eq!(value(&mut solver, pushed), Some(Ty::Unit));
}

/// `let v = Vec::new(); v.push(0u8); v.push("a");`: what `v` is a `Vec` of is
/// a `u8` and a `str`, which is no type. `v` is still a `Vec`.
#[test]
fn a_vector_of_two_types_is_a_vector_of_no_type() {
    let mut solver = Solver::default();
    let (new, push) = (vec_new(&mut solver), vec_push(&mut solver));
    let v = call(&mut solver, new, &[]);
    let zero = ty(&mut solver, Ty::U8, &[]);
    let a = ty(&mut solver, Ty::Str, &[]);
    call(&mut solver, push, &[v, zero]);
    call(&mut solver, push, &[v, a]);

    solver.solve(&mut ());

    assert_eq!(value(&mut solver, v), Some(Ty::Vec));
    let element = part(&mut solver, v, 0);
    assert_eq!(value(&mut solver, element), Some(Ty::Fail));
}

/// `id(0u8); id("a");`: each use has its own `T`, and the `T` of `id` is
/// neither.
#[test]
fn each_use_of_a_function_has_parameters_of_its_own() {
    let mut solver = Solver::default();
    let id = id(&mut solver);
    let zero = ty(&mut solver, Ty::U8, &[]);
    let a = ty(&mut solver, Ty::Str, &[]);
    let of_zero = call(&mut solver, id, &[zero]);
    let of_a = call(&mut solver, id, &[a]);

    solver.solve(&mut ());

    assert_eq!(value(&mut solver, of_zero), Some(Ty::U8));
    assert_eq!(value(&mut solver, of_a), Some(Ty::Str));
    let t = part(&mut solver, id, 0);
    assert_eq!(value(&mut solver, t), None);
}

/// `fn f<T>(t: T) -> &T`, called with a `u8`: what it returns refers to what
/// it was given.
#[test]
fn what_a_use_returns_is_of_the_parameters_it_was_given() {
    let mut solver = Solver::default();
    let t = parameter(&mut solver, None);
    let to_t = ty(&mut solver, Ty::Ref, &[t]);
    let f = function(&mut solver, &[t], to_t);
    let zero = ty(&mut solver, Ty::U8, &[]);
    let returned = call(&mut solver, f, &[zero]);

    solver.solve(&mut ());

    assert_eq!(value(&mut solver, returned), Some(Ty::Ref));
    let referred = part(&mut solver, returned, 0);
    assert_eq!(solver.find(referred), solver.find(zero));
}

/// `fn f<T: AsU8>(t: T) -> &u8`, called with something of which nothing is
/// known: the bound holds of `u8` alone, so that is what it was called with.
#[test]
fn a_bound_that_holds_of_one_type_says_what_the_parameter_is() {
    let mut solver = Solver::default();
    let t = parameter(&mut solver, Some(Bound::AsU8));
    let u8 = ty(&mut solver, Ty::U8, &[]);
    let to_u8 = ty(&mut solver, Ty::Ref, &[u8]);
    let f = function(&mut solver, &[t], to_u8);
    let given = hole(&mut solver);
    let returned = call(&mut solver, f, &[given]);

    solver.solve(&mut ());

    assert_eq!(value(&mut solver, given), Some(Ty::U8));
    assert_eq!(value(&mut solver, returned), Some(Ty::Ref));
    assert_ne!(solver.find(given), solver.find(u8));
}

/// `v.push(0u8)` where what `v` is comes to be known only later: while its
/// head is not known, whether it is handed over as it is or by referring to
/// it cannot be told, and nothing is said. It turns out a `&Vec`, and is
/// handed over as it is.
#[test]
fn an_argument_whose_head_is_not_known_is_not_handed_over_until_it_is() {
    let mut solver = Solver::default();
    let (new, push) = (vec_new(&mut solver), vec_push(&mut solver));
    let v = call(&mut solver, new, &[]);
    let w = hole(&mut solver);
    let zero = ty(&mut solver, Ty::U8, &[]);
    call(&mut solver, push, &[w, zero]);

    solver.solve(&mut ());
    assert_eq!(value(&mut solver, w), None);
    let element = part(&mut solver, v, 0);
    assert_eq!(value(&mut solver, element), None);

    let to_v = ty(&mut solver, Ty::Ref, &[v]);
    solver.same(w, to_v);
    solver.solve(&mut ());

    assert_eq!(value(&mut solver, w), Some(Ty::Ref));
    assert_eq!(value(&mut solver, v), Some(Ty::Vec));
    let element = part(&mut solver, v, 0);
    assert_eq!(value(&mut solver, element), Some(Ty::U8));
}

/// `(&&&v).push(0u8)`: a `&Vec<T>` takes a reference to a `Vec`, however
/// many references deep.
#[test]
fn a_reference_to_a_reference_is_handed_to_what_takes_a_reference() {
    let mut solver = Solver::default();
    let (new, push) = (vec_new(&mut solver), vec_push(&mut solver));
    let v = call(&mut solver, new, &[]);
    let deep = (0..3).fold(v, |to, _| ty(&mut solver, Ty::Ref, &[to]));
    let zero = ty(&mut solver, Ty::U8, &[]);
    call(&mut solver, push, &[deep, zero]);

    solver.solve(&mut ());

    assert_eq!(value(&mut solver, deep), Some(Ty::Ref));
    let element = part(&mut solver, v, 0);
    assert_eq!(value(&mut solver, element), Some(Ty::U8));
}

/// `let y = if c { &mut a } else { &b };`, for `a: u8`: `y` is a `&`, and
/// what it refers to is `a` and `b`, which are one type.
#[test]
fn a_unique_and_a_shared_reference_flow_together_into_a_shared_one() {
    let mut solver = Solver::default();
    let a = ty(&mut solver, Ty::U8, &[]);
    let b = hole(&mut solver);
    let to_a = ty(&mut solver, Ty::RefMut, &[a]);
    let to_b = ty(&mut solver, Ty::Ref, &[b]);
    let y = above(&mut solver, &[to_a, to_b]);

    solver.solve(&mut ());

    assert_eq!(value(&mut solver, y), Some(Ty::Ref));
    assert_eq!(value(&mut solver, to_a), Some(Ty::RefMut));
    let referred = part(&mut solver, y, 0);
    assert_eq!(solver.find(referred), solver.find(a));
    assert_eq!(solver.find(a), solver.find(b));
    assert_eq!(value(&mut solver, b), Some(Ty::U8));
}

/// `let add = |x, y| x + y; add(1i32, 2i32); add("a", "b");`: the lambda is
/// what `x + y` is defined on, so the `+` is below it: it is generalized
/// once the `+` has its signature and has been instantiated on `x` and `y`,
/// over the one parameter both are, with the bound the `+` still asks of
/// it. The bound holds of an `i32`, and does not hold of a `str`.
#[test]
fn a_function_is_generalized_with_what_its_body_asks_of_its_parameters() {
    let mut solver = Solver::default();
    let t = parameter(&mut solver, Some(Bound::Add));
    let plus = function(&mut solver, &[t, t], t);
    let x = parameter(&mut solver, None);
    let y = parameter(&mut solver, None);
    let sum = hole(&mut solver);
    let add = function(&mut solver, &[x, y], sum);
    solver.instance(add, Instance::default());
    solver.flow(plus, add);
    let [one, two] = [(); 2].map(|()| ty(&mut solver, Ty::I32, &[]));
    let [a, b] = [(); 2].map(|()| ty(&mut solver, Ty::Str, &[]));
    let of_integers = call(&mut solver, add, &[one, two]);
    let of_strings = call(&mut solver, add, &[a, b]);

    solver.solve(&mut ());

    assert_eq!(value(&mut solver, of_integers), Some(Ty::I32));
    assert_eq!(value(&mut solver, of_strings), Some(Ty::Fail));
    assert_eq!(solver.find(x), solver.find(y));
    assert_eq!(value(&mut solver, x), None);
}

/// `let v = Vec::new(); v.push(1); v.push(0u8);` and `let w = Vec::new();
/// w.push(1);`: a literal is the integer type it is one type with, and an
/// `i32` when nothing says which.
#[test]
fn a_literal_is_the_integer_type_it_meets_and_its_default_when_it_meets_none() {
    let mut solver = Solver::default();
    let (new, push) = (vec_new(&mut solver), vec_push(&mut solver));
    let [v, w] = [(); 2].map(|()| call(&mut solver, new, &[]));
    let [one, other] = [(); 2].map(|()| {
        let id = solver.domain(Domain::Integer);
        solver.signature(
            id,
            toy::Signature {
                class: id,
                bounds: Vec::new(),
            },
        );
        id
    });
    let zero = ty(&mut solver, Ty::U8, &[]);
    call(&mut solver, push, &[v, one]);
    call(&mut solver, push, &[v, zero]);
    call(&mut solver, push, &[w, other]);

    solver.solve(&mut ());

    assert_eq!(value(&mut solver, one), Some(Ty::U8));
    assert_eq!(value(&mut solver, other), Some(Ty::I32));
    let element = part(&mut solver, w, 0);
    assert_eq!(value(&mut solver, element), Some(Ty::I32));
}

/// `let mut a; let mut b; a = b; b = a; a = 0u8;`: each flows into the other,
/// so they are one type.
#[test]
fn classes_that_flow_into_one_another_are_one_type() {
    let mut solver = Solver::default();
    let zero = ty(&mut solver, Ty::U8, &[]);
    let [a, b] = [(); 2].map(|()| hole(&mut solver));
    solver.instance(a, Instance::default());
    solver.instance(b, Instance::default());
    solver.flow(a, b);
    solver.flow(b, a);
    solver.flow(zero, a);

    solver.solve(&mut ());

    assert_eq!(solver.find(a), solver.find(b));
    assert_eq!(value(&mut solver, b), Some(Ty::U8));
}

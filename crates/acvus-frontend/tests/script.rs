//! Scripts drawn and solved, each read as what its bindings, its calls and
//! its result came to.

use acvus_ast::{AstId, Expr, Script, Stmt, parse_script};
use acvus_frontend::{Drawn, Error, Names, draw_script};
use acvus_typeck::ClassId;
use acvus_typeck::type_model::{
    Axiom, Constructor, Exact, Exported, Indexed, Mutability, Scalar, Typing,
};
use acvus_utils::{Interner, QualifiedRef};

// -- What a script sees from outside ------------------------------------------------

/// A function drawn by `draw` in a unit of its own, as that unit exports it.
fn exported<F>(draw: F) -> Exported
where
    F: FnOnce(&mut Typing) -> ClassId,
{
    let mut unit = Typing::default();
    let function = draw(&mut unit);
    unit.solve();
    unit.export(function, |_| None)
        .expect("it is a function of types")
}

fn scalar(typing: &mut Typing, scalar: Scalar) -> ClassId {
    typing.value(Exact::Scalar(scalar), Vec::new())
}

fn reference(typing: &mut Typing, mutability: Mutability, of: ClassId) -> ClassId {
    typing.value(Indexed::Ref(mutability), vec![of])
}

/// `(of, of) -> of`, what `core::add` is at `of`.
fn add_at(of: Scalar) -> Exported {
    exported(|unit| {
        let ty = scalar(unit, of);
        unit.function(&[ty, ty], ty)
    })
}

/// `(&of, &of) -> bool`, what `core::eq` is at `of`.
fn eq_at(of: Scalar) -> Exported {
    exported(|unit| {
        let ty = scalar(unit, of);
        let operand = reference(unit, Mutability::Shared, ty);
        let bool_ty = scalar(unit, Scalar::Bool);
        unit.function(&[operand, operand], bool_ty)
    })
}

/// `(parameter) -> ()`.
fn taking<F>(parameter: F) -> Exported
where
    F: FnOnce(&mut Typing) -> ClassId,
{
    exported(|unit| {
        let taken = parameter(unit);
        let unit_ty = scalar(unit, Scalar::Unit);
        unit.function(&[taken], unit_ty)
    })
}

fn core(interner: &Interner, name: &str) -> QualifiedRef {
    QualifiedRef::qualified(
        interner.namespace(&[interner.intern("core")]),
        interner.intern(name),
    )
}

fn root(interner: &Interner, name: &str) -> QualifiedRef {
    QualifiedRef::root(interner.intern(name))
}

/// What every script here sees: `core::add` and `core::eq` at `u8` and at
/// `i32`;
/// `take_u8(u8)`, `take_ref(&u8)`, and `id<T>(T) -> T`.
fn names(interner: &Interner) -> Names {
    let mut names = Names::default();
    for of in [Scalar::U8, Scalar::I32] {
        names.add(core(interner, "add"), add_at(of));
        names.add(core(interner, "eq"), eq_at(of));
    }
    names.add(
        root(interner, "take_u8"),
        taking(|unit| scalar(unit, Scalar::U8)),
    );
    names.add(
        root(interner, "take_ref"),
        taking(|unit| {
            let u8_ty = scalar(unit, Scalar::U8);
            reference(unit, Mutability::Shared, u8_ty)
        }),
    );
    names.add(
        root(interner, "id"),
        exported(|unit| {
            let t = unit.hole();
            unit.function(&[t], t)
        }),
    );
    names
}

// -- Drawing, solving and reading ------------------------------------------------------

struct Solved {
    script: Script,
    drawn: Drawn,
    interner: Interner,
}

fn solved(source: &str) -> Solved {
    let interner = Interner::new();
    let script = parse_script(&interner, source).expect("it parses");
    let mut drawn = draw_script(&interner, &names(&interner), &script);
    drawn.typing.solve();
    Solved {
        script,
        drawn,
        interner,
    }
}

impl Solved {
    /// The last `let name = ..` at the top of the script.
    fn let_of(&self, name: &str) -> (AstId, &Expr) {
        let name = self.interner.intern(name);
        self.script
            .stmts
            .iter()
            .rev()
            .find_map(|stmt| match stmt {
                Stmt::LetBind { binder, expr, .. } if binder.name == name => {
                    Some((binder.id, expr))
                }
                _ => None,
            })
            .expect("the script binds the name")
    }

    /// The type of the binding `name`, as the language writes it.
    fn binding(&mut self, name: &str) -> String {
        let (binder, _) = self.let_of(name);
        let class = self.drawn.bindings[&binder];
        show(&mut self.drawn.typing, class)
    }

    /// The type of what the script gives.
    fn result(&mut self) -> String {
        show(&mut self.drawn.typing, self.drawn.result)
    }

    /// The function the call `id` applied.
    fn applied_by(&mut self, at: ClassId) -> Option<ClassId> {
        self.drawn
            .typing
            .applied(at)
            .map(|applied| applied.function)
    }
}

/// The type `id` is, as the language writes it, or what was refused of it.
fn show(typing: &mut Typing, id: ClassId) -> String {
    let Some((value, parts)) = typing.quotient(id) else {
        return "_".into();
    };
    let Some(constructor) = value.constructor() else {
        return format!("refused {:?}", value.refusals());
    };
    // The parts are read while the graph is asked again for each.
    let parts = parts.to_vec();
    let parts: Vec<String> = parts.into_iter().map(|part| show(typing, part)).collect();
    match constructor {
        Constructor::Exact(Exact::Scalar(Scalar::Unit)) => "()".into(),
        Constructor::Exact(Exact::Scalar(scalar)) => format!("{scalar:?}").to_lowercase(),
        Constructor::Exact(Exact::Tuple(_)) => format!("({})", parts.join(", ")),
        Constructor::Indexed(Indexed::Ref(Mutability::Shared)) => format!("&{}", parts[0]),
        Constructor::Indexed(Indexed::Ref(Mutability::Mut)) => format!("&mut {}", parts[0]),
        Constructor::Exact(Exact::Fn(_)) => {
            let (result, parameters) = parts.split_last().expect("a function has a result");
            format!("fn({}) -> {result}", parameters.join(", "))
        }
        other => format!("{other:?}<{}>", parts.join(", ")),
    }
}

// -- Values and the positions they enter ---------------------------------------------

#[test]
fn a_literal_is_the_type_it_writes() {
    let mut solved = solved(r#"let a = 1u8; let b = "s"; let c = true; let d = 'c'; (a, b)"#);

    assert_eq!(solved.binding("a"), "u8");
    assert_eq!(solved.binding("b"), "&str");
    assert_eq!(solved.binding("c"), "bool");
    assert_eq!(solved.binding("d"), "char");
    assert_eq!(solved.result(), "(u8, &str)");
}

#[test]
fn a_value_that_enters_a_binding_is_a_bound_on_it() {
    // The binding is above the literal, and below the parameter it is given
    // to.
    let mut solved = solved("let a = 1; take_u8(a); a");

    assert_eq!(solved.binding("a"), "u8");
    assert_eq!(solved.result(), "u8");
}

#[test]
fn a_value_assigned_to_a_binding_is_one_type_with_it() {
    // An assignment is no call: nothing is cast, and `&` is not `&mut`.
    let mut solved = solved("let a = 0u8; let b = 1u8; let r = &mut a; r = &b; r");

    assert!(solved.binding("r").starts_with("refused"));
}

#[test]
fn the_branches_of_an_if_meet_where_its_value_is() {
    let mut solved = solved("let a = 0u8; let b = 1u8; let x = if true { &mut a } else { &b }; x");

    assert_eq!(solved.binding("x"), "&u8");
    assert_eq!(solved.result(), "&u8");
}

#[test]
fn a_literal_that_meets_a_typed_value_in_an_if_is_of_that_type() {
    let mut solved = solved("let x = if true { 1u8 } else { 0 }; x");

    assert_eq!(solved.binding("x"), "u8");
}

#[test]
fn a_return_and_the_tail_are_each_a_bound_on_the_result() {
    let mut solved = solved("if true { return 1u8; } 2u8");

    assert_eq!(solved.result(), "u8");
}

// -- Calls --------------------------------------------------------------------------------

#[test]
fn an_arithmetic_operator_is_a_call_of_its_core_function_on_its_operands() {
    let mut solved = solved("let a = 1u8; let b = a + 2u8; b");

    let (_, sum) = solved.let_of("b");
    let given = solved.drawn.calls[&sum.id()];
    assert_eq!(show(&mut solved.drawn.typing, given), "u8");
    let add = solved.applied_by(given).expect("an `add` was chosen");
    assert_eq!(
        solved.drawn.name_of(add),
        Some(core(&solved.interner, "add"))
    );
}

#[test]
fn a_literal_operand_is_of_the_type_the_operator_is_chosen_at() {
    let mut solved = solved("let a = 1u8; let b = a + 2; b");

    let (_, sum) = solved.let_of("b");
    let given = solved.drawn.calls[&sum.id()];
    assert_eq!(show(&mut solved.drawn.typing, given), "u8");
}

#[test]
fn a_binding_is_of_what_an_operator_gives() {
    let mut solved = solved("let a = 1u8; let b = a + 2u8; b");

    assert_eq!(solved.binding("b"), "u8");
    assert_eq!(solved.result(), "u8");
}

#[test]
fn an_arithmetic_operand_is_taken_as_it_is() {
    // By value: a reference is the operand it is, and `add` is at `u8`.
    let mut solved = solved("let a = 1u8; let r = &a; let s = r + 2u8; s");

    let (_, sum) = solved.let_of("s");
    let given = solved.drawn.calls[&sum.id()];
    assert_eq!(
        show(&mut solved.drawn.typing, given),
        "refused [NoCandidate]"
    );
}

impl Solved {
    /// What was done to the operand at `place` of the comparison that `let
    /// name = ..` writes, to bring it to the `&T` the comparison takes.
    fn adjusted(&mut self, name: &str, place: usize) -> (String, Vec<Axiom>) {
        let (_, operator) = self.let_of(name);
        let taken = self.drawn.adjustments[&(operator.id(), place)];
        let said = self
            .drawn
            .typing
            .quotient(taken)
            .map(|(value, _)| value.by().to_vec())
            .unwrap_or_default();
        (show(&mut self.drawn.typing, taken), said)
    }
}

#[test]
fn an_operand_of_a_comparison_is_adjusted_to_the_reference_it_takes() {
    let mut solved = solved("let a = 1u8; let r = &a; let rr = &r; let s = rr == a; s");

    let (_, compared) = solved.let_of("s");
    let given = solved.drawn.calls[&compared.id()];
    assert_eq!(show(&mut solved.drawn.typing, given), "bool");
    // `&&u8` has one reference too many: it is taken off.
    let (taken, said) = solved.adjusted("s", 0);
    assert_eq!(taken, "&u8");
    assert_eq!(
        said.iter()
            .filter(|axiom| matches!(axiom, Axiom::Deref(_)))
            .count(),
        1
    );
    // `u8` has none: one is put on.
    let (taken, said) = solved.adjusted("s", 1);
    assert_eq!(taken, "&u8");
    assert!(said.iter().any(|axiom| matches!(axiom, Axiom::Autoref(_))));
}

#[test]
#[ignore = "typeck: an adjustment takes the default of a literal where it is to make the \
            inside one with what it is adjusted to"]
fn a_literal_operand_of_a_comparison_is_of_the_type_it_is_compared_with() {
    let mut solved = solved("let a = 1u8; let s = a == 2; s");

    let (_, compared) = solved.let_of("s");
    let given = solved.drawn.calls[&compared.id()];
    assert_eq!(show(&mut solved.drawn.typing, given), "bool");
    let (taken, _) = solved.adjusted("s", 1);
    assert_eq!(taken, "&u8");
}

#[test]
fn an_exclusive_reference_is_no_operand_of_a_comparison() {
    // `&mut` is invariant: what it refers to is not lent as `&` by an
    // adjustment.
    let mut solved = solved("let a = 1u8; let m = &mut a; let s = m == 2u8; s");

    let (taken, _) = solved.adjusted("s", 0);
    assert!(taken.starts_with("refused"), "{taken}");
}

#[test]
fn a_call_casts_an_argument_where_its_callee_writes_a_type() {
    // `take_ref(&u8)` is given a `&mut u8`: the casting to `&` is applied.
    let mut solved = solved("let a = 0u8; let c = take_ref(&mut a); c");

    let (_, call) = solved.let_of("c");
    let cast = solved.drawn.castings[&(call.id(), 0)];
    assert_eq!(solved.applied_by(cast), Some(solved.drawn.coercions.shared));
    assert_eq!(show(&mut solved.drawn.typing, cast), "&u8");
    assert_eq!(solved.result(), "()");
}

#[test]
fn a_call_takes_an_argument_as_it_is_where_its_callee_writes_a_bare_hole() {
    // `id<T>(T) -> T`: whatever it is given is `T`.
    let mut solved = solved("let a = 0u8; let c = id(&mut a); c");

    let (_, call) = solved.let_of("c");
    assert!(!solved.drawn.castings.contains_key(&(call.id(), 0)));
    assert_eq!(solved.binding("c"), "&mut u8");
}

#[test]
fn a_lambda_is_a_function_of_its_own_used_at_what_it_is_given() {
    let mut solved = solved(r#"let f = |x| -> x; let a = f(1u8); let b = f("s"); a"#);

    assert_eq!(solved.binding("a"), "u8");
    assert_eq!(solved.binding("b"), "&str");
}

#[test]
fn a_binding_in_a_lambda_is_of_each_use_of_the_lambda() {
    let mut solved =
        solved(r#"let f = |y| -> { let z = y; z }; let a = f(1u8); let b = f("s"); a"#);

    assert_eq!(solved.binding("a"), "u8");
    assert_eq!(solved.binding("b"), "&str");
}

// -- Names --------------------------------------------------------------------------------

#[test]
fn a_use_brings_a_name_in_by_its_last_segment() {
    let mut solved = solved("use core::add; let a = 1u8; let b = 2u8; add(a, b)");

    assert_eq!(solved.result(), "u8");
    assert!(solved.drawn.errors.is_empty());
}

#[test]
fn a_name_nothing_stands_at_is_unresolved() {
    let solved = solved("nothing(1)");

    assert!(matches!(
        solved.drawn.errors.as_slice(),
        [Error::Unresolved { name, .. }] if *name == root(&solved.interner, "nothing")
    ));
}

#[test]
fn the_inputs_are_the_parameters_in_the_order_they_are_first_read() {
    let solved = solved("$b; $a; $b");

    let inputs: Vec<&str> = solved
        .drawn
        .inputs
        .iter()
        .map(|(name, _)| solved.interner.resolve(*name))
        .collect();
    assert_eq!(inputs, ["b", "a"]);
}

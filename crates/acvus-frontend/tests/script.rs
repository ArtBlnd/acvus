//! Scripts drawn and solved, each read as what its bindings, its calls and
//! its result came to.

use acvus_ast::{AstId, Expr, Script, Stmt, parse_script};
use acvus_frontend::{Call, Error, Names, Unit, draw_script};
use acvus_typeck::type_system::{self, Acvus, Index, Kind, Layer, Scalar, reference};
use acvus_typeck::{Case, Signature, Type, Types, Typing, Variable};
use acvus_utils::{Interner, QualifiedRef};

// -- What a script sees from outside ------------------------------------------------

/// The function `draw` draws in a program of its own, as that program
/// exports it.
fn exported<F>(draw: F) -> Signature<Acvus>
where
    F: FnOnce(&mut Typing<Acvus>) -> Variable,
{
    let mut unit = Typing::default();
    let function = draw(&mut unit);
    let types = unit.solve().expect("the function is decided");
    types.signature(function).expect("the function is of types")
}

fn written(typing: &mut Typing<Acvus>, layer: Layer) -> Variable {
    let variable = typing.variable();
    typing.bound(layer, variable);
    variable
}

fn scalar(typing: &mut Typing<Acvus>, of: Scalar) -> Variable {
    written(typing, type_system::scalar(of))
}

/// `fn(parameter) -> ()`, its parameter what `parameter` draws.
fn taking<F>(parameter: F) -> Signature<Acvus>
where
    F: FnOnce(&mut Typing<Acvus>) -> Variable,
{
    exported(|unit| {
        unit.enter();
        let taken = parameter(unit);
        let given = written(unit, type_system::tuple([]));
        unit.function(type_system::function([taken], given))
    })
}

/// `fn(T, T) -> T where T: u8 or i32`: what `core::add` is.
fn add() -> Signature<Acvus> {
    exported(|unit| {
        unit.enter();
        let t = unit.generic();
        let cases = [Scalar::U8, Scalar::I32].map(|of| Case::of(type_system::scalar(of)));
        unit.within(t, cases);
        let [left, right, sum] = [(); 3].map(|()| {
            let place = unit.variable();
            unit.bound(t, place);
            place
        });
        unit.function(type_system::function([left, right], sum))
    })
}

/// `fn(&T, &T) -> bool where T: u8 or i32`: what `core::eq` is.
fn eq() -> Signature<Acvus> {
    exported(|unit| {
        unit.enter();
        let t = unit.generic();
        let cases = [Scalar::U8, Scalar::I32].map(|of| Case::of(type_system::scalar(of)));
        unit.within(t, cases);
        let [left, right] = [(); 2].map(|()| {
            let referent = unit.variable();
            unit.bound(t, referent);
            let lifetime = unit.variable();
            written(unit, reference(false, referent, lifetime))
        });
        let truth = scalar(unit, Scalar::Bool);
        unit.function(type_system::function([left, right], truth))
    })
}

/// `fn<T>(T) -> T`.
fn id() -> Signature<Acvus> {
    exported(|unit| {
        unit.enter();
        let t = unit.generic();
        let [taken, given] = [(); 2].map(|()| {
            let place = unit.variable();
            unit.bound(t, place);
            place
        });
        unit.function(type_system::function([taken], given))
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

/// What every script here sees: `core::add`, `core::eq`, `take_u8(u8)`,
/// `take_ref(&u8)`, and `id<T>(T) -> T`.
fn names(interner: &Interner) -> Names {
    let mut names = Names::default();
    names.add(core(interner, "add"), add());
    names.add(core(interner, "eq"), eq());
    names.add(
        root(interner, "take_u8"),
        taking(|unit| scalar(unit, Scalar::U8)),
    );
    names.add(
        root(interner, "take_ref"),
        taking(|unit| {
            let byte = scalar(unit, Scalar::U8);
            let lifetime = unit.variable();
            written(unit, reference(false, byte, lifetime))
        }),
    );
    names.add(root(interner, "id"), id());
    names
}

// -- Drawing, solving and reading ------------------------------------------------------

struct Solved {
    script: Script,
    unit: Unit,
    types: Types<Acvus>,
    interner: Interner,
}

fn solved(source: &str) -> Solved {
    let interner = Interner::new();
    let script = parse_script(&interner, source).expect("it parses");
    let drawn = draw_script(&interner, &names(&interner), &script);
    let types = drawn.typing.solve().expect("every variable is decided");
    Solved {
        script,
        unit: drawn.unit,
        types,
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
    fn binding(&self, name: &str) -> String {
        let (binder, _) = self.let_of(name);
        self.show(self.unit.bindings[&binder])
    }

    /// The call `let name = ..` makes.
    fn call(&self, name: &str) -> &Call {
        let (_, call) = self.let_of(name);
        &self.unit.calls[&call.id()]
    }

    /// The type of what the script gives.
    fn result(&self) -> String {
        self.show(self.unit.result)
    }

    /// The type of `variable`, as the language writes it: a generic is `T`,
    /// and what is no type is `Error`.
    fn show(&self, variable: Variable) -> String {
        match self.types.of(variable) {
            Type::Never => "!".into(),
            Type::Generic { .. } => "T".into(),
            Type::Error(_) => "Error".into(),
            Type::Layer(layer) | Type::Function { layer, .. } | Type::Instance { layer, .. } => {
                self.layer(&layer)
            }
        }
    }

    fn layer(&self, layer: &Layer) -> String {
        let parts: Vec<String> = layer.places.values().map(|part| self.show(*part)).collect();
        match (&layer.constructor, &layer.index) {
            (Kind::Scalar(of), _) => format!("{of:?}").to_lowercase(),
            (Kind::Reference(_), Index::Reference(reference::Exclusive(true))) => {
                format!("&mut {}", parts[0])
            }
            (Kind::Reference(_), _) => format!("&{}", parts[0]),
            (Kind::Tuple(_), _) => format!("({})", parts.join(", ")),
            (Kind::Function(_), _) => {
                let (result, parameters) = parts.split_last().expect("a function has a result");
                format!("fn({}) -> {result}", parameters.join(", "))
            }
            (other, _) => format!("{other:?}<{}>", parts.join(", ")),
        }
    }
}

// -- Values and the positions they enter ---------------------------------------------

#[test]
fn a_literal_is_the_type_it_writes() {
    let solved = solved(r#"let a = 1u8; let b = "s"; let c = true; let d = 'c'; (a, b)"#);

    assert_eq!(solved.binding("a"), "u8");
    assert_eq!(solved.binding("b"), "&str");
    assert_eq!(solved.binding("c"), "bool");
    assert_eq!(solved.binding("d"), "char");
    assert_eq!(solved.result(), "(u8, &str)");
}

#[test]
fn a_value_that_enters_a_binding_is_below_it() {
    let solved = solved("let a = 1; take_u8(a); a");

    assert_eq!(solved.binding("a"), "u8");
    assert_eq!(solved.result(), "u8");
}

#[test]
fn a_value_assigned_to_a_binding_is_below_it_as_a_let_is() {
    // `&mut u8` and `&u8` are both below `r`, which is the least above both.
    let solved = solved("let a = 0u8; let b = 1u8; let r = &mut a; r = &b; r");

    assert_eq!(solved.binding("r"), "&u8");
}

#[test]
fn the_branches_of_an_if_are_below_its_value() {
    let solved = solved("let a = 0u8; let b = 1u8; let x = if true { &mut a } else { &b }; x");

    assert_eq!(solved.binding("x"), "&u8");
    assert_eq!(solved.result(), "&u8");
}

#[test]
fn a_literal_that_meets_a_typed_value_in_an_if_is_of_that_type() {
    let solved = solved("let x = if true { 1u8 } else { 0 }; x");

    assert_eq!(solved.binding("x"), "u8");
}

#[test]
fn a_return_and_the_tail_are_each_below_the_result() {
    let solved = solved("if true { return 1u8; } 2u8");

    assert_eq!(solved.result(), "u8");
}

#[test]
fn what_a_place_is_given_goes_through_each_place_it_enters() {
    let solved = solved("let a = 1u8; let b = a; let c = b; c");

    for name in ["a", "b", "c"] {
        assert_eq!(solved.binding(name), "u8");
    }
}

// -- Calls --------------------------------------------------------------------------------

#[test]
fn a_call_takes_a_mutable_reference_where_its_callee_writes_a_shared_one() {
    let solved = solved("let a = 0u8; let c = take_ref(&mut a); c");

    let call = solved.call("c");
    assert_eq!(solved.show(call.arguments[0]), "&mut u8");
    assert_eq!(solved.show(call.callee), "fn(&u8) -> ()");
    assert_eq!(solved.binding("c"), "()");
}

#[test]
fn a_call_of_a_function_of_generics_has_an_instance_of_its_own() {
    let solved = solved(r#"let a = 0u8; let c = id(&mut a); let d = id("s"); c"#);

    assert_eq!(solved.binding("c"), "&mut u8");
    assert_eq!(solved.binding("d"), "&str");
    assert!(matches!(
        solved.types.of(solved.call("c").callee),
        Type::Instance { .. }
    ));
}

#[test]
fn an_argument_of_another_type_makes_the_parameter_the_error() {
    let solved = solved(r#"let c = take_u8("s"); c"#);

    let call = solved.call("c");
    assert_eq!(solved.show(call.arguments[0]), "&str");
    assert_eq!(solved.show(call.parameters[0]), "Error");
}

#[test]
fn a_lambda_is_a_function_of_its_own_used_at_what_it_is_given() {
    let solved = solved(r#"let f = |x| -> x; let a = f(1u8); let b = f("s"); a"#);

    assert_eq!(solved.binding("a"), "u8");
    assert_eq!(solved.binding("b"), "&str");
    assert_eq!(solved.binding("f"), "fn(T) -> T");
}

#[test]
fn a_binding_in_a_lambda_is_of_each_use_of_the_lambda() {
    let solved = solved(r#"let f = |y| -> { let z = y; z }; let a = f(1u8); let b = f("s"); a"#);

    assert_eq!(solved.binding("a"), "u8");
    assert_eq!(solved.binding("b"), "&str");
}

// -- Operators ----------------------------------------------------------------------------

#[test]
fn an_arithmetic_operator_is_a_call_of_its_core_function_on_its_operands() {
    let solved = solved("let a = 1u8; let b = a + 2u8; b");

    assert_eq!(solved.binding("b"), "u8");
    assert_eq!(solved.show(solved.call("b").callee), "fn(u8, u8) -> u8");
}

#[test]
fn a_literal_operand_is_of_the_type_the_operator_is_chosen_at() {
    let solved = solved("let a = 1u8; let b = a + 2; b");

    assert_eq!(solved.binding("b"), "u8");
    assert_eq!(solved.show(solved.call("b").arguments[1]), "u8");
}

#[test]
fn an_arithmetic_operand_is_taken_as_it_is() {
    // By value: a reference is the operand it is, and `add` takes none.
    let solved = solved("let a = 1u8; let r = &a; let s = r + 2u8; s");

    let call = solved.call("s");
    assert_eq!(solved.show(call.arguments[0]), "&u8");
    assert_eq!(solved.show(call.parameters[0]), "Error");
}

#[test]
fn an_operand_of_a_comparison_is_taken_as_a_reference_to_what_is_below_its_own() {
    let solved = solved("let a = 1u8; let r = &a; let rr = &r; let s = rr == a; s");

    assert_eq!(solved.binding("s"), "bool");
    let call = solved.call("s");
    assert_eq!(solved.show(call.arguments[0]), "&u8");
    assert_eq!(solved.show(call.arguments[1]), "&u8");
}

#[test]
fn an_exclusive_reference_is_gone_through_as_an_operand_of_a_comparison() {
    let solved = solved("let a = 1u8; let m = &mut a; let s = m == 2u8; s");

    assert_eq!(solved.binding("s"), "bool");
    assert_eq!(solved.show(solved.call("s").arguments[0]), "&u8");
}

// -- Names --------------------------------------------------------------------------------

#[test]
fn a_use_brings_a_name_in_by_its_last_segment() {
    let solved = solved("use core::add; let a = 1u8; let b = 2u8; add(a, b)");

    assert_eq!(solved.result(), "u8");
    assert!(solved.unit.errors.is_empty());
}

#[test]
fn a_name_nothing_stands_at_is_unresolved() {
    let interner = Interner::new();
    let script = parse_script(&interner, "nothing(1)").expect("it parses");
    let drawn = draw_script(&interner, &names(&interner), &script);

    assert!(matches!(
        drawn.unit.errors.as_slice(),
        [Error::Unresolved { name, .. }] if *name == root(&interner, "nothing")
    ));
}

// -- The unit as a function ---------------------------------------------------------------

#[test]
fn the_inputs_are_the_parameters_in_the_order_they_are_first_read() {
    let solved = solved("let f = |x| -> $b; $a; $b");

    let inputs: Vec<&str> = solved
        .unit
        .inputs
        .iter()
        .map(|(name, _)| solved.interner.resolve(*name))
        .collect();
    assert_eq!(inputs, ["b", "a"]);
}

#[test]
fn a_script_is_a_function_of_its_inputs_and_is_exported_as_one() {
    let solved = solved("$a + 1u8");

    assert_eq!(solved.show(solved.unit.function), "fn(u8) -> u8");
    let signature = solved
        .types
        .signature(solved.unit.function)
        .expect("it is of types");
    assert!(signature.generics.is_empty());
}

#[test]
fn a_script_whose_input_nothing_says_is_a_function_of_a_generic() {
    let solved = solved("id($a)");

    assert_eq!(solved.show(solved.unit.function), "fn(T) -> T");
}

#[test]
fn what_a_body_is_in_a_call_is_read_through_the_call_s_mapping() {
    // `+` in `f` is at the generic `f` binds, and in `f(2u8)` that is `u8`.
    let solved = solved("let f = |x| -> x + 1; f(2u8)");

    let tail = solved.script.tail.as_ref().expect("it has a tail");
    let outer = &solved.unit.calls[&tail.id()];
    let Type::Function { bound, .. } = solved.types.of(outer.function) else {
        panic!("what is called is a function");
    };
    let Type::Instance { mapping: outer, .. } = solved.types.of(outer.callee) else {
        panic!("the call is an instance of it");
    };
    assert!(outer.iter().all(|(generic, _)| bound.contains(generic)));

    let inner = solved
        .unit
        .calls
        .values()
        .find(|call| solved.unit.imported.contains_key(&call.function))
        .expect("`+` is a call of what is drawn from outside");
    assert_eq!(
        solved.unit.imported[&inner.function],
        core(&solved.interner, "add")
    );
    let Type::Instance { mapping, .. } = solved.types.of(inner.callee) else {
        panic!("`+` is an instance of `add`");
    };
    for (_, variable) in mapping {
        let Type::Generic { generic, .. } = solved.types.of(variable) else {
            panic!("in `f`, what `add` is at is `f`'s generic");
        };
        let (_, here) = outer
            .iter()
            .find(|(of, _)| *of == generic)
            .expect("`f` binds it");
        assert_eq!(solved.show(*here), "u8");
    }
}

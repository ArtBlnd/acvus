//! Scripts drawn, solved and lowered to MIR, each held to the module it is
//! and to the judgments of MIR's checks.

use acvus_ast::parse_script;
use acvus_frontend::lower::{Externs, lower_script};
use acvus_frontend::{Names, draw_script};
use acvus_mir::decl::{Declarations, DeclaredFacts, RawDeclarations};
use acvus_mir::ir::cfg::Op;
use acvus_mir::ir::cfg::print::{self, View};
use acvus_mir::lower::required;
use acvus_mir::passes::analysis::AnalysisManager;
use acvus_mir::ty::print as print_ty;
use acvus_mir::ty::{Concrete, Effect, IntTy, Ty, TyKind, Types as MirTypes};
use acvus_typeck::type_system::{self, Acvus, Layer, Scalar, reference};
use acvus_typeck::{Case, Signature, Typing, Variable};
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
    names.add(root(interner, "first"), first());
    names
}

/// `fn first<'l, 'm>(x: &'l u8, y: &'m u8) -> &'l u8`.
fn first() -> Signature<Acvus> {
    exported(|unit| {
        unit.enter();
        let (l, m) = (unit.variable(), unit.variable());
        let [x_of, y_of, given_of] = [(); 3].map(|()| scalar(unit, Scalar::U8));
        let x = written(unit, reference(false, x_of, l));
        let y = written(unit, reference(false, y_of, m));
        let given = written(unit, reference(false, given_of, l));
        unit.function(type_system::function([x, y], given))
    })
}

// -- Lowering --------------------------------------------------------------------------

/// Every function from outside is pure here.
struct Pure;

impl Externs for Pure {
    fn effect(&self, _: QualifiedRef) -> Effect {
        Effect::pure()
    }
}

/// `source`, drawn, solved and lowered at the instance whose inputs and
/// result `entry` declares: the module, printed, and what MIR's checks
/// refuse of it.
fn lowered<F>(source: &str, entry: F) -> (String, Vec<String>)
where
    F: FnOnce(&mut MirTypes<Concrete>) -> (Vec<Ty>, Ty),
{
    let interner = Interner::new();
    let script = parse_script(&interner, source).expect("it parses");
    let drawn = draw_script(&interner, &names(&interner), &script);
    assert!(drawn.unit.errors.is_empty(), "{:?}", drawn.unit.errors);
    let types = drawn.typing.solve().expect("every variable is decided");
    let module = lower_script(&types, &drawn.unit, &script, &Pure, entry);
    // Each function a script here sees declares no fact.
    let functions = ["add", "eq"]
        .map(|name| core(&interner, name))
        .into_iter()
        .chain(["take_u8", "take_ref", "id", "first"].map(|name| root(&interner, name)))
        .map(|name| (name, DeclaredFacts::default()))
        .collect();
    let decls = Declarations::new(RawDeclarations {
        functions,
        user_types: Vec::new(),
    });
    // The module is shown as it is lowered, before the required steps.
    let mut printed = print::module(&module, &interner, View::CFG);
    for body in module.body_ids() {
        for (_, block) in module.body(body).blocks() {
            for inst in block.insts() {
                if let Op::FunctionCall { callee_ty, .. } = inst.op() {
                    printed.push_str(&format!(
                        "callee: {}\n",
                        print_ty::ty(module.types(), &interner, *callee_ty)
                    ));
                }
            }
        }
    }
    // The required steps after lowering, the checks among them.
    let mut module = module;
    let mut am = AnalysisManager::new(&decls);
    let refused = match required::run(&mut module, &mut am) {
        Ok(()) => Vec::new(),
        Err(refusals) => refusals
            .iter()
            .map(|refusal| refusal.kind.written())
            .collect(),
    };
    (printed, refused)
}

fn int(types: &mut MirTypes<Concrete>, width: IntTy) -> Ty {
    types.intern(TyKind::Int(width))
}

/// `source` lowered at the instance that gives a `u8` from no input: the
/// module printed, held to have no refusal.
fn admitted(source: &str) -> String {
    let (printed, refused) = lowered(source, |types| (Vec::new(), int(types, IntTy::U8)));
    assert!(refused.is_empty(), "{source}: {refused:?}\n{printed}");
    printed
}

#[test]
fn a_binding_is_a_slot_assigned_once_and_taken_where_it_is_read() {
    let printed = admitted("let a = 1u8; let b = a; b");

    assert_eq!(
        printed,
        "body0 entry=b0\nb0():\n  v0: u8 = Const 1u8\n  Assign slot0, v0\n  v2: u8 = Take slot0\n  \
         Assign slot1, v2\n  v4: u8 = Take slot1\n  Return v4\n"
    );
}

#[test]
fn an_exclusive_reference_that_enters_a_shared_one_is_reborrowed_shared() {
    let printed = admitted(
        "let a = 0u8; let b = 1u8; let x = if true { &mut a } else { &b }; let y = x; 1u8",
    );

    assert!(printed.contains("v6: &mut u8 = Ref(mut) slot0\n  v7: &u8 = Ref *v6\n  Jump b3(v7)"));
    assert!(printed.contains("b3(v5: &u8):"));
}

#[test]
fn a_tuple_is_made_of_its_elements() {
    let (printed, refused) = lowered(r#"let r = (1u8, "s"); r"#, |types| {
        let u8_ty = int(types, IntTy::U8);
        let text = types.intern(TyKind::Str);
        let text = types.intern(TyKind::Ref(acvus_mir::ty::Mutability::Shared, text));
        (
            Vec::new(),
            types.intern(TyKind::Tuple(Box::new([u8_ty, text]))),
        )
    });

    assert!(refused.is_empty(), "{refused:?}");
    assert!(printed.contains("v2: (u8, &str) = MakeTuple v0, v1"));
}

#[test]
fn a_return_ends_its_block_and_the_tail_is_returned_after_the_if() {
    let printed = admitted("if true { return 1u8; } 2u8");

    assert!(printed.contains("b1():\n  v2: u8 = Const 1u8\n  Return v2"));
    assert!(printed.contains("v4: u8 = Const 2u8\n  Return v4"));
}

#[test]
fn an_operator_is_a_call_of_its_core_function_at_the_types_it_is_chosen_at() {
    let printed = admitted("let a = 1u8; let b = a + 2; b");

    assert!(printed.contains("v2: u8 = Take slot0"), "{printed}");
    assert!(
        printed.contains("v3: u8 = Const 2\n"),
        "the literal is a `u8`: {printed}"
    );
    assert!(printed.contains("Call core::add(v2, v3)"), "{printed}");
}

#[test]
fn an_exclusive_reference_given_where_a_shared_one_is_taken_is_reborrowed() {
    let printed = admitted("let a = 0u8; take_ref(&mut a); 1u8");

    assert!(
        printed.contains("v2: &mut u8 = Ref(mut) slot0\n  v3: &u8 = Ref *v2"),
        "{printed}"
    );
    assert!(printed.contains("Call take_ref(v3)"), "{printed}");
}

#[test]
fn a_comparison_takes_a_shared_reference_to_each_operand() {
    let printed = admitted("let a = 1u8; let r = &a; if r == 2u8 { 1u8 } else { 0u8 }");

    assert!(printed.contains("Call core::eq("), "{printed}");
}

#[test]
fn a_call_s_function_type_has_the_lifetimes_of_its_signature() {
    // `first`'s first parameter and its result are of one lifetime, its
    // second parameter of another, and what it captured of a third.
    let printed = admitted("let a = 1u8; let b = 2u8; let r = first(&a, &b); 3u8");

    assert!(printed.contains("Call first(v4, v5)"), "{printed}");
    assert!(
        printed
            .contains("callee: fn(&u8, &u8) -> &u8 [pure, no_suspend, lifetimes=['0, '1, '0, '2]]"),
        "{printed}"
    );
}

/// What `first` gives holds the loan of its first argument alone: writing
/// what the second lends while it is used is admitted, and writing what the
/// first lends is the conflict.
#[test]
fn what_a_call_gives_holds_the_loans_of_the_arguments_of_its_lifetime() {
    let entry = |types: &mut MirTypes<Concrete>| (Vec::new(), int(types, IntTy::U8));
    let (_, refused) = lowered(
        "let a = 1u8; let b = 2u8; let r = first(&a, &b); b = 5u8; take_ref(r); 3u8",
        entry,
    );
    assert!(refused.is_empty(), "{refused:?}");

    let (_, refused) = lowered(
        "let a = 1u8; let b = 2u8; let r = first(&a, &b); a = 5u8; take_ref(r); 3u8",
        entry,
    );
    assert!(
        matches!(refused.as_slice(), [conflict] if conflict.starts_with("LoanConflict")),
        "{refused:?}"
    );
}

#[test]
fn and_and_or_answer_without_the_right_operand_where_the_left_does() {
    let printed = admitted("let a = 1u8; let c = true && false; if c || true { a } else { 3u8 }");

    // `&&`: the right operand where the left is true, `false` otherwise.
    assert!(printed.contains("Diamond v2 ? b1() : b2()\nb1():\n  v4: bool = Const false"));
    assert!(printed.contains("b2():\n  v5: bool = Const false"));
}

// -- Lambdas -----------------------------------------------------------------------------

#[test]
fn a_lambda_of_no_generic_is_a_closure_of_one_body_at_its_type() {
    let printed = admitted("let f = |x| -> x + 1u8; f(2u8)");

    assert!(printed.contains("MakeClosure [body0]()"), "{printed}");
    // Called many times, it is lent to the call, and `f` keeps it.
    assert!(
        printed
            .contains("v3: &fn(u8) -> u8 [pure, no_suspend] = Ref slot0\n  v4: u8 = Call v3(v2)"),
        "{printed}"
    );
}

#[test]
fn a_lambda_used_at_two_signatures_has_a_body_at_each() {
    // Called once at each, through a closure kept at the one it is called
    // at.
    let printed = admitted(r#"let f = |x| -> x; let g = |x| -> x; let a = f(1u8); g("s"); a"#);

    assert!(
        printed.contains("fn(u8) -> u8 [pure, no_suspend] = MakeClosure"),
        "{printed}"
    );
    assert!(
        printed.contains("fn(&str) -> &str [pure, no_suspend] = MakeClosure"),
        "{printed}"
    );
}

/// A closure called many times is lent to each call, so the binding keeps
/// it: one closure at two signatures, each call at its own.
#[test]
fn a_lambda_called_at_two_signatures_is_lent_to_each_call() {
    let printed = admitted(r#"let f = |x| -> x; let a = f(1u8); let b = f("s"); a"#);

    assert!(printed.contains("v4: u8 = Call v3(v2)"), "{printed}");
    assert!(printed.contains("v8: &str = Call v7(v6)"), "{printed}");
    assert!(printed.contains("v7: &Closures<"), "{printed}");
    assert!(printed.contains("callee: fn(u8) -> u8"), "{printed}");
    assert!(printed.contains("callee: fn(&str) -> &str"), "{printed}");
}

/// A closure that writes what it captured is lent exclusively to each
/// call: called twice, then what it wrote read.
#[test]
fn a_lambda_that_writes_what_it_captured_is_lent_exclusively_to_each_call() {
    let printed =
        admitted("let acc = 0u8; let f = |y| -> { acc = acc + y; () }; f(1u8); f(2u8); acc");

    assert!(printed.contains("= Ref(mut) slot1\n"), "{printed}");
}

/// What a closure holds exclusively is its own while the closure lives:
/// reading it between two calls of the closure is the conflict.
#[test]
fn what_a_closure_holds_exclusively_is_not_read_while_it_lives() {
    let entry = |types: &mut MirTypes<Concrete>| (Vec::new(), int(types, IntTy::U8));
    let (_, refused) = lowered(
        "let acc = 0u8; let f = |y| -> { acc = acc + y; () }; f(1u8); let seen = acc; f(2u8); seen",
        entry,
    );
    assert!(
        matches!(refused.as_slice(), [conflict] if conflict.starts_with("LoanConflict")),
        "{refused:?}"
    );
}

#[test]
fn a_name_a_lambda_reads_is_captured_by_a_shared_reference() {
    let printed = admitted("let k = 1u8; let f = |x| -> x + k; f(2u8)");

    assert!(printed.contains("v2: &u8 = Ref slot0"), "{printed}");
    assert!(
        printed.contains("holds=shared] = MakeClosure [body0](v2)"),
        "{printed}"
    );
}

#[test]
fn a_name_a_lambda_writes_is_captured_by_an_exclusive_reference_and_written_through_it() {
    let printed = admitted("let acc = 0u8; let f = |y| -> { acc = acc + y; () }; f(1u8); acc");

    assert!(
        printed.contains("v2: &mut u8 = Ref(mut) slot0"),
        "{printed}"
    );
    assert!(printed.contains("Assign *c0, v5"), "{printed}");
    assert!(
        printed.contains("holds=mut] = MakeClosure [body0](v2)"),
        "{printed}"
    );
}

#[test]
fn a_lambda_given_to_a_lambda_is_called_through_its_parameter() {
    let printed = admitted("let g = |h| -> h(1u8); g(|x| -> x + 1u8)");

    // `h`, a parameter that holds the closure, is lent to its call.
    assert!(
        printed
            .contains("v3: &fn(u8) -> u8 [pure, no_suspend] = Ref slot0\n  v4: u8 = Call v3(v2)"),
        "{printed}"
    );
    // The closure given to `g` is a value of its own.
    assert!(printed.contains("= MakeClosure [body1]()"), "{printed}");
}

//! What whoever lowers a program draws with, and reads from.

use acvus_typeck::ClassId;
use acvus_typeck::type_model::{
    Axiom, Callee, Constructor, Exact, Exported, Indexed, IntRange, Mutability, NotExported,
    Refusal, Required, Scalar, ScopeId, Shape, Typing,
};
use acvus_utils::{Interner, QualifiedRef};

fn scalar(typing: &mut Typing, scalar: Scalar) -> ClassId {
    typing.value(Exact::Scalar(scalar), Vec::new())
}

fn literal(typing: &mut Typing) -> ClassId {
    typing.integer(IntRange::for_signed(1))
}

/// The scalar `id` is, if it is one.
fn is(typing: &mut Typing, id: ClassId) -> Option<Scalar> {
    match typing.quotient(id)?.0.constructor()? {
        Constructor::Exact(Exact::Scalar(scalar)) => Some(scalar),
        _ => None,
    }
}

/// `add(of, of) -> of`
fn add_of(typing: &mut Typing, of: Scalar) -> ClassId {
    let ty = scalar(typing, of);
    typing.function(&[ty, ty], ty)
}

#[test]
fn what_a_call_applied_is_read_at_what_it_gave() {
    // `add(u8, u8)`, `add(i32, i32)`;  `add(1, y)` with `y: u8`
    let mut typing = Typing::default();
    let adds = [
        add_of(&mut typing, Scalar::U8),
        add_of(&mut typing, Scalar::I32),
    ];
    let (one, y) = (literal(&mut typing), scalar(&mut typing, Scalar::U8));
    let sum = typing.apply(&adds, &[one, y]);

    typing.solve();

    let applied = typing.applied(sum).expect("it was chosen");
    assert_eq!(applied.function, adds[0]);
    assert!(applied.copies.is_empty(), "the candidate has no hole");
    assert_eq!(is(&mut typing, sum), Some(Scalar::U8));
}

#[test]
fn what_a_hole_is_in_one_application_is_read_from_its_copy() {
    // `id(T) -> T`;  `id(a)` with `a: u8`, `id(b)` with `b: str`
    let mut typing = Typing::default();
    let t = typing.hole();
    let id = typing.function(&[t], t);
    let (a, b) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::Str),
    );
    let (of_a, of_b) = (typing.apply(&[id], &[a]), typing.apply(&[id], &[b]));

    typing.solve();

    let (first, second) = (typing.applied(of_a).unwrap(), typing.applied(of_b).unwrap());
    let (t_in_first, t_in_second) = (
        typing.in_application(&first, t),
        typing.in_application(&second, t),
    );
    assert_eq!(is(&mut typing, t_in_first), Some(Scalar::U8));
    assert_eq!(is(&mut typing, t_in_second), Some(Scalar::Str));
    assert!(
        typing.quotient(t).is_none(),
        "the hole itself is never decided"
    );
}

#[test]
fn what_is_written_in_a_candidate_is_read_for_each_application_of_it() {
    // `add(u8, u8)`, `add(i32, i32)`;  `let f = |x, y| add(x, y);`
    // `f(a, b)` with `a: u8`;  `f(c, d)` with `d: i32`
    let mut typing = Typing::default();
    let adds = [
        add_of(&mut typing, Scalar::U8),
        add_of(&mut typing, Scalar::I32),
    ];
    let (x, y) = (typing.hole(), typing.hole());
    let f = typing.function_class();
    let sum = typing.apply_in(f, &adds, &[x, y]);
    typing.function_of(f, &[x, y], sum);
    let (a, b) = (scalar(&mut typing, Scalar::U8), typing.variable());
    let (c, d) = (typing.variable(), scalar(&mut typing, Scalar::I32));
    let (of_ab, of_cd) = (typing.apply(&[f], &[a, b]), typing.apply(&[f], &[c, d]));

    typing.solve();

    // Where it is written, the call in the body is not chosen.
    assert!(typing.applied(sum).is_none());
    // In each application of the lambda it is, and is read at the copy of
    // what it gives.
    for (at, add, scalar) in [(of_ab, adds[0], Scalar::U8), (of_cd, adds[1], Scalar::I32)] {
        let of_f = typing.applied(at).expect("the lambda was applied");
        assert_eq!(of_f.function, f);
        let sum_here = typing.in_application(&of_f, sum);
        let of_add = typing
            .applied(sum_here)
            .expect("`add` was chosen for this call");
        assert_eq!(of_add.function, add);
        let x_here = typing.in_application(&of_f, x);
        assert_eq!(is(&mut typing, x_here), Some(scalar));
    }
}

#[test]
fn what_is_decided_where_it_is_written_is_one_for_every_application() {
    // `add(u8, u8)`, `add(i32, i32)`;  `let f = |x| add(x, 1);  f(c)`
    let mut typing = Typing::default();
    let adds = [
        add_of(&mut typing, Scalar::U8),
        add_of(&mut typing, Scalar::I32),
    ];
    let (x, one) = (typing.hole(), literal(&mut typing));
    let f = typing.function_class();
    let sum = typing.apply_in(f, &adds, &[x, one]);
    typing.function_of(f, &[x], sum);
    let c = typing.variable();
    let of_c = typing.apply(&[f], &[c]);

    typing.solve();

    assert_eq!(
        typing.applied(sum).map(|applied| applied.function),
        Some(adds[1])
    );
    let of_f = typing.applied(of_c).unwrap();
    assert_eq!(
        typing.in_application(&of_f, sum),
        sum,
        "it has no copy: it is itself"
    );
    assert_eq!(is(&mut typing, c), Some(Scalar::I32));
}

#[test]
fn what_was_done_to_an_end_is_read_at_the_class_it_came_to() {
    // `a: u8` to `d: &mut u8`;  `&&u8` meeting `&u8`
    let mut typing = Typing::default();
    let (a, under) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::U8),
    );
    let d = typing.value(Indexed::Ref(Mutability::Mut), vec![under]);
    typing.adjust(a, d);
    let (deep, shallow) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::U8),
    );
    let inner = typing.value(Indexed::Ref(Mutability::Shared), vec![deep]);
    let y = typing.value(Indexed::Ref(Mutability::Shared), vec![inner]);
    let z = typing.value(Indexed::Ref(Mutability::Shared), vec![shallow]);
    let x = typing.variable();
    typing.join(x, &[y, z]);

    typing.solve();

    let said_of = |typing: &mut Typing, id| typing.quotient(id).unwrap().0.by().to_vec();
    assert_eq!(said_of(&mut typing, d), [Axiom::Autoref(a)]);
    assert!(matches!(
        said_of(&mut typing, x).as_slice(),
        [Axiom::Deref(end), Axiom::Join(_)] if *end == y
    ));
}

#[test]
fn objects_enums_brands_and_scopes_are_drawn_and_what_is_refused_is_read() {
    // `let outer;  { let b = Branded;  outer = {tag: b}; }`
    let interner = Interner::new();
    let mut typing = Typing::default();
    let (root, block) = (ScopeId(0), ScopeId(1));
    typing.scope(root, None);
    typing.scope(block, Some(root));
    let outer = typing.variable();
    typing.within(outer, root);
    let (b, brand) = typing.brand(block);
    let tagged = typing.object([(interner.intern("tag"), b)]);
    typing.identity(outer, tagged);

    typing.solve();

    let (value, _) = typing.quotient(outer).expect("it is refused");
    assert_eq!(value.refusals(), [Refusal::Escapes { brand, scope: root }]);
    assert!(
        value
            .met()
            .iter()
            .any(|met| matches!(met, Constructor::Indexed(Indexed::Object(_)))),
        "what met in it is kept"
    );
}

// -- From one graph to another ---------------------------------------------------

#[test]
fn a_function_of_one_graph_is_applied_in_another() {
    // In one unit: `get(&mut T) -> T`, and `wrap(u8) -> {a: u8}`.
    let interner = Interner::new();
    let (get, wrap) = {
        let mut unit = Typing::default();
        let t = unit.hole();
        let parameter = unit.value(Indexed::Ref(Mutability::Mut), vec![t]);
        let (from, a) = (scalar(&mut unit, Scalar::U8), scalar(&mut unit, Scalar::U8));
        let wrapped = unit.object([(interner.intern("a"), a)]);
        let (get, wrap) = (
            unit.function(&[parameter], t),
            unit.function(&[from], wrapped),
        );
        unit.solve();
        (
            unit.export(get, |_| None).unwrap(),
            unit.export(wrap, |_| None).unwrap(),
        )
    };
    assert_eq!(
        get.parameters,
        [Shape::Ref(Mutability::Mut, Box::new(Shape::Hole(0)))]
    );
    assert_eq!(get.result, Shape::Hole(0));

    // In another: `get(s)` with `s: &mut str`, and `wrap(1)`.
    let mut unit = Typing::default();
    let (get, wrap) = (
        unit.import(&get, |_| Vec::new()).function,
        unit.import(&wrap, |_| Vec::new()).function,
    );
    let str_ty = scalar(&mut unit, Scalar::Str);
    let s = unit.value(Indexed::Ref(Mutability::Mut), vec![str_ty]);
    let one = literal(&mut unit);
    let (got, wrapped) = (unit.apply(&[get], &[s]), unit.apply(&[wrap], &[one]));

    unit.solve();

    assert_eq!(is(&mut unit, got), Some(Scalar::Str));
    assert_eq!(
        is(&mut unit, one),
        Some(Scalar::U8),
        "the literal is what `wrap` takes"
    );
    let (value, parts) = unit.quotient(wrapped).expect("it has its type");
    assert!(matches!(
        value.constructor(),
        Some(Constructor::Indexed(Indexed::Object(_)))
    ));
    let a = parts[0];
    assert_eq!(is(&mut unit, a), Some(Scalar::U8));
}

#[test]
fn what_a_unit_found_out_by_solving_is_what_it_exports() {
    // In one unit: `add(u8, u8)`, `add(i32, i32)`;  `let f = |x| add(x, 1);`
    let exported = {
        let mut unit = Typing::default();
        let adds = [
            add_of(&mut unit, Scalar::U8),
            add_of(&mut unit, Scalar::I32),
        ];
        let (x, one) = (unit.hole(), literal(&mut unit));
        let f = unit.function_class();
        let sum = unit.apply_in(f, &adds, &[x, one]);
        unit.function_of(f, &[x], sum);
        unit.solve();
        unit.export(f, |_| None).unwrap()
    };
    let i32_ty = Shape::Exact(Exact::Scalar(Scalar::I32), Vec::new());
    assert_eq!(exported.parameters, std::slice::from_ref(&i32_ty));
    assert_eq!(exported.result, i32_ty);

    // In another: `f(c)`.
    let mut unit = Typing::default();
    let f = unit.import(&exported, |_| Vec::new()).function;
    let c = unit.variable();
    let of_c = unit.apply(&[f], &[c]);

    unit.solve();

    assert_eq!(is(&mut unit, c), Some(Scalar::I32));
    assert_eq!(is(&mut unit, of_c), Some(Scalar::I32));
}

#[test]
fn a_brand_and_what_is_refused_are_not_exported() {
    let mut unit = Typing::default();
    unit.scope(ScopeId(0), None);
    let (b, _) = unit.brand(ScopeId(0));
    let (u8_ty, str_ty) = (
        scalar(&mut unit, Scalar::U8),
        scalar(&mut unit, Scalar::Str),
    );
    unit.same(u8_ty, str_ty);
    let (of_a_brand, of_what_is_refused) = (unit.function(&[], b), unit.function(&[u8_ty], b));
    unit.solve();

    assert_eq!(
        unit.export(of_a_brand, |_| None),
        Err(NotExported::Brand(b))
    );
    assert_eq!(
        unit.export(of_what_is_refused, |_| None),
        Err(NotExported::Refused(u8_ty))
    );
    assert_eq!(unit.export(b, |_| None), Err(NotExported::NotAFunction(b)));
}

// -- What a function requires of its holes ----------------------------------------

/// `struct A<T> where fn add(T, T) -> T { x: T }`, in a graph of its own:
/// what it lets another graph apply.
fn struct_a(interner: &Interner) -> Exported {
    let mut unit = Typing::default();
    let t = unit.hole();
    let name = QualifiedRef::root(interner.intern("A"));
    let a_of_t = unit.value(Exact::Struct(name), vec![t]);
    // What `add` is in this graph: a name, and nothing by it here.
    let add = unit.variable();
    let a = unit.function_class();
    unit.require(a, &[add], &[t, t], t);
    unit.function_of(a, &[t], a_of_t);
    unit.solve();
    let add_name = QualifiedRef::root(interner.intern("add"));
    unit.export(a, |class| (class == add).then_some(add_name))
        .unwrap()
}

/// `fn add(of, of) -> of`, in a graph of its own.
fn add_in_its_own_graph(of: Scalar) -> Exported {
    let mut unit = Typing::default();
    let ty = scalar(&mut unit, of);
    let add = unit.function(&[ty, ty], ty);
    unit.solve();
    unit.export(add, |_| None).unwrap()
}

/// A graph that has `A` and each of `adds`, and `A { x }` for each of the
/// four: `1u8`, `3i32`, `"s"` and `1`. What each `x` is, what each gives, and
/// which `add` each chose, as its place among `adds`.
fn made_of_a(adds: &[Scalar]) -> Vec<(Option<Scalar>, Vec<String>, Option<usize>)> {
    let interner = Interner::new();
    let (a, adds): (Exported, Vec<Exported>) = (
        struct_a(&interner),
        adds.iter().map(|of| add_in_its_own_graph(*of)).collect(),
    );
    let mut unit = Typing::default();
    let adds: Vec<ClassId> = adds
        .iter()
        .map(|add| unit.import(add, |_| Vec::new()).function)
        .collect();
    let a = unit.import(&a, |_| adds.clone());
    let (a, sum) = (a.function, a.requirements[0]);
    let xs = [
        scalar(&mut unit, Scalar::U8),
        scalar(&mut unit, Scalar::I32),
        scalar(&mut unit, Scalar::Str),
        literal(&mut unit),
    ];
    let made = xs.map(|x| unit.apply(&[a], &[x]));

    unit.solve();

    xs.iter()
        .zip(made)
        .map(|(x, made)| {
            // What a requirement finds wrong is wrong of the use: it is read
            // at what the application gave.
            let refused: Vec<String> = unit
                .quotient(made)
                .map(|(value, _)| value.refusals().iter().map(|r| format!("{r:?}")).collect())
                .unwrap_or_default();
            // What was chosen for the requirement is read where this
            // application has what the requirement gives.
            let add = unit
                .applied(made)
                .map(|of_a| unit.in_application(&of_a, sum))
                .and_then(|sum_here| unit.applied(sum_here))
                .and_then(|add| adds.iter().position(|class| *class == add.function));
            (is(&mut unit, *x), refused, add)
        })
        .collect()
}

#[test]
fn what_a_candidate_requires_is_chosen_by_each_application_of_it() {
    // `add` for `u8` and for `i32`
    let made = made_of_a(&[Scalar::U8, Scalar::I32]);

    assert_eq!(made[0], (Some(Scalar::U8), Vec::new(), Some(0)));
    assert_eq!(made[1], (Some(Scalar::I32), Vec::new(), Some(1)));
    assert_eq!(
        made[2],
        (Some(Scalar::Str), vec!["NoCandidate".to_string()], None),
        "the argument is what it was: the use is what is refused"
    );
    assert_eq!(
        made[3],
        (Some(Scalar::I32), Vec::new(), Some(1)),
        "the literal took its default"
    );
}

#[test]
fn what_a_candidate_requires_says_nothing_of_its_hole_though_one_candidate_be_all_there_is() {
    // `add` for `u8` alone: `A` is of any `T` still. Each application makes
    // the requirement as it makes any call, and the only function of a call
    // says what its arguments are: so an argument that is not `u8` is what
    // is refused, as it is of any call of the one `add`.
    let made = made_of_a(&[Scalar::U8]);

    assert_eq!(made[0], (Some(Scalar::U8), Vec::new(), Some(0)));
    for of_another_type in [&made[1], &made[2]] {
        let (x, refused_of_the_use, _) = of_another_type;
        assert_eq!(*x, None, "the argument is refused");
        assert!(refused_of_the_use.is_empty());
    }
    assert_eq!(
        made[3],
        (Some(Scalar::U8), Vec::new(), Some(0)),
        "and a literal is what the one `add` takes"
    );
}

#[test]
fn everything_a_candidate_requires_is_to_hold_and_each_choice_is_read_by_what_it_chose_among() {
    // `struct B<T> where fn add(T, T) -> T, fn mul(T, T) -> T { x: T }`
    // `add` for `u8` and for `i32`; `mul` for `u8` alone
    let interner = Interner::new();
    let (add, mul) = (
        QualifiedRef::root(interner.intern("add")),
        QualifiedRef::root(interner.intern("mul")),
    );
    let b = {
        let mut unit = Typing::default();
        let t = unit.hole();
        let name = QualifiedRef::root(interner.intern("B"));
        let b_of_t = unit.value(Exact::Struct(name), vec![t]);
        let (adds_here, muls_here) = (unit.variable(), unit.variable());
        let b = unit.function_class();
        unit.require(b, &[adds_here], &[t, t], t);
        unit.require(b, &[muls_here], &[t, t], t);
        unit.function_of(b, &[t], b_of_t);
        unit.solve();
        unit.export(b, |class| {
            if class == adds_here {
                Some(add)
            } else if class == muls_here {
                Some(mul)
            } else {
                None
            }
        })
        .unwrap()
    };
    let mut unit = Typing::default();
    let adds = [Scalar::U8, Scalar::I32].map(|of| {
        unit.import(&add_in_its_own_graph(of), |_| Vec::new())
            .function
    });
    let muls = [unit
        .import(&add_in_its_own_graph(Scalar::U8), |_| Vec::new())
        .function];
    let b = unit.import(&b, |name| {
        if name == add {
            adds.to_vec()
        } else {
            muls.to_vec()
        }
    });
    let (u8_x, i32_x) = (
        scalar(&mut unit, Scalar::U8),
        scalar(&mut unit, Scalar::I32),
    );
    let (of_u8, of_i32) = (
        unit.apply(&[b.function], &[u8_x]),
        unit.apply(&[b.function], &[i32_x]),
    );

    unit.solve();

    // `B { x: 1u8 }`: both hold. Both give `T`, so both are read at the one
    // class this application has for `T`, and are told apart by what each
    // chose among.
    let of_b = unit.applied(of_u8).expect("`B` was applied");
    let t_here = unit.in_application(&of_b, b.requirements[0]);
    assert_eq!(t_here, unit.in_application(&of_b, b.requirements[1]));
    let chosen: Vec<ClassId> = unit
        .applied_all(t_here)
        .into_iter()
        .map(|applied| applied.function)
        .collect();
    assert_eq!(chosen.len(), 2);
    assert!(chosen.contains(&adds[0]) && chosen.contains(&muls[0]));
    assert_eq!(is(&mut unit, u8_x), Some(Scalar::U8));

    // `B { x: 3i32 }`: there is an `add` for it, and the one `mul` takes
    // `u8`. One that does not hold is enough, and it is said once: the `add`
    // says nothing more of what is refused.
    let (value, _) = unit.quotient(i32_x).expect("it is refused");
    assert!(matches!(value.refusals(), [Refusal::NotWanted { .. }]));
    assert!(
        unit.quotient(of_i32)
            .is_some_and(|(value, _)| value.refusals().is_empty())
    );
    // What was applied is read all the same: `B` was chosen.
    assert_eq!(
        unit.applied(of_i32).map(|of_b| of_b.function),
        Some(b.function)
    );
}

#[test]
fn each_call_written_in_a_candidate_chooses_among_its_own() {
    // `add(u8, u8)`, `add(i32, i32)`;  `mul(u8, u8)`, `mul(i32, i32)`;
    // `let f = |x, y| mul(add(x, y), y);  f(a, b)` with `a: u8`
    let mut typing = Typing::default();
    let adds = [
        add_of(&mut typing, Scalar::U8),
        add_of(&mut typing, Scalar::I32),
    ];
    let muls = [
        add_of(&mut typing, Scalar::U8),
        add_of(&mut typing, Scalar::I32),
    ];
    let (x, y) = (typing.hole(), typing.hole());
    let f = typing.function_class();
    let sum = typing.apply_in(f, &adds, &[x, y]);
    let product = typing.apply_in(f, &muls, &[sum, y]);
    typing.function_of(f, &[x, y], product);
    let (a, b) = (scalar(&mut typing, Scalar::U8), typing.variable());
    let of_ab = typing.apply(&[f], &[a, b]);

    typing.solve();

    assert_eq!(is(&mut typing, of_ab), Some(Scalar::U8));
    assert_eq!(is(&mut typing, b), Some(Scalar::U8));
    let of_f = typing.applied(of_ab).expect("the lambda was applied");
    let (sum_here, product_here) = (
        typing.in_application(&of_f, sum),
        typing.in_application(&of_f, product),
    );
    assert_eq!(
        typing.applied(sum_here).map(|add| add.function),
        Some(adds[0])
    );
    assert_eq!(
        typing.applied(product_here).map(|mul| mul.function),
        Some(muls[0])
    );
}

// -- Any use that waits for a hole is made by each application ----------------------

fn reference(typing: &mut Typing, mutability: Mutability, of: ClassId) -> ClassId {
    typing.value(Indexed::Ref(mutability), vec![of])
}

/// `&` or `&mut` of `u8`, as it reads: the mutability, if it is that.
fn reference_to_u8(typing: &mut Typing, id: ClassId) -> Option<Mutability> {
    let (value, parts) = typing.quotient(id)?;
    let mutability = value.constructor()?.as_reference()?;
    let refers_to = parts[0];
    (is(typing, refers_to) == Some(Scalar::U8)).then_some(mutability)
}

#[test]
fn a_join_written_in_a_candidate_is_made_by_each_application() {
    // `let f = |y| if c { y } else { &x };  f(&mut a);  f(&b)`
    let mut typing = Typing::default();
    let x = scalar(&mut typing, Scalar::U8);
    let borrowed = reference(&mut typing, Mutability::Shared, x);
    let (y, met) = (typing.hole(), typing.hole());
    let f = typing.function_class();
    typing.join_in(f, met, &[y, borrowed]);
    typing.function_of(f, &[y], met);
    let (a, b) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::U8),
    );
    let (of_a, of_b) = (
        reference(&mut typing, Mutability::Mut, a),
        reference(&mut typing, Mutability::Shared, b),
    );
    let (first, second) = (typing.apply(&[f], &[of_a]), typing.apply(&[f], &[of_b]));

    typing.solve();

    assert_eq!(
        reference_to_u8(&mut typing, first),
        Some(Mutability::Shared)
    );
    assert_eq!(
        reference_to_u8(&mut typing, second),
        Some(Mutability::Shared)
    );
    assert!(
        typing.quotient(y).is_none(),
        "the parameter is a hole still"
    );
    assert!(
        typing.quotient(met).is_none(),
        "and nothing met where it was written"
    );
}

#[test]
fn an_adjustment_written_in_a_candidate_is_made_by_each_application() {
    // `let f = |x| { let d: &mut u8 = <x, adjusted>; };  f(a);  f(b)`
    // with `a: u8` and `b: &&mut u8`
    let mut typing = Typing::default();
    let under = scalar(&mut typing, Scalar::U8);
    let d = reference(&mut typing, Mutability::Mut, under);
    let x = typing.hole();
    let f = typing.function_class();
    typing.adjust_in(f, x, d);
    let unit = scalar(&mut typing, Scalar::Unit);
    typing.function_of(f, &[x], unit);
    let a = scalar(&mut typing, Scalar::U8);
    let inner = scalar(&mut typing, Scalar::U8);
    let unique = reference(&mut typing, Mutability::Mut, inner);
    let b = reference(&mut typing, Mutability::Shared, unique);
    let (of_a, of_b) = (typing.apply(&[f], &[a]), typing.apply(&[f], &[b]));

    typing.solve();

    // What was done to `x` is read where it went, by what `x` is in each
    // application.
    let (x_of_a, x_of_b) = (
        typing
            .applied(of_a)
            .map(|applied| typing.in_application(&applied, x)),
        typing
            .applied(of_b)
            .map(|applied| typing.in_application(&applied, x)),
    );
    let said = typing.quotient(d).expect("it has its type").0.by().to_vec();
    assert!(said.contains(&Axiom::Autoref(x_of_a.expect("`f` was applied to `a`"))));
    assert!(said.contains(&Axiom::Deref(x_of_b.expect("`f` was applied to `b`"))));
    assert_eq!(is(&mut typing, a), Some(Scalar::U8), "`a` is what it was");
    assert!(
        typing.quotient(x).is_none(),
        "the parameter is a hole still"
    );
}

#[test]
fn what_a_candidate_puts_in_a_place_outside_is_put_there_by_each_application() {
    // `let last;  let f = |y| { last = y; };  f(1u8);  f("s")`
    let mut typing = Typing::default();
    let last = typing.variable();
    let y = typing.hole();
    let f = typing.function_class();
    typing.identity_in(f, last, y);
    let unit = scalar(&mut typing, Scalar::Unit);
    typing.function_of(f, &[y], unit);
    let (a, b) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::Str),
    );
    typing.apply(&[f], &[a]);
    typing.apply(&[f], &[b]);

    typing.solve();

    let (value, _) = typing.quotient(last).expect("two types were put in it");
    assert!(matches!(value.refusals(), [Refusal::Mismatch(_)]));
    assert!(
        typing.quotient(y).is_none(),
        "the parameter is a hole still"
    );
}

// -- Functions that meet ----------------------------------------------------------

/// `|x, y| op(x, y)` over `ops`: the lambda.
fn lambda_of(typing: &mut Typing, ops: &[ClassId]) -> ClassId {
    let (x, y) = (typing.hole(), typing.hole());
    let f = typing.function_class();
    let given = typing.apply_in(f, ops, &[x, y]);
    typing.function_of(f, &[x, y], given);
    f
}

/// What two functions meet at: a function that requires each of them of the
/// same parameters and the same result. No type of one is met with a type of
/// the other: what meets is what they require.
fn met(typing: &mut Typing, candidates: &[ClassId]) -> ClassId {
    let (p, q, r) = (typing.hole(), typing.hole(), typing.hole());
    let both = typing.function_class();
    for candidate in candidates {
        typing.require(both, &[*candidate], &[p, q], r);
    }
    typing.function_of(both, &[p, q], r);
    both
}

#[test]
fn candidates_that_meet_are_a_candidate_that_requires_each_of_them() {
    // `add` and `mul`, each for `u8` and for `i32`;
    // `let f = if c { |x, y| add(x, y) } else { |x, y| mul(x, y) };  f(a, b)` with `a: u8`
    let mut typing = Typing::default();
    let adds = [
        add_of(&mut typing, Scalar::U8),
        add_of(&mut typing, Scalar::I32),
    ];
    let muls = [
        add_of(&mut typing, Scalar::U8),
        add_of(&mut typing, Scalar::I32),
    ];
    let (adding, multiplying) = (lambda_of(&mut typing, &adds), lambda_of(&mut typing, &muls));
    let f = met(&mut typing, &[adding, multiplying]);
    let (a, b) = (scalar(&mut typing, Scalar::U8), typing.variable());
    let of_ab = typing.apply(&[f], &[a, b]);

    typing.solve();

    assert_eq!(is(&mut typing, of_ab), Some(Scalar::U8));
    assert_eq!(is(&mut typing, b), Some(Scalar::U8));
    // Each of the two was applied, to the same arguments, and each chose for
    // itself: what a call of the two does is read of either.
    let applied: Vec<ClassId> = typing
        .applied_all(of_ab)
        .into_iter()
        .map(|applied| applied.function)
        .collect();
    assert!(applied.contains(&f));
    let of_f = typing.applied(of_ab).expect("the two were applied as one");
    let chosen_within: Vec<ClassId> = of_f
        .copies
        .iter()
        .flat_map(|(_, copy)| typing.applied_all(*copy))
        .map(|applied| applied.function)
        .collect();
    assert!(chosen_within.contains(&adding) && chosen_within.contains(&multiplying));
}

#[test]
fn candidates_that_meet_give_one_type_or_none() {
    // `add(u8, u8) -> u8`, `add(i32, i32) -> i32`;  `same(u8, u8) -> str`, `same(i32, i32) -> str`;
    // `let f = if c { |x, y| add(x, y) } else { |x, y| same(x, y) };  f(a, b)` with `a: u8`
    let mut typing = Typing::default();
    let adds = [
        add_of(&mut typing, Scalar::U8),
        add_of(&mut typing, Scalar::I32),
    ];
    let sames = [Scalar::U8, Scalar::I32].map(|of| {
        let (ty, str_ty) = (scalar(&mut typing, of), scalar(&mut typing, Scalar::Str));
        typing.function(&[ty, ty], str_ty)
    });
    let (adding, comparing) = (
        lambda_of(&mut typing, &adds),
        lambda_of(&mut typing, &sames),
    );
    let f = met(&mut typing, &[adding, comparing]);
    let (a, b) = (scalar(&mut typing, Scalar::U8), typing.variable());
    let of_ab = typing.apply(&[f], &[a, b]);

    typing.solve();

    // What the two give is one class: it is not met, it is the same or it is
    // refused.
    let (value, _) = typing.quotient(of_ab).expect("the two give two types");
    assert!(!value.refusals().is_empty());
    assert_eq!(
        is(&mut typing, b),
        Some(Scalar::U8),
        "the arguments are decided all the same"
    );
}

// -- A function that is given, and a parameter that is called ------------------------

#[test]
fn a_parameter_that_is_called_is_a_function_of_what_it_is_called_with() {
    // `let ap = |h, v| h(v);  ap(|x| x, a);  ap(to_str, b)`
    // with `to_str(u8) -> str`, and `a`, `b` of `u8`
    let mut typing = Typing::default();
    let (h, v) = (typing.hole(), typing.hole());
    let ap = typing.function_class();
    let given = typing.apply_in(ap, &[h], &[v]);
    typing.function_of(ap, &[h, v], given);

    let x = typing.hole();
    let id = typing.function(&[x], x);
    let (u8_ty, str_ty) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::Str),
    );
    let to_str = typing.function(&[u8_ty], str_ty);
    let (a, b) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::U8),
    );
    let (of_id, of_to_str) = (
        typing.apply(&[ap], &[id, a]),
        typing.apply(&[ap], &[to_str, b]),
    );

    typing.solve();

    assert_eq!(is(&mut typing, of_id), Some(Scalar::U8));
    assert_eq!(is(&mut typing, of_to_str), Some(Scalar::Str));
    assert!(
        typing.quotient(v).is_none(),
        "`ap` is of any argument still"
    );
}

#[test]
fn a_lambda_that_is_given_as_an_argument_is_used_at_the_type_it_is_required_at() {
    // `add` for `u8` and for `i32`;  `fn take<H>(h: H) where H(u8, u8) -> u8`;
    // `let f = |x, y| add(x, y);  take(f);  f(c, d)` with `c: i32`
    let mut typing = Typing::default();
    let adds = [
        add_of(&mut typing, Scalar::U8),
        add_of(&mut typing, Scalar::I32),
    ];
    let f = lambda_of(&mut typing, &adds);
    let h = typing.hole();
    let take = typing.function_class();
    let (p, q, r) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::U8),
    );
    typing.require(take, &[h], &[p, q], r);
    let unit = scalar(&mut typing, Scalar::Unit);
    typing.function_of(take, &[h], unit);

    typing.apply(&[take], &[f]);
    let (c, d) = (scalar(&mut typing, Scalar::I32), typing.variable());
    let of_cd = typing.apply(&[f], &[c, d]);

    typing.solve();

    // What `take` requires of what it is given was made hold of `f`: `f` was
    // applied at `u8`, and which `add` that is was chosen by that alone.
    let class_of_f = typing.find(f);
    let required: Vec<_> = typing.applied_all(r);
    let of_f = required
        .iter()
        .find(|applied| typing.find(applied.function) == class_of_f)
        .expect("`f` was applied for what `take` requires");
    let chosen: Vec<ClassId> = of_f
        .copies
        .iter()
        .flat_map(|(_, copy)| typing.applied_all(*copy))
        .map(|applied| applied.function)
        .collect();
    assert_eq!(chosen, [adds[0]]);
    // Called elsewhere, it is of what it is called with.
    assert_eq!(is(&mut typing, of_cd), Some(Scalar::I32));
    assert_eq!(is(&mut typing, d), Some(Scalar::I32));
}

#[test]
fn a_function_that_is_not_what_is_required_is_refused() {
    // `fn take<H>(h: H) where H(u8) -> u8`;  `take(to_str)` with `to_str(u8) -> str`
    let mut typing = Typing::default();
    let h = typing.hole();
    let take = typing.function_class();
    let (p, r) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::U8),
    );
    typing.require(take, &[h], &[p], r);
    let unit = scalar(&mut typing, Scalar::Unit);
    typing.function_of(take, &[h], unit);
    let (u8_ty, str_ty) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::Str),
    );
    let to_str = typing.function(&[u8_ty], str_ty);
    typing.apply(&[take], &[to_str]);

    typing.solve();

    let (value, _) = typing
        .quotient(r)
        .expect("what is required is not what it gives");
    assert!(!value.refusals().is_empty());
}

// -- A function is a type value ---------------------------------------------------
//
// The quotient of a function's class is `Fn` of its parameters and its result,
// with what it requires. It is instantiated only where it is used: so it
// keeps all it is wherever it goes as a value.

#[test]
fn a_function_in_a_variable_is_used_at_each_type_it_is_called_with() {
    // `let f = |x| x;  let g = f;  g(a);  g(b)` with `a: u8`, `b: str`
    let mut typing = Typing::default();
    let x = typing.hole();
    let f = typing.function(&[x], x);
    let g = typing.variable();
    typing.identity(g, f);
    let (a, b) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::Str),
    );
    let (of_a, of_b) = (typing.apply(&[g], &[a]), typing.apply(&[g], &[b]));

    typing.solve();

    assert_eq!(is(&mut typing, of_a), Some(Scalar::U8));
    assert_eq!(is(&mut typing, of_b), Some(Scalar::Str));
    assert_eq!(
        typing.find(g),
        typing.find(f),
        "the variable is the function"
    );
}

#[test]
fn a_parameter_that_is_called_is_what_the_function_requires_of_it() {
    // `let both = |h, a, b| (h(a), h(b));  both(|x| x, c, d)` with `c: u8`, `d: str`
    let mut typing = Typing::default();
    let (h, a, b) = (typing.hole(), typing.hole(), typing.hole());
    let both = typing.function_class();
    let (of_a, of_b) = (
        typing.apply_in(both, &[h], &[a]),
        typing.apply_in(both, &[h], &[b]),
    );
    typing.function_of(both, &[h, a, b], of_a);
    let x = typing.hole();
    let id = typing.function(&[x], x);
    let (c, d) = (
        scalar(&mut typing, Scalar::U8),
        scalar(&mut typing, Scalar::Str),
    );
    let first = typing.apply(&[both], &[id, c, d]);

    typing.solve();

    // `h` is given as it is, and is used at two types in the one
    // application: nothing made it one type on the way in.
    assert_eq!(is(&mut typing, first), Some(Scalar::U8));
    let applied = typing.applied(first).expect("it was applied");
    let second = typing.in_application(&applied, of_b);
    assert_eq!(is(&mut typing, second), Some(Scalar::Str));
    assert!(
        typing.quotient(h).is_none(),
        "the parameter is a hole still"
    );
}

#[test]
fn functions_that_meet_are_one_function_that_requires_what_each_does() {
    // `add` and `mul`, each for `u8` and for `i32`;
    // `let f = if c { |x, y| add(x, y) } else { |x, y| mul(x, y) };  f(a, b)` with `a: u8`
    let mut typing = Typing::default();
    let adds = [
        add_of(&mut typing, Scalar::U8),
        add_of(&mut typing, Scalar::I32),
    ];
    let muls = [
        add_of(&mut typing, Scalar::U8),
        add_of(&mut typing, Scalar::I32),
    ];
    let (adding, multiplying) = (lambda_of(&mut typing, &adds), lambda_of(&mut typing, &muls));
    let f = typing.variable();
    typing.join(f, &[adding, multiplying]);
    let (a, b) = (scalar(&mut typing, Scalar::U8), typing.variable());
    let of_ab = typing.apply(&[f], &[a, b]);

    typing.solve();

    assert_eq!(is(&mut typing, of_ab), Some(Scalar::U8));
    assert_eq!(is(&mut typing, b), Some(Scalar::U8));
    // No type of one was met with a type of the other: the function they are
    // together keeps what each requires, and the one call chose for both.
    let (value, _) = typing.quotient(f).expect("it is a function");
    let required = value
        .requires()
        .expect("it is no refusal")
        .constraints
        .len();
    assert_eq!(
        required, 2,
        "the `add` of the one and the `mul` of the other"
    );
    let applied = typing.applied(of_ab).expect("it was applied");
    let chosen: Vec<ClassId> = applied
        .copies
        .iter()
        .flat_map(|(_, copy)| typing.applied_all(*copy))
        .map(|applied| applied.function)
        .collect();
    assert!(chosen.contains(&adds[0]) && chosen.contains(&muls[0]));
}

// -- A casting at a call ---------------------------------------------------------------

/// `f(<arg, cast>)` with `arg: &mut u8`, the casting one of `(T) -> T` and
/// `(&mut T) -> &T`, and `f` taking what `parameter` draws: what the casting
/// gives, whether it is refused, and which of the two it applied.
fn cast_into<F>(parameter: F) -> (Option<Mutability>, Vec<Refusal>, Option<&'static str>)
where
    F: FnOnce(&mut Typing) -> ClassId,
{
    let mut typing = Typing::default();
    let v = typing.hole();
    let identity = typing.function(&[v], v);
    let w = typing.hole();
    let (from, into) = (
        reference(&mut typing, Mutability::Mut, w),
        reference(&mut typing, Mutability::Shared, w),
    );
    let shared = typing.function(&[from], into);
    let taken = parameter(&mut typing);
    let unit = scalar(&mut typing, Scalar::Unit);
    let f = typing.function(&[taken], unit);
    let under = scalar(&mut typing, Scalar::U8);
    let arg = reference(&mut typing, Mutability::Mut, under);
    let cast = typing.apply(&[identity, shared], &[arg]);
    typing.apply(&[f], &[cast]);

    typing.solve();

    let applied = typing.applied(cast).map(|applied| {
        if applied.function == identity {
            "identity"
        } else {
            "shared"
        }
    });
    let refusals = typing
        .quotient(cast)
        .map(|(value, _)| value.refusals().to_vec())
        .unwrap_or_default();
    (reference_to_u8(&mut typing, cast), refusals, applied)
}

#[test]
fn a_casting_is_chosen_by_what_its_result_is_given_to() {
    // A hole of a function is one type in one application: `(T) -> T`
    // of `&mut u8` gives `&mut u8`, and so is not what gives `&u8`.
    let to_shared = cast_into(|typing| {
        let under = scalar(typing, Scalar::U8);
        reference(typing, Mutability::Shared, under)
    });
    let to_mutable = cast_into(|typing| {
        let under = scalar(typing, Scalar::U8);
        reference(typing, Mutability::Mut, under)
    });

    assert_eq!(
        to_shared,
        (Some(Mutability::Shared), Vec::new(), Some("shared"))
    );
    assert_eq!(
        to_mutable,
        (Some(Mutability::Mut), Vec::new(), Some("identity"))
    );
}

#[test]
fn a_casting_that_nothing_tells_apart_is_refused() {
    // `f<T>(T)` takes either: both castings give something it takes.
    let (_, refusals, applied) = cast_into(|typing| typing.hole());

    assert_eq!(refusals, [Refusal::Ambiguous]);
    assert_eq!(applied, None);
}

// -- What a function requires goes with it from graph to graph ----------------------

#[test]
fn what_was_left_in_a_function_is_carried_with_it_and_made_hold_where_it_is_applied() {
    // In one unit, with its own `add` for `u8`: `let f = |x, y| add(x, y);`
    // and `let ap = |h, v| h(v);`
    let interner = Interner::new();
    let add_name = QualifiedRef::root(interner.intern("add"));
    let (f, ap) = {
        let mut unit = Typing::default();
        let adds = [
            add_of(&mut unit, Scalar::U8),
            add_of(&mut unit, Scalar::I32),
        ];
        let f = lambda_of(&mut unit, &adds);
        let (h, v) = (unit.hole(), unit.hole());
        let ap = unit.function_class();
        let given = unit.apply_in(ap, &[h], &[v]);
        unit.function_of(ap, &[h, v], given);
        unit.solve();
        (
            unit.export(f, |class| adds.contains(&class).then_some(add_name))
                .unwrap(),
            unit.export(ap, |_| None).unwrap(),
        )
    };
    // The call of `add` that `f` left is carried by the name of what it
    // calls, and the call of its parameter that `ap` left as a call of a
    // hole.
    assert!(matches!(
        f.requires.as_slice(),
        [Required::Call { callee: Callee::Named(name), .. }] if *name == add_name
    ));
    assert!(matches!(
        ap.requires.as_slice(),
        [Required::Call {
            callee: Callee::Is(Shape::Hole(_)),
            ..
        }]
    ));

    // In another, where `add` is for `str` and for `i32`: `f(a, b)` with
    // `a: i32`, and `ap(to_str, c)` with `c: u8`.
    let mut unit = Typing::default();
    let adds = [
        add_of(&mut unit, Scalar::Str),
        add_of(&mut unit, Scalar::I32),
    ];
    let f = unit.import(&f, |_| adds.to_vec()).function;
    let ap = unit.import(&ap, |_| Vec::new()).function;
    let (a, b) = (scalar(&mut unit, Scalar::I32), unit.variable());
    let of_ab = unit.apply(&[f], &[a, b]);
    let (u8_ty, str_ty) = (
        scalar(&mut unit, Scalar::U8),
        scalar(&mut unit, Scalar::Str),
    );
    let to_str = unit.function(&[u8_ty], str_ty);
    let c = scalar(&mut unit, Scalar::U8);
    let of_c = unit.apply(&[ap], &[to_str, c]);

    unit.solve();

    assert_eq!(is(&mut unit, of_ab), Some(Scalar::I32));
    assert_eq!(is(&mut unit, b), Some(Scalar::I32));
    assert_eq!(is(&mut unit, of_c), Some(Scalar::Str));
}

// -- A bound between two classes ------------------------------------------------------

#[test]
fn classes_that_are_put_below_one_another_are_one_class() {
    // `a` below `b` and `b` below `a`, and `b` is `u8`
    let mut typing = Typing::default();
    let (a, b) = (typing.variable(), typing.variable());
    typing.bound(a, b);
    typing.bound(b, a);
    let u8_ty = scalar(&mut typing, Scalar::U8);
    typing.same(b, u8_ty);

    typing.solve();

    assert_eq!(typing.find(a), typing.find(b));
    assert_eq!(is(&mut typing, a), Some(Scalar::U8));
}

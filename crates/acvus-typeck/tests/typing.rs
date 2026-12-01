//! What whoever lowers a program draws with, and reads from.

use acvus_typeck::ClassId;
use acvus_typeck::type_model::{
    Axiom, Constructor, Exact, Indexed, IntRange, Mutability, NotExported, Refusal, Scalar,
    ScopeId, Shape, Typing,
};
use acvus_utils::Interner;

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
    typing.candidate(&[ty, ty], ty)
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
    assert_eq!(applied.candidate, adds[0]);
    assert!(applied.copies.is_empty(), "the candidate has no variable");
    assert_eq!(is(&mut typing, sum), Some(Scalar::U8));
}

#[test]
fn what_a_variable_is_in_one_application_is_read_from_its_copy() {
    // `id(T) -> T`;  `id(a)` with `a: u8`, `id(b)` with `b: str`
    let mut typing = Typing::default();
    let t = typing.variable();
    let id = typing.candidate(&[t], t);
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
        "the variable itself is never decided"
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
    let (x, y) = (typing.variable(), typing.variable());
    let f = typing.candidate_class();
    let sum = typing.apply_in(f, &adds, &[x, y]);
    typing.candidate_of(f, &[x, y], sum);
    let (a, b) = (scalar(&mut typing, Scalar::U8), typing.unknown());
    let (c, d) = (typing.unknown(), scalar(&mut typing, Scalar::I32));
    let (of_ab, of_cd) = (typing.apply(&[f], &[a, b]), typing.apply(&[f], &[c, d]));

    typing.solve();

    // Where it is written, the call in the body is not chosen.
    assert!(typing.applied(sum).is_none());
    // In each application of the lambda it is, and is read at the copy of
    // what it gives.
    for (at, add, scalar) in [(of_ab, adds[0], Scalar::U8), (of_cd, adds[1], Scalar::I32)] {
        let of_f = typing.applied(at).expect("the lambda was applied");
        assert_eq!(of_f.candidate, f);
        let sum_here = typing.in_application(&of_f, sum);
        let of_add = typing
            .applied(sum_here)
            .expect("`add` was chosen for this call");
        assert_eq!(of_add.candidate, add);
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
    let (x, one) = (typing.variable(), literal(&mut typing));
    let f = typing.candidate_class();
    let sum = typing.apply_in(f, &adds, &[x, one]);
    typing.candidate_of(f, &[x], sum);
    let c = typing.unknown();
    let of_c = typing.apply(&[f], &[c]);

    typing.solve();

    assert_eq!(
        typing.applied(sum).map(|applied| applied.candidate),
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
    let x = typing.unknown();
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
    let outer = typing.unknown();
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
fn a_candidate_of_one_graph_is_applied_in_another() {
    // In one unit: `get(&mut T) -> T`, and `wrap(u8) -> {a: u8}`.
    let interner = Interner::new();
    let (get, wrap) = {
        let mut unit = Typing::default();
        let t = unit.variable();
        let parameter = unit.value(Indexed::Ref(Mutability::Mut), vec![t]);
        let (from, a) = (scalar(&mut unit, Scalar::U8), scalar(&mut unit, Scalar::U8));
        let wrapped = unit.object([(interner.intern("a"), a)]);
        unit.solve();
        (
            unit.export(&[parameter], t).unwrap(),
            unit.export(&[from], wrapped).unwrap(),
        )
    };
    assert_eq!(
        get.parameters,
        [Shape::Ref(Mutability::Mut, Box::new(Shape::Variable(0)))]
    );
    assert_eq!(get.result, Shape::Variable(0));

    // In another: `get(s)` with `s: &mut str`, and `wrap(1)`.
    let mut unit = Typing::default();
    let (get, wrap) = (unit.import(&get), unit.import(&wrap));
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
        let (x, one) = (unit.variable(), literal(&mut unit));
        let f = unit.candidate_class();
        let sum = unit.apply_in(f, &adds, &[x, one]);
        unit.candidate_of(f, &[x], sum);
        unit.solve();
        unit.export(&[x], sum).unwrap()
    };
    let i32_ty = Shape::Exact(Exact::Scalar(Scalar::I32), Vec::new());
    assert_eq!(exported.parameters, std::slice::from_ref(&i32_ty));
    assert_eq!(exported.result, i32_ty);

    // In another: `f(c)`.
    let mut unit = Typing::default();
    let f = unit.import(&exported);
    let c = unit.unknown();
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
    unit.solve();

    assert_eq!(unit.export(&[], b), Err(NotExported::Brand(b)));
    assert_eq!(unit.export(&[u8_ty], b), Err(NotExported::Refused(u8_ty)));
}

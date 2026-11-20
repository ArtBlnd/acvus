//! The examples of `docs/transparency-constraint-type-system.md`, each recorded
//! as the text gives it and solved to the outcome the document states. Each
//! names the obligations the document says it witnesses.

use std::collections::BTreeSet;

use crate::primitive::domain::Domain;
use crate::primitive::id::{Arena, Id};
use crate::primitive::refusal::Cause;
use crate::primitive::ty::{PartKey, Scalar, Shape, Ty, VariantOf};
use crate::primitive::{ItemId, Name};

use super::{Class, Solving};

/// A program as it is recorded: each expression is the class of its value.
#[derive(Default)]
struct Text {
    solving: Solving,
    items: Arena<ItemId, ()>,
}

impl Text {
    fn at(&mut self) -> ItemId {
        self.items.push(())
    }

    /// An expression the text writes a type of: a literal of one type, a
    /// constructor application, or a `return`.
    fn typed(&mut self, shape: Shape<Option<Class>>) -> Class {
        let (class, at) = (self.solving.class(), self.at());
        self.solving.writes(class, &shape, at);
        class
    }

    /// A literal with no suffix, of the integer types that hold it: `0`, `1`,
    /// `10`.
    fn integer(&mut self) -> Class {
        let integers = [
            Scalar::I8,
            Scalar::I16,
            Scalar::I32,
            Scalar::I64,
            Scalar::U8,
            Scalar::U16,
            Scalar::U32,
            Scalar::U64,
            Scalar::Usize,
        ];
        let (class, at) = (self.solving.class(), self.at());
        self.solving.registers(class, Domain(BTreeSet::from(integers)), at);
        class
    }

    /// A place the values meet in: a `let`, the branches of an `if`, or a hole
    /// the arguments are passed to (*Meetings*, O1, O2).
    fn meeting<const N: usize>(&mut self, values: [Class; N]) -> Class {
        let place = self.solving.class();
        for value in values {
            let at = self.at();
            self.solving.enters(value, place, at);
        }
        place
    }

    fn solved(mut self) -> Solving {
        self.solving.solve();
        self.solving
    }
}

fn of(shape: Shape<Ty>) -> Ty {
    Ty::Node(Box::new(shape))
}

fn scalar(scalar: Scalar) -> Ty {
    of(Shape::Scalar(scalar))
}

fn some() -> PartKey {
    PartKey::Payload(VariantOf::Option, Name::new("Some"))
}

/// The number the classes are looked at by: that of the node `class` names.
fn number(solving: &Solving, class: Class) -> usize {
    solving.snapshot().node(class.index()).ids[0]
}

/// The causes `class` is refused by.
fn refused(solving: &Solving, class: Class) -> Vec<Cause> {
    let class = number(solving, class);
    solving.refusals().into_iter().filter(|refusal| refusal.class == class).map(|refusal| refusal.cause).collect()
}

/// `let a = 1u32; let b = if c { a } else { 10 };` (O1, O6, O8, O19)
#[test]
fn example_1_a_literal_and_a_u32_in_one_if() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U32));
    let a = text.meeting([one]);
    let ten = text.integer();
    let branches = text.meeting([a, ten]);
    let b = text.meeting([branches]);
    let solving = text.solved();
    for class in [a, b, ten] {
        assert_eq!(solving.ty(class), Some(scalar(Scalar::U32)));
    }
}

/// `let a = if c { Some(1u8) } else { None };` (O1, O6)
#[test]
fn example_2_an_if_with_information_on_one_side() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let some = text.typed(Shape::Option(Some(one)));
    let none = text.typed(Shape::Option(None));
    let branches = text.meeting([some, none]);
    let a = text.meeting([branches]);
    let solving = text.solved();
    assert_eq!(solving.ty(a), Some(of(Shape::Option(scalar(Scalar::U8)))));
    assert_eq!(solving.ty(none), Some(of(Shape::Option(scalar(Scalar::U8)))));
}

/// `let a; a.x = 0;` (O7, O20, O22)
#[test]
fn example_10_a_structural_constraint_with_nothing_that_gives_a_head() {
    let mut text = Text::default();
    let a = text.solving.class();
    let at = text.at();
    let field = text.solving.names(a, PartKey::Field(Name::new("x")), at);
    let zero = text.integer();
    let at = text.at();
    text.solving.enters(zero, field, at);
    let solving = text.solved();
    assert_eq!(solving.ty(a), Some(of(Shape::Never)));
    assert_eq!(refused(&solving, a), [Cause::NotHeld]);
}

/// `let x = None;` (O20)
#[test]
fn example_11_a_payload_nothing_enters() {
    let mut text = Text::default();
    let none = text.typed(Shape::Option(None));
    let x = text.meeting([none]);
    let solving = text.solved();
    assert_eq!(solving.ty(x), Some(of(Shape::Option(of(Shape::Never)))));
    assert_eq!(refused(&solving, x), []);
}

/// `f(0, 1u8);` with `f(T, T)` (O6, O19)
#[test]
fn example_21_a_literal_passed_to_a_hole_with_a_typed_argument() {
    let mut text = Text::default();
    let zero = text.integer();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let hole = text.meeting([zero, one]);
    let solving = text.solved();
    assert_eq!(solving.ty(hole), Some(scalar(Scalar::U8)));
    assert_eq!(solving.ty(zero), Some(scalar(Scalar::U8)));
}

/// `f(0, 1);` with `f(T, T)` (O17, O20)
#[test]
fn example_22_literals_passed_to_a_hole_alone() {
    let mut text = Text::default();
    let zero = text.integer();
    let one = text.integer();
    let hole = text.meeting([zero, one]);
    let solving = text.solved();
    for class in [hole, zero, one] {
        assert_eq!(solving.ty(class), Some(scalar(Scalar::I32)));
    }
}

/// `let a = if c { return 0u8 } else { 1u8 };` (O1, O6)
#[test]
fn example_24_a_branch_that_does_not_complete() {
    let mut text = Text::default();
    let returned = text.typed(Shape::Never);
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let branches = text.meeting([returned, one]);
    let a = text.meeting([branches]);
    let solving = text.solved();
    assert_eq!(solving.ty(a), Some(scalar(Scalar::U8)));
    assert_eq!(solving.ty(returned), Some(of(Shape::Never)), "a value that meets in a place keeps its own class");
}

/// *Consequences*, "within a class, the heads joined are of one head class":
/// `if c { 1u8 } else { true }` (O6, O22)
#[test]
fn lower_bounds_of_two_head_classes_in_one_class_are_refused_there() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let truth = text.typed(Shape::Scalar(Scalar::Bool));
    let branches = text.meeting([one, truth]);
    let solving = text.solved();
    assert_eq!(solving.ty(branches), None);
    assert_eq!(refused(&solving, branches), [Cause::Mismatch]);
    assert_eq!(refused(&solving, one), []);
}

/// *Lower bounds*: each part of a lower bound is one type with the
/// corresponding part of the class. The payloads of `Some(1u8)`, of `None` and
/// of the `if` they meet in are one class from where they are recorded, before
/// anything is decided.
#[test]
fn the_parts_of_one_key_of_a_class_and_its_lower_bounds_are_one_class_as_recorded() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let some_one = text.typed(Shape::Option(Some(one)));
    let none = text.typed(Shape::Option(None));
    let branches = text.meeting([some_one, none]);
    let solving = text.solving;
    let snapshot = solving.snapshot();
    assert!(snapshot.nodes.values().all(|seen| seen.decision.is_none()));
    let payload = |class: Class| {
        let root = snapshot.node(class.index()).ids[0];
        let edge = snapshot.edges.iter().find(|edge| edge.source == root && edge.key == Some(some()));
        snapshot.node(edge.expect("an `Option` has a payload").target).ids[0]
    };
    assert_eq!(payload(none), snapshot.node(one.index()).ids[0]);
    assert_eq!(payload(branches), snapshot.node(one.index()).ids[0]);
}

/// `let p; let o = if c { Some(p) } else { Some(1u8) };` (O1, O6, *Lower
/// bounds*): `p` is the payload of a lower bound of `o`, as `1u8` is, so the two
/// are one class.
#[test]
fn the_payloads_of_two_lower_bounds_of_one_class_are_one_type() {
    let mut text = Text::default();
    let p = text.solving.class();
    let some_p = text.typed(Shape::Option(Some(p)));
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let some_one = text.typed(Shape::Option(Some(one)));
    let o = text.meeting([some_p, some_one]);
    let solving = text.solved();
    assert_eq!(solving.ty(p), Some(scalar(Scalar::U8)));
    assert_eq!(solving.ty(o), Some(of(Shape::Option(scalar(Scalar::U8)))));
    assert_eq!(solving.refusals(), []);
}

/// `let mut x = None; x = Some(x);` (O5): `x` is the payload of a lower bound
/// of `x`, and so its own payload.
#[test]
fn a_class_that_enters_itself_as_its_own_part_is_refused() {
    let mut text = Text::default();
    let none = text.typed(Shape::Option(None));
    let x = text.meeting([none]);
    let some_x = text.typed(Shape::Option(Some(x)));
    let at = text.at();
    text.solving.enters(some_x, x, at);
    let solving = text.solved();
    assert_eq!(solving.ty(x), None);
    assert_eq!(refused(&solving, x), [Cause::Occurs]);
}

/// `let o = if c { Some(p) } else { p };`, `p` being what a `return` gives
/// (O1, O6, *Joins*): `p` is a part of a class it is decided with. Nothing
/// more is one with `p` than what is recorded, so `p` is decided once, as `!`.
#[test]
fn a_class_is_decided_with_a_class_it_is_a_part_of() {
    let mut text = Text::default();
    let p = text.typed(Shape::Never);
    let some_p = text.typed(Shape::Option(Some(p)));
    let o = text.meeting([some_p, p]);
    let solving = text.solved();
    assert_eq!(solving.ty(p), Some(of(Shape::Never)));
    assert_eq!(solving.ty(o), Some(of(Shape::Option(of(Shape::Never)))));
    assert_eq!(solving.refusals(), []);
}

/// `let o = if c { Some(p) } else if d { Some(1u8) } else { p };`, `p` being
/// what a `return` gives (O4, O6, O22): `p` is one class with `1u8` from where
/// the two are recorded, so it is decided once, as `u8`, and never as `!`. As
/// `u8` it does not join the `Option` it meets.
#[test]
fn a_part_decided_with_what_has_it_is_decided_by_everything_it_is_one_with() {
    let mut text = Text::default();
    let p = text.typed(Shape::Never);
    let some_p = text.typed(Shape::Option(Some(p)));
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let some_one = text.typed(Shape::Option(Some(one)));
    let o = text.meeting([some_p, some_one, p]);
    let solving = text.solved();
    assert_eq!(number(&solving, p), number(&solving, one));
    assert_eq!(solving.ty(p), Some(scalar(Scalar::U8)));
    assert_eq!(refused(&solving, o), [Cause::Mismatch]);
    assert_eq!(refused(&solving, p), []);
}

/// `let z; let a = if c { z } else { Some(0) }; let b = if d { z } else {
/// Some(1u8) };` (O9, O19): `z` takes `Option` from its upper bounds, and only
/// then has a payload, which is the payload of `a` and of `b`. So `0` and
/// `1u8` are one class once `z` is decided, and not before.
#[test]
fn a_class_that_takes_its_head_from_its_upper_bounds_makes_their_parts_one() {
    let mut text = Text::default();
    let z = text.solving.class();
    let zero = text.integer();
    let some_zero = text.typed(Shape::Option(Some(zero)));
    let a = text.meeting([z, some_zero]);
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let some_one = text.typed(Shape::Option(Some(one)));
    let b = text.meeting([z, some_one]);
    assert_ne!(number(&text.solving, zero), number(&text.solving, one));
    let solving = text.solved();
    assert_eq!(number(&solving, zero), number(&solving, one));
    for class in [z, a, b] {
        assert_eq!(solving.ty(class), Some(of(Shape::Option(scalar(Scalar::U8)))));
    }
    assert_eq!(solving.refusals(), []);
}

/// `let a = if c { 1u8 } else { true }; let b = a;` (O18, O21, O22): `b` has
/// no head as its lower bound gave it none, and its refusal follows that of
/// `a`.
#[test]
fn a_class_left_undecided_by_a_refused_lower_bound_is_refused_after_it() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let truth = text.typed(Shape::Scalar(Scalar::Bool));
    let a = text.meeting([one, truth]);
    let b = text.meeting([a]);
    let solving = text.solved();
    let refusals = solving.refusals();
    let of_b = refusals.iter().find(|refusal| refusal.class == number(&solving, b)).expect("`b` has no head");
    assert_eq!((of_b.cause, &of_b.follows), (Cause::UndecidedClass, &BTreeSet::from([number(&solving, a)])));
    let of_a = refusals.iter().find(|refusal| refusal.class == number(&solving, a)).expect("the two heads do not join");
    assert_eq!((of_a.cause, &of_a.follows), (Cause::Mismatch, &BTreeSet::new()));
}

/// `let m = 1u8; m.x; let o = m;` (O7): the constraint is on `m`, whose
/// projection it is, and `o`, which `m` enters, is refused by nothing.
#[test]
fn a_structural_constraint_is_on_the_class_its_projection_is_of_alone() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let m = text.meeting([one]);
    let at = text.at();
    text.solving.names(m, PartKey::Field(Name::new("x")), at);
    let o = text.meeting([m]);
    let solving = text.solved();
    assert_eq!(refused(&solving, m), [Cause::NotHeld]);
    assert_eq!(refused(&solving, o), []);
    assert_eq!(solving.ty(o), Some(scalar(Scalar::U8)));
}

/// ```text
/// let z;
/// let q = {j: 1u8};
/// let a = if c { z } else if d { {k: q} } else { q };
/// let b = if e { z } else { {k: {j: 2u8, m: true}} };
/// ```
/// (O4, O9, O19): `z` takes `{k}` from `a` and `b`, and its part `k` is then
/// one with theirs, which makes `q` one class with the object `b` holds. `q` is
/// decided with `z`, and is decided only once it is that one class: by both
/// objects, as `{j, m}`, and never as `{j}`.
#[test]
fn a_part_is_decided_once_the_class_that_makes_it_one_with_another_is_decided() {
    let object = |fields: Vec<(&str, Class)>| {
        Shape::Object(fields.into_iter().map(|(field, class)| (Name::new(field), Some(class))).collect())
    };
    let written = |fields: Vec<(&str, Ty)>| of(Shape::Object(fields.into_iter().map(|(field, ty)| (Name::new(field), ty)).collect()));
    let mut text = Text::default();
    let z = text.solving.class();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let q = text.typed(object(vec![("j", one)]));
    let holding_q = text.typed(object(vec![("k", q)]));
    let a = text.meeting([z, holding_q, q]);
    let two = text.typed(Shape::Scalar(Scalar::U8));
    let truth = text.typed(Shape::Scalar(Scalar::Bool));
    let other = text.typed(object(vec![("j", two), ("m", truth)]));
    let holding_other = text.typed(object(vec![("k", other)]));
    let b = text.meeting([z, holding_other]);
    let solving = text.solved();

    let of_q = written(vec![("j", scalar(Scalar::U8)), ("m", scalar(Scalar::Bool))]);
    assert_eq!(number(&solving, q), number(&solving, other));
    assert_eq!(solving.ty(q), Some(of_q.clone()));
    assert_eq!(solving.ty(z), Some(written(vec![("k", of_q.clone())])));
    assert_eq!(solving.ty(b), Some(written(vec![("k", of_q.clone())])));
    let of_a = written(vec![("j", scalar(Scalar::U8)), ("k", of_q), ("m", scalar(Scalar::Bool))]);
    assert_eq!(solving.ty(a), Some(of_a));
    assert_eq!(solving.refusals(), []);
}

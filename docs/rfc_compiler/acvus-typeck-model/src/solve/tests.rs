//! The examples of `docs/transparency-constraint-type-system.md`, each recorded
//! as the text gives it and solved to the outcome the document states. Each
//! names the obligations the document says it witnesses.

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::adjustment::{Adjustment, Adjustments, Subtyping};
use crate::primitive::class::{Candidate, Constraints, Decision, Kind, Record};
use crate::primitive::domain::Domain;
use crate::primitive::id::{Arena, Id};
use crate::primitive::refusal::Cause;
use crate::primitive::ty::{Mutability, PartKey, Scalar, Shape, Ty, VariantOf};
use crate::primitive::{ItemId, Name};

use crate::store::classes::Join;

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

    /// `operand.field`.
    fn field(&mut self, operand: Class, field: &str) -> (Class, ItemId) {
        let at = self.at();
        (self.solving.projects(operand, PartKey::Field(Name::new(field)), at), at)
    }

    /// `&operand` or `&mut operand` (*Lower bounds*, O23).
    fn lend(&mut self, mutability: Mutability, operand: Class) -> Class {
        let at = self.at();
        self.solving.lends(mutability, operand, at)
    }

    /// `name(arguments)`, of a declared function of one candidate. Returns the
    /// class of the result, and the item of each argument.
    fn call<const N: usize>(&mut self, parameters: [Ty; N], result: Ty, arguments: [Class; N]) -> (Class, [ItemId; N]) {
        let of_arguments = arguments.map(|_| self.at());
        let passed: Vec<(Class, ItemId)> = arguments.into_iter().zip(of_arguments).collect();
        let at = self.at();
        (self.solving.uses(&parameters, &result, &passed, at), of_arguments)
    }

    /// The conversions `as_slice: &Vec⟨T⟩ → &[T]` and `as_slice_mut: &mut Vec⟨T⟩
    /// → &mut [T]`.
    fn declare_slices(&mut self) {
        for (name, mutability) in [("as_slice", Mutability::Shared), ("as_slice_mut", Mutability::Exclusive)] {
            let (from, to) = (reference(mutability, vec_of(hole("T"))), reference(mutability, slice_of(hole("T"))));
            self.solving.converts(Name::new(name), from, to);
        }
    }

    /// `name(arguments)`, of a function of several candidates. Returns the
    /// class of the result, the item of each argument, and that of the use.
    fn call_one_of<const N: usize>(&mut self, candidates: &[Candidate], arguments: [Class; N]) -> (Class, [ItemId; N], ItemId) {
        let of_arguments = arguments.map(|_| self.at());
        let passed: Vec<(Class, ItemId)> = arguments.into_iter().zip(of_arguments).collect();
        let at = self.at();
        (self.solving.uses_one_of(candidates, &passed, at), of_arguments, at)
    }

    /// `receiver.name(arguments)`. Returns the class of the result, the item of
    /// the receiver, and that of the call.
    fn call_on<const N: usize>(&mut self, receiver: Class, candidates: &[Candidate], arguments: [Class; N]) -> (Class, ItemId, ItemId) {
        let passed: Vec<(Class, ItemId)> = arguments.into_iter().map(|argument| (argument, self.at())).collect();
        let (of_receiver, at) = (self.at(), self.at());
        (self.solving.calls_on((receiver, of_receiver), candidates, &passed, at), of_receiver, at)
    }

    /// `operand as _`.
    fn taken_as(&mut self, operand: Class) -> Class {
        let at = self.at();
        self.solving.taken_as(operand, at)
    }

    /// `{field: value, ..}`.
    fn object<const N: usize>(&mut self, fields: [(&str, Option<Class>); N]) -> Class {
        self.typed(Shape::Object(fields.into_iter().map(|(field, value)| (Name::new(field), value)).collect()))
    }

    /// Solves. What is left as it was when nothing more comes is decided a
    /// group at a time, and comes to the same in whatever order the groups are
    /// taken: this is held of every program solved here, by solving it in the
    /// other order too.
    fn solved(mut self) -> Solving {
        let made = self.solving.snapshot().nodes.values().map(|seen| seen.ids.len()).sum();
        let mut reversed = self.solving.clone();
        reversed.classes.take_what_is_left_in_reverse();
        reversed.solve();
        self.solving.solve();
        assert_eq!(come_to(&reversed, made), come_to(&self.solving, made), "what is left is taken a last time in the other order");
        self.solving
    }
}

/// What a solved program comes to, by what does not name a node made while
/// solving: the heads of each node of the first `made`, each refusal by its
/// cause and what it is by, the adjustments and the changes.
fn come_to(solving: &Solving, made: usize) -> impl PartialEq + std::fmt::Debug {
    let snapshot = solving.snapshot();
    let mut heads = BTreeMap::new();
    for seen in snapshot.nodes.values() {
        let of_node = seen.decision.as_ref().and_then(Decision::heads).cloned();
        heads.extend(seen.ids.iter().filter(|id| **id < made).map(|id| (*id, of_node.clone())));
    }
    let mut refusals: Vec<_> = solving.refusals().into_iter().map(|refusal| (refusal.cause, refusal.by)).collect();
    refusals.sort();
    (heads, refusals, solving.adjustments(), solving.changes())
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
    let field = text.solving.projects(a, PartKey::Field(Name::new("x")), at);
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
    text.solving.projects(m, PartKey::Field(Name::new("x")), at);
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

fn fields<const N: usize>(fields: [(&str, Ty); N]) -> Ty {
    of(Shape::Object(fields.into_iter().map(|(field, ty)| (Name::new(field), ty)).collect()))
}

/// `let r = if c { &mut x } else { &y };` (O6, O10, O24)
#[test]
fn example_3_a_reborrow_within_a_class() {
    let mut text = Text::default();
    let x = text.typed(Shape::Scalar(Scalar::U8));
    let y = text.typed(Shape::Scalar(Scalar::U8));
    let exclusive = text.lend(Mutability::Exclusive, x);
    let shared = text.lend(Mutability::Shared, y);
    let branches = text.solving.class();
    let (of_exclusive, of_shared) = (text.at(), text.at());
    text.solving.enters(exclusive, branches, of_exclusive);
    text.solving.enters(shared, branches, of_shared);
    let r = text.meeting([branches]);
    let solving = text.solved();
    assert_eq!(solving.ty(r), Some(of(Shape::Ref(Mutability::Shared, scalar(Scalar::U8)))));
    assert_eq!(solving.ty(exclusive), Some(of(Shape::Ref(Mutability::Exclusive, scalar(Scalar::U8)))));
    let coerced = |class: Class| match solving.snapshot().node(class.index()).decision.clone().expect("it is decided").kind {
        Kind::Class { coerced, .. } => coerced,
        other => panic!("a class is decided as a class, and not as {other:?}"),
    };
    assert_eq!(coerced(branches), [(Subtyping::Reborrow, BTreeSet::from([of_exclusive]))].into());
    assert_eq!(coerced(r), [].into(), "the `if` is shared already where it meets `r`");
    assert_eq!(solving.refusals(), []);
}

/// *Adjustments*, the auto-deref: `r.f` where `r` is `&{f: u8}` is `(*r).f`
/// (O24).
#[test]
fn a_projection_of_a_reference_is_of_its_target_and_records_the_deref() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let object = text.object([("f", Some(one))]);
    let r = text.lend(Mutability::Shared, object);
    let (read, at) = text.field(r, "f");
    let solving = text.solved();
    assert_eq!(number(&solving, read), number(&solving, one));
    assert_eq!(solving.ty(read), Some(scalar(Scalar::U8)));
    assert_eq!(solving.adjustments(), Adjustments::from([(at, vec![Adjustment::Deref])]));
    assert_eq!(solving.refusals(), []);
}

/// *Adjustments*: `p.f` where `p` is `{f: u8}` is as it is written, and takes
/// no adjustment.
#[test]
fn a_projection_of_what_is_no_reference_is_of_it_and_records_nothing() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let p = text.object([("f", Some(one))]);
    let (read, _) = text.field(p, "f");
    let solving = text.solved();
    assert_eq!(number(&solving, read), number(&solving, one));
    assert_eq!(solving.adjustments(), Adjustments::new());
    assert_eq!(solving.refusals(), []);
}

/// A projection whose adjustment is taken is the text that writes it out:
/// `r.f` with `r` a reference is solved as `(*r).f` written so is.
#[test]
fn a_projection_adjusted_is_solved_as_the_text_that_writes_the_adjustment_out() {
    let solve = |adjusted: bool| {
        let mut text = Text::default();
        let one = text.typed(Shape::Scalar(Scalar::U8));
        let object = text.object([("f", Some(one)), ("g", None)]);
        let r = text.lend(Mutability::Exclusive, object);
        let operand = match adjusted {
            true => r,
            false => {
                let at = text.at();
                text.solving.derefs(r, at)
            }
        };
        let (read, _) = text.field(operand, "f");
        let (missing, _) = text.field(operand, "h");
        let solving = text.solved();
        (solving.ty(r), solving.ty(read), solving.ty(missing), refused(&solving, object))
    };
    let (of_r, of_read, of_missing, of_object) = solve(true);
    assert_eq!(of_read, Some(scalar(Scalar::U8)));
    assert_eq!(of_missing, Some(of(Shape::Never)));
    assert_eq!(of_object, [Cause::NotHeld]);
    assert_eq!(solve(false), (of_r, of_read, of_missing, of_object));
}

/// `let o = {f: _}; let r = &mut o; r.f = 1u8;`, the field written through the
/// reference (*Adjustments*, O18): the class of the field is decided only once
/// the projection is of the object, and what is written through it has entered
/// the field. Decided before, it has nothing entering it, and is `!`.
#[test]
fn a_part_is_decided_once_the_projection_that_names_it_is_of_its_class() {
    let mut text = Text::default();
    let object = text.object([("f", None)]);
    let r = text.lend(Mutability::Exclusive, object);
    let (written, _) = text.field(r, "f");
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let at = text.at();
    text.solving.enters(one, written, at);
    let solving = text.solved();
    assert_eq!(solving.ty(object), Some(fields([("f", scalar(Scalar::U8))])));
    assert_eq!(solving.refusals(), []);
}

/// `a.x.y` (*Adjustments*): the operand of the second projection is the class
/// the first names, which is decided only once the first is of a class.
#[test]
fn a_projection_of_what_a_projection_names_waits_on_it() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let inner = text.object([("y", Some(one))]);
    let inner_lent = text.lend(Mutability::Shared, inner);
    let outer = text.object([("x", Some(inner_lent))]);
    let (x, first) = text.field(outer, "x");
    let (y, second) = text.field(x, "y");
    let solving = text.solved();
    assert_eq!(solving.ty(y), Some(scalar(Scalar::U8)));
    assert_eq!(solving.adjustments(), Adjustments::from([(second, vec![Adjustment::Deref])]));
    assert!(!solving.adjustments().contains_key(&first));
    assert_eq!(solving.refusals(), []);
}

fn reference(mutability: Mutability, target: Ty) -> Ty {
    of(Shape::Ref(mutability, target))
}

/// `let x = 1u8; let y = 2; let r = if c { &x } else { &y };` (O6, O23, *Lower
/// bounds*): the targets of the two lends are one type, so `y` is `u8`. `x`
/// and `y` are lent before their heads are decided, and decided as one class.
#[test]
fn the_targets_of_lends_that_meet_are_one_class_before_either_is_decided() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let x = text.meeting([one]);
    let two = text.integer();
    let y = text.meeting([two]);
    let of_x = text.lend(Mutability::Shared, x);
    let of_y = text.lend(Mutability::Shared, y);
    let r = text.meeting([of_x, of_y]);
    let solving = text.solved();
    assert_eq!(number(&solving, x), number(&solving, y));
    assert_eq!(solving.ty(y), Some(scalar(Scalar::U8)));
    assert_eq!(solving.ty(two), Some(scalar(Scalar::U8)));
    assert_eq!(solving.ty(r), Some(reference(Mutability::Shared, scalar(Scalar::U8))));
    assert_eq!(solving.refusals(), []);
}

/// O23: a lend's target is its operand's type with the references above it
/// taken off, and it is exclusive where it and every reference taken off are.
#[test]
fn a_lend_of_a_reference_takes_the_reference_off() {
    for (outer, inner, lent) in [
        (Mutability::Shared, Mutability::Shared, Mutability::Shared),
        (Mutability::Shared, Mutability::Exclusive, Mutability::Shared),
        (Mutability::Exclusive, Mutability::Shared, Mutability::Shared),
        (Mutability::Exclusive, Mutability::Exclusive, Mutability::Exclusive),
    ] {
        let mut text = Text::default();
        let x = text.typed(Shape::Scalar(Scalar::U8));
        let r = text.lend(inner, x);
        let again = text.lend(outer, r);
        let solving = text.solved();
        assert_eq!(solving.ty(again), Some(reference(lent, scalar(Scalar::U8))), "`{outer:?}` of `{inner:?}`");
        assert_eq!(solving.ty(r), Some(reference(inner, scalar(Scalar::U8))), "the operand keeps its own class");
        assert_eq!(solving.refusals(), []);
    }
}

/// O23: a lend of what a projection names. `&o.f` where `o` is `{f: &u8}` is
/// `&u8`: the field is borrowed, which is told only once the projection is of
/// `o`.
#[test]
fn a_lend_of_what_a_projection_names_waits_to_be_told_what_it_is() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let lent = text.lend(Mutability::Shared, one);
    let o = text.object([("f", Some(lent))]);
    let (field, _) = text.field(o, "f");
    let again = text.lend(Mutability::Exclusive, field);
    let solving = text.solved();
    assert_eq!(solving.ty(again), Some(reference(Mutability::Shared, scalar(Scalar::U8))));
    assert_eq!(solving.refusals(), []);
}

fn hole(name: &str) -> Ty {
    Ty::Hole(Name::new(name))
}

/// `Vec⟨element⟩`, an extern-defined type with no brand.
fn vec_of(element: Ty) -> Ty {
    of(Shape::Extern(Name::new("Vec"), vec![element], None))
}

fn slice_of(element: Ty) -> Ty {
    of(Shape::Slice(element))
}

fn unit() -> Ty {
    of(Shape::Unit)
}

/// The refusals of `solving`, each by its cause and whether `at` registered
/// what it fails on.
fn refused_at(solving: &Solving, at: ItemId) -> Vec<Cause> {
    solving.refusals().into_iter().filter(|refusal| refusal.by.contains(&at)).map(|refusal| refusal.cause).collect()
}

/// `let a = Vec::new(); fill_all(&mut a);` with `new() -> Vec⟨T⟩` and
/// `fill_all(&mut Vec⟨u8⟩)` (O2, O9, O13, O18, O19)
#[test]
fn example_4_a_part_a_boundary_decides() {
    let mut text = Text::default();
    let (new, []) = text.call([], vec_of(hole("T")), []);
    let a = text.meeting([new]);
    let lent = text.lend(Mutability::Exclusive, a);
    text.call([reference(Mutability::Exclusive, vec_of(scalar(Scalar::U8)))], unit(), [lent]);
    let solving = text.solved();
    assert_eq!(solving.ty(a), Some(vec_of(scalar(Scalar::U8))));
    assert_eq!(solving.refusals(), []);
}

/// `let mut buf = Vec::new(); push(&mut buf, 1u16); consume(buf);` with
/// `push(&mut Vec⟨T⟩, T)` and `consume(Vec⟨u8⟩)` (O2, O9, O17, O22): refused at
/// `consume`'s argument.
#[test]
fn example_6_a_boundary_does_not_change_what_enters_a_part() {
    let mut text = Text::default();
    let (new, []) = text.call([], vec_of(hole("T")), []);
    let buf = text.meeting([new]);
    let lent = text.lend(Mutability::Exclusive, buf);
    let one = text.typed(Shape::Scalar(Scalar::U16));
    text.call([reference(Mutability::Exclusive, vec_of(hole("T"))), hole("T")], unit(), [lent, one]);
    let (_, [consumed]) = text.call([vec_of(scalar(Scalar::U8))], unit(), [buf]);
    let solving = text.solved();
    assert_eq!(solving.ty(buf), Some(vec_of(scalar(Scalar::U16))));
    assert_eq!(refused_at(&solving, consumed), [Cause::Mismatch]);
    assert_eq!(solving.refusals().len(), 1);
}

/// `let x = 0; take(x);` with `take(u8)` (O8, O17, O19)
#[test]
fn example_9_a_literal_passed_to_a_boundary() {
    let mut text = Text::default();
    let zero = text.integer();
    let x = text.meeting([zero]);
    text.call([scalar(Scalar::U8)], unit(), [x]);
    let solving = text.solved();
    assert_eq!(solving.ty(zero), Some(scalar(Scalar::U8)));
    assert_eq!(solving.ty(x), Some(scalar(Scalar::U8)));
    assert_eq!(solving.refusals(), []);
}

/// `take(Some(&mut x));` with `take(Option⟨&T⟩)` (O9, O17, O22): refused at
/// `take`'s argument.
#[test]
fn example_12_a_part_whose_head_what_enters_it_decides_at_a_boundary() {
    let mut text = Text::default();
    let x = text.typed(Shape::Scalar(Scalar::U8));
    let lent = text.lend(Mutability::Exclusive, x);
    let some = text.typed(Shape::Option(Some(lent)));
    let (_, [taken]) = text.call([of(Shape::Option(reference(Mutability::Shared, hole("T"))))], unit(), [some]);
    let solving = text.solved();
    assert_eq!(solving.ty(lent), Some(reference(Mutability::Exclusive, scalar(Scalar::U8))));
    assert_eq!(refused_at(&solving, taken), [Cause::Mismatch]);
    assert_eq!(solving.refusals().len(), 1);
}

/// `let a; if let Some(v) = a {}; take(a);` with `take(Option⟨u8⟩)` (O20)
#[test]
fn example_23_fallback_after_what_upper_bounds_give() {
    let mut text = Text::default();
    let a = text.solving.class();
    let at = text.at();
    let v = text.solving.projects(a, some(), at);
    text.call([of(Shape::Option(scalar(Scalar::U8)))], unit(), [a]);
    let solving = text.solved();
    assert_eq!(solving.ty(v), Some(scalar(Scalar::U8)));
    assert_eq!(solving.ty(a), Some(of(Shape::Option(scalar(Scalar::U8)))));
    assert_eq!(solving.refusals(), []);
}

/// `take(1u16);` with `take(u8)` (O11, O22): nothing goes from `u16` to `u8`.
#[test]
fn a_class_that_does_not_reach_the_type_it_is_passed_to_is_refused_there() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U16));
    let (_, [taken]) = text.call([scalar(Scalar::U8)], unit(), [one]);
    let solving = text.solved();
    assert_eq!(solving.ty(one), Some(scalar(Scalar::U16)));
    assert_eq!(refused_at(&solving, taken), [Cause::NoChange]);
    assert_eq!(solving.refusals().len(), 1);
}

/// `let a; g(&a); h(&a);` with `g(&[u8])` and `h(&Vec⟨u8⟩)` (`ANSWERS.md`,
/// coercion과 conversion): nothing enters `a`, and its two upper bounds give
/// two heads, so it is given none. That a conversion goes from one to the
/// other is not looked for.
#[test]
fn a_class_two_upper_bounds_give_two_heads_is_not_decided() {
    let mut text = Text::default();
    let a = text.solving.class();
    let (first, second) = (text.lend(Mutability::Shared, a), text.lend(Mutability::Shared, a));
    text.call([reference(Mutability::Shared, slice_of(scalar(Scalar::U8)))], unit(), [first]);
    text.call([reference(Mutability::Shared, vec_of(scalar(Scalar::U8)))], unit(), [second]);
    let solving = text.solved();
    assert_eq!(solving.ty(a), None);
    assert_eq!(refused(&solving, a), [Cause::UndecidedClass]);
}

/// `let a; g(&a); h(&a as _);` with `g(&[u8])`, `h(&Vec⟨u8⟩)` and the
/// conversion `as_slice: &Vec⟨T⟩ → &[T]` (`ANSWERS.md`, `as _`): what `&a as _`
/// is decided as by `h` alone is a lower bound of `&a` at every depth, so `a`
/// is `Vec⟨u8⟩` by what enters it, and `g` is reached from that through the
/// conversion.
#[test]
fn what_is_taken_as_is_a_lower_bound_of_its_operand_at_every_depth() {
    let mut text = Text::default();
    text.declare_slices();
    let a = text.solving.class();
    let (first, second) = (text.lend(Mutability::Shared, a), text.lend(Mutability::Shared, a));
    let (_, [of_g]) = text.call([reference(Mutability::Shared, slice_of(scalar(Scalar::U8)))], unit(), [first]);
    let taken = text.taken_as(second);
    text.call([reference(Mutability::Shared, vec_of(scalar(Scalar::U8)))], unit(), [taken]);
    let solving = text.solved();
    assert_eq!(solving.ty(a), Some(vec_of(scalar(Scalar::U8))));
    assert_ne!(number(&solving, taken), number(&solving, second));
    assert_eq!(solving.changes().1, [(of_g, vec![Name::new("as_slice")])].into());
    assert_eq!(solving.refusals(), []);
}

/// `let a; take(a);` with `take(&u8)`: a class nothing tells of is held as the
/// type given it is, as it takes that type as it is given. So `&a` is the
/// reborrow of `a`, and no reference to a reference (O23).
#[test]
fn a_class_nothing_tells_of_is_held_as_the_type_given_it() {
    let mut text = Text::default();
    let a = text.solving.class();
    text.call([reference(Mutability::Shared, scalar(Scalar::U8))], unit(), [a]);
    let lent = text.lend(Mutability::Exclusive, a);
    let solving = text.solved();
    assert_eq!(solving.ty(a), Some(reference(Mutability::Shared, scalar(Scalar::U8))));
    assert_eq!(solving.ty(lent), Some(reference(Mutability::Shared, scalar(Scalar::U8))));
    assert_eq!(solving.refusals(), []);
}

/// `let v = Vec::new(); sum(&v);` with `new() -> Vec⟨T⟩`, `sum(&[u8])` and the
/// conversion `as_slice` (O11, O12, O19)
#[test]
fn example_5_a_conversion_through_a_hole() {
    let mut text = Text::default();
    text.declare_slices();
    let (new, []) = text.call([], vec_of(hole("T")), []);
    let v = text.meeting([new]);
    let lent = text.lend(Mutability::Shared, v);
    let (_, [summed]) = text.call([reference(Mutability::Shared, slice_of(scalar(Scalar::U8)))], unit(), [lent]);
    let solving = text.solved();
    assert_eq!(solving.ty(v), Some(vec_of(scalar(Scalar::U8))));
    assert_eq!(solving.changes(), ([].into(), [(summed, vec![Name::new("as_slice")])].into()));
    assert_eq!(solving.refusals(), []);
}

/// `let mut v = bytes(); sum(&mut v);` with `bytes() -> Vec⟨u8⟩`, `sum(&[u8])`
/// and the conversions `as_slice` and `as_slice_mut` (O11): accepted by `&mut
/// → &` and then `as_slice`. `as_slice_mut` ends at `&mut [u8]`, and no
/// coercion follows a conversion.
#[test]
fn example_13_a_coercion_before_a_conversion() {
    let mut text = Text::default();
    text.declare_slices();
    let (bytes, []) = text.call([], vec_of(scalar(Scalar::U8)), []);
    let v = text.meeting([bytes]);
    let lent = text.lend(Mutability::Exclusive, v);
    let (_, [summed]) = text.call([reference(Mutability::Shared, slice_of(scalar(Scalar::U8)))], unit(), [lent]);
    let solving = text.solved();
    let (coerced, called) = solving.changes();
    assert_eq!(coerced, [(Subtyping::Reborrow, BTreeSet::from([summed]))].into());
    assert_eq!(called, [(summed, vec![Name::new("as_slice")])].into());
    assert_eq!(solving.ty(lent), Some(reference(Mutability::Exclusive, vec_of(scalar(Scalar::U8)))));
    assert_eq!(solving.refusals(), []);
}

/// *Changes*: each coercion the language gives, taken where a class decided is
/// passed to a type it is not (O10, O24).
#[test]
fn a_class_passed_to_a_type_takes_the_one_coercion_that_goes_to_it() {
    let u8_ty = || scalar(Scalar::U8);
    let coerced = |record: &dyn Fn(&mut Text) -> (Class, Ty)| {
        let mut text = Text::default();
        let (argument, parameter) = record(&mut text);
        let (_, [passed]) = text.call([parameter], unit(), [argument]);
        let solving = text.solved();
        assert_eq!(solving.refusals(), []);
        let (coerced, called) = solving.changes();
        assert_eq!(called, [].into());
        coerced.into_iter().filter(|(_, by)| by.contains(&passed)).map(|(coerced, _)| coerced).collect::<Vec<_>>()
    };
    // `&mut x` to `&u8`.
    let reborrow = coerced(&|text| {
        let x = text.typed(Shape::Scalar(Scalar::U8));
        (text.lend(Mutability::Exclusive, x), reference(Mutability::Shared, u8_ty()))
    });
    assert_eq!(reborrow, [Subtyping::Reborrow]);
    // `return` to `u8`.
    let never = coerced(&|text| (text.typed(Shape::Never), u8_ty()));
    assert_eq!(never, [Subtyping::Never]);
    // `{f: 1u8, g: 2u8}` to `{f: u8}`.
    let drop_fields = coerced(&|text| {
        let (one, two) = (text.typed(Shape::Scalar(Scalar::U8)), text.typed(Shape::Scalar(Scalar::U8)));
        (text.object([("f", Some(one)), ("g", Some(two))]), fields([("f", u8_ty())]))
    });
    assert_eq!(drop_fields, [Subtyping::DropFields]);
    // `&mut [1u8, 2u8]` to `&[u8]`: the mutability and the target's constructor
    // in one stage.
    let unsize = coerced(&|text| {
        let one = text.typed(Shape::Scalar(Scalar::U8));
        let array = text.typed(Shape::Array(2, Some(one)));
        (text.lend(Mutability::Exclusive, array), reference(Mutability::Shared, slice_of(u8_ty())))
    });
    assert_eq!(unsize, [Subtyping::Reborrow, Subtyping::Unsize]);
    // `1u8` to `u8`: the empty change.
    let none = coerced(&|text| (text.typed(Shape::Scalar(Scalar::U8)), u8_ty()));
    assert_eq!(none, []);
}

/// O9: a coercion changes no part below the class node. `{f: 1u16, g: _}`
/// passed to `{f: u8}` goes by dropping `g`, and its part `f` does not satisfy
/// `u8`.
#[test]
fn a_coercion_changes_no_part_below_the_class_node() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U16));
    let object = text.object([("f", Some(one)), ("g", None)]);
    let (_, [passed]) = text.call([fields([("f", scalar(Scalar::U8))])], unit(), [object]);
    let solving = text.solved();
    assert_eq!(refused_at(&solving, passed), [Cause::Mismatch]);
    assert_eq!(solving.refusals().len(), 1);
}

/// O11: exactly one change goes. Two conversions from `&Vec⟨T⟩` to `&[T]` are
/// two ways, and a class passed through them is refused there.
#[test]
fn a_class_two_changes_go_from_is_refused_where_it_is_passed() {
    let mut text = Text::default();
    text.declare_slices();
    let shared = |ty: Ty| reference(Mutability::Shared, ty);
    text.solving.converts(Name::new("as_other_slice"), shared(vec_of(hole("T"))), shared(slice_of(hole("T"))));
    let (bytes, []) = text.call([], vec_of(scalar(Scalar::U8)), []);
    let lent = text.lend(Mutability::Shared, bytes);
    let (_, [summed]) = text.call([shared(slice_of(scalar(Scalar::U8)))], unit(), [lent]);
    let solving = text.solved();
    assert_eq!(refused_at(&solving, summed), [Cause::NoChange]);
}

/// O11: a chain of conversions. `&Vec⟨u8⟩` passed to `&str` goes through
/// `as_slice` and then `utf8: &[u8] → &str`.
#[test]
fn a_class_goes_through_a_chain_of_conversions() {
    let mut text = Text::default();
    text.declare_slices();
    let shared = |ty: Ty| reference(Mutability::Shared, ty);
    text.solving.converts(Name::new("utf8"), shared(slice_of(scalar(Scalar::U8))), shared(of(Shape::Str)));
    let (bytes, []) = text.call([], vec_of(hole("T")), []);
    let lent = text.lend(Mutability::Shared, bytes);
    let (_, [shown]) = text.call([shared(of(Shape::Str))], unit(), [lent]);
    let solving = text.solved();
    assert_eq!(solving.changes().1, [(shown, vec![Name::new("as_slice"), Name::new("utf8")])].into());
    assert_eq!(solving.ty(bytes), Some(vec_of(scalar(Scalar::U8))), "the element is `u8` through both signatures");
    assert_eq!(solving.refusals(), []);
}

fn candidate<const N: usize>(parameters: [Ty; N], result: Ty) -> Candidate {
    Candidate {
        parameters: parameters.into(),
        result,
    }
}

/// The candidate each use is decided as.
fn chosen(solving: &Solving, at: ItemId) -> Option<usize> {
    let snapshot = solving.snapshot();
    snapshot.nodes.values().find_map(|seen| match &seen.decision.as_ref()?.kind {
        Kind::Use { chose } => chose.get(&at).copied(),
        _ => None,
    })
}

/// `let a; g(&a); k(&a);` with `g(&[u8])` and `k(&str)` (O19, O21): refused
/// at `a`.
#[test]
fn example_8_upper_bounds_that_give_no_one_head() {
    let mut text = Text::default();
    let a = text.solving.class();
    let (first, second) = (text.lend(Mutability::Shared, a), text.lend(Mutability::Shared, a));
    text.call([reference(Mutability::Shared, slice_of(scalar(Scalar::U8)))], unit(), [first]);
    text.call([reference(Mutability::Shared, of(Shape::Str))], unit(), [second]);
    let solving = text.solved();
    assert_eq!(solving.ty(a), None);
    assert_eq!(refused(&solving, a), [Cause::UndecidedClass]);
}

/// ```text
/// let mut x = 1u8;
/// let y = 2u8;
/// let p = &mut x;
/// let r = if c { p } else { &y };
/// touch(p);                // touch(&mut u8)
/// ```
/// (O1, O10): accepted; `r` is `&u8`, and `p` is `&mut u8`.
#[test]
fn example_25_a_value_that_meets_in_a_place_keeps_its_own_class() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let x = text.meeting([one]);
    let two = text.typed(Shape::Scalar(Scalar::U8));
    let y = text.meeting([two]);
    let of_x = text.lend(Mutability::Exclusive, x);
    let p = text.meeting([of_x]);
    let of_y = text.lend(Mutability::Shared, y);
    let branches = text.meeting([p, of_y]);
    let r = text.meeting([branches]);
    text.call([reference(Mutability::Exclusive, scalar(Scalar::U8))], unit(), [p]);
    let solving = text.solved();
    assert_eq!(solving.ty(r), Some(reference(Mutability::Shared, scalar(Scalar::U8))));
    assert_eq!(solving.ty(p), Some(reference(Mutability::Exclusive, scalar(Scalar::U8))));
    assert_eq!(solving.refusals(), []);
}

/// `let y = pick(0);` with `pick(i32) -> i32` and `pick(String) -> String`
/// (O14, O19): `y` is `i32`.
#[test]
fn example_18_a_literal_passed_to_overloaded_candidates() {
    let mut text = Text::default();
    let zero = text.integer();
    let candidates = [candidate([scalar(Scalar::I32)], scalar(Scalar::I32)), candidate([of(Shape::String)], of(Shape::String))];
    let (picked, _, used) = text.call_one_of(&candidates, [zero]);
    let y = text.meeting([picked]);
    let solving = text.solved();
    assert_eq!(solving.ty(zero), Some(scalar(Scalar::I32)));
    assert_eq!(solving.ty(y), Some(scalar(Scalar::I32)));
    assert_eq!(chosen(&solving, used), Some(0));
    assert_eq!(solving.refusals(), []);
}

/// `let y = pick(0);` with `pick(i32) -> i32` and `pick(u8) -> u8` (O17,
/// O21): refused at `0`, at `y` and at the use. Fallback, which would give
/// `i32`, does not reach the class of `0`, whose dimension is upper.
#[test]
fn example_19_two_candidates_in_one_domain() {
    let mut text = Text::default();
    let zero = text.integer();
    let candidates = [candidate([scalar(Scalar::I32)], scalar(Scalar::I32)), candidate([scalar(Scalar::U8)], scalar(Scalar::U8))];
    let (picked, _, used) = text.call_one_of(&candidates, [zero]);
    let y = text.meeting([picked]);
    let solving = text.solved();
    assert_eq!(solving.ty(zero), None);
    assert_eq!(solving.ty(y), None);
    assert_eq!(chosen(&solving, used), None);
    assert_eq!(refused(&solving, zero), [Cause::UndecidedClass]);
    assert_eq!(refused(&solving, y), [Cause::UndecidedClass]);
    assert!(refused_at(&solving, used).contains(&Cause::UndecidedClass));
}

/// `let y; take(y); pick2(0, y);` with `take(u8)`, `pick2(i32, i32)` and
/// `pick2(u8, u8)` (O19, O21): `y` and `0` are `u8`. `y` decides the use
/// before `0` is decided, and `0` is decided by the use.
#[test]
fn example_20_a_head_that_another_class_s_upper_bounds_settle() {
    let mut text = Text::default();
    let y = text.solving.class();
    text.call([scalar(Scalar::U8)], unit(), [y]);
    let zero = text.integer();
    let both = |scalar_of: Scalar| candidate([scalar(scalar_of), scalar(scalar_of)], unit());
    let (_, _, used) = text.call_one_of(&[both(Scalar::I32), both(Scalar::U8)], [zero, y]);
    let solving = text.solved();
    assert_eq!(solving.ty(y), Some(scalar(Scalar::U8)));
    assert_eq!(solving.ty(zero), Some(scalar(Scalar::U8)));
    assert_eq!(chosen(&solving, used), Some(1));
    assert_eq!(solving.refusals(), []);
}

/// `f(&mut a)` with `f(&mut A)` and `f(&A)` (`ANSWERS.md`, 후보에 닿는 순서):
/// both are reached, the first as it is and the second by the reborrow, and
/// the use is the first: exact comes before coercion.
#[test]
fn a_use_is_the_candidate_reached_first_in_the_order_exact_coercion_casting() {
    let mut text = Text::default();
    text.declare_slices();
    let a = || vec_of(scalar(Scalar::U8));
    let candidates = [
        candidate([reference(Mutability::Shared, a())], unit()),
        candidate([reference(Mutability::Exclusive, a())], unit()),
        candidate([reference(Mutability::Shared, slice_of(scalar(Scalar::U8)))], unit()),
    ];
    let (bytes, []) = text.call([], a(), []);
    let lent = text.lend(Mutability::Exclusive, bytes);
    let (_, [passed], used) = text.call_one_of(&candidates, [lent]);
    let solving = text.solved();
    assert_eq!(chosen(&solving, used), Some(1));
    assert_eq!(solving.changes(), ([].into(), [].into()), "it is reached as it is");
    assert!(refused_at(&solving, passed).is_empty());
    assert_eq!(solving.refusals(), []);

    // With no exact candidate, the coercion comes before the conversion.
    let mut text = Text::default();
    text.declare_slices();
    let (bytes, []) = text.call([], a(), []);
    let lent = text.lend(Mutability::Exclusive, bytes);
    let (_, [passed], used) = text.call_one_of(&[candidates[2].clone(), candidates[0].clone()], [lent]);
    let solving = text.solved();
    assert_eq!(chosen(&solving, used), Some(1));
    assert_eq!(solving.changes(), ([(Subtyping::Reborrow, BTreeSet::from([passed]))].into(), [].into()));
    assert_eq!(solving.refusals(), []);
}

/// `show(1u8)` with `show(String)` and `show(bool)` (O15, O22): no candidate
/// is reached, and the use is refused.
#[test]
fn a_use_whose_arguments_reach_no_candidate_is_refused() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let candidates = [candidate([of(Shape::String)], of(Shape::String)), candidate([scalar(Scalar::Bool)], scalar(Scalar::Bool))];
    let (shown, _, used) = text.call_one_of(&candidates, [one]);
    let solving = text.solved();
    assert_eq!(refused_at(&solving, used), [Cause::NoChange, Cause::UndecidedClass]);
    assert_eq!(solving.ty(shown), None);
    assert_eq!(solving.ty(one), Some(scalar(Scalar::U8)));
}

/// *Common part*: `push(&mut buf, 1u16)` with `push(&mut Vec⟨T⟩, T)` and
/// `push(&mut Vec⟨u8⟩, u8)`. The common part is `push(&mut Vec⟨?a⟩, ?a)`: the
/// constructors both write are kept, and where they differ by the same types
/// the class is one. `1u16` does not reach `u8`, so the use is the first.
#[test]
fn the_common_part_keeps_what_the_candidates_share() {
    let mut text = Text::default();
    let (new, []) = text.call([], vec_of(hole("T")), []);
    let buf = text.meeting([new]);
    let lent = text.lend(Mutability::Exclusive, buf);
    let one = text.typed(Shape::Scalar(Scalar::U16));
    let push = |element: Ty| candidate([reference(Mutability::Exclusive, vec_of(element.clone())), element], unit());
    let (_, _, used) = text.call_one_of(&[push(hole("T")), push(scalar(Scalar::U8))], [lent, one]);
    let solving = text.solved();
    assert_eq!(chosen(&solving, used), Some(0));
    assert_eq!(solving.ty(buf), Some(vec_of(scalar(Scalar::U16))));
    assert_eq!(solving.refusals(), []);
}

/// `take(parse(s));` with `take(u8)`, `parse(&str) -> u8` and `parse(&str) ->
/// String` (O15, O17): the candidates differ at the result alone. The class of
/// the result takes `u8` from the type it is passed to, of those the use gives
/// it, before the use is decided, and the use is the candidate whose result
/// type that is.
#[test]
fn a_use_is_decided_by_what_its_result_is_decided_as() {
    let mut text = Text::default();
    let s = text.typed(Shape::Str);
    let lent = text.lend(Mutability::Shared, s);
    let parse = |result: Ty| candidate([reference(Mutability::Shared, of(Shape::Str))], result);
    let (parsed, _, used) = text.call_one_of(&[parse(of(Shape::String)), parse(scalar(Scalar::U8))], [lent]);
    text.call([scalar(Scalar::U8)], unit(), [parsed]);
    let solving = text.solved();
    assert_eq!(chosen(&solving, used), Some(1));
    assert_eq!(solving.ty(parsed), Some(scalar(Scalar::U8)));
    assert_eq!(solving.refusals(), []);
}

/// `show(Some(0));` with `show(Option⟨i32⟩)` and `show(Option⟨String⟩)` (O9,
/// O14, O15): the candidates share `Option` and differ below it. The argument
/// reaches the common part `Option⟨?a⟩`, its payload corresponds to `?a`, and
/// is given what each candidate writes there: `0` takes `i32`, the one in its
/// domain, and the use is the candidate that writes `i32` there.
#[test]
fn a_use_is_decided_by_a_part_below_what_its_candidates_share() {
    let mut text = Text::default();
    let zero = text.integer();
    let some = text.typed(Shape::Option(Some(zero)));
    let show = |payload: Ty| candidate([of(Shape::Option(payload))], unit());
    let (_, _, used) = text.call_one_of(&[show(of(Shape::String)), show(scalar(Scalar::I32))], [some]);
    let solving = text.solved();
    assert_eq!(solving.ty(zero), Some(scalar(Scalar::I32)));
    assert_eq!(chosen(&solving, used), Some(1));
    assert_eq!(solving.refusals(), []);
}

/// `show(Some(true));` with the same candidates (O15, O22): the payload is
/// decided by what enters it, and is what neither candidate writes.
#[test]
fn a_use_no_candidate_writes_a_part_of_is_refused() {
    let mut text = Text::default();
    let truth = text.typed(Shape::Scalar(Scalar::Bool));
    let some = text.typed(Shape::Option(Some(truth)));
    let show = |payload: Ty| candidate([of(Shape::Option(payload))], unit());
    let (_, _, used) = text.call_one_of(&[show(of(Shape::String)), show(scalar(Scalar::I32))], [some]);
    let solving = text.solved();
    assert_eq!(chosen(&solving, used), None);
    assert!(refused_at(&solving, used).contains(&Cause::NoChange));
}

/// `f(&mut a, &b)` with `f(&mut A, &[u8])` and `f(&A, &Vec⟨u8⟩)` (`ANSWERS.md`):
/// the first argument reaches the first candidate first, and the second the
/// second. Neither is the use: what is ambiguous is refused.
#[test]
fn a_use_each_argument_reaches_another_candidate_first_is_refused() {
    let mut text = Text::default();
    text.declare_slices();
    let a = || vec_of(scalar(Scalar::U8));
    let shared = |ty: Ty| reference(Mutability::Shared, ty);
    let candidates = [
        candidate([reference(Mutability::Exclusive, a()), shared(slice_of(scalar(Scalar::U8)))], unit()),
        candidate([shared(a()), shared(a())], unit()),
    ];
    let (first, []) = text.call([], a(), []);
    let (second, []) = text.call([], a(), []);
    let (of_first, of_second) = (text.lend(Mutability::Exclusive, first), text.lend(Mutability::Shared, second));
    let (_, _, used) = text.call_one_of(&candidates, [of_first, of_second]);
    let solving = text.solved();
    assert_eq!(chosen(&solving, used), None);
    // The use, and each class its common part puts where the candidates differ.
    assert_eq!(refused_at(&solving, used), [Cause::UndecidedClass; 3]);
}

/// `a.f()` with `f(&mut A)` and `f(&A)` (*Adjustments*; `ANSWERS.md`): no
/// candidate takes the head of the receiver as written, and one takes a
/// `&mut`, so the call is `f(&mut a)`.
#[test]
fn a_receiver_is_passed_as_the_first_of_itself_its_mut_and_its_ref_whose_head_a_candidate_takes() {
    let a = || vec_of(scalar(Scalar::U8));
    let exclusive = || candidate([reference(Mutability::Exclusive, a())], unit());
    let shared = || candidate([reference(Mutability::Shared, a())], scalar(Scalar::U64));
    let owned = || candidate([a()], of(Shape::String));
    let taken = |candidates: &[Candidate]| {
        let mut text = Text::default();
        let (receiver, []) = text.call([], a(), []);
        let (result, _, at) = text.call_on(receiver, candidates, []);
        let solving = text.solved();
        assert_eq!(solving.refusals(), []);
        (solving.adjustments().get(&at).cloned(), solving.ty(result))
    };
    // Owned, mut, ref.
    assert_eq!(taken(&[exclusive(), shared(), owned()]), (None, Some(of(Shape::String))));
    assert_eq!(taken(&[shared(), exclusive()]), (Some(vec![Adjustment::ReceiverAutoref(Mutability::Exclusive)]), Some(unit())));
    assert_eq!(taken(&[shared()]), (Some(vec![Adjustment::ReceiverAutoref(Mutability::Shared)]), Some(scalar(Scalar::U64))));
}

/// A call whose adjustment is taken is the call that writes it out: `a.f(1)`
/// is solved as `f(&mut a, 1)` written so is (`ANSWERS.md`).
#[test]
fn a_call_adjusted_is_solved_as_the_call_that_writes_the_adjustment_out() {
    let solve = |on_receiver: bool| {
        let mut text = Text::default();
        let (new, []) = text.call([], vec_of(hole("T")), []);
        let a = text.meeting([new]);
        let one = text.integer();
        let exclusive = |element: Ty| reference(Mutability::Exclusive, vec_of(element));
        let candidates = [
            candidate([exclusive(scalar(Scalar::U8)), scalar(Scalar::U8)], unit()),
            candidate([exclusive(of(Shape::String)), of(Shape::String)], scalar(Scalar::Bool)),
        ];
        let result = match on_receiver {
            true => text.call_on(a, &candidates, [one]).0,
            false => {
                let lent = text.lend(Mutability::Exclusive, a);
                text.call_one_of(&candidates, [lent, one]).0
            }
        };
        let solving = text.solved();
        (solving.ty(a), solving.ty(one), solving.ty(result), solving.refusals().len())
    };
    assert_eq!(solve(true), (Some(vec_of(scalar(Scalar::U8))), Some(scalar(Scalar::U8)), Some(unit()), 0));
    assert_eq!(solve(false), solve(true));
}

/// The adjustment is taken by heads alone, before how a candidate is reached
/// is looked at (`ANSWERS.md`): `a.f()` with `f(Boxed⟨u8⟩)`, `f(&mut Vec⟨u8⟩)`
/// and the conversion `boxed: Vec⟨T⟩ → Boxed⟨T⟩`. The receiver as written
/// would reach the first through the conversion, but no candidate takes a
/// `Vec`, and one takes a `&mut`: the call is `f(&mut a)`.
#[test]
fn a_receiver_is_not_passed_as_written_where_no_candidate_takes_its_head() {
    let mut text = Text::default();
    let boxed = |element: Ty| of(Shape::Extern(Name::new("Boxed"), vec![element], None));
    text.solving.converts(Name::new("boxed"), vec_of(hole("T")), boxed(hole("T")));
    let (a, []) = text.call([], vec_of(scalar(Scalar::U8)), []);
    let candidates = [
        candidate([boxed(scalar(Scalar::U8))], unit()),
        candidate([reference(Mutability::Exclusive, vec_of(scalar(Scalar::U8)))], scalar(Scalar::Bool)),
    ];
    let (result, _, at) = text.call_on(a, &candidates, []);
    let solving = text.solved();
    assert_eq!(solving.adjustments().get(&at), Some(&vec![Adjustment::ReceiverAutoref(Mutability::Exclusive)]));
    assert_eq!(solving.ty(result), Some(scalar(Scalar::Bool)));
    assert_eq!(solving.changes().1, [].into());
    assert_eq!(solving.refusals(), []);
}

/// What the receiver passed points to is not looked at either: `a.f()` with
/// `a` a `Vec⟨u8⟩`, `f(&mut String)` and `f(&Vec⟨u8⟩)`. A candidate takes a
/// `&mut`, so the call is `f(&mut a)`, which reaches the second by the
/// reborrow, as that call written out does.
#[test]
fn a_receiver_is_lent_as_a_candidate_takes_a_reference_whatever_its_target() {
    let mut text = Text::default();
    let (a, []) = text.call([], vec_of(scalar(Scalar::U8)), []);
    let candidates = [
        candidate([reference(Mutability::Exclusive, of(Shape::String))], unit()),
        candidate([reference(Mutability::Shared, vec_of(scalar(Scalar::U8)))], scalar(Scalar::Bool)),
    ];
    let (result, of_receiver, at) = text.call_on(a, &candidates, []);
    let solving = text.solved();
    assert_eq!(solving.adjustments().get(&at), Some(&vec![Adjustment::ReceiverAutoref(Mutability::Exclusive)]));
    assert_eq!(solving.ty(result), Some(scalar(Scalar::Bool)));
    assert_eq!(solving.changes().0, [(Subtyping::Reborrow, BTreeSet::from([of_receiver]))].into());
    assert_eq!(solving.refusals(), []);
}

/// A head is the same as another where the two join as one: `o.f()` with `o`
/// a `{a: u8, b: u8}` and `f({a: u8})` is `f(o)`, which drops a field at the
/// boundary. And `s.len()` with `s` a `[u8; 3]` and `len(&[u8])` is `len(&s)`,
/// whose target goes from an array to a slice there.
#[test]
fn a_receiver_passed_goes_to_its_parameter_by_the_change_the_call_written_out_takes() {
    let u8_ty = || scalar(Scalar::U8);
    let mut text = Text::default();
    let (o, []) = text.call([], fields([("a", u8_ty()), ("b", u8_ty())]), []);
    let (_, of_o, dropped) = text.call_on(o, &[candidate([fields([("a", u8_ty())])], unit())], []);
    let (s, []) = text.call([], of(Shape::Array(3, u8_ty())), []);
    let (_, of_s, unsized_at) = text.call_on(s, &[candidate([reference(Mutability::Shared, slice_of(u8_ty()))], unit())], []);
    let solving = text.solved();
    let adjustments = solving.adjustments();
    assert_eq!(adjustments.get(&dropped), None);
    assert_eq!(adjustments.get(&unsized_at), Some(&vec![Adjustment::ReceiverAutoref(Mutability::Shared)]));
    let coerced = solving.changes().0;
    assert_eq!(coerced.get(&Subtyping::DropFields), Some(&BTreeSet::from([of_o])));
    assert_eq!(coerced.get(&Subtyping::Unsize), Some(&BTreeSet::from([of_s])));
    assert_eq!(solving.refusals(), []);
}

/// A receiver that is a reference (*Adjustments*, O23): `r.len()` with `r` a
/// `&mut Vec⟨u8⟩` and `len(&Vec⟨u8⟩)`. Neither it nor its `&mut`, which is a
/// `&mut` too, has the head `len` takes, and its `&` has. With `r` a
/// `&Vec⟨u8⟩` and `push(&mut Vec⟨u8⟩)` neither it, its `&mut` nor its `&`
/// has, as a lend of a shared reference is shared.
#[test]
fn a_receiver_that_is_a_reference_is_lent_as_a_lend_of_it_is() {
    let a = || vec_of(scalar(Scalar::U8));
    let called = |held: Mutability, parameter: Mutability| {
        let mut text = Text::default();
        let (owned, []) = text.call([], a(), []);
        let r = text.lend(held, owned);
        let (_, of_receiver, at) = text.call_on(r, &[candidate([reference(parameter, a())], unit())], []);
        let solving = text.solved();
        (solving.adjustments().get(&at).cloned(), refused_at(&solving, of_receiver))
    };
    assert_eq!(called(Mutability::Exclusive, Mutability::Shared), (Some(vec![Adjustment::ReceiverAutoref(Mutability::Shared)]), vec![]));
    assert_eq!(called(Mutability::Shared, Mutability::Shared), (None, vec![]));
    assert_eq!(called(Mutability::Shared, Mutability::Exclusive), (None, vec![Cause::NoChange]));
}

/// `@count = 0;` with `@count` a `u8` (O2, O13): what is committed into a
/// context is passed to its context type, as an argument to a parameter.
#[test]
fn what_is_committed_into_a_context_reaches_its_context_type() {
    let mut text = Text::default();
    let zero = text.integer();
    let at = text.at();
    text.solving.commits(zero, &scalar(Scalar::U8), at);
    let one = text.typed(Shape::Scalar(Scalar::U16));
    let refused_there = text.at();
    text.solving.commits(one, &scalar(Scalar::U8), refused_there);
    let solving = text.solved();
    assert_eq!(solving.ty(zero), Some(scalar(Scalar::U8)));
    assert_eq!(refused_at(&solving, refused_there), [Cause::NoChange]);
    assert_eq!(solving.refusals().len(), 1);
}

/// `let v = @buffer; consume(v); fill(&mut @buffer);` with `@buffer` a
/// `Vec⟨u8⟩`, `consume(Vec⟨u8⟩)` and `fill(&mut Vec⟨T⟩)` (O13): a context is
/// read and lent as the place it is, and each use of it makes its type anew.
#[test]
fn a_context_is_read_and_lent_as_the_place_it_is() {
    let mut text = Text::default();
    let buffer = || vec_of(scalar(Scalar::U8));
    let (first, second) = (text.at(), text.at());
    let read = text.solving.context(&buffer(), first);
    let v = text.meeting([read]);
    text.call([buffer()], unit(), [v]);
    let place = text.solving.context(&buffer(), second);
    let lent = text.lend(Mutability::Exclusive, place);
    text.call([reference(Mutability::Exclusive, vec_of(hole("T")))], unit(), [lent]);
    let solving = text.solved();
    assert_ne!(number(&solving, read), number(&solving, place));
    assert_eq!(solving.ty(v), Some(buffer()));
    assert_eq!(solving.ty(lent), Some(reference(Mutability::Exclusive, buffer())));
    assert_eq!(solving.refusals(), []);
}

/// *Consequences*, "a context type never changes": `let r = &mut @count; *r =
/// 0; *r = 1u16;` with `@count` a `u8`. What is written through the lend is a
/// lower bound of the context's class: `0` takes `u8` from it, and `1u16` does
/// not enter it. The class keeps the head the host gives.
#[test]
fn a_context_type_never_changes() {
    let mut text = Text::default();
    let at = text.at();
    let count = text.solving.context(&scalar(Scalar::U8), at);
    let r = text.lend(Mutability::Exclusive, count);
    let at = text.at();
    let target = text.solving.derefs(r, at);
    let zero = text.integer();
    let at = text.at();
    text.solving.enters(zero, target, at);
    let one = text.typed(Shape::Scalar(Scalar::U16));
    let at = text.at();
    text.solving.enters(one, target, at);
    let solving = text.solved();
    assert_eq!(number(&solving, target), number(&solving, count));
    assert_eq!(solving.ty(zero), Some(scalar(Scalar::U8)));
    assert_eq!(refused(&solving, count), [Cause::Mismatch]);
    let decided = solving.snapshot().node(count.index()).decision.clone().expect("the context's class is decided");
    let heads = decided.heads().expect("it is a class");
    assert!(heads.contains_key(&Shape::Scalar(Scalar::U8)), "the head the host gives is kept");
}

/// *Transparency*: a context type has no hole, and holds neither a reference
/// nor a function.
#[test]
fn a_type_with_a_hole_or_a_reference_is_no_context_type() {
    for ty in [hole("T"), vec_of(hole("T")), reference(Mutability::Shared, scalar(Scalar::U8)), vec_of(reference(Mutability::Shared, of(Shape::Str)))] {
        let refused = std::panic::catch_unwind(|| {
            let mut text = Text::default();
            let at = text.at();
            text.solving.context(&ty, at);
        });
        assert!(refused.is_err(), "{ty:?} is no context type");
    }
}

/// `let p; p = &root; p.next`, with the projection recorded before the lend
/// and after it: whether `p` is borrowed is told by the lend, whose reference
/// enters `p`, so what tells it of `p` waits on the lend in either order.
#[test]
fn whether_a_class_is_borrowed_waits_on_a_lend_that_enters_it() {
    let solve = |lend_first: bool| {
        let mut text = Text::default();
        let one = text.typed(Shape::Scalar(Scalar::U8));
        let root = text.object([("next", Some(one))]);
        let p = text.solving.class();
        let record_lend = |text: &mut Text| {
            let lent = text.lend(Mutability::Shared, root);
            let at = text.at();
            text.solving.enters(lent, p, at);
        };
        let next = match lend_first {
            true => {
                record_lend(&mut text);
                text.field(p, "next").0
            }
            false => {
                let next = text.field(p, "next").0;
                record_lend(&mut text);
                next
            }
        };
        let solving = text.solved();
        (solving.ty(next), solving.adjustments().len(), solving.refusals())
    };
    assert_eq!(solve(true), (Some(scalar(Scalar::U8)), 1, vec![]));
    assert_eq!(solve(false), solve(true));
}

/// `f(a, n)` with `f(Vec⟨T⟩, T) -> T`, `a` a `Vec⟨u8⟩` and `n` what a `return`
/// gives, where `a` and `n` also meet in one `if` (O9): the hole `T` is one
/// class with the element of `a` once `a` reaches `Vec⟨T⟩`, and is decided only
/// then, though it is decided with what gives it that.
#[test]
fn a_hole_is_decided_once_the_argument_that_reaches_its_type_has_reached_it() {
    let mut text = Text::default();
    let (a, []) = text.call([], vec_of(scalar(Scalar::U8)), []);
    let n = text.typed(Shape::Never);
    let (result, _) = text.call([vec_of(hole("T")), hole("T")], hole("T"), [a, n]);
    text.meeting([a, n]);
    let solving = text.solved();
    assert_eq!(solving.ty(result), Some(scalar(Scalar::U8)));
    assert_eq!(solving.ty(a), Some(vec_of(scalar(Scalar::U8))));
    assert_eq!(solving.refusals(), []);
}

/// Two classes decided apart and then made one have every head they were
/// decided as, and a class of several heads is refused by them (O22): `x =
/// &true; y = id(x); want(y); x = &false;` with `id(T) -> T` and `id(&u8) ->
/// &u8`, and `want(&u16)`.
#[test]
fn a_class_decided_as_several_heads_is_refused() {
    let mut text = Text::default();
    let truth = text.typed(Shape::Scalar(Scalar::Bool));
    let of_truth = text.lend(Mutability::Shared, truth);
    let x = text.meeting([of_truth]);
    let shared = |ty: Ty| reference(Mutability::Shared, ty);
    let id = [candidate([hole("T")], hole("T")), candidate([shared(scalar(Scalar::U8))], shared(scalar(Scalar::U8)))];
    let (y, _, _) = text.call_one_of(&id, [x]);
    text.call([shared(scalar(Scalar::U16))], unit(), [y]);
    let falsity = text.typed(Shape::Scalar(Scalar::Bool));
    let of_falsity = text.lend(Mutability::Shared, falsity);
    let at = text.at();
    text.solving.enters(of_falsity, x, at);
    let solving = text.solved();
    let snapshot = solving.snapshot();
    let several = snapshot.nodes.iter().filter(|(_, seen)| seen.decision.as_ref().and_then(Decision::heads).is_some_and(|heads| heads.len() > 1));
    for (class, _) in several {
        let causes: Vec<Cause> = solving.refusals().into_iter().filter(|refusal| refusal.class == *class).map(|refusal| refusal.cause).collect();
        assert!(causes.contains(&Cause::Mismatch), "class {class} has several heads and is refused by {causes:?}");
    }
    assert!(!solving.refusals().is_empty());
}

/// One statement of a program whose statements name only its variables, each
/// by its place: so the statements can be recorded in any order.
#[derive(Clone)]
enum Statement {
    /// `v = <a type the text writes>`, each part a variable or none.
    Writes(usize, Shape<Option<usize>>),
    /// `v = <an integer literal with no suffix>`.
    Integer(usize),
    /// `place = value`.
    Meets(usize, usize),
    /// `into = &operand` or `&mut operand`.
    Lends(Mutability, usize, usize),
    /// `into = operand.field`.
    Reads(usize, &'static str, usize),
    /// `operand.field = value`.
    Stores(usize, &'static str, usize),
    /// `into = operand as _`.
    TakenAs(usize, usize),
    /// `into = name(arguments)`, of the candidates.
    Calls(Vec<Candidate>, Vec<usize>, Option<usize>),
    /// `into = receiver.name(arguments)`.
    CallsOn(usize, Vec<Candidate>, Vec<usize>, Option<usize>),
}

/// What a program comes to: the type of each variable, and the causes it is
/// refused by, in order.
type Outcome = (Vec<Option<Ty>>, Vec<Cause>);

/// A program by what it shows, its number of variables and its statements,
/// with the type some of its variables come to.
type Program = (&'static str, usize, Vec<Statement>, Vec<(usize, Option<Ty>)>);

/// Records the statements in the order given over `variables` variables, with
/// the slice conversions declared, and solves.
fn outcome(variables: usize, statements: &[&Statement]) -> Outcome {
    let mut text = Text::default();
    text.declare_slices();
    let classes: Vec<Class> = (0..variables).map(|_| text.solving.class()).collect();
    for statement in statements {
        let into = |text: &mut Text, value: Class, into: &Option<usize>| {
            if let Some(into) = into {
                let at = text.at();
                text.solving.enters(value, classes[*into], at);
            }
        };
        match statement {
            Statement::Writes(variable, shape) => {
                let written = text.typed(shape.map(|part| part.map(|part| classes[part])));
                into(&mut text, written, &Some(*variable));
            }
            Statement::Integer(variable) => {
                let literal = text.integer();
                into(&mut text, literal, &Some(*variable));
            }
            Statement::Meets(place, value) => into(&mut text, classes[*value], &Some(*place)),
            Statement::Lends(mutability, operand, variable) => {
                let lent = text.lend(*mutability, classes[*operand]);
                into(&mut text, lent, &Some(*variable));
            }
            Statement::Reads(operand, field, variable) => {
                let read = text.field(classes[*operand], field).0;
                into(&mut text, read, &Some(*variable));
            }
            Statement::Stores(operand, field, value) => {
                let stored = text.field(classes[*operand], field).0;
                let at = text.at();
                text.solving.enters(classes[*value], stored, at);
            }
            Statement::TakenAs(operand, variable) => {
                let taken = text.taken_as(classes[*operand]);
                into(&mut text, taken, &Some(*variable));
            }
            Statement::Calls(candidates, arguments, variable) => {
                let passed: Vec<(Class, ItemId)> = arguments.iter().map(|argument| (classes[*argument], text.at())).collect();
                let at = text.at();
                let result = text.solving.uses_one_of(candidates, &passed, at);
                into(&mut text, result, variable);
            }
            Statement::CallsOn(receiver, candidates, arguments, variable) => {
                let passed: Vec<(Class, ItemId)> = arguments.iter().map(|argument| (classes[*argument], text.at())).collect();
                let (of_receiver, at) = (text.at(), text.at());
                let result = text.solving.calls_on((classes[*receiver], of_receiver), candidates, &passed, at);
                into(&mut text, result, variable);
            }
        }
    }
    let solving = text.solved();
    let mut causes: Vec<Cause> = solving.refusals().into_iter().map(|refusal| refusal.cause).collect();
    causes.sort();
    (classes.iter().map(|class| solving.ty(*class)).collect(), causes)
}

/// Every order of the places `0..count`.
fn orders(count: usize) -> Vec<Vec<usize>> {
    fn of(rest: &[usize]) -> Vec<Vec<usize>> {
        if rest.is_empty() {
            return vec![Vec::new()];
        }
        let mut found = Vec::new();
        for first in rest {
            let others: Vec<usize> = rest.iter().copied().filter(|other| other != first).collect();
            for mut order in of(&others) {
                order.insert(0, *first);
                found.push(order);
            }
        }
        found
    }
    of(&(0..count).collect::<Vec<usize>>())
}

/// Solving records every constraint as soon as it is given, and its outcome
/// does not depend on the order (O18): each program below comes to the same
/// types and the same refusals in whatever order its statements are recorded.
#[test]
fn a_program_comes_to_the_same_in_whatever_order_its_statements_are_recorded() {
    use Statement::{Calls, CallsOn, Integer, Lends, Meets, Reads, Stores, TakenAs, Writes};
    let u8_ty = || scalar(Scalar::U8);
    let shared = |ty: Ty| reference(Mutability::Shared, ty);
    let exclusive = |ty: Ty| reference(Mutability::Exclusive, ty);
    let object = |fields: &[(&str, Option<usize>)]| Shape::Object(fields.iter().map(|(field, part)| (Name::new(*field), *part)).collect());
    let one = |parameters: Vec<Ty>, result: Ty| vec![Candidate { parameters, result }];
    let both = |of: Scalar| Candidate {
        parameters: vec![scalar(of), scalar(of)],
        result: unit(),
    };
    let programs: Vec<Program> = vec![
        (
            "a literal and a u32 in one if",
            4,
            vec![Writes(0, Shape::Scalar(Scalar::U32)), Integer(1), Meets(2, 0), Meets(2, 1), Meets(3, 2)],
            vec![(1, Some(scalar(Scalar::U32))), (3, Some(scalar(Scalar::U32)))],
        ),
        (
            "a projection of a class a lend enters",
            4,
            vec![Writes(3, Shape::Scalar(Scalar::U8)), Writes(0, object(&[("next", Some(3))])), Lends(Mutability::Shared, 0, 1), Reads(1, "next", 2)],
            vec![(2, Some(u8_ty()))],
        ),
        (
            "the targets of two lends that meet",
            3,
            vec![Writes(0, Shape::Scalar(Scalar::U8)), Integer(1), Lends(Mutability::Shared, 0, 2), Lends(Mutability::Shared, 1, 2)],
            vec![(1, Some(u8_ty())), (2, Some(shared(u8_ty())))],
        ),
        (
            "a part a boundary decides",
            2,
            vec![
                Calls(one(vec![], vec_of(hole("T"))), vec![], Some(0)),
                Lends(Mutability::Exclusive, 0, 1),
                Calls(one(vec![exclusive(vec_of(u8_ty()))], unit()), vec![1], None),
            ],
            vec![(0, Some(vec_of(u8_ty())))],
        ),
        (
            "a boundary does not change what enters a part",
            3,
            vec![
                Calls(one(vec![], vec_of(hole("T"))), vec![], Some(0)),
                Lends(Mutability::Exclusive, 0, 1),
                Writes(2, Shape::Scalar(Scalar::U16)),
                Calls(one(vec![exclusive(vec_of(hole("T"))), hole("T")], unit()), vec![1, 2], None),
                Calls(one(vec![vec_of(u8_ty())], unit()), vec![0], None),
            ],
            vec![(0, Some(vec_of(scalar(Scalar::U16))))],
        ),
        (
            "a head that another class's upper bounds settle",
            2,
            vec![Calls(one(vec![u8_ty()], unit()), vec![0], None), Integer(1), Calls(vec![both(Scalar::I32), both(Scalar::U8)], vec![1, 0], None)],
            vec![(0, Some(u8_ty())), (1, Some(u8_ty()))],
        ),
        (
            "a field written through a reference",
            4,
            vec![Writes(0, object(&[("f", None)])), Lends(Mutability::Exclusive, 0, 1), Writes(3, Shape::Scalar(Scalar::U8)), Stores(1, "f", 3)],
            vec![(0, Some(fields([("f", u8_ty())])))],
        ),
        (
            "a call on a receiver",
            3,
            vec![
                Calls(one(vec![], vec_of(hole("T"))), vec![], Some(0)),
                Integer(1),
                CallsOn(0, one(vec![exclusive(vec_of(u8_ty())), u8_ty()], scalar(Scalar::Bool)), vec![1], Some(2)),
            ],
            vec![(0, Some(vec_of(u8_ty()))), (1, Some(u8_ty())), (2, Some(scalar(Scalar::Bool)))],
        ),
        (
            "what is taken as",
            4,
            vec![
                Lends(Mutability::Shared, 0, 1),
                Lends(Mutability::Shared, 0, 2),
                TakenAs(2, 3),
                Calls(one(vec![shared(slice_of(u8_ty()))], unit()), vec![1], None),
                Calls(one(vec![shared(vec_of(u8_ty()))], unit()), vec![3], None),
            ],
            vec![(0, Some(vec_of(u8_ty())))],
        ),
    ];
    for (name, variables, statements, expected) in &programs {
        let written: Vec<&Statement> = statements.iter().collect();
        let as_written = outcome(*variables, &written);
        for (variable, ty) in expected {
            assert_eq!(&as_written.0[*variable], ty, "{name}: variable {variable}, as written");
        }
        for order in orders(statements.len()) {
            let ordered: Vec<&Statement> = order.iter().map(|place| &statements[*place]).collect();
            assert_eq!(outcome(*variables, &ordered), as_written, "{name}: in the order {order:?}");
        }
    }
}

/// A node is of one kind from where it is made: what is recorded of a class is
/// joined into nothing recorded of what is no class.
#[test]
#[should_panic(expected = "nodes of two kinds are made one")]
fn what_is_recorded_of_two_kinds_is_not_made_one() {
    let mut of_class = Record::Class(Constraints::default());
    of_class.join(Record::Holding([].into()));
}

/// `f(&mut a, b)` with `f(&mut A, i32)` and `f(&A, u8)`, where nothing tells
/// what `b` is: the first argument reaches the first candidate first, and the
/// second, which has no head, tells nothing and never will. The use is the one
/// candidate each argument reaches first once every argument has told (O15),
/// so it is not decided, whichever of the use and `b` is found so first.
#[test]
fn a_use_is_not_decided_by_how_it_is_reached_while_an_argument_has_no_head() {
    let mut text = Text::default();
    let a = || vec_of(scalar(Scalar::U8));
    let candidates = [
        candidate([reference(Mutability::Exclusive, a()), scalar(Scalar::I32)], unit()),
        candidate([reference(Mutability::Shared, a()), scalar(Scalar::U8)], unit()),
    ];
    let (first, []) = text.call([], a(), []);
    let of_first = text.lend(Mutability::Exclusive, first);
    let b = text.solving.class();
    let (_, _, used) = text.call_one_of(&candidates, [of_first, b]);
    let solving = text.solved();
    assert_eq!(chosen(&solving, used), None);
    assert_eq!(solving.ty(b), None);
    assert_eq!(refused(&solving, b), [Cause::UndecidedClass]);
    assert!(refused_at(&solving, used).contains(&Cause::UndecidedClass));
}

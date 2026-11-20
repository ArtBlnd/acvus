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

fn refused(solving: &Solving, class: Class) -> Vec<Cause> {
    let decision = solving.snapshot().node(class.index()).decision.clone().expect("solving decides every class");
    decision.refused.into_keys().collect()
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

/// The payload both branches of example 2 have is one class, whichever names
/// it: what the text writes names it at `Some(1u8)`, and deciding names it at
/// `None`.
#[test]
fn the_parts_of_one_key_of_a_class_and_its_lower_bounds_are_one_class() {
    let mut text = Text::default();
    let one = text.typed(Shape::Scalar(Scalar::U8));
    let some_one = text.typed(Shape::Option(Some(one)));
    let none = text.typed(Shape::Option(None));
    let branches = text.meeting([some_one, none]);
    let solving = text.solved();
    let snapshot = solving.snapshot();
    let payload = |class: Class| {
        let root = snapshot.node(class.index()).ids[0];
        let edge = snapshot.edges.iter().find(|edge| edge.source == root && edge.key == Some(some()));
        snapshot.node(edge.expect("an `Option` has a payload").target).ids[0]
    };
    assert_eq!(payload(none), snapshot.node(one.index()).ids[0]);
    assert_eq!(payload(branches), snapshot.node(one.index()).ids[0]);
}

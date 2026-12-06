//! The constant domain: bottom, one known value, or top; height 3, so its
//! widening is its join, stated. Abstract operations compute as the language
//! does (operators §1): an operation that would trap or overflow on the
//! known operands is top, since the trap is the run's and an overflow is
//! undefined, and neither is a value.

use std::cmp::Ordering;

use acvus_ast::Literal;

use crate::ir::{BinOp, UnaryOp};
use crate::passes::domain::{
    Arithmetic, Comparison, JoinSemiLattice, Operation, Scalar, ValueDomain, Widen, not_an_operation,
};
use crate::ty::{CastTy, IntTy};

#[derive(Debug, Clone, PartialEq)]
pub enum Constant {
    Bottom,
    Known(acvus_ast::Literal),
    Top,
}

/// Whether two literals spell one value of the language. An `f64` is its
/// bits, so `0.0` and `-0.0` are two values and a `NaN` is itself; the
/// suffix of an integer and the byte form of a byte string are the
/// literal's type, not its value.
fn same_value(a: &Literal, b: &Literal) -> bool {
    match (a.desugared(), b.desugared()) {
        (Literal::Float(x), Literal::Float(y)) => x.to_bits() == y.to_bits(),
        (Literal::List(xs), Literal::List(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(&ys).all(|(x, y)| same_value(x, y))
        }
        (a, b) => a == b,
    }
}

impl JoinSemiLattice for Constant {
    fn bottom() -> Self {
        Constant::Bottom
    }

    fn join(&mut self, other: &Self) -> bool {
        let next = match (&*self, other) {
            (_, Constant::Bottom) | (Constant::Top, _) => return false,
            (Constant::Known(a), Constant::Known(b)) if same_value(a, b) => return false,
            (Constant::Bottom, _) => other.clone(),
            (Constant::Known(_), Constant::Known(_) | Constant::Top) => Constant::Top,
        };
        *self = next;
        true
    }

    fn le(&self, other: &Self) -> bool {
        match (self, other) {
            (Constant::Bottom, _) | (_, Constant::Top) => true,
            (Constant::Known(a), Constant::Known(b)) => same_value(a, b),
            (Constant::Known(_) | Constant::Top, Constant::Bottom) | (Constant::Top, Constant::Known(_)) => false,
        }
    }
}

/// The lattice has height three, so every ascending chain is finite and
/// the widening is the join.
impl Widen for Constant {
    fn widen(&mut self, next: &Self) -> bool {
        self.join(next)
    }
}

pub struct ConstantDomain;

impl ValueDomain for ConstantDomain {
    type Value = Constant;

    fn top(&self) -> Constant {
        Constant::Top
    }

    fn constant(&self, literal: &Literal, ty: CastTy) -> Constant {
        Constant::Known(Scalar::of(literal, ty).literal())
    }

    fn binary(&self, op: BinOp, ty: CastTy, left: &Constant, right: &Constant) -> Constant {
        match (left, right) {
            (Constant::Bottom, _) | (_, Constant::Bottom) => Constant::Bottom,
            (Constant::Top, _) | (_, Constant::Top) => Constant::Top,
            (Constant::Known(left), Constant::Known(right)) => {
                let right = match op {
                    BinOp::Shl | BinOp::Shr => Scalar::amount(right),
                    _ => Scalar::of(right, ty),
                };
                outcome(binary(op, ty, Scalar::of(left, ty), right))
            }
        }
    }

    fn unary(&self, op: UnaryOp, ty: CastTy, operand: &Constant) -> Constant {
        match operand {
            Constant::Bottom => Constant::Bottom,
            Constant::Top => Constant::Top,
            Constant::Known(operand) => outcome(unary(op, ty, Scalar::of(operand, ty))),
        }
    }

    fn cast(&self, from: CastTy, to: CastTy, operand: &Constant) -> Constant {
        match operand {
            Constant::Bottom => Constant::Bottom,
            Constant::Top => Constant::Top,
            Constant::Known(operand) => Constant::Known(cast(from, to, Scalar::of(operand, from)).literal()),
        }
    }
}

/// What an operation on known operands gives: its value, a trap, which
/// belongs to the run, or an overflow, which is undefined (undefined
/// behaviour §2). Neither of the last two is a value.
enum Computed {
    Value(Scalar),
    Traps,
    Overflows,
}

fn outcome(computed: Computed) -> Constant {
    match computed {
        Computed::Value(value) => Constant::Known(value.literal()),
        Computed::Traps | Computed::Overflows => Constant::Top,
    }
}

/// The exact result where it fits `width`, else the overflow.
fn fitting(exact: Option<i128>, width: IntTy) -> Computed {
    match exact.filter(|n| width.holds(*n)) {
        Some(n) => Computed::Value(Scalar::Int(n)),
        None => Computed::Overflows,
    }
}

/// A left shift's result: the bits past `width` discarded, read at
/// `width`'s signedness, as Rust's `<<`. `n` is congruent to the exact
/// result modulo `2^128`, which `2^bits` divides.
fn truncated(n: i128, width: IntTy) -> Computed {
    Computed::Value(Scalar::Int(width.read(n as u64)))
}

/// A shift's amount, where it is below the width; a negative amount or
/// one of the width or more overflows.
fn amount_within(amount: i128, width: IntTy) -> Option<u32> {
    u32::try_from(amount).ok().filter(|amount| *amount < width.bits())
}

/// `left op right` at `ty`, as the language computes it (operators §1-2,
/// §4).
fn binary(op: BinOp, ty: CastTy, left: Scalar, right: Scalar) -> Computed {
    let value = Computed::Value;
    let arithmetic = match Operation::of(op) {
        Operation::Compare(comparison) => return value(Scalar::Bool(compare(comparison, ty, left, right))),
        Operation::Compute(arithmetic) => arithmetic,
    };
    match (left, right) {
        (Scalar::Int(a), Scalar::Int(b)) => {
            let CastTy::Int(width) = ty else { not_an_operation(op, ty) };
            match arithmetic {
                Arithmetic::Add => fitting(a.checked_add(b), width),
                Arithmetic::Sub => fitting(a.checked_sub(b), width),
                Arithmetic::Mul => fitting(a.checked_mul(b), width),
                Arithmetic::Div | Arithmetic::Mod if b == 0 => Computed::Traps,
                Arithmetic::Div => fitting(Some(a / b), width),
                Arithmetic::Mod if !width.holds(a / b) => Computed::Overflows,
                Arithmetic::Mod => value(Scalar::Int(a % b)),
                Arithmetic::Shl => match amount_within(b, width) {
                    Some(amount) => truncated(a << amount, width),
                    None => Computed::Overflows,
                },
                Arithmetic::Shr => match amount_within(b, width) {
                    Some(amount) => value(Scalar::Int(a >> amount)),
                    None => Computed::Overflows,
                },
                Arithmetic::BitAnd => value(Scalar::Int(a & b)),
                Arithmetic::BitOr => value(Scalar::Int(a | b)),
                Arithmetic::Xor => value(Scalar::Int(a ^ b)),
                Arithmetic::Min => value(Scalar::Int(a.min(b))),
                Arithmetic::Max => value(Scalar::Int(a.max(b))),
                Arithmetic::And | Arithmetic::Or => not_an_operation(op, ty),
            }
        }
        (Scalar::F64(a), Scalar::F64(b)) => {
            let CastTy::Float(width) = ty else { not_an_operation(op, ty) };
            // An `f32` operation is the `f64` one rounded once: the `f64`
            // result of two `f32`s rounds to the `f32` one for `+`, `-`,
            // `*`, `/`, and `%` is exact.
            let float = |x: f64| value(Scalar::F64(width.round(x)));
            match arithmetic {
                Arithmetic::Add => float(a + b),
                Arithmetic::Sub => float(a - b),
                Arithmetic::Mul => float(a * b),
                Arithmetic::Div => float(a / b),
                Arithmetic::Mod => float(a % b),
                Arithmetic::And
                | Arithmetic::Or
                | Arithmetic::Xor
                | Arithmetic::BitAnd
                | Arithmetic::BitOr
                | Arithmetic::Shl
                | Arithmetic::Shr
                | Arithmetic::Min
                | Arithmetic::Max => not_an_operation(op, ty),
            }
        }
        (Scalar::Bool(a), Scalar::Bool(b)) => match arithmetic {
            Arithmetic::And | Arithmetic::BitAnd => value(Scalar::Bool(a & b)),
            Arithmetic::Or | Arithmetic::BitOr => value(Scalar::Bool(a | b)),
            Arithmetic::Xor => value(Scalar::Bool(a ^ b)),
            Arithmetic::Add
            | Arithmetic::Sub
            | Arithmetic::Mul
            | Arithmetic::Div
            | Arithmetic::Mod
            | Arithmetic::Shl
            | Arithmetic::Shr
            | Arithmetic::Min
            | Arithmetic::Max => not_an_operation(op, ty),
        },
        (Scalar::Int(_) | Scalar::F64(_) | Scalar::Char(_) | Scalar::Bool(_), _) => not_an_operation(op, ty),
    }
}

/// Whether `comparison` holds of two scalars of `ty`. Equality and ordering
/// are Rust's, but that an `f64` `NaN` equals itself (operators §4).
fn compare(comparison: Comparison, ty: CastTy, left: Scalar, right: Scalar) -> bool {
    let ordering = match (left, right) {
        (Scalar::Int(a), Scalar::Int(b)) => Some(a.cmp(&b)),
        (Scalar::F64(a), Scalar::F64(b)) => match comparison {
            Comparison::Eq | Comparison::Neq if a.is_nan() && b.is_nan() => Some(Ordering::Equal),
            _ => a.partial_cmp(&b),
        },
        (Scalar::Char(a), Scalar::Char(b)) => Some(a.cmp(&b)),
        (Scalar::Bool(a), Scalar::Bool(b)) => Some(a.cmp(&b)),
        (Scalar::Int(_) | Scalar::F64(_) | Scalar::Char(_) | Scalar::Bool(_), _) => {
            not_an_operation(comparison, ty)
        }
    };
    comparison.holds(ordering)
}

fn unary(op: UnaryOp, ty: CastTy, operand: Scalar) -> Computed {
    match (op, ty, operand) {
        (UnaryOp::Neg, CastTy::Int(width), Scalar::Int(n)) if width.signed() => fitting(n.checked_neg(), width),
        (UnaryOp::Neg, CastTy::Float(_), Scalar::F64(x)) => Computed::Value(Scalar::F64(-x)),
        (UnaryOp::Not, CastTy::Bool, Scalar::Bool(b)) => Computed::Value(Scalar::Bool(!b)),
        _ => not_an_operation(op, ty),
    }
}

/// `value as to`, with Rust's values (operators §5): an integer wraps to
/// the target width, an `f64` saturates and `NaN` is `0` (Rust's float `as`
/// already gives both), and only a `u8` becomes a `char`.
fn cast(from: CastTy, to: CastTy, value: Scalar) -> Scalar {
    assert!(from.admits(to), "`{} as {}` is not a cast the language admits", from.name(), to.name());
    let wrap = |n: i128, width: IntTy| width.read(n as u64);
    match (value, to) {
        (Scalar::Int(n), CastTy::Int(width)) => Scalar::Int(wrap(n, width)),
        (Scalar::Int(n), CastTy::Float(width)) => Scalar::F64(width.of_int(n)),
        (Scalar::Int(n), CastTy::Char) => Scalar::Char(char::from(n as u8)),
        (Scalar::F64(x), CastTy::Int(width)) => Scalar::Int((x as i128).clamp(width.min(), width.max())),
        (Scalar::F64(x), CastTy::Float(width)) => Scalar::F64(width.round(x)),
        (Scalar::Char(c), CastTy::Int(width)) => Scalar::Int(wrap(i128::from(u32::from(c)), width)),
        (Scalar::Bool(b), CastTy::Int(_)) => Scalar::Int(i128::from(b)),
        (value, to) => panic!("{value:?} as {} is admitted but has no value", to.name()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples() -> Vec<Constant> {
        vec![
            Constant::Bottom,
            Constant::Known(Literal::Int(0)),
            Constant::Known(Literal::Int(1)),
            Constant::Known(Literal::Bool(true)),
            Constant::Known(Literal::Float(0.0)),
            Constant::Known(Literal::Float(-0.0)),
            Constant::Known(Literal::Float(f64::NAN)),
            Constant::Top,
        ]
    }

    fn joined(a: &Constant, b: &Constant) -> Constant {
        let mut out = a.clone();
        out.join(b);
        out
    }

    /// Equality of lattice elements, which is mutual order; a `Known`
    /// `NaN` is not `==` to itself under `Literal`'s `PartialEq`.
    fn same(a: &Constant, b: &Constant) -> bool {
        a.le(b) && b.le(a)
    }

    #[test]
    fn join_is_associative_commutative_and_idempotent() {
        let all = samples();
        for a in &all {
            assert!(same(&joined(a, a), a), "{a:?} ⊔ {a:?}");
            for b in &all {
                assert!(same(&joined(a, b), &joined(b, a)), "{a:?} ⊔ {b:?}");
                for c in &all {
                    assert!(same(&joined(&joined(a, b), c), &joined(a, &joined(b, c))), "{a:?} {b:?} {c:?}");
                }
            }
        }
    }

    #[test]
    fn bottom_is_the_unit_of_join() {
        for a in &samples() {
            assert!(same(&joined(&Constant::bottom(), a), a));
            assert!(same(&joined(a, &Constant::bottom()), a));
        }
    }

    #[test]
    fn le_agrees_with_join() {
        let all = samples();
        for a in &all {
            for b in &all {
                assert_eq!(a.le(b), same(&joined(a, b), b), "{a:?} ≤ {b:?}");
            }
        }
    }

    #[test]
    fn join_reports_growth_exactly() {
        let all = samples();
        for a in &all {
            for b in &all {
                let mut grown = a.clone();
                let grew = grown.join(b);
                assert_eq!(grew, !same(&grown, a), "{a:?} ⊔ {b:?}");
            }
        }
    }

    #[test]
    fn zero_and_negative_zero_are_two_values() {
        let zero = Constant::Known(Literal::Float(0.0));
        let negative = Constant::Known(Literal::Float(-0.0));
        assert_eq!(joined(&zero, &negative), Constant::Top);
    }

    #[test]
    fn a_suffix_is_the_type_not_the_value() {
        let plain = Constant::Known(Literal::Int(7));
        let suffixed = Constant::Known(Literal::IntOf(acvus_ast::SuffixedInt {
            value: 7,
            width: acvus_ast::IntWidth::U8,
        }));
        assert!(same(&joined(&plain, &suffixed), &plain));
    }

    #[test]
    fn widening_terminates_on_an_ascending_chain() {
        let chain = (0..100).map(|n| Constant::Known(Literal::Int(n)));
        let mut fact = Constant::bottom();
        let mut rises = 0;
        for next in chain {
            if fact.widen(&next) {
                rises += 1;
            }
        }
        assert_eq!(fact, Constant::Top);
        assert!(rises <= 2, "a chain of height three rises at most twice, rose {rises}");
    }

    // -- Value operations against the language's --------------------------

    const I8: CastTy = CastTy::Int(IntTy::I8);
    const U64: CastTy = CastTy::Int(IntTy::U64);
    const I64: CastTy = CastTy::Int(IntTy::I64);

    fn int(n: i128) -> Constant {
        Constant::Known(Literal::Int(n))
    }

    fn float(x: f64) -> Constant {
        Constant::Known(Literal::Float(x))
    }

    fn truth(b: bool) -> Constant {
        Constant::Known(Literal::Bool(b))
    }

    /// Rust's own checked result of the operation, or `Top` where it
    /// traps or overflows.
    fn rust(result: Option<i128>) -> Constant {
        result.map_or(Constant::Top, int)
    }

    #[test]
    fn integer_operations_compute_as_the_language_or_leave_no_value() {
        use BinOp::*;
        let max = i128::from(u64::MAX);
        let cases: Vec<(BinOp, CastTy, i128, i128, Constant)> = vec![
            (Add, I8, 100, 27, rust(100i8.checked_add(27).map(i128::from))),
            (Add, I8, 100, 28, rust(100i8.checked_add(28).map(i128::from))),
            (Sub, I8, -128, 1, rust((-128i8).checked_sub(1).map(i128::from))),
            (Mul, I8, 16, 8, rust(16i8.checked_mul(8).map(i128::from))),
            (Div, I8, -128, -1, rust((-128i8).checked_div(-1).map(i128::from))),
            (Mod, I8, -128, -1, rust((-128i8).checked_rem(-1).map(i128::from))),
            (Div, I8, 7, 0, rust(7i8.checked_div(0).map(i128::from))),
            (Mod, I8, 7, 0, rust(7i8.checked_rem(0).map(i128::from))),
            (Div, I8, -7, 2, int(i128::from(-7i8 / 2))),
            (Mod, I8, -7, 2, int(i128::from(-7i8 % 2))),
            (Shl, I8, 1, 7, rust(1i8.checked_shl(7).map(i128::from))),
            (Shl, I8, 1, 8, rust(1i8.checked_shl(8).map(i128::from))),
            (Shl, I8, 1, -1, Constant::Top),
            (Shr, I8, -128, 7, rust((-128i8).checked_shr(7).map(i128::from))),
            (Shr, I8, -128, 8, rust((-128i8).checked_shr(8).map(i128::from))),
            (Add, U64, max, 1, rust(u64::MAX.checked_add(1).map(i128::from))),
            (Mul, U64, max, max, rust(u64::MAX.checked_mul(u64::MAX).map(i128::from))),
            (Shl, U64, 1, 63, rust(1u64.checked_shl(63).map(i128::from))),
            (Shl, U64, 1, 64, rust(1u64.checked_shl(64).map(i128::from))),
            (Shr, U64, max, 63, rust(u64::MAX.checked_shr(63).map(i128::from))),
            (Div, U64, max, 2, int(i128::from(u64::MAX / 2))),
            (BitAnd, I8, -1, 5, int(i128::from(-1i8 & 5))),
            (BitOr, I8, -128, 1, int(i128::from(-128i8 | 1))),
            (Xor, U64, max, 1, int(i128::from(u64::MAX ^ 1))),
            (Min, I8, -3, 2, int(-3)),
            (Max, U64, max, 0, int(max)),
            (Lt, U64, max, 0, truth(false)),
            (Gte, I8, -1, -1, truth(true)),
            (Neq, I64, 4, 5, truth(true)),
        ];
        for (op, ty, a, b, expected) in cases {
            let got = ConstantDomain.binary(op, ty, &int(a), &int(b));
            assert_eq!(got, expected, "{a} {op:?} {b} at {}", ty.name());
        }
    }

    /// D79: a shift's amount keeps its own width, so an amount of a wider
    /// type is read as the integer it is: the shift overflows where it is
    /// at least the value's width, never truncated to the value's type
    /// first.
    #[test]
    fn a_shift_amount_is_read_at_its_own_width() {
        use BinOp::*;
        let wide = 1i128 << 40;
        assert_eq!(ConstantDomain.binary(Shl, CastTy::Int(IntTy::U8), &int(1), &int(wide)), Constant::Top);
        assert_eq!(ConstantDomain.binary(Shl, CastTy::Int(IntTy::U8), &int(1), &int(wide + 1)), Constant::Top);
        assert_eq!(ConstantDomain.binary(Shr, CastTy::Int(IntTy::U8), &int(128), &int(-1)), Constant::Top);
        assert_eq!(ConstantDomain.binary(Shl, CastTy::Int(IntTy::U8), &int(1), &int(7)), int(128));
    }

    #[test]
    fn negation_of_the_minimum_leaves_no_value() {
        let domain = ConstantDomain;
        assert_eq!(domain.unary(UnaryOp::Neg, I8, &int(-128)), Constant::Top);
        assert_eq!(domain.unary(UnaryOp::Neg, I8, &int(5)), int(-5));
        assert_eq!(domain.unary(UnaryOp::Not, CastTy::Bool, &truth(true)), truth(false));
    }

    #[test]
    fn float_operations_are_ieee_and_nan_equals_itself() {
        let f64_ty = CastTy::Float(crate::ty::FloatTy::F64);
        let domain = ConstantDomain;
        let division = domain.binary(BinOp::Div, f64_ty, &float(1.0), &float(0.0));
        assert_eq!(division, float(f64::INFINITY), "division by zero is an infinity, not a trap");
        assert_eq!(domain.binary(BinOp::Eq, f64_ty, &float(f64::NAN), &float(f64::NAN)), truth(true));
        assert_eq!(domain.binary(BinOp::Neq, f64_ty, &float(f64::NAN), &float(f64::NAN)), truth(false));
        assert_eq!(domain.binary(BinOp::Lt, f64_ty, &float(f64::NAN), &float(1.0)), truth(false));
        assert_eq!(domain.binary(BinOp::Lte, f64_ty, &float(f64::NAN), &float(f64::NAN)), truth(false));
        assert_eq!(domain.binary(BinOp::Eq, f64_ty, &float(0.0), &float(-0.0)), truth(true));
    }

    #[test]
    fn casts_are_rusts() {
        let domain = ConstantDomain;
        let u8_ty = CastTy::Int(IntTy::U8);
        assert_eq!(domain.cast(I64, u8_ty, &int(300)), int(i128::from(300i64 as u8)));
        assert_eq!(domain.cast(I64, U64, &int(-1)), int(i128::from(-1i64 as u64)));
        assert_eq!(domain.cast(CastTy::Float(crate::ty::FloatTy::F64), I8, &float(1e300)), int(i128::from(1e300f64 as i8)));
        assert_eq!(domain.cast(CastTy::Float(crate::ty::FloatTy::F64), CastTy::Int(IntTy::I32), &float(f64::NAN)), int(0));
        assert_eq!(domain.cast(CastTy::Float(crate::ty::FloatTy::F64), u8_ty, &float(-1.5)), int(i128::from(-1.5f64 as u8)));
        assert_eq!(domain.cast(CastTy::Char, u8_ty, &Constant::Known(Literal::Char('A'))), int(65));
        assert_eq!(domain.cast(u8_ty, CastTy::Char, &int(200)), Constant::Known(Literal::Char(200u8 as char)));
        assert_eq!(domain.cast(CastTy::Bool, I64, &truth(true)), int(1));
        assert_eq!(domain.cast(U64, CastTy::Float(crate::ty::FloatTy::F64), &int(i128::from(u64::MAX))), float(u64::MAX as f64));
    }

    /// An `f32` operation, folded, is the `f32` operation: the `f64` result
    /// rounded once to `f32`.
    #[test]
    fn an_f32_operation_is_rounded_to_f32() {
        let f32_ty = CastTy::Float(crate::ty::FloatTy::F32);
        let (a, b) = (0.1f32, 0.2f32);
        let sum = ConstantDomain.binary(BinOp::Add, f32_ty, &float(f64::from(a)), &float(f64::from(b)));
        assert_eq!(sum, float(f64::from(a + b)));
        assert_eq!(ConstantDomain.cast(U64, f32_ty, &int(i128::from(u64::MAX))), float(f64::from(u64::MAX as f32)));
        assert_eq!(ConstantDomain.cast(CastTy::Float(crate::ty::FloatTy::F64), f32_ty, &float(0.1)), float(f64::from(0.1f32)));
    }

    #[test]
    fn usize_and_the_float_widths_are_cast_targets_by_their_names() {
        assert_eq!(CastTy::of_name("usize"), Some(CastTy::Int(IntTy::Usize)));
        assert_eq!(CastTy::of_name("f32"), Some(CastTy::Float(crate::ty::FloatTy::F32)));
        assert_eq!(CastTy::of_name("f64"), Some(CastTy::Float(crate::ty::FloatTy::F64)));
    }

    #[test]
    fn bottom_and_top_pass_through_an_operation() {
        let domain = ConstantDomain;
        let add = BinOp::Add;
        assert_eq!(domain.binary(add, I64, &Constant::Bottom, &Constant::Top), Constant::Bottom);
        assert_eq!(domain.binary(add, I64, &int(1), &Constant::Top), Constant::Top);
        assert_eq!(domain.cast(I64, U64, &Constant::Bottom), Constant::Bottom);
    }

    #[test]
    #[should_panic(expected = "does not fit its type i8")]
    fn a_constant_that_does_not_fit_its_width_is_a_defect() {
        ConstantDomain.constant(&Literal::Int(200), I8);
    }

}

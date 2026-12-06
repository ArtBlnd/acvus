//! A value that enters a position: an argument a call takes, a value a place
//! is given, a branch an `if` meets, what a body returns. The types put the
//! value's type below the position's; where the two differ, the value is
//! changed into the position's type here, by what the two types are.

use acvus_ast::Span;
use acvus_mir::ir::ValueId;
use acvus_mir::ir::cfg::Op;
use acvus_mir::ty::{Mutability, Ty, TyKind};

use super::{Lcx, Lowered};

impl Lcx<'_, '_> {
    /// `value` as a value of `to`.
    ///
    /// # Panics
    /// The change from its type to `to` is not lowered yet.
    pub(super) fn into(&mut self, value: ValueId, to: Ty, span: Span) -> Lowered<ValueId> {
        let from = self.value_ty(value);
        if from == to {
            return Ok(value);
        }
        match (self.kind(from), self.kind(to)) {
            // `&mut T` below `&T`: a shared reborrow.
            (TyKind::Ref(Mutability::Mut, target), TyKind::Ref(Mutability::Shared, wanted))
                if target == wanted =>
            {
                let target = *target;
                Ok(self.reborrow(value, Mutability::Mut, target, Mutability::Shared, span))
            }
            // A closure at several signatures, called or given at one of
            // them: that one (functions §2).
            (TyKind::Closures(signatures), TyKind::Fn { .. }) if signatures.contains(&to) => {
                let op = Op::Specialize {
                    closure: value,
                    signatures: vec![to],
                };
                Ok(self.made(op, to, span))
            }
            (from, to) => panic!("a value of {from:?} into {to:?} is not lowered yet"),
        }
    }
}

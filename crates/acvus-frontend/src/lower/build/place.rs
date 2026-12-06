//! Places: a binding and an input, each a slot of the body, or the storage
//! a reference the body captured names (rustc's `as_place`). A place is read by a `Take`, lent by a `Ref`, and written by
//! an `Assign`. A value that is not a place and is lent is put in a slot of
//! its own first (rustc's `as_temp`).
//!
//! A reference's target is never a reference in the IR (types §4): a lend
//! of a reference is a reborrow of what it names.

use acvus_ast::{Expr, RefKind, Span};
use acvus_mir::ir::cfg::Op;
use acvus_mir::ir::{PathSeg, RefTarget, ValueId};
use acvus_mir::ty::{Mutability, Ty, TyKind};

use super::{Lcx, Lowered};
use crate::Name;

/// A storage and a path under it, holding a `ty`.
#[derive(Debug, Clone)]
pub(super) struct Place {
    pub target: RefTarget,
    pub path: Vec<PathSeg>,
    pub ty: Ty,
}

impl Place {
    /// The whole of the slot `slot`.
    pub(super) fn slot(lcx: &Lcx<'_, '_>, slot: ValueId) -> Place {
        Place {
            target: RefTarget::Var(slot),
            path: Vec::new(),
            ty: lcx.value_ty(slot),
        }
    }
}

/// Where a binding or an input lives in a body: a slot of its own, or, for
/// one a lambda captured by reference, the storage its captured reference
/// names (functions §2).
#[derive(Debug, Clone, Copy)]
pub(in crate::lower) enum Home {
    Slot(ValueId),
    Through(ValueId),
}

impl Place {
    /// The whole of what `home` holds.
    pub(super) fn of_home(lcx: &Lcx<'_, '_>, home: Home) -> Place {
        match home {
            Home::Slot(slot) => Place::slot(lcx, slot),
            Home::Through(reference) => {
                let TyKind::Ref(_, lent) = lcx.kind(lcx.value_ty(reference)) else {
                    panic!("a capture by reference is a reference");
                };
                Place {
                    target: RefTarget::Through(reference),
                    path: Vec::new(),
                    ty: *lent,
                }
            }
        }
    }
}

/// An expression as a place where it names one, and as a value otherwise.
#[derive(Debug, Clone)]
pub(super) enum Operand {
    Place(Place),
    Value(ValueId),
}

impl Lcx<'_, '_> {
    /// The place `expr` names, where it names one.
    pub(super) fn place_of(&self, expr: &Expr) -> Option<Place> {
        match expr {
            Expr::Ident {
                id,
                ref_kind: RefKind::Value | RefKind::ExternParam,
                ..
            } => match self.at.unit.names.get(id)? {
                Name::Binding(binder) => Some(Place::of_home(self, self.home(*binder))),
                Name::Input(name) => Some(Place::of_home(self, self.inputs[name])),
                Name::Outside(_) => None,
            },
            Expr::Paren { inner, .. } => self.place_of(inner),
            _ => None,
        }
    }

    /// Where the binding `binder` makes lives.
    ///
    /// # Panics
    /// It was not lowered before: a name reaches only a binding in scope.
    pub(super) fn home(&self, binder: acvus_ast::AstId) -> Home {
        *self
            .homes
            .get(&binder)
            .unwrap_or_else(|| panic!("the binder {binder:?} a name reaches is lowered first"))
    }

    /// `expr` as a place where it names one, and as its value otherwise.
    pub(super) fn operand(&mut self, expr: &Expr) -> Lowered<Operand> {
        match self.place_of(expr) {
            Some(place) => Ok(Operand::Place(place)),
            None => self.expr(expr).map(Operand::Value),
        }
    }

    /// The value of `operand`: a place's is taken.
    pub(super) fn read(&mut self, operand: Operand, span: Span) -> Lowered<ValueId> {
        match operand {
            Operand::Place(place) => {
                let op = Op::Take {
                    target: place.target,
                    path: place.path,
                    taken_out: false,
                };
                self.emit(op, place.ty, span)
            }
            Operand::Value(value) => Ok(value),
        }
    }

    /// Stores `value` into `place`.
    pub(super) fn assign(&mut self, place: Place, value: ValueId, span: Span) {
        let op = Op::Assign {
            target: place.target,
            path: place.path,
            value,
            restores: false,
        };
        self.emit_unit(op, span);
    }

    /// A `mutability` reference to `operand`: a place is lent where it
    /// stands, a reference is reborrowed, and any other value is put in a
    /// slot of its own and lent there.
    pub(super) fn lend(
        &mut self,
        operand: Operand,
        mutability: Mutability,
        span: Span,
    ) -> Lowered<ValueId> {
        let held = match &operand {
            Operand::Place(place) => place.ty,
            Operand::Value(value) => self.value_ty(*value),
        };
        if let TyKind::Ref(made, target) = self.kind(held) {
            let (made, target) = (*made, *target);
            let reference = self.read(operand, span)?;
            return Ok(self.reborrow(reference, made, target, mutability, span));
        }
        let place = match operand {
            Operand::Place(place) => place,
            Operand::Value(value) => {
                let slot = self.slot(held, span);
                let place = Place::slot(self, slot);
                self.assign(place.clone(), value, span);
                place
            }
        };
        let ty = self.intern(TyKind::Ref(mutability, place.ty));
        let op = Op::Ref {
            target: place.target,
            path: place.path,
            mutability,
        };
        self.emit(op, ty, span)
    }

    /// `reference`, a `made` reference to `target`, as a `wanted` one: itself
    /// where the two agree, and a shared reborrow of a `&mut` otherwise.
    ///
    /// # Panics
    /// A `&mut` is wanted of a `&`: the types refuse that.
    pub(super) fn reborrow(
        &mut self,
        reference: ValueId,
        made: Mutability,
        target: Ty,
        wanted: Mutability,
        span: Span,
    ) -> ValueId {
        match (made, wanted) {
            (Mutability::Shared, Mutability::Mut) => {
                panic!("a `&mut` of a `&` is refused by the types, so no unit lowered lends one")
            }
            (made, wanted) if made == wanted => reference,
            _ => {
                let ty = self.intern(TyKind::Ref(Mutability::Shared, target));
                let op = Op::Ref {
                    target: RefTarget::Through(reference),
                    path: Vec::new(),
                    mutability: Mutability::Shared,
                };
                self.made(op, ty, span)
            }
        }
    }
}

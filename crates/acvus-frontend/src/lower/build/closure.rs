//! A lambda is a `MakeClosure` of a body at each signature it is used at
//! (functions §2), each lowered over a nested builder at the instance it is
//! used at. Its environment is captured once, where it is written: a
//! capture by move passes the value, and by reference a reference to the
//! binding, or the reborrow of a reference (types §4). Inside, a name
//! captured by reference lives in the storage its reference names, and
//! every other captured name and every parameter in a slot of the body's
//! own.

use acvus_ast::{AstId, Span};
use acvus_mir::ir::ValueId;
use acvus_mir::ir::cfg::{BodyId, Op};
use acvus_mir::ty::{Mutability, Ty, TyKind};
use acvus_utils::Astr;

use super::place::{Home, Operand, Place};
use super::{Lcx, Lowered};
use crate::lower::at::At;
use crate::lower::collect::{self, Here};
use crate::lower::issues;
use crate::{Capture, Name};

/// One captured name as the enclosing body passes it.
struct Passed {
    name: Name,
    how: Capture,
    value: ValueId,
    /// The captured binding's own type.
    held: Ty,
}

impl<'a> Lcx<'a, '_> {
    /// The lambda `id`: its value, a closure at each signature it is used
    /// at here.
    pub(super) fn lambda(&mut self, id: AstId, span: Span) -> Lowered<ValueId> {
        let at = self.at.clone();
        let mut signatures = collect::signatures(id, self.here, &at, &mut self.builder);
        // A closure's bodies are in the canonical order of its signatures.
        signatures.sort_by_key(|(signature, _)| signature.canonical_key());
        let passed = self.passed(id, span)?;
        let mut bodies = Vec::with_capacity(signatures.len());
        for (signature, at) in &signatures {
            bodies.push(self.closure_body(id, *signature, at.clone(), &passed));
        }
        let ty = match signatures[..] {
            [(one, _)] => one,
            _ => {
                let signatures = signatures.iter().map(|(signature, _)| *signature);
                self.intern(TyKind::Closures(signatures.collect()))
            }
        };
        self.at.closures.insert(id, ty);
        let captures = passed.iter().map(|passed| passed.value).collect();
        Ok(self.made(Op::MakeClosure { bodies, captures }, ty, span))
    }

    /// What this body passes for each name the lambda `id` captures.
    fn passed(&mut self, id: AstId, span: Span) -> Lowered<Vec<Passed>> {
        let captures = self.at.unit.captures.get(&id).cloned().unwrap_or_default();
        let mut passed = Vec::with_capacity(captures.len());
        for (name, how) in captures {
            let home = match name {
                Name::Binding(binder) => self.home(binder),
                Name::Input(input) => self.inputs[&input],
                Name::Outside(_) => panic!("a lambda captures no function from outside"),
            };
            let place = Place::of_home(self, home);
            let held = place.ty;
            let value = match how {
                Capture::Move => self.read(Operand::Place(place), span)?,
                Capture::Shared => self.lend(Operand::Place(place), Mutability::Shared, span)?,
                Capture::Exclusive => self.lend(Operand::Place(place), Mutability::Mut, span)?,
            };
            passed.push(Passed {
                name,
                how,
                value,
                held,
            });
        }
        Ok(passed)
    }

    /// The body of the lambda `id` at `signature`, lowered at `at`: its
    /// captures `passed`, and its parameters the signature's.
    fn closure_body(&mut self, id: AstId, signature: Ty, at: At<'a>, passed: &[Passed]) -> BodyId {
        let TyKind::Fn {
            params,
            ret,
            effect,
            ..
        } = self.kind(signature).clone()
        else {
            panic!("a signature is a function type");
        };
        let lambda = at.lambdas.get(id);
        let (binders, body, span) = (lambda.params, lambda.body, lambda.span);
        let names = &at.lambdas.names;
        let name_of = |name: Name| -> Astr {
            match name {
                Name::Binding(binder) => names[&binder],
                Name::Input(input) => input,
                Name::Outside(_) => unreachable!("a lambda captures no function from outside"),
            }
        };
        // What each capture is, read in this body, before the nested one is
        // begun.
        let captured: Vec<Ty> = passed
            .iter()
            .map(|passed| self.value_ty(passed.value))
            .collect();
        let externs = self.externs;
        let builder = self
            .builder
            .build_nested(issues(acvus_mir::ir::known_effect(&effect)), ret);
        let mut inner = Lcx::new(at.clone(), externs, builder, ret, Here::Lambda(lambda.expr));
        for (passed, ty) in passed.iter().zip(captured) {
            let capture = inner.builder.capture(name_of(passed.name), ty, span);
            let by_reference = passed.how != Capture::Move;
            let home = match by_reference && !matches!(inner.kind(passed.held), TyKind::Ref(..)) {
                true => Home::Through(capture),
                false => {
                    let ty = inner.value_ty(capture);
                    let slot = inner.slot(ty, span);
                    let place = Place::slot(&inner, slot);
                    inner.assign(place, capture, span);
                    Home::Slot(slot)
                }
            };
            match passed.name {
                Name::Binding(binder) => {
                    inner.homes.insert(binder, home);
                }
                Name::Input(input) => {
                    inner.inputs.insert(input, home);
                }
                Name::Outside(_) => unreachable!("a lambda captures no function from outside"),
            }
        }
        for (binder, ty) in binders.iter().zip(params.iter()) {
            let param = inner.param(binder.name, *ty, binder.span);
            let slot = inner.slot(*ty, binder.span);
            let place = Place::slot(&inner, slot);
            inner.assign(place, param, binder.span);
            inner.homes.insert(binder.id, Home::Slot(slot));
        }
        if let Ok(value) = inner.expr(body) {
            inner.return_value(value, span);
        }
        inner.seal()
    }
}

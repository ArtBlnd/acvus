//! Lowering a solved unit to a MIR module.
//!
//! The unit is read at one instance at a time ([`at`]): what each of its
//! generics is there, and so the MIR type of each of its variables. Each
//! body is built as rustc's MIR builder builds one ([`build`]), from the
//! unit's syntax, asking the view for every type and every call.

mod at;
mod build;
mod collect;
mod lambdas;
mod lifetimes;
mod syntax;

use acvus_ast::Script;
use acvus_mir::ir::cfg::Module;
use acvus_mir::ty::{Effect, Reissue, Ty, Types as MirTypes};
use acvus_typeck::Types;
use acvus_typeck::type_system::Acvus;
use acvus_utils::QualifiedRef;

use crate::Unit;
use at::At;
use build::Lcx;
use collect::Here;
use lambdas::Lambdas;

/// What the lowerer is told of the functions from outside a unit.
pub trait Externs {
    /// The effect of the function at `name` (effects §2).
    fn effect(&self, name: QualifiedRef) -> Effect;
}

/// Lowers `script`, drawn as `unit` and solved as `types`, to a module whose
/// entry is the script at the instance `entry` declares: the types of its
/// inputs, in the order of the unit's inputs, and of its result, interned in
/// the module's table.
pub fn lower_script<F>(
    types: &Types<Acvus>,
    unit: &Unit,
    script: &Script,
    externs: &dyn Externs,
    entry: F,
) -> Module
where
    F: FnOnce(&mut MirTypes<acvus_mir::ty::Concrete>) -> (Vec<Ty>, Ty),
{
    let mut module = Module::new(MirTypes::new());
    let (parameters, result) = entry(module.types_mut());
    let lambdas = Lambdas::of(script, types, unit);
    let effect = effect_of(unit, externs);
    let ordered = issues(&effect);
    let at = At::entry(
        (types, unit, &lambdas),
        effect,
        &parameters,
        result,
        module.types_mut(),
    );
    let builder = module.build_body(ordered, result);
    let here = Here::Unit(&script.stmts, script.tail.as_deref());
    let lcx = Lcx::new(at, externs, builder, result, here);
    let inputs: Vec<_> = unit
        .inputs
        .iter()
        .map(|(name, _)| *name)
        .zip(parameters)
        .collect();
    let body = build::body(lcx, &inputs, script.span, |lcx| {
        lcx.block(&script.stmts, script.tail.as_deref(), script.span)
    });
    module.set_entry(body);
    module
}

/// The effect of the unit's own functions, and of each value of a function
/// type in it: pure where every function from outside it calls is, and
/// opaque otherwise. A function of the unit is taken to do what any of them
/// does, so the function types of the unit are one in their effect.
fn effect_of(unit: &Unit, externs: &dyn Externs) -> Effect {
    let calls_an_effect = unit.calls.values().any(|call| {
        unit.imported
            .get(&call.function)
            .is_some_and(|name| issues(&externs.effect(*name)))
    });
    match calls_an_effect {
        true => Effect::opaque(),
        false => Effect::pure(),
    }
}

/// Whether a body of `effect` issues effects, and so takes an order token
/// (effects §3).
pub(super) fn issues(effect: &Effect) -> bool {
    effect.reissue() != Reissue::Pure || !effect.reads().is_empty() || !effect.writes().is_empty()
}

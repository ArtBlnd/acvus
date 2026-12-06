//! The lambdas of a unit, and which of them a function type is of.
//!
//! A lambda's function binds the generics of its lambda: a use of it is an
//! instance of it, whose mapping names those generics. So the lambda a type
//! is of is read off the generics it binds; a lambda that binds none is one
//! function type wherever it goes, read off the places of its type, which
//! are its own.

use std::collections::HashMap;

use acvus_ast::{AstId, Binder, Expr, Script, Span};
use acvus_mir::ty::Holds;
use acvus_typeck::type_system::Acvus;
use acvus_typeck::{Generic, Type, Types, Variable};
use acvus_utils::Astr;

use super::syntax::{self, Into, Visit};
use crate::{Capture, Unit};

/// One lambda of a unit.
pub(super) struct Lambda<'s> {
    pub id: AstId,
    /// The lambda as it is written.
    pub expr: &'s Expr,
    pub params: &'s [Binder],
    pub body: &'s Expr,
    pub span: Span,
    /// The function the lambda is.
    pub function: Variable,
    /// What its captures hold (ownership §5): the strongest reference it
    /// captures by.
    pub holds: Holds,
}

/// The lambdas of a unit, and the name of each binder.
pub(super) struct Lambdas<'s> {
    lambdas: HashMap<AstId, Lambda<'s>>,
    /// The lambda each generic is bound by.
    by_generic: HashMap<Generic, AstId>,
    /// The lambda that binds no generic whose result each class is.
    by_result: HashMap<Variable, AstId>,
    /// The name of each binder of the unit.
    pub names: HashMap<AstId, Astr>,
}

impl<'s> Lambdas<'s> {
    pub fn of(script: &'s Script, types: &Types<Acvus>, unit: &Unit) -> Self {
        let mut found = Found {
            lambdas: Vec::new(),
            names: HashMap::new(),
        };
        syntax::block(&mut found, &script.stmts, script.tail.as_deref());
        let mut lambdas = Lambdas {
            lambdas: HashMap::new(),
            by_generic: HashMap::new(),
            by_result: HashMap::new(),
            names: found.names,
        };
        for expr in found.lambdas {
            let Expr::Lambda {
                id,
                params,
                body,
                span,
                ..
            } = expr
            else {
                unreachable!("only a lambda is found as one");
            };
            let function = unit.exprs[id];
            match types.of(function) {
                Type::Function { layer, bound, .. } => {
                    for generic in &bound {
                        lambdas.by_generic.insert(*generic, *id);
                    }
                    if bound.is_empty() {
                        let result = *layer
                            .places
                            .values()
                            .last()
                            .expect("a function has a result");
                        lambdas.by_result.insert(types.class(result), *id);
                    }
                }
                other => panic!("a lambda is a function, not {other:?}"),
            }
            let holds = unit.captures.get(id).map_or(Holds::Nothing, |captures| {
                captures.iter().fold(Holds::Nothing, |holds, (_, how)| {
                    holds.join(match how {
                        Capture::Move => Holds::Nothing,
                        Capture::Shared => Holds::Shared,
                        Capture::Exclusive => Holds::Mut,
                    })
                })
            });
            let lambda = Lambda {
                id: *id,
                expr,
                params,
                body,
                span: *span,
                function,
                holds,
            };
            lambdas.lambdas.insert(*id, lambda);
        }
        lambdas
    }

    pub fn get(&self, id: AstId) -> &Lambda<'s> {
        &self.lambdas[&id]
    }

    /// The lambda the function type `variable` is of, where it is of one: an
    /// instance of it, or the function itself.
    pub fn of_type(&self, types: &Types<Acvus>, variable: Variable) -> Option<&Lambda<'s>> {
        let id = match types.of(variable) {
            Type::Instance { mapping, .. } => {
                let (generic, _) = mapping.first()?;
                self.by_generic.get(generic)?
            }
            Type::Function { layer, bound, .. } => match bound.first() {
                Some(generic) => self.by_generic.get(generic)?,
                None => self
                    .by_result
                    .get(&types.class(*layer.places.values().last()?))?,
            },
            // A lambda of no generic is called at its own type: the places of
            // a function are held fixed, so what the call takes and gives is
            // one with what the lambda does.
            Type::Layer(layer)
                if matches!(
                    layer.constructor,
                    acvus_typeck::type_system::Kind::Function(_)
                ) =>
            {
                self.by_result
                    .get(&types.class(*layer.places.values().last()?))?
            }
            _ => return None,
        };
        Some(&self.lambdas[id])
    }
}

/// The lambdas and the binders a walk of the whole unit finds.
struct Found<'s> {
    lambdas: Vec<&'s Expr>,
    names: HashMap<AstId, Astr>,
}

impl<'s> Visit<'s> for Found<'s> {
    fn expr(&mut self, expr: &'s Expr) -> Into {
        if matches!(expr, Expr::Lambda { .. }) {
            self.lambdas.push(expr);
        }
        Into::Lambda
    }

    fn binder(&mut self, binder: &'s Binder) {
        self.names.insert(binder.id, binder.name);
    }
}

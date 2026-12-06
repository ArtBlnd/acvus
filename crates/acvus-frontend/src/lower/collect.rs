//! The signatures each lambda is used at.
//!
//! A lambda captures its environment once, where it is written (functions
//! §2): its value has a body at each function type it is used at. Those are
//! its instances, which the solved types name: a variable that is an
//! instance of the lambda's function, where it is called or given to what
//! takes a function. An instance written in a body that is itself a
//! lambda's is one at each instance of that lambda: so the signatures of a
//! lambda are found by going through every body, from the one the lambda is
//! written in, at every instance each is used at.

use std::collections::HashSet;

use acvus_ast::{AstId, Expr, Stmt};
use acvus_mir::ty::Ty;
use acvus_typeck::Type;

use super::at::{At, Table};
use super::syntax::{self, Into, Visit};

/// A body, as it is written.
#[derive(Clone, Copy)]
pub(super) enum Here<'s> {
    /// The unit's own: its statements and its tail.
    Unit(&'s [Stmt], Option<&'s Expr>),
    /// A lambda's.
    Lambda(&'s Expr),
}

/// Each signature the lambda `target`, written in `here`, is used at, with
/// the instance its body is lowered at there: in the order first met, each
/// once.
pub(super) fn signatures<'a, T>(
    target: AstId,
    here: Here<'a>,
    at: &At<'a>,
    table: &mut T,
) -> Vec<(Ty, At<'a>)>
where
    T: Table,
{
    let mut collect = Collect {
        target,
        found: Vec::new(),
        seen: HashSet::new(),
    };
    collect.body(here, at, table);
    collect.found
}

struct Collect<'a> {
    target: AstId,
    found: Vec<(Ty, At<'a>)>,
    /// Each lambda and signature whose body was gone through.
    seen: HashSet<(AstId, Ty)>,
}

impl<'a> Collect<'a> {
    /// Goes through `here` at `at`.
    fn body<T>(&mut self, here: Here<'a>, at: &At<'a>, table: &mut T)
    where
        T: Table,
    {
        let mut direct = Direct {
            at,
            calls: Vec::new(),
            lambdas: Vec::new(),
        };
        match here {
            Here::Unit(stmts, tail) => syntax::block(&mut direct, stmts, tail),
            Here::Lambda(Expr::Lambda { body, .. }) => syntax::expr(&mut direct, body),
            Here::Lambda(other) => panic!("a lambda's body is a lambda's, not {:?}", other.span()),
        }
        let Direct { calls, lambdas, .. } = direct;
        for call in calls {
            let call = &at.unit.calls[&call];
            let ends = [call.callee]
                .into_iter()
                .chain(call.arguments.iter().copied())
                .chain(call.parameters.iter().copied());
            for variable in ends {
                let Type::Instance { mapping, .. } = at.types.of(variable) else {
                    continue;
                };
                let Some(lambda) = at.lambdas.of_type(at.types, variable) else {
                    continue;
                };
                let signature = at.ty(variable, table);
                let within = at.within(&mapping, table);
                self.used(lambda.id, signature, within, table);
            }
        }
        // A lambda of no generic is one function type, used or not.
        for id in lambdas {
            let lambda = at.lambdas.get(id);
            if matches!(at.types.of(lambda.function), Type::Function { bound, .. } if bound.is_empty())
            {
                let signature = at.ty(lambda.function, table);
                self.used(id, signature, at.clone(), table);
            }
        }
    }

    /// The lambda `id` is used at `signature`, its body at `at`.
    fn used<T>(&mut self, id: AstId, signature: Ty, at: At<'a>, table: &mut T)
    where
        T: Table,
    {
        if !self.seen.insert((id, signature)) {
            return;
        }
        let body = Here::Lambda(at.lambdas.get(id).expr);
        self.body(body, &at, table);
        if id == self.target {
            self.found.push((signature, at));
        }
    }
}

/// The calls and the lambdas written directly in a body: not in a lambda
/// written in it.
struct Direct<'r, 'a> {
    at: &'r At<'a>,
    calls: Vec<AstId>,
    lambdas: Vec<AstId>,
}

impl<'s> Visit<'s> for Direct<'_, '_> {
    fn expr(&mut self, expr: &'s Expr) -> Into {
        let id = expr.id();
        if self.at.unit.calls.contains_key(&id) {
            self.calls.push(id);
        }
        match expr {
            Expr::Lambda { .. } => {
                self.lambdas.push(id);
                Into::Not
            }
            _ => Into::Lambda,
        }
    }
}

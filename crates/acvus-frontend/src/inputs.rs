//! The inputs a unit reads, `$name`, in the order they are first read.
//!
//! An input is a parameter of the unit's function, so it is a variable of
//! that function: it is made before anything of the body is drawn, though it
//! is first read inside a lambda.

use acvus_ast::{ElseBranch, Expr, ForHead, Place, PlaceBase, RefKind, Root, Stmt, TupleElem};
use acvus_utils::Astr;

/// Each input read in `stmts` and then `tail`, once, in the order first read.
pub(crate) fn read_in(stmts: &[Stmt], tail: Option<&Expr>) -> Vec<Astr> {
    let mut inputs = Inputs(Vec::new());
    inputs.stmts(stmts);
    if let Some(tail) = tail {
        inputs.expr(tail);
    }
    inputs.0
}

struct Inputs(Vec<Astr>);

impl Inputs {
    fn read(&mut self, name: Astr) {
        if !self.0.contains(&name) {
            self.0.push(name);
        }
    }

    fn stmts(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            acvus_utils::grow(|| self.stmt(stmt));
        }
    }

    fn stmt(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Store { place, expr, .. } => {
                self.place(place);
                self.expr(expr);
            }
            Stmt::DerefStore { target, expr, .. } => {
                self.expr(target);
                self.expr(expr);
            }
            Stmt::Expr(expr)
            | Stmt::LetBind { expr, .. }
            | Stmt::Assign { expr, .. }
            | Stmt::Append { expr, .. } => self.expr(expr),
            Stmt::While { cond, body, .. } => {
                self.expr(cond);
                self.stmts(body);
            }
            Stmt::WhileLet { source, body, .. } => {
                self.expr(source);
                self.stmts(body);
            }
            Stmt::For { head, body, .. } => {
                match head {
                    ForHead::Value(expr) => self.expr(expr),
                    ForHead::Range { lo, hi } => {
                        self.expr(lo);
                        self.expr(hi);
                    }
                }
                self.stmts(body);
            }
            Stmt::Anyorder { body, .. } => self.stmts(body),
            // A `fn` is a function of its own, and reads no input of the
            // unit it is declared in.
            Stmt::FnDecl(_)
            | Stmt::LetUninit { .. }
            | Stmt::Break { .. }
            | Stmt::Continue { .. }
            | Stmt::Text { .. } => {}
            Stmt::Error(never) => match *never {},
        }
    }

    fn place(&mut self, place: &Place) {
        match place {
            Place::Field { object, .. } => self.place(object),
            Place::Base(PlaceBase::Root {
                root: Root::ExternParam(name),
                ..
            }) => self.read(*name),
            Place::Base(PlaceBase::Root { .. }) => {}
            Place::Base(PlaceBase::Element {
                container, index, ..
            }) => {
                self.expr(container.expr());
                self.expr(index);
            }
        }
    }

    fn block(&mut self, stmts: &[Stmt], tail: Option<&Expr>) {
        self.stmts(stmts);
        if let Some(tail) = tail {
            self.expr(tail);
        }
    }

    fn expr(&mut self, expr: &Expr) {
        acvus_utils::grow(|| self.expr_level(expr));
    }

    fn expr_level(&mut self, expr: &Expr) {
        match expr {
            Expr::Ident {
                name,
                ref_kind: RefKind::ExternParam,
                ..
            } => self.read(name.name),
            Expr::Ident { .. } | Expr::Literal { .. } | Expr::ContextRef { .. } => {}
            Expr::BinaryOp { left, right, .. } | Expr::Pipe { left, right, .. } => {
                self.expr(left);
                self.expr(right);
            }
            Expr::UnaryOp { operand: inner, .. }
            | Expr::FieldAccess { object: inner, .. }
            | Expr::Lambda { body: inner, .. }
            | Expr::Paren { inner, .. }
            | Expr::Borrow { place: inner, .. }
            | Expr::Cast { expr: inner, .. }
            | Expr::Try { inner, .. }
            | Expr::Return { value: inner, .. } => self.expr(inner),
            Expr::Index { object, index, .. } => {
                self.expr(object);
                self.expr(index);
            }
            Expr::FuncCall { func, args, .. } => {
                self.expr(func);
                for arg in args.exprs() {
                    self.expr(arg);
                }
            }
            Expr::MethodCall { receiver, args, .. } => {
                self.expr(receiver);
                for arg in args {
                    self.expr(arg);
                }
            }
            Expr::List { head, tail, .. } => {
                for element in head.iter().chain(tail) {
                    self.expr(element);
                }
            }
            Expr::Group { elements, .. } => {
                for element in elements {
                    self.expr(element);
                }
            }
            Expr::Object { fields, .. } | Expr::Struct { fields, .. } => {
                for field in fields {
                    self.expr(&field.value);
                }
            }
            Expr::Tuple { elements, .. } => {
                for element in elements {
                    if let TupleElem::Expr(element) = element {
                        self.expr(element);
                    }
                }
            }
            Expr::Variant { payload, .. } => {
                if let Some(payload) = payload {
                    self.expr(payload);
                }
            }
            Expr::Block { stmts, tail, .. } => self.block(stmts, Some(tail)),
            Expr::If {
                cond,
                then_body,
                then_tail,
                else_branch,
                ..
            } => {
                self.expr(cond);
                self.block(then_body, then_tail.as_deref());
                self.else_branch(else_branch.as_deref());
            }
            Expr::IfLet {
                source,
                then_body,
                then_tail,
                else_branch,
                ..
            } => {
                self.expr(source);
                self.block(then_body, then_tail.as_deref());
                self.else_branch(else_branch.as_deref());
            }
            Expr::Match {
                scrutinee, arms, ..
            } => {
                self.expr(scrutinee);
                for arm in arms {
                    self.block(&arm.body, arm.tail.as_deref());
                }
            }
            Expr::Error(never) => match *never {},
        }
    }

    fn else_branch(&mut self, branch: Option<&ElseBranch>) {
        match branch {
            None => {}
            Some(ElseBranch::ElseIf(expr)) => self.expr(expr),
            Some(ElseBranch::Else { body, tail, .. }) => self.block(body, tail.as_deref()),
        }
    }
}

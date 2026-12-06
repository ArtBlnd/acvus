//! Drawing a body: each statement and each expression as what it is in the
//! program.

use std::collections::HashMap;

use acvus_ast::{
    Args, AstId, BinOp, Binder, ElseBranch, Expr, IntWidth, Literal, RefKind, Span, Stmt,
    TupleElem, UnaryOp, UseDecl,
};
use acvus_typeck::type_system::{self, Acvus, Layer, Scalar, lifetime};
use acvus_typeck::{Case, Lower, Typing, Variable};
use acvus_utils::{Astr, Interner, QualifiedRef};

use crate::{Call, Capture, Drawn, Error, Name, Names, Unit};

/// What a name written in a body stands for.
enum Resolved {
    /// A binding in scope: its variable, its binder's id, and the function
    /// it is of.
    Local(Variable, AstId, usize),
    /// The function from outside the unit at this name.
    Outside(QualifiedRef),
}

/// One scope of bindings: the function it is of, by its place among the
/// functions being drawn, and each name with its variable and its binder's
/// id.
type Scope = (usize, Vec<(Astr, Variable, AstId)>);

pub(crate) struct Drawer<'n> {
    interner: &'n Interner,
    names: &'n Names,
    /// What each `use` brings in, by its last segment.
    uses: HashMap<Astr, QualifiedRef>,
    typing: Typing<Acvus>,
    /// The result of each function being drawn, the innermost last: what its
    /// tail and each `return` are below.
    results: Vec<Variable>,
    /// The lambda each function being drawn is, the innermost last: its id
    /// and whether it captures by move; none for the unit itself.
    lambdas: Vec<Option<(AstId, bool)>>,
    /// The bindings in scope, the innermost scope last.
    scopes: Vec<Scope>,
    /// What each lambda captures.
    captures: HashMap<AstId, Vec<(Name, Capture)>>,
    /// Whether the name being drawn is written or lent `&mut`.
    exclusive: bool,
    inputs: Vec<(Astr, Variable)>,
    exprs: HashMap<AstId, Variable>,
    calls: HashMap<AstId, Call>,
    bindings: HashMap<AstId, Variable>,
    imported: HashMap<Variable, QualifiedRef>,
    resolved: HashMap<AstId, Name>,
    /// The lends drawn so far: each is a loan of its own (a brand).
    lends: u32,
    errors: Vec<Error>,
}

impl<'n> Drawer<'n> {
    pub(crate) fn new(interner: &'n Interner, names: &'n Names) -> Self {
        Self {
            interner,
            names,
            uses: HashMap::new(),
            typing: Typing::default(),
            results: Vec::new(),
            lambdas: Vec::new(),
            scopes: Vec::new(),
            captures: HashMap::new(),
            exclusive: false,
            inputs: Vec::new(),
            exprs: HashMap::new(),
            calls: HashMap::new(),
            bindings: HashMap::new(),
            imported: HashMap::new(),
            resolved: HashMap::new(),
            lends: 0,
            errors: Vec::new(),
        }
    }

    /// The drawing, of the unit that is the function `function` with the
    /// result `result`.
    pub(crate) fn finish(self, function: Variable, result: Variable) -> Drawn {
        Drawn {
            typing: self.typing,
            unit: Unit {
                function,
                result,
                inputs: self.inputs,
                exprs: self.exprs,
                calls: self.calls,
                bindings: self.bindings,
                imported: self.imported,
                names: self.resolved,
                captures: self.captures,
                errors: self.errors,
            },
        }
    }

    /// Brings in what each of `uses` names, by its last segment.
    pub(crate) fn uses(&mut self, uses: &[UseDecl]) {
        for path in uses.iter().flat_map(|use_decl| &use_decl.imports) {
            if self.names.contains(path.name) {
                self.uses.insert(path.name.name, path.name);
            } else {
                self.errors.push(Error::Unresolved {
                    name: path.name,
                    span: path.name_span,
                });
            }
        }
    }

    /// The inputs `names` of the unit, each a variable of the function being
    /// drawn: its parameters, in that order.
    pub(crate) fn inputs(&mut self, names: Vec<Astr>) -> Vec<Variable> {
        for name in names {
            let input = self.typing.variable();
            self.inputs.push((name, input));
        }
        self.inputs.iter().map(|(_, input)| *input).collect()
    }

    // -- Functions -------------------------------------------------------------------

    /// Begins a function: what is drawn until it is closed is of it. Its
    /// result is a variable of it. `lambda` is the lambda it is, and whether
    /// it captures by move; none for the unit.
    pub(crate) fn open(&mut self, lambda: Option<(AstId, bool)>) -> Variable {
        self.typing.enter();
        let result = self.typing.variable();
        self.results.push(result);
        self.lambdas.push(lambda);
        self.scopes.push((self.lambdas.len() - 1, Vec::new()));
        result
    }

    /// Ends the function being drawn, whose body gives `given`: the function
    /// from `parameters` to its result.
    pub(crate) fn close(&mut self, given: Variable, parameters: &[Variable]) -> Variable {
        let result = self.results.pop().expect("a function is drawn");
        self.lambdas.pop();
        self.scopes.pop();
        self.typing.bound(given, result);
        let layer = type_system::function(parameters.iter().copied(), result);
        self.typing.function(layer)
    }

    // -- Statements ------------------------------------------------------------------

    pub(crate) fn stmt(&mut self, stmt: &Stmt) {
        acvus_utils::grow(|| self.stmt_level(stmt));
    }

    fn stmt_level(&mut self, stmt: &Stmt) {
        match stmt {
            Stmt::Expr(expr) => {
                self.expr(expr);
            }
            Stmt::LetBind { binder, expr, .. } => {
                let given = self.expr(expr);
                let place = self.typing.variable();
                self.typing.bound(given, place);
                self.bind(binder, place);
            }
            Stmt::LetUninit { binder, .. } => {
                let place = self.typing.variable();
                self.bind(binder, place);
            }
            Stmt::Assign {
                id,
                name,
                name_span,
                expr,
                ..
            } => {
                let given = self.expr(expr);
                match self.local(*name) {
                    Some((place, binder, frame)) => {
                        self.resolved.insert(*id, Name::Binding(binder));
                        self.exclusive = true;
                        self.captured(Name::Binding(binder), frame);
                        self.exclusive = false;
                        self.typing.bound(given, place);
                    }
                    None => self.errors.push(Error::Unresolved {
                        name: QualifiedRef::root(*name),
                        span: *name_span,
                    }),
                }
            }
            Stmt::Store { span, .. } => self.not_yet_here("a store into a place", *span),
            Stmt::DerefStore { span, .. } => {
                self.not_yet_here("a store through a reference", *span);
            }
            Stmt::While { span, .. } => self.not_yet_here("a `while`", *span),
            Stmt::WhileLet { span, .. } => self.not_yet_here("a `while let`", *span),
            Stmt::For { span, .. } => self.not_yet_here("a `for`", *span),
            Stmt::Break { span, .. } => self.not_yet_here("a `break`", *span),
            Stmt::Continue { span, .. } => self.not_yet_here("a `continue`", *span),
            Stmt::Anyorder { span, .. } => self.not_yet_here("an `anyorder`", *span),
            Stmt::FnDecl(decl) => self.not_yet_here("a `fn`", decl.span),
            Stmt::Text { span, .. } => self.not_yet_here("a template's text", *span),
            Stmt::Append { span, .. } => self.not_yet_here("a template's `{{ }}`", *span),
            Stmt::Error(never) => match *never {},
        }
    }

    /// The statements `stmts` and then `tail`, in a scope of their own: what
    /// `tail` gives, or `()` without one.
    fn block(&mut self, stmts: &[Stmt], tail: Option<&Expr>) -> Variable {
        self.scopes.push((self.lambdas.len() - 1, Vec::new()));
        for stmt in stmts {
            self.stmt(stmt);
        }
        let given = match tail {
            Some(tail) => self.expr(tail),
            None => self.unit(),
        };
        self.scopes.pop();
        given
    }

    // -- Expressions -----------------------------------------------------------------

    pub(crate) fn expr(&mut self, expr: &Expr) -> Variable {
        acvus_utils::grow(|| {
            let variable = self.expr_level(expr);
            self.exprs.insert(expr.id(), variable);
            variable
        })
    }

    fn expr_level(&mut self, expr: &Expr) -> Variable {
        match expr {
            Expr::Literal { value, span, .. } => self.literal(value, *span),
            Expr::Ident {
                id,
                name,
                ref_kind: RefKind::Value,
                span,
            } => self.name(*id, *name, *span),
            Expr::Ident {
                id,
                name,
                ref_kind: RefKind::ExternParam,
                ..
            } => {
                self.resolved.insert(*id, Name::Input(name.name));
                // An input is a parameter of the unit, the outermost function.
                self.captured(Name::Input(name.name), 0);
                self.input(name.name)
            }
            Expr::Paren { inner, .. } => self.expr(inner),
            Expr::Borrow { mutable, place, .. } => {
                let exclusive = std::mem::replace(&mut self.exclusive, *mutable);
                let target = self.expr(place);
                self.exclusive = exclusive;
                let lifetime = self.lent();
                self.written(type_system::reference(*mutable, target, lifetime))
            }
            Expr::FuncCall {
                id,
                func,
                args,
                span,
            } => {
                let Args::Positional(args) = args else {
                    return self.not_yet("a call by named arguments", *span);
                };
                let mut arguments = Vec::with_capacity(args.len());
                for arg in args {
                    arguments.push(self.expr(arg));
                }
                let function = self.expr(func);
                self.call(*id, function, &arguments)
            }
            Expr::Pipe {
                id, left, right, ..
            } => {
                let argument = self.expr(left);
                let function = self.expr(right);
                self.call(*id, function, &[argument])
            }
            Expr::BinaryOp {
                id,
                left,
                op,
                right,
                span,
            } => self.binary(*id, left, *op, right, *span),
            Expr::UnaryOp {
                id,
                op,
                operand,
                span,
            } => self.unary(*id, *op, operand, *span),
            Expr::Lambda {
                id,
                captures_by_move,
                params,
                body,
                ..
            } => self.lambda(*id, *captures_by_move, params, body),
            Expr::Block { stmts, tail, .. } => self.block(stmts, Some(tail)),
            Expr::If {
                cond,
                then_body,
                then_tail,
                else_branch,
                ..
            } => {
                let condition = self.expr(cond);
                self.is_bool(condition);
                let then = self.block(then_body, then_tail.as_deref());
                let otherwise = match else_branch.as_deref() {
                    None => self.unit(),
                    Some(ElseBranch::ElseIf(expr)) => self.expr(expr),
                    Some(ElseBranch::Else { body, tail, .. }) => self.block(body, tail.as_deref()),
                };
                let met = self.typing.variable();
                self.typing.bound(then, met);
                self.typing.bound(otherwise, met);
                met
            }
            Expr::Return { value, .. } => {
                let given = self.expr(value);
                let result = *self.results.last().expect("a body is drawn in a function");
                self.typing.bound(given, result);
                let never = self.typing.variable();
                self.typing.bound(Lower::Never, never);
                never
            }
            Expr::Tuple { elements, span, .. } => self.tuple(elements, *span),
            Expr::FieldAccess { span, .. } => self.not_yet("a field access", *span),
            Expr::Index { span, .. } => self.not_yet("an index", *span),
            Expr::MethodCall { span, .. } => self.not_yet("a method call", *span),
            Expr::List { span, .. } => self.not_yet("a list", *span),
            Expr::Group { span, .. } => self.not_yet("a group", *span),
            Expr::Object { span, .. } => self.not_yet("an object", *span),
            Expr::Struct { span, .. } => self.not_yet("a struct value", *span),
            Expr::ContextRef { span, .. } => self.not_yet("a context", *span),
            Expr::Variant { span, .. } => self.not_yet("a variant", *span),
            Expr::Cast { span, .. } => self.not_yet("an `as`", *span),
            Expr::Try { span, .. } => self.not_yet("a `?`", *span),
            Expr::Match { span, .. } => self.not_yet("a `match`", *span),
            Expr::IfLet { span, .. } => self.not_yet("an `if let`", *span),
            Expr::Error(never) => match *never {},
        }
    }

    fn literal(&mut self, value: &Literal, span: Span) -> Variable {
        match value {
            Literal::Int(_) => self.one_of(type_system::integer()),
            Literal::Float(_) => self.one_of(type_system::float()),
            Literal::IntOf(suffixed) => self.scalar(scalar_of(suffixed.width)),
            Literal::Bool(_) => self.scalar(Scalar::Bool),
            Literal::Char(_) => self.scalar(Scalar::Char),
            Literal::Unit => self.unit(),
            Literal::String(_) => {
                let text = self.scalar(Scalar::Str);
                // A literal lends nothing of the program.
                let lifetime = self.written(type_system::lifetime([]));
                self.written(type_system::reference(false, text, lifetime))
            }
            Literal::Bytes(_) => self.not_yet("a byte string", span),
            Literal::List(_) => self.not_yet("a list literal", span),
        }
    }

    /// `(a, b)`, and `()` with no element.
    fn tuple(&mut self, elements: &[TupleElem], span: Span) -> Variable {
        let mut parts = Vec::with_capacity(elements.len());
        for element in elements {
            match element {
                TupleElem::Expr(expr) => parts.push(self.expr(expr)),
                TupleElem::Wildcard(_) => return self.not_yet("a `_` in a tuple", span),
            }
        }
        self.written(type_system::tuple(parts))
    }

    /// A name written as a value by the expression `id`: a binding, or the
    /// function from outside at the name.
    fn name(&mut self, id: AstId, name: QualifiedRef, span: Span) -> Variable {
        match self.resolve(name, span) {
            Some(Resolved::Local(variable, binder, frame)) => {
                self.resolved.insert(id, Name::Binding(binder));
                self.captured(Name::Binding(binder), frame);
                variable
            }
            Some(Resolved::Outside(name)) => {
                self.resolved.insert(id, Name::Outside(name));
                self.imported(name)
            }
            None => self.typing.variable(),
        }
    }

    /// The input `$name` of the unit, a parameter of it.
    fn input(&mut self, name: Astr) -> Variable {
        let found = self.inputs.iter().find(|(own, _)| *own == name);
        let (_, input) = found.expect("every input the unit reads is a parameter of it");
        *input
    }

    fn lambda(&mut self, id: AstId, by_move: bool, params: &[Binder], body: &Expr) -> Variable {
        self.open(Some((id, by_move)));
        let mut parameters = Vec::with_capacity(params.len());
        for param in params {
            let parameter = self.typing.variable();
            self.bind(param, parameter);
            parameters.push(parameter);
        }
        let given = self.expr(body);
        self.close(given, &parameters)
    }

    // -- Calls -----------------------------------------------------------------------

    /// `function` applied to `arguments`, the call `id` makes: what it gives.
    ///
    /// Each argument goes to a use of its own, and the use to the parameter
    /// as the call takes it. The function goes to the call's own variable,
    /// which is a function from those parameters to what the call gives: an
    /// instance of it, where it is of generics.
    fn call(&mut self, id: AstId, function: Variable, arguments: &[Variable]) -> Variable {
        let mut uses = Vec::with_capacity(arguments.len());
        let mut parameters = Vec::with_capacity(arguments.len());
        for given in arguments {
            let used = self.typing.variable();
            self.typing.bound(*given, used);
            let parameter = self.typing.variable();
            self.typing.bound(used, parameter);
            uses.push(used);
            parameters.push(parameter);
        }
        let result = self.typing.variable();
        let callee = self.typing.variable();
        self.typing.bound(function, callee);
        let taken = type_system::function(parameters.iter().copied(), result);
        self.typing.bound(taken, callee);
        self.calls.insert(
            id,
            Call {
                function,
                callee,
                arguments: uses,
                parameters,
                result,
            },
        );
        result
    }

    /// The function at `name`, drawn here from its signature.
    fn imported(&mut self, name: QualifiedRef) -> Variable {
        let signature = self
            .names
            .get(name)
            .expect("a name that resolves outside has a function at it");
        let function = self.typing.import(signature);
        self.imported.insert(function, name);
        function
    }

    // -- Operators -------------------------------------------------------------------

    fn binary(&mut self, id: AstId, left: &Expr, op: BinOp, right: &Expr, span: Span) -> Variable {
        match op {
            BinOp::Add => self.arithmetic(id, "add", &[left, right], span),
            BinOp::Sub => self.arithmetic(id, "sub", &[left, right], span),
            BinOp::Mul => self.arithmetic(id, "mul", &[left, right], span),
            BinOp::Div => self.arithmetic(id, "div", &[left, right], span),
            BinOp::Mod => self.arithmetic(id, "rem", &[left, right], span),
            BinOp::Eq | BinOp::Neq => self.comparison(id, "eq", left, right, span),
            BinOp::Lt | BinOp::Gt | BinOp::Lte | BinOp::Gte => {
                // An ordering is what `core::cmp` answers, read as a `bool`.
                self.comparison(id, "cmp", left, right, span);
                self.scalar(Scalar::Bool)
            }
            BinOp::And | BinOp::Or => {
                for operand in [left, right] {
                    let variable = self.expr(operand);
                    self.is_bool(variable);
                }
                self.scalar(Scalar::Bool)
            }
            BinOp::Xor | BinOp::BitAnd | BinOp::Shl | BinOp::Shr => {
                self.not_yet("a bitwise operator", span)
            }
        }
    }

    fn unary(&mut self, id: AstId, op: UnaryOp, operand: &Expr, span: Span) -> Variable {
        match op {
            UnaryOp::Neg => self.arithmetic(id, "neg", &[operand], span),
            UnaryOp::Not => {
                let variable = self.expr(operand);
                self.is_bool(variable);
                self.scalar(Scalar::Bool)
            }
            UnaryOp::Deref => self.not_yet("a `*`", span),
        }
    }

    /// A call of `core::named` on `operands` as they are: an arithmetic
    /// operator takes its operands by value (operators §2).
    fn arithmetic(&mut self, id: AstId, named: &str, operands: &[&Expr], span: Span) -> Variable {
        let mut arguments = Vec::with_capacity(operands.len());
        for operand in operands {
            arguments.push(self.expr(operand));
        }
        let Some(function) = self.lang_item(named, span) else {
            return self.typing.variable();
        };
        self.call(id, function, &arguments)
    }

    /// A call of `core::named` on `left` and `right`, each taken as `&` of
    /// what is below its references, as a receiver written `&self` is.
    fn comparison(
        &mut self,
        id: AstId,
        named: &str,
        left: &Expr,
        right: &Expr,
        span: Span,
    ) -> Variable {
        let mut arguments = Vec::with_capacity(2);
        for operand in [left, right] {
            let variable = self.expr(operand);
            let below = self.typing.below_references(variable);
            let lifetime = self.lent();
            arguments.push(self.written(type_system::reference(false, below, lifetime)));
        }
        let Some(function) = self.lang_item(named, span) else {
            return self.typing.variable();
        };
        self.call(id, function, &arguments)
    }

    /// `core::named`, a lang item, drawn here: none where the unit sees no
    /// function at it, which is the error at `span`.
    fn lang_item(&mut self, named: &str, span: Span) -> Option<Variable> {
        let core = self.interner.namespace(&[self.interner.intern("core")]);
        let name = QualifiedRef::qualified(core, self.interner.intern(named));
        if !self.names.contains(name) {
            self.errors.push(Error::Unresolved { name, span });
            return None;
        }
        Some(self.imported(name))
    }

    // -- Names and bindings ------------------------------------------------------------

    fn resolve(&mut self, name: QualifiedRef, span: Span) -> Option<Resolved> {
        if name.namespace.is_root() {
            if let Some((variable, binder, frame)) = self.local(name.name) {
                return Some(Resolved::Local(variable, binder, frame));
            }
            if let Some(whole) = self.uses.get(&name.name) {
                return Some(Resolved::Outside(*whole));
            }
        }
        if self.names.contains(name) {
            return Some(Resolved::Outside(name));
        }
        self.errors.push(Error::Unresolved { name, span });
        None
    }

    /// The binding `name` is in scope: its variable, its binder's id, and
    /// the function it is of.
    fn local(&self, name: Astr) -> Option<(Variable, AstId, usize)> {
        self.scopes.iter().rev().find_map(|(frame, scope)| {
            let (_, variable, binder) = scope.iter().rev().find(|(own, _, _)| *own == name)?;
            Some((*variable, *binder, *frame))
        })
    }

    /// `name`, of the function at `frame`, is read here: each lambda between
    /// that function and here captures it.
    fn captured(&mut self, name: Name, frame: usize) {
        let inside = self.lambdas.iter().skip(frame + 1).flatten().copied();
        for (lambda, by_move) in inside.collect::<Vec<_>>() {
            let how = match (by_move, self.exclusive) {
                (true, _) => Capture::Move,
                (false, true) => Capture::Exclusive,
                (false, false) => Capture::Shared,
            };
            let captures = self.captures.entry(lambda).or_default();
            match captures.iter_mut().find(|(own, _)| *own == name) {
                Some((_, held)) if *held == Capture::Shared => *held = how,
                Some(_) => {}
                None => captures.push((name, how)),
            }
        }
    }

    fn bind(&mut self, binder: &Binder, variable: Variable) {
        self.bindings.insert(binder.id, variable);
        self.scopes
            .last_mut()
            .expect("a body is drawn in a scope")
            .1
            .push((binder.name, variable, binder.id));
    }

    // -- Types -----------------------------------------------------------------------

    /// A value of the type `layer` writes: at least it.
    fn written(&mut self, layer: Layer) -> Variable {
        let variable = self.typing.variable();
        self.typing.bound(layer, variable);
        variable
    }

    /// The lifetime of a lend: of the loan it makes, one of its own.
    fn lent(&mut self) -> Variable {
        let origin = lifetime::Origin(self.lends);
        self.lends += 1;
        self.written(type_system::lifetime([origin]))
    }

    /// A value that is one of `cases`, as a literal is.
    fn one_of(&mut self, cases: Vec<Case<Acvus>>) -> Variable {
        let variable = self.typing.variable();
        self.typing.bound(Lower::one_of(cases), variable);
        variable
    }

    fn scalar(&mut self, scalar: Scalar) -> Variable {
        self.written(type_system::scalar(scalar))
    }

    pub(crate) fn unit(&mut self) -> Variable {
        self.written(type_system::tuple([]))
    }

    /// `variable` goes where a `bool` is taken.
    fn is_bool(&mut self, variable: Variable) {
        let truth = self.scalar(Scalar::Bool);
        self.typing.bound(variable, truth);
    }

    /// Records that `construct` at `span` is not drawn, and gives a variable
    /// nothing is said of in its place.
    fn not_yet(&mut self, construct: &'static str, span: Span) -> Variable {
        self.not_yet_here(construct, span);
        self.typing.variable()
    }

    fn not_yet_here(&mut self, construct: &'static str, span: Span) {
        self.errors.push(Error::NotYet { construct, span });
    }
}

fn scalar_of(width: IntWidth) -> Scalar {
    match width {
        IntWidth::I8 => Scalar::I8,
        IntWidth::I16 => Scalar::I16,
        IntWidth::I32 => Scalar::I32,
        IntWidth::I64 => Scalar::I64,
        IntWidth::U8 => Scalar::U8,
        IntWidth::U16 => Scalar::U16,
        IntWidth::U32 => Scalar::U32,
        IntWidth::U64 => Scalar::U64,
    }
}

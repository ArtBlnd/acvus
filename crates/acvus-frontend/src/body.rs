//! Drawing a body: each statement and each expression as what it is in the
//! graph.

use std::collections::HashMap;

use acvus_ast::{
    Args, AstId, BinOp, Binder, ElseBranch, Expr, IntWidth, Literal, RefKind, Span, Stmt,
    TupleElem, UnaryOp, UseDecl,
};
use acvus_typeck::ClassId;
use acvus_typeck::type_model::{
    Callee, Exact, Indexed, IntRange, Mutability, Required, Scalar, Shape, Typing,
};
use acvus_utils::{Astr, Interner, QualifiedRef};

use crate::{Coercions, Drawn, Error, Names};

/// A function being drawn: what is written in it is drawn in its class, and
/// each value it gives, its tail's and each `return`'s, is bound below its
/// result.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Frame {
    function: ClassId,
    result: ClassId,
}

/// What a name written in a body stands for.
enum Resolved {
    /// A binding in scope.
    Local(ClassId),
    /// The functions from outside the unit at this name.
    Outside(QualifiedRef),
}

pub(crate) struct Drawer<'n> {
    interner: &'n Interner,
    names: &'n Names,
    /// What each `use` brings in, by its last segment.
    uses: HashMap<Astr, QualifiedRef>,
    typing: Typing,
    coercions: Coercions,
    /// The classes drawn for the functions at each name, once a call of the
    /// name is drawn.
    imported: HashMap<QualifiedRef, Vec<ClassId>>,
    /// The name each of those classes stands at.
    named: HashMap<ClassId, QualifiedRef>,
    /// The functions being drawn, the innermost last.
    frames: Vec<Frame>,
    /// The bindings in scope, the innermost scope last.
    scopes: Vec<Vec<(Astr, ClassId)>>,
    inputs: Vec<(Astr, ClassId)>,
    exprs: HashMap<AstId, ClassId>,
    calls: HashMap<AstId, ClassId>,
    bindings: HashMap<AstId, ClassId>,
    castings: HashMap<(AstId, usize), ClassId>,
    adjustments: HashMap<(AstId, usize), ClassId>,
    errors: Vec<Error>,
}

impl<'n> Drawer<'n> {
    pub(crate) fn new(interner: &'n Interner, names: &'n Names) -> Self {
        let mut typing = Typing::default();
        let coercions = coercions(&mut typing);
        Self {
            interner,
            names,
            uses: HashMap::new(),
            typing,
            coercions,
            imported: HashMap::new(),
            named: HashMap::new(),
            frames: Vec::new(),
            scopes: Vec::new(),
            inputs: Vec::new(),
            exprs: HashMap::new(),
            calls: HashMap::new(),
            bindings: HashMap::new(),
            castings: HashMap::new(),
            adjustments: HashMap::new(),
            errors: Vec::new(),
        }
    }

    pub(crate) fn finish(self, frame: Frame) -> Drawn {
        Drawn {
            typing: self.typing,
            function: frame.function,
            result: frame.result,
            inputs: self.inputs,
            coercions: self.coercions,
            exprs: self.exprs,
            calls: self.calls,
            bindings: self.bindings,
            castings: self.castings,
            adjustments: self.adjustments,
            named: self.named,
            errors: self.errors,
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

    /// The parameters of the unit: the inputs it read.
    pub(crate) fn inputs(&self) -> Vec<ClassId> {
        self.inputs.iter().map(|(_, class)| *class).collect()
    }

    // -- Functions -------------------------------------------------------------------

    /// Begins a function: what is drawn until it is closed is drawn in it.
    pub(crate) fn open(&mut self) -> Frame {
        let frame = Frame {
            function: self.typing.function_class(),
            result: self.typing.hole(),
        };
        self.frames.push(frame);
        self.scopes.push(Vec::new());
        frame
    }

    /// Ends the function `frame`, whose body gives `given`: it is the
    /// function of `parameters` to its result.
    pub(crate) fn close(&mut self, frame: Frame, given: ClassId, parameters: &[ClassId]) {
        self.typing.bound(given, frame.result);
        self.scopes.pop();
        self.frames.pop();
        self.typing
            .function_of(frame.function, parameters, frame.result);
    }

    fn within(&self) -> ClassId {
        self.frames
            .last()
            .expect("a body is drawn in a function")
            .function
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
                name,
                name_span,
                expr,
                ..
            } => {
                let given = self.expr(expr);
                match self.local(*name) {
                    Some(place) => self.typing.bound(given, place),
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
    fn block(&mut self, stmts: &[Stmt], tail: Option<&Expr>) -> ClassId {
        self.scopes.push(Vec::new());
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

    pub(crate) fn expr(&mut self, expr: &Expr) -> ClassId {
        acvus_utils::grow(|| {
            let class = self.expr_level(expr);
            self.exprs.insert(expr.id(), class);
            class
        })
    }

    fn expr_level(&mut self, expr: &Expr) -> ClassId {
        match expr {
            Expr::Literal { value, span, .. } => self.literal(value, *span),
            Expr::Ident {
                name,
                ref_kind: RefKind::Value,
                span,
                ..
            } => self.name(*name, *span),
            Expr::Ident {
                name,
                ref_kind: RefKind::ExternParam,
                ..
            } => self.input(name.name),
            Expr::Paren { inner, .. } => self.expr(inner),
            Expr::Borrow { mutable, place, .. } => {
                let target = self.expr(place);
                self.reference(*mutable, target)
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
                self.call(*id, func, arguments)
            }
            Expr::Pipe {
                id, left, right, ..
            } => {
                let argument = self.expr(left);
                self.call(*id, right, vec![argument])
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
            Expr::Lambda { params, body, .. } => self.lambda(params, body),
            Expr::Block { stmts, tail, .. } => self.block(stmts, Some(tail)),
            Expr::If {
                cond,
                then_body,
                then_tail,
                else_branch,
                ..
            } => {
                let condition = self.expr(cond);
                self.is_of(condition, Scalar::Bool);
                let then = self.block(then_body, then_tail.as_deref());
                let otherwise = match else_branch.as_deref() {
                    None => self.unit(),
                    Some(ElseBranch::ElseIf(expr)) => self.expr(expr),
                    Some(ElseBranch::Else { body, tail, .. }) => self.block(body, tail.as_deref()),
                };
                let met = self.typing.variable();
                self.typing.join_in(self.within(), met, &[then, otherwise]);
                met
            }
            Expr::Return { value, .. } => {
                let given = self.expr(value);
                let frame = *self.frames.last().expect("a body is drawn in a function");
                self.typing.bound(given, frame.result);
                self.typing.never()
            }
            Expr::FieldAccess { span, .. } => self.not_yet("a field access", *span),
            Expr::Index { span, .. } => self.not_yet("an index", *span),
            Expr::MethodCall { span, .. } => self.not_yet("a method call", *span),
            Expr::List { span, .. } => self.not_yet("a list", *span),
            Expr::Group { span, .. } => self.not_yet("a group", *span),
            Expr::Object { span, .. } => self.not_yet("an object", *span),
            Expr::Struct { span, .. } => self.not_yet("a struct value", *span),
            Expr::Tuple { elements, span, .. } => self.tuple(elements, *span),
            Expr::ContextRef { span, .. } => self.not_yet("a context", *span),
            Expr::Variant { span, .. } => self.not_yet("a variant", *span),
            Expr::Cast { span, .. } => self.not_yet("an `as`", *span),
            Expr::Try { span, .. } => self.not_yet("a `?`", *span),
            Expr::Match { span, .. } => self.not_yet("a `match`", *span),
            Expr::IfLet { span, .. } => self.not_yet("an `if let`", *span),
            Expr::Error(never) => match *never {},
        }
    }

    fn literal(&mut self, value: &Literal, span: Span) -> ClassId {
        match value {
            Literal::Int(value) => self.typing.integer(IntRange::for_signed(*value)),
            Literal::IntOf(suffixed) => self.scalar(scalar_of(suffixed.width)),
            Literal::Float(_) => self.typing.float(),
            Literal::Bool(_) => self.scalar(Scalar::Bool),
            Literal::Char(_) => self.scalar(Scalar::Char),
            Literal::Unit => self.unit(),
            Literal::String(_) => {
                let text = self.scalar(Scalar::Str);
                self.reference(false, text)
            }
            Literal::Bytes(_) => self.not_yet("a byte string", span),
            Literal::List(_) => self.not_yet("a list literal", span),
        }
    }

    /// `(a, b)`, and `()` with no element.
    fn tuple(&mut self, elements: &[TupleElem], span: Span) -> ClassId {
        let mut parts = Vec::with_capacity(elements.len());
        for element in elements {
            match element {
                TupleElem::Expr(expr) => parts.push(self.expr(expr)),
                TupleElem::Wildcard(_) => return self.not_yet("a `_` in a tuple", span),
            }
        }
        if parts.is_empty() {
            return self.unit();
        }
        self.typing.value(Exact::Tuple(parts.len()), parts)
    }

    /// A name written as a value: a binding, or the one function from outside
    /// at the name.
    fn name(&mut self, name: QualifiedRef, span: Span) -> ClassId {
        match self.resolve(name, span) {
            Some(Resolved::Local(class)) => class,
            Some(Resolved::Outside(name)) => match self.candidates(name).as_slice() {
                [function] => *function,
                _ => self.not_yet("a name of several functions as a value", span),
            },
            None => self.typing.variable(),
        }
    }

    /// The input `$name` of the unit, a parameter of it.
    fn input(&mut self, name: Astr) -> ClassId {
        if let Some((_, class)) = self.inputs.iter().find(|(own, _)| *own == name) {
            return *class;
        }
        let class = self.typing.hole();
        self.inputs.push((name, class));
        class
    }

    fn lambda(&mut self, params: &[Binder], body: &Expr) -> ClassId {
        let frame = self.open();
        let mut parameters = Vec::with_capacity(params.len());
        for param in params {
            let parameter = self.typing.hole();
            self.bind(param, parameter);
            parameters.push(parameter);
        }
        let given = self.expr(body);
        self.close(frame, given, &parameters);
        frame.function
    }

    // -- Calls -----------------------------------------------------------------------

    /// `func` applied to `arguments`, the call `id` makes: what it gives.
    fn call(&mut self, id: AstId, func: &Expr, arguments: Vec<ClassId>) -> ClassId {
        if let Expr::Ident {
            name,
            ref_kind: RefKind::Value,
            span,
            ..
        } = func
        {
            match self.resolve(*name, *span) {
                Some(Resolved::Outside(name)) => return self.call_named(id, name, arguments),
                Some(Resolved::Local(callee)) => {
                    self.exprs.insert(func.id(), callee);
                    return self.call_value(id, callee, arguments);
                }
                None => return self.typing.variable(),
            }
        }
        let callee = self.expr(func);
        self.call_value(id, callee, arguments)
    }

    /// A call of the functions at `name`. Each argument is cast, unless every
    /// function there takes it at a bare hole.
    fn call_named(&mut self, id: AstId, name: QualifiedRef, arguments: Vec<ClassId>) -> ClassId {
        let callees = self.candidates(name);
        let within = self.within();
        let mut taken = Vec::with_capacity(arguments.len());
        for (place, argument) in arguments.into_iter().enumerate() {
            if !self.casts_at(name, place) {
                taken.push(argument);
                continue;
            }
            let cast = self
                .typing
                .apply_in(within, &self.coercions.all(), &[argument]);
            self.castings.insert((id, place), cast);
            taken.push(cast);
        }
        let given = self.typing.apply_in(within, &callees, &taken);
        self.calls.insert(id, given);
        given
    }

    /// A call of `callee`, a value: it takes its arguments as they are.
    fn call_value(&mut self, id: AstId, callee: ClassId, arguments: Vec<ClassId>) -> ClassId {
        let given = self.typing.apply_in(self.within(), &[callee], &arguments);
        self.calls.insert(id, given);
        given
    }

    /// Whether a call of `name` casts its argument at `place`: whether a
    /// function there writes anything but a bare hole at it.
    fn casts_at(&self, name: QualifiedRef, place: usize) -> bool {
        self.names.get(name).iter().any(|function| {
            function
                .parameters
                .get(place)
                .is_some_and(|parameter| !matches!(parameter, Shape::Hole(_)))
        })
    }

    /// The classes of the functions at `name`, drawn the first time they are
    /// asked for. What one requires by name is drawn before it.
    fn candidates(&mut self, name: QualifiedRef) -> Vec<ClassId> {
        if let Some(classes) = self.imported.get(&name) {
            return classes.clone();
        }
        // A name that is required on the way to itself has nothing at it yet.
        self.imported.insert(name, Vec::new());
        let functions = self.names.get(name);
        for required in functions.iter().flat_map(|function| &function.requires) {
            if let Required::Call {
                callee: Callee::Named(other),
                ..
            } = required
            {
                self.candidates(*other);
            }
        }
        let mut classes = Vec::with_capacity(functions.len());
        for function in functions {
            let imported = &self.imported;
            let class = self
                .typing
                .import(function, |other| {
                    imported.get(&other).cloned().unwrap_or_default()
                })
                .function;
            self.named.insert(class, name);
            classes.push(class);
        }
        self.imported.insert(name, classes.clone());
        classes
    }

    // -- Operators -------------------------------------------------------------------

    fn binary(&mut self, id: AstId, left: &Expr, op: BinOp, right: &Expr, span: Span) -> ClassId {
        match op {
            BinOp::Add => self.arithmetic(id, "add", &[left, right]),
            BinOp::Sub => self.arithmetic(id, "sub", &[left, right]),
            BinOp::Mul => self.arithmetic(id, "mul", &[left, right]),
            BinOp::Div => self.arithmetic(id, "div", &[left, right]),
            BinOp::Mod => self.arithmetic(id, "rem", &[left, right]),
            BinOp::Eq | BinOp::Neq => self.comparison(id, "eq", left, right),
            BinOp::Lt | BinOp::Gt | BinOp::Lte | BinOp::Gte => {
                // An ordering is what `core::cmp` answers, read as a `bool`.
                self.comparison(id, "cmp", left, right);
                self.scalar(Scalar::Bool)
            }
            BinOp::And | BinOp::Or => {
                for operand in [left, right] {
                    let class = self.expr(operand);
                    self.is_of(class, Scalar::Bool);
                }
                self.scalar(Scalar::Bool)
            }
            BinOp::Xor | BinOp::BitAnd | BinOp::Shl | BinOp::Shr => {
                self.not_yet("a bitwise operator", span)
            }
        }
    }

    fn unary(&mut self, id: AstId, op: UnaryOp, operand: &Expr, span: Span) -> ClassId {
        match op {
            UnaryOp::Neg => self.arithmetic(id, "neg", &[operand]),
            UnaryOp::Not => {
                let class = self.expr(operand);
                self.is_of(class, Scalar::Bool);
                self.scalar(Scalar::Bool)
            }
            UnaryOp::Deref => self.not_yet("a `*`", span),
        }
    }

    /// A call of `core::named` on `operands` as they are: an arithmetic
    /// operator takes its operands by value (operators §2).
    fn arithmetic(&mut self, id: AstId, named: &str, operands: &[&Expr]) -> ClassId {
        let mut arguments = Vec::with_capacity(operands.len());
        for operand in operands {
            arguments.push(self.expr(operand));
        }
        let name = self.core(named);
        self.call_named(id, name, arguments)
    }

    /// A call of `core::named` on `left` and `right`, each adjusted to the
    /// `&T` a comparison takes (operators §2): references are put on it or
    /// taken off it until it is one.
    fn comparison(&mut self, id: AstId, named: &str, left: &Expr, right: &Expr) -> ClassId {
        let within = self.within();
        let mut arguments = Vec::with_capacity(2);
        for (place, operand) in [left, right].into_iter().enumerate() {
            let class = self.expr(operand);
            let referent = self.typing.variable();
            let taken = self.reference(false, referent);
            self.typing.adjust_in(within, class, taken);
            self.adjustments.insert((id, place), taken);
            arguments.push(taken);
        }
        let name = self.core(named);
        self.call_named(id, name, arguments)
    }

    /// `core::named`, a lang item.
    fn core(&self, named: &str) -> QualifiedRef {
        let core = self.interner.namespace(&[self.interner.intern("core")]);
        QualifiedRef::qualified(core, self.interner.intern(named))
    }

    // -- Names and bindings ------------------------------------------------------------

    fn resolve(&mut self, name: QualifiedRef, span: Span) -> Option<Resolved> {
        if name.namespace.is_root() {
            if let Some(class) = self.local(name.name) {
                return Some(Resolved::Local(class));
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

    fn local(&self, name: Astr) -> Option<ClassId> {
        self.scopes
            .iter()
            .rev()
            .flat_map(|scope| scope.iter().rev())
            .find(|(own, _)| *own == name)
            .map(|(_, class)| *class)
    }

    fn bind(&mut self, binder: &Binder, class: ClassId) {
        self.bindings.insert(binder.id, class);
        self.scopes
            .last_mut()
            .expect("a body is drawn in a scope")
            .push((binder.name, class));
    }

    // -- Types -----------------------------------------------------------------------

    /// Bounds `class` below `scalar`: it is a value where a `scalar` is
    /// taken.
    fn is_of(&mut self, class: ClassId, scalar: Scalar) {
        let position = self.scalar(scalar);
        self.typing.bound(class, position);
    }

    fn scalar(&mut self, scalar: Scalar) -> ClassId {
        self.typing.value(Exact::Scalar(scalar), Vec::new())
    }

    pub(crate) fn unit(&mut self) -> ClassId {
        self.scalar(Scalar::Unit)
    }

    fn reference(&mut self, mutable: bool, target: ClassId) -> ClassId {
        let mutability = if mutable {
            Mutability::Mut
        } else {
            Mutability::Shared
        };
        self.typing.value(Indexed::Ref(mutability), vec![target])
    }

    /// Records that `construct` at `span` is not drawn, and gives a class
    /// nothing is said of in its place.
    fn not_yet(&mut self, construct: &'static str, span: Span) -> ClassId {
        self.not_yet_here(construct, span);
        self.typing.variable()
    }

    fn not_yet_here(&mut self, construct: &'static str, span: Span) {
        self.errors.push(Error::NotYet { construct, span });
    }
}

/// The coercions of the language, drawn in `typing`.
fn coercions(typing: &mut Typing) -> Coercions {
    let value = typing.hole();
    let identity = typing.function(&[value], value);
    let target = typing.hole();
    let from = typing.value(Indexed::Ref(Mutability::Mut), vec![target]);
    let into = typing.value(Indexed::Ref(Mutability::Shared), vec![target]);
    let shared = typing.function(&[from], into);
    Coercions { identity, shared }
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

//! Program text to bodies (`ir`). Each construct becomes the vertices and
//! the calls the definition reduces it to: B3 (assignment, join, return),
//! B4 (`as _`), B5 (`?`), B6 (method and field), P1-1 (a type vertex used
//! as a callee).

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ast::{Block, Expr, ExprKind, Pat, Stmt, Ty};
use crate::decl::{Decls, Function, rename, struct_ctor_name};
use crate::graph::{Kind, Site};
use crate::ir::{Body, BodyId, Lowered, Op, Shape, Spec, Tv};
use crate::order::{Ctor, Domain, Head, Position, RefKind, Scalar, ScopeId, Scopes};
use crate::reject::{Cause, Rejection};
use crate::schedule::Schedule;

#[derive(Debug)]
pub struct LowerError(pub String);

/// Whether control does not come to the end of the block: it holds a
/// `return`, or a statement that is itself such an expression.
fn leaves(block: &Block) -> bool {
    fn expr_leaves(expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Loop(_) => true,
            ExprKind::Block(block) => leaves(block),
            ExprKind::If(_, then, otherwise) => leaves(then) && leaves(otherwise),
            ExprKind::Match(_, arms) => !arms.is_empty() && arms.iter().all(|(_, body)| expr_leaves(body)),
            _ => false,
        }
    }
    let by_statement = block.stmts.iter().any(|stmt| match stmt {
        Stmt::Return { .. } => true,
        Stmt::Expr(expr) => expr_leaves(expr),
        _ => false,
    });
    by_statement || block.tail.as_ref().is_some_and(|tail| expr_leaves(tail))
}

fn expr_len(expr: &Expr) -> usize {
    match &expr.kind {
        ExprKind::Tuple(items) => items.len(),
        _ => 0,
    }
}

type LResult<T> = Result<T, LowerError>;

struct Frame {
    body: usize,
    vars: Vec<HashMap<String, Tv>>,
    scope: ScopeId,
    result: Tv,
    in_lambda: bool,
    /// Qualifies the reported names of the body's variables.
    prefix: String,
    /// P6-2: the struct whose `impl` block the body is in.
    owner: Option<String>,
}

pub struct Lowerer<'a> {
    decls: &'a Decls,
    scopes: Scopes,
    next_tv: u32,
    out: Lowered,
    frames: Vec<Frame>,
    schedule: &'a mut Schedule,
    callee_written: HashSet<(Tv, usize)>,
    /// Where each vertex's spec is: body and op.
    spec_at: HashMap<Tv, (usize, usize)>,
    /// The functions solved here, which a call may name.
    solved: HashSet<String>,
    contexts: HashMap<String, Tv>,
}

pub fn rigid_name(function: &str, param: &str) -> String {
    format!("'{function}::{param}")
}

fn rigid_types(f: &Function) -> Vec<Ty> {
    f.rigid.iter().map(|p| Ty::named(&rigid_name(&f.sig.name, p))).collect()
}

impl<'a> Lowerer<'a> {
    fn new(decls: &'a Decls, schedule: &'a mut Schedule) -> Self {
        let mut scopes = Scopes::default();
        let root = scopes.root();
        let mut lowerer = Lowerer {
            decls,
            scopes,
            next_tv: 0,
            out: Lowered::default(),
            frames: Vec::new(),
            schedule,
            callee_written: HashSet::new(),
            spec_at: HashMap::new(),
            solved: HashSet::new(),
            contexts: HashMap::new(),
        };
        let result = lowerer.fresh();
        lowerer.out.bodies.push(Body {
            id: BodyId(0),
            params: Vec::new(),
            result,
            ops: Vec::new(),
            owned: BTreeSet::from([result]),
            scope: root,
            site: "script".into(),
            generalized: Vec::new(),
            captures: BTreeSet::new(),
            linked_captures: BTreeSet::new(),
            called_captures: BTreeSet::new(),
            related_captures: Default::default(),
        });
        lowerer.frames.push(Frame {
            body: 0,
            vars: vec![HashMap::new()],
            scope: root,
            result,
            in_lambda: false,
            prefix: String::new(),
            owner: None,
        });
        lowerer.emit(Op::Vertex(Spec {
            tv: result,
            kind: Kind::Scheme,
            scope: root,
            site: "result of the script".into(),
            shape: Shape::Plain,
            domain: None,
        }));
        for (name, ty, text) in &decls.contexts {
            let tv = lowerer.vertex(Kind::Type, Shape::Ty(ty.clone()), text.clone());
            lowerer.contexts.insert(name.clone(), tv);
        }
        lowerer
    }

    fn finish(mut self) -> (Lowered, Scopes) {
        let ops = self.out.bodies[0].ops.len();
        self.out.bodies[0].generalized = vec![false; ops];
        (self.out, self.scopes)
    }

    // ---- emission ------------------------------------------------------

    fn fresh(&mut self) -> Tv {
        self.next_tv += 1;
        Tv(self.next_tv - 1)
    }

    fn frame(&mut self) -> &mut Frame {
        self.frames.last_mut().expect("lowering happens inside a body")
    }

    fn emit(&mut self, op: Op) -> usize {
        let body = self.frame().body;
        let ops = &mut self.out.bodies[body].ops;
        if let Op::Vertex(spec) = &op {
            self.spec_at.insert(spec.tv, (body, ops.len()));
        }
        ops.push(op);
        ops.len() - 1
    }

    /// §1.2: a vertex placed at a child position is a type vertex. The
    /// kind is fixed here, before any graph exists, so that no order of
    /// placing meets the vertex with another kind.
    fn demand_type(&mut self, tv: Tv) {
        let Some((body, op)) = self.spec_at.get(&tv).copied() else {
            return;
        };
        if let Op::Vertex(spec) = &mut self.out.bodies[body].ops[op] {
            spec.kind = Kind::Type;
        }
    }

    fn vertex_with(&mut self, kind: Kind, shape: Shape, site: Site, domain: Option<Domain>) -> Tv {
        let tv = self.fresh();
        let (body, scope) = (self.frame().body, self.frame().scope);
        self.out.bodies[body].owned.insert(tv);
        self.emit(Op::Vertex(Spec { tv, kind, scope, site, shape, domain }));
        tv
    }

    fn vertex(&mut self, kind: Kind, shape: Shape, site: Site) -> Tv {
        self.vertex_with(kind, shape, site, None)
    }

    fn written(&mut self, head: Head, children: Vec<(Position, Tv)>, site: &Site) -> Tv {
        for (_, child) in &children {
            self.demand_type(*child);
        }
        self.vertex(Kind::Scheme, Shape::Head(head, children), site.clone())
    }

    fn plain_type_vertex(&mut self, site: Site) -> Tv {
        self.vertex(Kind::Type, Shape::Plain, site)
    }

    fn connect(&mut self, arg: Tv, target: Tv, site: &Site) {
        self.emit(Op::Connect { arg, target, site: site.clone(), conversions: true });
    }

    fn lookup(&self, name: &str) -> Option<Tv> {
        self.frames
            .iter()
            .rev()
            .flat_map(|frame| frame.vars.iter().rev())
            .find_map(|vars| vars.get(name).copied())
    }

    fn declare(&mut self, name: &str, tv: Tv) {
        let prefix = self.frame().prefix.clone();
        let in_lambda = self.frame().in_lambda;
        self.frame().vars.last_mut().expect("a body has a scope").insert(name.to_string(), tv);
        if !in_lambda {
            self.out.names.push((format!("{prefix}{name}"), tv));
        }
    }

    // ---- bodies --------------------------------------------------------

    /// A block's statements in an order the schedule picks (G3). `let`
    /// names are declared first, so that no order hides a name.
    /// §1.1: a block, a branch or a loop body is a lexical scope. Inside a
    /// lambda the scope is the lambda's (T6-1). Returns the scope left.
    fn enter(&mut self) -> ScopeId {
        let outer_scope = self.frame().scope;
        if !self.frame().in_lambda {
            self.frame().scope = self.scopes.child(outer_scope);
        }
        self.frame().vars.push(HashMap::new());
        outer_scope
    }

    fn leave(&mut self, outer_scope: ScopeId) {
        self.frame().vars.pop();
        self.frame().scope = outer_scope;
    }

    fn block(&mut self, block: &Block) -> LResult<Option<Tv>> {
        let outer_scope = self.enter();
        let mut patterns = HashMap::new();
        for (i, stmt) in block.stmts.iter().enumerate() {
            let Stmt::Let { pat, ty, text, .. } = stmt else {
                continue;
            };
            patterns.insert(i, self.pattern(pat, ty.as_ref(), text, true)?);
        }
        let mut order: Vec<usize> = (0..block.stmts.len()).collect();
        self.schedule.shuffle(&mut order);
        for i in order {
            self.stmt(&block.stmts[i], patterns.get(&i).copied())?;
        }
        let tail = block.tail.as_ref().map(|e| self.expr(e)).transpose()?;
        self.leave(outer_scope);
        Ok(tail)
    }

    /// The value of a block: its last expression; without one, `!` where
    /// the block does not come to its end, and `()` otherwise. `return e`
    /// is a call whose result is `!` (B3-2), and so is the block that
    /// holds it — whichever statement it is (G3).
    fn block_value(&mut self, block: &Block, site: &Site) -> LResult<Tv> {
        Ok(match self.block(block)? {
            Some(value) => value,
            None if leaves(block) => self.written(Head::Bottom, Vec::new(), site),
            None => self.unit(site),
        })
    }

    /// B3-2: the last expression of a body. A body without one whose end
    /// is not come to passes nothing but what its `return`s pass; one
    /// whose end is come to has the value `()`.
    fn last_expression(&mut self, block: &Block, site: &Site) -> LResult<Option<Tv>> {
        Ok(match self.block(block)? {
            Some(value) => Some(value),
            None if leaves(block) => None,
            None => Some(self.unit(site)),
        })
    }

    /// The head a variant pattern asks of what it matches, and the child
    /// position of the variant's payload: read off the signature of the
    /// variant's constructor. The variants are those of the declared
    /// enums and `Some`, `None`, `Ok`, `Err` — no other function, whatever
    /// it returns.
    fn variant(&self, path: &str) -> Option<(Head, Option<Position>)> {
        let sig = self.decls.sigs.iter().find(|s| s.name == path)?;
        let payload = |name: &str| (!sig.params.is_empty()).then(|| Position::Payload(name.to_string()));
        match &sig.ret {
            Ty::Option(_) if matches!(path, "Some" | "None") => Some((Head::of(Ctor::Option), payload("Some"))),
            Ty::Result(..) if matches!(path, "Ok" | "Err") => Some((Head::of(Ctor::Result), payload(path))),
            Ty::EnumOf { name, variants } => {
                let (head, _) = self.decls.head_of(&Ty::named(name))?;
                Some((head, payload(variants.first()?)))
            }
            _ => None,
        }
    }

    fn pattern(&mut self, pat: &Pat, ty: Option<&Ty>, text: &Site, root: bool) -> LResult<Tv> {
        let binds = matches!(pat, Pat::Name(name) if self.variant(name).is_none());
        if let (Some(written), false) = (ty, binds) {
            // §1.2, B3-1: the written type is the head of the target
            // vertex, whatever the shape of the pattern.
            let pattern = self.pattern(pat, None, text, root)?;
            let annotation = self.vertex(Kind::Type, Shape::Ty(written.clone()), text.clone());
            self.emit(Op::Same { a: pattern, b: annotation });
            return Ok(pattern);
        }
        Ok(match pat {
            Pat::Name(name) if self.variant(name).is_some_and(|(_, payload)| payload.is_none()) => {
                return self.pattern(&Pat::Variant(name.clone(), None), ty, text, root);
            }
            Pat::Variant(path, inner) => {
                let (head, position) =
                    self.variant(path).ok_or_else(|| LowerError(format!("`{path}` is no variant")))?;
                let children = match (position, inner) {
                    (Some(position), Some(inner)) => vec![(position, self.pattern(inner, None, text, false)?)],
                    (None, None) => Vec::new(),
                    _ => return Err(LowerError(format!("`{path}` is written with the wrong payload"))),
                };
                self.written(head, children, text)
            }
            Pat::Name(name) => {
                let tv = match (ty, root) {
                    (Some(ty), _) => self.vertex(Kind::Type, Shape::Ty(ty.clone()), name.as_str().into()),
                    (None, true) => self.vertex(Kind::Scheme, Shape::Plain, name.as_str().into()),
                    (None, false) => self.plain_type_vertex(name.as_str().into()),
                };
                self.declare(name, tv);
                tv
            }
            // §1.2: at the top it stands for the target itself, which is
            // no child vertex.
            Pat::Wild if root => self.vertex(Kind::Scheme, Shape::Plain, format!("_ in {text}").into()),
            Pat::Wild => self.vertex(Kind::Type, Shape::Plain, format!("_ in {text}").into()),
            Pat::Tuple(items) => {
                let mut children = Vec::new();
                for (i, item) in items.iter().enumerate() {
                    children.push((Position::Item(i), self.pattern(item, None, text, false)?));
                }
                self.written(Head::of(Ctor::Tuple(items.len())), children, text)
            }
        })
    }

    fn unit(&mut self, site: &Site) -> Tv {
        self.written(Head::scalar(Scalar::Unit), Vec::new(), site)
    }

    fn stmt(&mut self, stmt: &Stmt, pattern: Option<Tv>) -> LResult<()> {
        match stmt {
            // B3-1: `let p = e` passes `e` to the place `p`.
            Stmt::Let { init, text, .. } => {
                let target = pattern.expect("every let was declared");
                if let Some(init) = init {
                    let value = self.expr(init)?;
                    self.connect(value, target, text);
                }
            }
            Stmt::Assign { place, value, text } => {
                let value = self.expr(value)?;
                self.assign(place, value, text)?;
            }
            // B3-2: `return e` passes `e` to the result vertex of the body.
            Stmt::Return { value, text } => {
                let value = match value {
                    Some(value) => self.expr(value)?,
                    None => self.unit(text),
                };
                let result = self.frame().result;
                self.connect(value, result, text);
            }
            Stmt::Expr(expr) => {
                self.expr(expr)?;
            }
        }
        Ok(())
    }

    /// B3-1: the place vertex is the target of the assignment.
    fn assign(&mut self, place: &Expr, value: Tv, text: &Site) -> LResult<()> {
        match &place.kind {
            ExprKind::Field(object, field) => {
                let (_, op) = self.field(object, field, &place.text)?;
                let body = self.frame().body;
                let Op::Field { assigns, .. } = &mut self.out.bodies[body].ops[op] else {
                    unreachable!("`field` emits a field op");
                };
                assigns.push((value, text.clone()));
            }
            ExprKind::Deref(pointer) => {
                // B3-1: the value is passed to the place `*p` names, as it
                // is to a field of it; which reference may be written
                // through is outside the rules (E1).
                let pointer = self.expr(pointer)?;
                let target = self.pointee(pointer, RefKind::Shared, &place.text);
                self.connect(value, target, text);
            }
            _ => {
                let target = self.expr(place)?;
                self.connect(value, target, text);
            }
        }
        Ok(())
    }

    /// `*p`: the child vertex of `p`, which a reference head is asked of.
    fn pointee(&mut self, pointer: Tv, kind: RefKind, site: &Site) -> Tv {
        let inner = self.vertex(Kind::Type, Shape::Plain, format!("target of {site}").into());
        let upper = self.written(Head::reference(kind), vec![(Position::Target, inner)], site);
        self.emit(Op::Connect { arg: pointer, target: upper, site: site.clone(), conversions: false });
        self.vertex(Kind::Type, Shape::ChildOf(pointer, Position::Target), site.clone())
    }

    fn field(&mut self, object: &Expr, field: &str, site: &Site) -> LResult<(Tv, usize)> {
        let object = self.expr(object)?;
        let place = self.vertex(Kind::Type, Shape::Plain, site.clone());
        let inside = self.frame().owner.clone();
        let op = self.emit(Op::Field {
            object,
            field: field.to_string(),
            place,
            assigns: Vec::new(),
            site: site.clone(),
            inside,
        });
        Ok((place, op))
    }

    fn call(&mut self, name: &str, args: Vec<Tv>, site: &Site) -> Tv {
        let result = self.vertex(Kind::Scheme, Shape::Plain, site.clone());
        let scope = self.frame().scope;
        self.emit(Op::Call { name: name.to_string(), args, result, site: site.clone(), scope });
        result
    }

    fn exprs(&mut self, exprs: &[Expr]) -> LResult<Vec<Tv>> {
        exprs.iter().map(|e| self.expr(e)).collect()
    }

    fn expr(&mut self, expr: &Expr) -> LResult<Tv> {
        let site = &expr.text;
        Ok(match &expr.kind {
            ExprKind::Int(_, Some(scalar)) | ExprKind::Float(Some(scalar)) => {
                self.written(Head::scalar(*scalar), Vec::new(), site)
            }
            ExprKind::Int(value, None) => {
                self.vertex_with(Kind::Scheme, Shape::Plain, site.clone(), Some(Domain::IntLit(*value)))
            }
            ExprKind::Float(None) => {
                self.vertex_with(Kind::Scheme, Shape::Plain, site.clone(), Some(Domain::FloatLit))
            }
            ExprKind::Bool => self.written(Head::scalar(Scalar::Bool), Vec::new(), site),
            ExprKind::Unit => self.unit(site),
            ExprKind::Str => {
                let inner = self.written(Head::scalar(Scalar::Str), Vec::new(), site);
                self.written(Head::reference(RefKind::Shared), vec![(Position::Target, inner)], site)
            }
            ExprKind::Path(name) => match self.lookup(name) {
                Some(tv) => tv,
                None if !self.solved.contains(name) && !self.candidates(name) => {
                    return Err(LowerError(format!("unknown name `{name}`")));
                }
                None => self.call(name, Vec::new(), site),
            },
            ExprKind::Context(name) => *self
                .contexts
                .get(name)
                .ok_or_else(|| LowerError(format!("unknown context `{name}`")))?,
            ExprKind::Ref(kind, inner) => {
                // The target of a reference is a place. An operand that
                // names one is that place; any other is a value passed to
                // a new place (B3-1), as `let tmp = e; &tmp` passes it.
                let names_place = match &inner.kind {
                    ExprKind::Path(name) => self.lookup(name).is_some(),
                    ExprKind::Context(_) | ExprKind::Field(..) | ExprKind::Deref(_) => true,
                    _ => false,
                };
                let value = self.expr(inner)?;
                let target = if names_place {
                    value
                } else {
                    let place = self.plain_type_vertex(format!("the place of {}", inner.text).into());
                    self.connect(value, place, site);
                    place
                };
                self.written(Head::reference(*kind), vec![(Position::Target, target)], site)
            }
            ExprKind::Deref(pointer) => {
                let pointer = self.expr(pointer)?;
                self.pointee(pointer, RefKind::Shared, site)
            }
            ExprKind::Tuple(items) => {
                let items = self.exprs(items)?;
                let parts = items.into_iter().enumerate().map(|(i, t)| (Position::Item(i), t)).collect();
                self.construct(Head::of(Ctor::Tuple(expr_len(expr))), parts, site)
            }
            ExprKind::Repeat(elem, n) => {
                let elem = self.expr(elem)?;
                self.construct(Head::of(Ctor::Array(*n)), vec![(Position::Elem, elem)], site)
            }
            ExprKind::Record(fields) => {
                let mut parts = Vec::new();
                for (name, value) in fields {
                    parts.push((Position::Field(name.clone()), self.expr(value)?));
                }
                let head = Head::names(Ctor::Record, fields.iter().map(|(n, _)| n.clone()));
                self.construct(head, parts, site)
            }
            ExprKind::StructLit(name, fields) => {
                let info = self
                    .decls
                    .structs
                    .get(name)
                    .ok_or_else(|| LowerError(format!("unknown struct `{name}`")))?;
                // P10: creating a struct value is a call of the struct's
                // fields. A value with other fields than the declared ones
                // is no such call.
                let declared: BTreeSet<&String> = info.fields.iter().map(|(f, _)| f).collect();
                let given: BTreeSet<&String> = fields.iter().map(|(f, _)| f).collect();
                if declared != given || given.len() != fields.len() {
                    let text = self.decls.candidates(&struct_ctor_name(name)).into_iter().map(|s| s.text.clone());
                    self.out.rejections.push(Rejection::new(Cause::NoAlternative, [site.clone()], text));
                    return Ok(self.vertex(Kind::Scheme, Shape::Plain, site.clone()));
                }
                let mut args = Vec::new();
                for (field, _) in &info.fields {
                    let (_, value) = fields.iter().find(|(f, _)| f == field).expect("the fields were compared");
                    args.push(self.expr(value)?);
                }
                self.call(&struct_ctor_name(name), args, site)
            }
            ExprKind::Call(callee, args) => {
                let args = self.exprs(args)?;
                match &callee.kind {
                    ExprKind::Path(name) if self.lookup(name).is_none() => {
                        if !self.solved.contains(name) && !self.candidates(name) {
                            return Err(LowerError(format!("unknown function `{name}`")));
                        }
                        self.call(name, args, site)
                    }
                    _ => {
                        let callee = self.expr(callee)?;
                        self.apply(callee, args, site)
                    }
                }
            }
            ExprKind::Method(receiver, name, args) => {
                // B6 may put the receiver behind a reference, whose target
                // is a place: a receiver that names none is a value passed
                // to a new one, as the operand of `&` is.
                let names_place = match &receiver.kind {
                    ExprKind::Path(name) => self.lookup(name).is_some(),
                    ExprKind::Context(_) | ExprKind::Field(..) | ExprKind::Deref(_) => true,
                    _ => false,
                };
                let value = self.expr(receiver)?;
                // §1.2: the target of the reference B6 adds is a child
                // vertex, a type vertex. Whether B6 can add one is read of
                // the declarations: it does where no candidate leaves the
                // receiver as it is whatever it is — none has a first
                // parameter without a written head — and one has a
                // reference there. The kind is fixed here, before any
                // graph exists, so that nothing is passed to the receiver
                // as to a vertex of another kind.
                let firsts: Vec<(&Ty, bool)> = self
                    .decls
                    .sigs
                    .iter()
                    .chain(&self.out.local_sigs)
                    .filter(|s| s.name == *name)
                    .filter_map(|s| s.params.first().map(|first| (first, s.generics.clone())))
                    .map(|(first, generics)| {
                        let open = match first {
                            Ty::Infer => true,
                            Ty::Named { name, args, .. } => args.is_empty() && generics.contains(name),
                            _ => false,
                        };
                        (first, open)
                    })
                    .collect();
                let may_be_referred_to = firsts.iter().all(|(_, open)| !open)
                    && firsts.iter().any(|(first, _)| matches!(first, Ty::Ref(..)));
                let receiver = match (names_place, may_be_referred_to) {
                    (true, true) => {
                        self.demand_type(value);
                        value
                    }
                    (true, false) => value,
                    (false, to_a_type) => {
                        let kind = if to_a_type { Kind::Type } else { Kind::Scheme };
                        let place = self.vertex(kind, Shape::Plain, format!("the place of {}", receiver.text).into());
                        self.connect(value, place, site);
                        place
                    }
                };
                let args = self.exprs(args)?;
                let result = self.vertex(Kind::Scheme, Shape::Plain, site.clone());
                let scope = self.frame().scope;
                self.emit(Op::Method {
                    name: name.clone(),
                    receiver,
                    value,
                    args,
                    result,
                    site: site.clone(),
                    scope,
                });
                result
            }
            ExprKind::Field(object, field) => self.field(object, field, site)?.0,
            ExprKind::Try(operand) => self.try_(operand, site)?,
            // B4: the result is a vertex of its own, fed by the operand's.
            ExprKind::As(operand) => {
                let operand = self.expr(operand)?;
                let result = self.vertex(Kind::Scheme, Shape::Plain, site.clone());
                self.emit(Op::As { operand, result });
                result
            }
            // §1.3: an operator application is a call of the operator's name.
            ExprKind::Binary(name, left, right) => {
                let args = vec![self.expr(left)?, self.expr(right)?];
                self.call(name, args, site)
            }
            ExprKind::If(cond, then, otherwise) => {
                let cond_value = self.expr(cond)?;
                let boolean = self.written(Head::scalar(Scalar::Bool), Vec::new(), &cond.text);
                self.connect(cond_value, boolean, &cond.text);
                // B3-1: each branch passes its value to the join vertex.
                let join = self.vertex(Kind::Scheme, Shape::Plain, site.clone());
                for branch in [then, otherwise] {
                    let value = self.block_value(branch, site)?;
                    self.connect(value, join, site);
                }
                join
            }
            // B3-1: the matched value is passed to each pattern, and each
            // branch to the join.
            ExprKind::Match(scrutinee, arms) => {
                let matched = self.expr(scrutinee)?;
                let join = self.vertex(Kind::Scheme, Shape::Plain, site.clone());
                for (pat, body) in arms {
                    let outer_scope = self.enter();
                    // A name at the top of a pattern is a local binding: a
                    // scheme vertex, as in `let` (§1.2).
                    let pattern = self.pattern(pat, None, &scrutinee.text, true)?;
                    self.connect(matched, pattern, &scrutinee.text);
                    let value = self.expr(body)?;
                    self.connect(value, join, site);
                    self.leave(outer_scope);
                }
                join
            }
            ExprKind::While(cond, body) => {
                let cond_value = self.expr(cond)?;
                let boolean = self.written(Head::scalar(Scalar::Bool), Vec::new(), &cond.text);
                self.connect(cond_value, boolean, &cond.text);
                self.block(body)?;
                self.unit(site)
            }
            // A loop without an exit has no value: `!`.
            ExprKind::Loop(body) => {
                self.block(body)?;
                self.written(Head::Bottom, Vec::new(), site)
            }
            ExprKind::Block(block) => self.block_value(block, site)?,
            ExprKind::Lambda(params, body) => self.lambda(params, body, site)?,
        })
    }

    /// A tuple, array or record value: each operand is passed to the
    /// child vertex at its position, as an argument to a parameter.
    fn construct(&mut self, head: Head, parts: Vec<(Position, Tv)>, site: &Site) -> Tv {
        let mut children = Vec::new();
        for (position, value) in parts {
            let child = self.vertex(Kind::Type, Shape::Plain, format!("{site}.{position:?}").into());
            self.connect(value, child, site);
            children.push((position, child));
        }
        self.written(head, children, site)
    }

    fn candidates(&self, name: &str) -> bool {
        self.decls.sigs.iter().chain(&self.out.local_sigs).any(|s| s.name == name)
    }

    /// P3, and P1-1 where the callee is a type vertex: whether it is one
    /// is read when the vertex is placed, not from the shape of the text.
    fn apply(&mut self, callee: Tv, args: Vec<Tv>, site: &Site) -> Tv {
        let n = args.len();
        // P1-1 says what the callee's vertex is, not what the call does:
        // the head and its children stand in the body that owns the
        // vertex — once, however many bodies inside it call it, and
        // placed with the vertex, before any of them is.
        let owner = self.spec_at.get(&callee).copied();
        if let Some((body, at)) = owner
            && self.callee_written.insert((callee, n))
        {
            let Op::Vertex(Spec { scope, site: named, .. }) = &self.out.bodies[body].ops[at] else {
                unreachable!("`spec_at` holds the op of a vertex");
            };
            let (scope, named) = (*scope, named.clone());
            let mut children = Vec::new();
            let positions = (0..n).map(Position::Param).chain([Position::Ret]);
            for position in positions {
                let site: Site = match &position {
                    Position::Param(i) => format!("parameter {i} of the callee {named}"),
                    _ => format!("result of the callee {named}"),
                }
                .into();
                let tv = self.fresh();
                self.out.bodies[body].owned.insert(tv);
                let spec = Spec { tv, kind: Kind::Type, scope, site, shape: Shape::OfCallee, domain: None };
                self.spec_at.insert(tv, (body, self.out.bodies[body].ops.len()));
                self.out.bodies[body].ops.push(Op::Vertex(spec));
                children.push((position, tv));
            }
            let site: Site = format!("the callee {named}").into();
            self.out.bodies[body].ops.push(Op::Callee { tv: callee, arity: n, children, site });
        }
        let result = self.vertex(Kind::Scheme, Shape::Plain, site.clone());
        self.emit(Op::Apply { callee, args, result, site: site.clone() });
        result
    }

    /// B5: `e` gets the upper bound `Result<V, x>`, `V` is a lower bound
    /// of the expression, and a rule on `x` passes the error on.
    fn try_(&mut self, operand: &Expr, site: &Site) -> LResult<Tv> {
        let operand = self.expr(operand)?;
        let value = self.vertex(Kind::Type, Shape::Plain, format!("value of {site}").into());
        let error = self.vertex(Kind::Type, Shape::Plain, format!("error of {site}").into());
        let children = vec![
            (Position::Payload("Ok".into()), value),
            (Position::Payload("Err".into()), error),
        ];
        let upper = self.written(Head::of(Ctor::Result), children, site);
        self.emit(Op::Connect { arg: operand, target: upper, site: site.clone(), conversions: false });
        let result = self.vertex(Kind::Scheme, Shape::Plain, site.clone());
        self.connect(value, result, site);
        let (ret, scope) = (self.frame().result, self.frame().scope);
        self.emit(Op::Try { error, ret, site: site.clone(), scope });
        Ok(result)
    }

    fn lambda(&mut self, params: &[String], body: &Expr, site: &Site) -> LResult<Tv> {
        let id = self.out.bodies.len();
        let outer_scope = self.frame().scope;
        let owner = self.frame().owner.clone();
        let scope = self.scopes.child(outer_scope);
        let result = self.fresh();
        self.out.bodies.push(Body {
            id: BodyId(id as u32),
            params: Vec::new(),
            result,
            ops: Vec::new(),
            owned: BTreeSet::from([result]),
            scope,
            site: site.clone(),
            generalized: Vec::new(),
            captures: BTreeSet::new(),
            linked_captures: BTreeSet::new(),
            called_captures: BTreeSet::new(),
            related_captures: Default::default(),
        });
        self.frames.push(Frame {
            body: id,
            vars: vec![HashMap::new()],
            scope,
            result,
            in_lambda: true,
            prefix: String::new(),
            owner,
        });
        self.emit(Op::Vertex(Spec {
            tv: result,
            kind: Kind::Scheme,
            scope,
            site: format!("result of {site}").into(),
            shape: Shape::Plain,
            domain: None,
        }));
        for name in params {
            let tv = self.plain_type_vertex(name.as_str().into());
            self.declare(name, tv);
            self.out.bodies[id].params.push(tv);
        }
        // B3-2: the body's last expression goes to its result vertex — a
        // scheme vertex, the lambda having no signature (§1.2).
        let value = match &body.kind {
            ExprKind::Block(block) => self.last_expression(block, &body.text)?,
            _ => Some(self.expr(body)?),
        };
        if let Some(value) = value {
            self.connect(value, result, &body.text);
        }
        self.frames.pop();
        // P2: the body's partition into what is generalized and what is not.
        let mut this = self.out.bodies[id].clone();
        this.partition(&self.out.bodies);
        self.out.bodies[id] = this;
        Ok(self.vertex(Kind::Scheme, Shape::Lambda(BodyId(id as u32)), site.clone()))
    }

    // ---- entry points --------------------------------------------------

    fn function(&mut self, f: &Function, signature: (Vec<Tv>, Tv)) -> LResult<()> {
        let (params, result) = signature;
        let scope = self.scopes.child(self.frames[0].scope);
        self.frames.push(Frame {
            body: 0,
            vars: vec![f.param_names.iter().cloned().zip(params).collect()],
            scope,
            result,
            in_lambda: false,
            prefix: format!("{}::", f.sig.name),
            owner: f.owner.clone(),
        });
        // B3-2: the last expression goes to the result vertex — the type
        // vertex of the declared result (§1.2).
        if let Some(value) = self.last_expression(&f.body, &f.sig.text)? {
            self.connect(value, result, &f.sig.text);
        }
        self.frames.pop();
        Ok(())
    }

    fn signature(&mut self, f: &Function) -> (Vec<Tv>, Tv) {
        let rigid = rigid_types(f);
        let place = |this: &mut Self, ty: &Ty, site: Site| {
            let ty = rename(ty, &f.rigid, &rigid);
            this.vertex(Kind::Type, Shape::Ty(ty), site)
        };
        let params: Vec<Tv> = f
            .sig
            .params
            .iter()
            .zip(&f.param_names)
            .map(|(ty, name)| place(self, ty, format!("{name} of {}", f.sig.name).into()))
            .collect();
        let result = place(self, &f.sig.ret, format!("result of {}", f.sig.name).into());
        (params, result)
    }
}

/// The script: one body, placed once.
pub fn lower_script(
    decls: &Decls,
    script: &Block,
    schedule: &mut Schedule,
) -> LResult<(Lowered, Scopes)> {
    let mut lowerer = Lowerer::new(decls, schedule);
    // B3-2: the last expression of the script goes to its result vertex.
    let tail = lowerer.block(script)?;
    if let Some(tail) = tail {
        let result = lowerer.frames[0].result;
        lowerer.connect(tail, result, &"result of the script".into());
    }
    Ok(lowerer.finish())
}

/// P7: the bodies solved together. With `share`, calls among them share
/// the parameter and result vertices (P5).
pub fn lower_functions(
    decls: &Decls,
    functions: &[&Function],
    share: bool,
    schedule: &mut Schedule,
) -> LResult<(Lowered, Scopes)> {
    let mut lowerer = Lowerer::new(decls, schedule);
    lowerer.out.shared = share;
    let mut signatures = Vec::new();
    for f in functions {
        let rigid = rigid_types(f);
        for sig in &f.wheres {
            let mut sig = (**sig).clone();
            sig.params = sig.params.iter().map(|t| rename(t, &f.rigid, &rigid)).collect();
            sig.ret = rename(&sig.ret, &f.rigid, &rigid);
            lowerer.out.local_sigs.push(sig.into());
        }
        let signature = lowerer.signature(f);
        lowerer.solved.insert(f.sig.name.clone());
        lowerer.out.signatures.push((f.sig.clone(), signature.0.clone(), signature.1));
        signatures.push(signature);
    }
    for (f, signature) in functions.iter().zip(signatures) {
        lowerer.function(f, signature)?;
    }
    Ok(lowerer.finish())
}

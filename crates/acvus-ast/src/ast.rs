use std::fmt;

use acvus_utils::{Astr, QualifiedRef};

pub use crate::literal::{IntWidth, LiteralErrorKind, SuffixedInt};
use crate::span::Span;

acvus_utils::declare_local_id!(pub AstId);

impl AstId {
    /// # Panics
    /// Every `u32` id is taken.
    pub fn alloc() -> Self {
        static NEXT: acvus_utils::NextId32 = acvus_utils::NextId32::new();
        Self(NEXT.take().expect("AstId::alloc: every u32 id is taken"))
    }
}

/// What an error node of a tree holds (RFC-0078 rule 4): a parse without
/// errors yields the tree over `Clean`, a parse with errors the tree over
/// `ErrorNode`.
pub trait Slot: Clone + fmt::Debug + PartialEq {
    fn node(&self) -> ErrorNode;
}

/// `acvus-mir` lowers only the tree over this slot, so a tree that holds an
/// error node has no path to the machine (RFC-0078 rule 6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Clean {}

impl Slot for Clean {
    fn node(&self) -> ErrorNode {
        match *self {}
    }
}

/// The source a statement, an expression or a pattern that did not parse
/// covered, which the parse replaced by this node and reported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErrorNode {
    pub id: AstId,
    pub span: Span,
}

impl Slot for ErrorNode {
    fn node(&self) -> ErrorNode {
        *self
    }
}

/// A parsed script (standalone expressions with semicolons).
#[derive(Debug, Clone, PartialEq)]
pub struct Script<S = Clean> {
    pub id: AstId,
    /// The `use`s at its head, which name what the whole script sees.
    pub uses: Vec<UseDecl>,
    pub stmts: Vec<Stmt<S>>,
    pub tail: Option<Box<Expr<S>>>,
    pub span: Span,
}

/// A statement in a script.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt<S = Clean> {
    /// Store into a place: `@a = 0;`, `a.x.y = 0;`, `a[i] = 0;`,
    /// `a.x[i].y = 0;`.
    Store {
        id: AstId,
        place: Place<S>,
        expr: Expr<S>,
        span: Span,
    },
    /// Store through a `&mut`: `*r = 0;`.
    DerefStore {
        id: AstId,
        target: Box<Expr<S>>,
        expr: Expr<S>,
        span: Span,
    },
    Expr(Expr<S>),

    // -- Script mode statements --------------------------------------
    /// `let x = expr;` - new binding (Script mode).
    LetBind {
        id: AstId,
        binder: Binder,
        expr: Expr<S>,
        span: Span,
    },
    /// `let x;` - uninitialized binding (Script mode).
    LetUninit {
        id: AstId,
        binder: Binder,
        span: Span,
    },
    /// `x = expr;` - reassignment to existing binding (Script mode).
    Assign {
        id: AstId,
        name: Astr,
        /// Where `name` is written.
        name_span: Span,
        expr: Expr<S>,
        span: Span,
    },
    /// `while cond { body }` - conditional loop (Script mode).
    While {
        id: AstId,
        cond: Expr<S>,
        body: Vec<Stmt<S>>,
        span: Span,
    },
    /// `for x in head { body }` - one traversal (RFC-0057 rule 1).
    For {
        id: AstId,
        /// Where the head's `as_slice` instance is recorded, as an index
        /// expression records its own (RFC-0047 rule 3).
        callee_id: AstId,
        binder: Binder,
        head: ForHead<S>,
        body: Vec<Stmt<S>>,
        span: Span,
    },
    /// `break;` - leave the innermost loop (RFC-0057 rule 4).
    Break {
        id: AstId,
        span: Span,
    },
    /// `continue;` - start the innermost loop's next iteration.
    Continue {
        id: AstId,
        span: Span,
    },
    /// `while let pattern = source { body }` - pattern loop (Script mode).
    WhileLet {
        id: AstId,
        pattern: Pattern<S>,
        source: Expr<S>,
        body: Vec<Stmt<S>>,
        span: Span,
    },
    /// `anyorder { body }` - the order of effects inside is irrelevant
    /// (RFC-0007). Script mode.
    Anyorder {
        id: AstId,
        body: Vec<Stmt<S>>,
        span: Span,
    },
    /// `fn name(a, b) { body }` - a function of the script, lifted into a
    /// graph function of its own (RFC-0100). The enclosing body runs
    /// nothing here.
    FnDecl(FnDecl<S>),
    /// A template's literal text, appended to its result as written
    /// (programs §1).
    Text {
        id: AstId,
        value: String,
        span: Span,
    },
    /// A template's `{{ }}` tag: the value is formatted and appended to the
    /// template's result (programs §1, RFC-0071 rule 3).
    Append {
        id: AstId,
        expr: Expr<S>,
        span: Span,
    },
    Error(S),
}

/// `fn name<T>(a: A, b) -> R where .. { body }` (RFC-0100, programs §3):
/// as much of its signature as it writes, and its body.
#[derive(Debug, Clone, PartialEq)]
pub struct FnDecl<S = Clean> {
    pub id: AstId,
    pub name: Binder,
    pub generics: Option<Generics>,
    pub params: Vec<Param>,
    /// The type after `->`, where one is written.
    pub ret: Option<TypeExpr>,
    pub where_clause: Option<WhereClause>,
    pub body: Vec<Stmt<S>>,
    pub tail: Option<Box<Expr<S>>>,
    pub span: Span,
}

/// A parsed module (programs §3): free fns, and at most one struct with the
/// methods its `impl` blocks hold.
#[derive(Debug, Clone, PartialEq)]
pub struct Module<S = Clean> {
    pub id: AstId,
    /// The `use`s at its head, which name what the whole module sees.
    pub uses: Vec<UseDecl>,
    pub decls: Vec<ModuleDecl<S>>,
    pub span: Span,
}

/// A declaration of a module, in the order written.
#[derive(Debug, Clone, PartialEq)]
pub enum ModuleDecl<S = Clean> {
    Fn(FnDecl<S>),
    Struct(StructDecl),
    Impl(ImplBlock<S>),
    Bound(BoundDecl),
    Error(S),
}

/// `struct Name<T> where .. { a: T, b }`: the module's struct, its fields
/// in the order written, each with the type it writes, if any.
#[derive(Debug, Clone, PartialEq)]
pub struct StructDecl {
    pub id: AstId,
    pub name: Binder,
    pub generics: Option<Generics>,
    pub where_clause: Option<WhereClause>,
    pub fields: Vec<Field>,
    pub span: Span,
}

/// A field of a struct: its name, and the type written after its `:`.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub binder: Binder,
    pub ty: Option<TypeExpr>,
    pub span: Span,
}

/// `impl<T> Name<T> where .. { fn .. }`: fns of the struct `name` names,
/// the module's own, at the type arguments `args`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImplBlock<S = Clean> {
    pub id: AstId,
    pub generics: Option<Generics>,
    /// The struct, as the `impl` names it.
    pub name: Binder,
    pub args: Vec<TypeExpr>,
    pub where_clause: Option<WhereClause>,
    pub fns: Vec<ImplFn<S>>,
    pub span: Span,
}

/// A `fn` of an impl block: a method where it takes a receiver, and one
/// called by its struct's name, `Name::f(..)`, where it takes none. `decl`'s
/// parameters follow the receiver.
#[derive(Debug, Clone, PartialEq)]
pub struct ImplFn<S = Clean> {
    pub receiver: Option<Receiver>,
    pub decl: FnDecl<S>,
}

/// A method's receiver, `self`, `&self` or `&mut self`, whose binder the
/// body reads it by as `self`.
#[derive(Debug, Clone, PartialEq)]
pub struct Receiver {
    pub binder: Binder,
    pub mode: ReceiverMode,
    pub span: Span,
}

/// How a method takes its receiver: `Self` itself, or a shared or an
/// exclusive reference to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiverMode {
    Value,
    Shared,
    Exclusive,
}

/// A parameter of a `fn`: its name, and the type written after its `:`.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub binder: Binder,
    pub ty: Option<TypeExpr>,
    pub span: Span,
}

/// `<T, U>`: the type parameters a declaration writes.
#[derive(Debug, Clone, PartialEq)]
pub struct Generics {
    pub params: Vec<Binder>,
    pub span: Span,
}

/// `where ..`: what a declaration requires of its type parameters
/// (programs §3).
#[derive(Debug, Clone, PartialEq)]
pub struct WhereClause {
    pub requirements: Vec<Requirement>,
    pub span: Span,
}

/// One requirement of a `where` or a `bound`.
#[derive(Debug, Clone, PartialEq)]
pub enum Requirement {
    /// `fn core::add(&T, &T) -> T`: a call of `name` at these types.
    Fn(FnSig),
    /// `Num<T>`: every requirement of the bound `name`, at `args`.
    Bound(BoundRef),
}

/// `fn name(A, B) -> R`, a signature with no body.
#[derive(Debug, Clone, PartialEq)]
pub struct FnSig {
    pub id: AstId,
    pub name: Path,
    pub params: Vec<TypeExpr>,
    /// The type after `->`, where one is written.
    pub ret: Option<TypeExpr>,
    pub span: Span,
}

/// `Name<A, B>`, a bound at its arguments.
#[derive(Debug, Clone, PartialEq)]
pub struct BoundRef {
    pub id: AstId,
    pub name: Path,
    pub args: Vec<TypeExpr>,
    pub span: Span,
}

/// `bound Name<T> { use ..; fn .., Other<T>, }`: a named set of
/// requirements over its type parameters (programs §3).
#[derive(Debug, Clone, PartialEq)]
pub struct BoundDecl {
    pub id: AstId,
    pub name: Binder,
    pub generics: Option<Generics>,
    /// The `use`s at the head of its body, which name what its requirements
    /// see.
    pub uses: Vec<UseDecl>,
    pub requirements: Vec<Requirement>,
    pub span: Span,
}

/// `use core::add;` or `use core::{add, mul};`: each of `imports` is a
/// name the scope sees by its last segment.
#[derive(Debug, Clone, PartialEq)]
pub struct UseDecl {
    pub id: AstId,
    pub imports: Vec<Path>,
    pub span: Span,
}

/// A name as written, `add` or `core::add`, which resolution reads by the
/// id.
#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    pub id: AstId,
    pub name: QualifiedRef,
    /// Where the last segment, the name itself, is written.
    pub name_span: Span,
    pub span: Span,
}

/// A type as a declaration writes it.
#[derive(Debug, Clone, PartialEq)]
pub enum TypeExpr {
    /// `_`: the body decides it (programs §3).
    Placeholder { id: AstId, span: Span },
    /// `!`, the bottom type.
    Never { id: AstId, span: Span },
    /// `Self`: the struct of the `impl` it is written in.
    SelfType { id: AstId, span: Span },
    /// A type by its name, with the arguments written after it: `u32`,
    /// `T`, `Vec<T>`.
    Named {
        id: AstId,
        path: Path,
        args: Vec<TypeExpr>,
        span: Span,
    },
    /// `&T` or `&mut T`.
    Ref {
        id: AstId,
        mutable: bool,
        target: Box<TypeExpr>,
        span: Span,
    },
    /// `(A, B)`, and `()` with no part. A type in parentheses alone, `(A)`,
    /// is that type.
    Tuple {
        id: AstId,
        elements: Vec<TypeExpr>,
        span: Span,
    },
    /// `[T; n]`, the length as written.
    Array {
        id: AstId,
        element: Box<TypeExpr>,
        len: u128,
        len_span: Span,
        span: Span,
    },
    /// `[T]`.
    Slice {
        id: AstId,
        element: Box<TypeExpr>,
        span: Span,
    },
    /// `fn(A, B) -> R`.
    Fn {
        id: AstId,
        params: Vec<TypeExpr>,
        /// The type after `->`, where one is written.
        ret: Option<Box<TypeExpr>>,
        span: Span,
    },
}

impl TypeExpr {
    pub fn id(&self) -> AstId {
        match self {
            TypeExpr::Placeholder { id, .. }
            | TypeExpr::Never { id, .. }
            | TypeExpr::SelfType { id, .. }
            | TypeExpr::Named { id, .. }
            | TypeExpr::Ref { id, .. }
            | TypeExpr::Tuple { id, .. }
            | TypeExpr::Array { id, .. }
            | TypeExpr::Slice { id, .. }
            | TypeExpr::Fn { id, .. } => *id,
        }
    }

    pub fn span(&self) -> Span {
        match self {
            TypeExpr::Placeholder { span, .. }
            | TypeExpr::Never { span, .. }
            | TypeExpr::SelfType { span, .. }
            | TypeExpr::Named { span, .. }
            | TypeExpr::Ref { span, .. }
            | TypeExpr::Tuple { span, .. }
            | TypeExpr::Array { span, .. }
            | TypeExpr::Slice { span, .. }
            | TypeExpr::Fn { span, .. } => *span,
        }
    }
}

/// What `e as ..` names: a number type, `bool` or `char` by its name, or
/// `_`, which lets the position the value passes into choose the change
/// (types §7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastTarget {
    Named(Astr),
    Infer,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Place<S = Clean> {
    Base(PlaceBase<S>),
    Field {
        id: AstId,
        object: Box<Place<S>>,
        field: Astr,
        span: Span,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum PlaceBase<S = Clean> {
    Root {
        id: AstId,
        root: Root,
        span: Span,
    },
    /// `place[i]`. The container is not a `Place`, and that is a decision:
    /// an index step settles its `as_slice_mut` instance and lends its
    /// container through the machinery every `a[i]` goes through, a read's
    /// included, and that machinery reads an `Expr` (RFC-0047).
    Element {
        id: AstId,
        callee_id: AstId,
        container: PlaceExpr<S>,
        index: Box<Expr<S>>,
        span: Span,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Root {
    Local(Astr),
    ExternParam(Astr),
    Context(Astr),
}

#[derive(Debug, Clone, PartialEq)]
pub struct PlaceExpr<S = Clean>(Expr<S>);

impl<S> PlaceExpr<S> {
    pub fn of(expr: Expr<S>) -> Option<Self> {
        match Self::names_a_place(&expr) {
            true => Some(Self(expr)),
            false => None,
        }
    }

    pub fn expr(&self) -> &Expr<S> {
        &self.0
    }

    fn names_a_place(expr: &Expr<S>) -> bool {
        acvus_utils::grow(|| Self::names_a_place_level(expr))
    }

    fn names_a_place_level(expr: &Expr<S>) -> bool {
        match expr {
            Expr::Ident {
                ref_kind: RefKind::Value | RefKind::ExternParam,
                ..
            }
            | Expr::ContextRef { .. } => true,
            Expr::FieldAccess { object, .. } | Expr::Index { object, .. } => {
                Self::names_a_place(object)
            }
            Expr::Error(_) => false,
            _ => false,
        }
    }
}

impl<S> Place<S>
where
    S: Slot,
{
    pub fn of(expr: Expr<S>) -> Option<Self> {
        acvus_utils::grow(|| Self::of_level(expr))
    }

    fn of_level(expr: Expr<S>) -> Option<Self> {
        match expr {
            Expr::FieldAccess {
                id,
                object,
                field,
                span,
            } => Some(Self::Field {
                id,
                object: Box::new(Self::of(*object)?),
                field,
                span,
            }),
            base => PlaceBase::of(base).map(Self::Base),
        }
    }

    pub fn id(&self) -> AstId {
        match self {
            Self::Base(base) => base.id(),
            Self::Field { id, .. } => *id,
        }
    }

    pub fn span(&self) -> Span {
        match self {
            Self::Base(base) => base.span(),
            Self::Field { span, .. } => *span,
        }
    }
}

impl<S> PlaceBase<S>
where
    S: Slot,
{
    fn of(expr: Expr<S>) -> Option<Self> {
        acvus_utils::grow(|| Self::of_level(expr))
    }

    fn of_level(expr: Expr<S>) -> Option<Self> {
        match expr {
            Expr::Ident {
                id,
                name,
                ref_kind,
                span,
            } => {
                let root = match ref_kind {
                    RefKind::Value => Root::Local(name.name),
                    RefKind::ExternParam => Root::ExternParam(name.name),
                };
                Some(Self::Root { id, root, span })
            }
            Expr::ContextRef { id, name, span } => Some(Self::Root {
                id,
                root: Root::Context(name.name),
                span,
            }),
            Expr::Index {
                id,
                callee_id,
                object,
                index,
                span,
            } => Some(Self::Element {
                id,
                callee_id,
                container: PlaceExpr::of(*object)?,
                index,
                span,
            }),
            Expr::Error(_) => None,
            _ => None,
        }
    }

    pub fn id(&self) -> AstId {
        match self {
            Self::Root { id, .. } | Self::Element { id, .. } => *id,
        }
    }

    pub fn span(&self) -> Span {
        match self {
            Self::Root { span, .. } | Self::Element { span, .. } => *span,
        }
    }
}

/// What a `for` traverses, as the parser reads it. Which of the four heads
/// a `ForHead::Value` is -- `&v`, `&mut v` or an array by value -- is the
/// expression's type, which the checker settles (RFC-0057 rule 1).
#[derive(Debug, Clone, PartialEq)]
pub enum ForHead<S = Clean> {
    Value(Expr<S>),
    Range { lo: Expr<S>, hi: Expr<S> },
}

/// A parsed template: a script whose text lines are output (RFC-0071).
/// Its statements are the script's, and its text and its `{{ }}` tags are
/// the two statements the script does not write, `Stmt::Text` and
/// `Stmt::Append`.
#[derive(Debug, Clone, PartialEq)]
pub struct Template<S = Clean> {
    pub id: AstId,
    /// The `% use` lines at its head, which name what the whole template
    /// sees.
    pub uses: Vec<UseDecl>,
    pub body: Vec<Stmt<S>>,
    pub span: Span,
}

/// An expression in the template language.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr<S = Clean> {
    /// A reference: `name`, `$name`, or `@name`.
    Ident {
        id: AstId,
        name: QualifiedRef,
        ref_kind: RefKind,
        span: Span,
    },
    /// A literal value.
    Literal {
        id: AstId,
        value: Literal,
        span: Span,
    },
    /// A binary operation: `a + b`.
    BinaryOp {
        id: AstId,
        left: Box<Expr<S>>,
        op: BinOp,
        right: Box<Expr<S>>,
        span: Span,
    },
    /// A unary operation: `-x`, `!x`.
    UnaryOp {
        id: AstId,
        op: UnaryOp,
        operand: Box<Expr<S>>,
        span: Span,
    },
    /// Field access: `a.b`.
    FieldAccess {
        id: AstId,
        object: Box<Expr<S>>,
        field: Astr,
        span: Span,
    },
    /// Index: `a[i]` (RFC-0047). A place, as `a.f` is. `callee_id` is the
    /// id the checker records the `as_slice` / `as_slice_mut` instance
    /// under, the same way a method call records its callee.
    Index {
        id: AstId,
        callee_id: AstId,
        object: Box<Expr<S>>,
        index: Box<Expr<S>>,
        span: Span,
    },
    /// Function call: `f(args)`.
    FuncCall {
        id: AstId,
        func: Box<Expr<S>>,
        args: Args<S>,
        span: Span,
    },
    /// `recv.f(args)`: the call `f(recv', args)` (RFC-0030). `callee_id`
    /// is the id the checker records the callee's type under.
    MethodCall {
        id: AstId,
        callee_id: AstId,
        receiver: Box<Expr<S>>,
        name: Astr,
        /// Where `name` is written, which is where the callee is.
        name_span: Span,
        args: Vec<Expr<S>>,
        span: Span,
    },
    /// Pipe: `expr | func`.
    Pipe {
        id: AstId,
        left: Box<Expr<S>>,
        right: Box<Expr<S>>,
        span: Span,
    },
    /// Lambda: `|x| -> expr` or `|x, y| -> expr`, and with `move` before
    /// it, `move |x| -> expr`.
    Lambda {
        id: AstId,
        /// `move`: each captured name is moved into the closure when it is
        /// made; without it, each is captured by reference (functions §2).
        captures_by_move: bool,
        params: Vec<Binder>,
        body: Box<Expr<S>>,
        span: Span,
    },
    /// Parenthesized expression: `(expr)`.
    Paren {
        id: AstId,
        inner: Box<Expr<S>>,
        span: Span,
    },
    /// A reference to a place: `&place` or `&mut place` (RFC-0018).
    Borrow {
        id: AstId,
        mutable: bool,
        place: Box<Expr<S>>,
        span: Span,
    },
    /// A list: `[a, b, c]`, `[a, b, ..]`, `[.., a, b]`, `[a, .., b]`.
    /// `rest` is `Some` if `..` is present. `head` is before `..`, `tail` is after.
    /// If no `..`, all elements are in `head` and `tail` is empty.
    List {
        id: AstId,
        head: Vec<Expr<S>>,
        rest: Option<Span>,
        tail: Vec<Expr<S>>,
        span: Span,
    },
    /// A group used for lambda parameter lists: `(a, b)`.
    /// This is a temporary node that only appears as the LHS of `->`.
    Group {
        id: AstId,
        elements: Vec<Expr<S>>,
        span: Span,
    },
    /// An object literal: `{ field1, $field2, field3 }`.
    Object {
        id: AstId,
        fields: Vec<ObjectExprField<S>>,
        span: Span,
    },
    /// `Self { a: e, b }`: a value of the module's struct, its fields named
    /// as an object literal names them.
    Struct {
        id: AstId,
        fields: Vec<ObjectExprField<S>>,
        span: Span,
    },
    /// A tuple: `(a, b, c)` - 0 or 2+ elements.
    /// Elements can be expressions or wildcards `_`.
    Tuple {
        id: AstId,
        elements: Vec<TupleElem<S>>,
        span: Span,
    },
    /// A block expression: `{ stmt; stmt; expr }`.
    Block {
        id: AstId,
        stmts: Vec<Stmt<S>>,
        tail: Box<Expr<S>>,
        span: Span,
    },
    /// A context reference: `@name`.
    ContextRef {
        id: AstId,
        name: QualifiedRef,
        span: Span,
    },
    /// A variant constructor: `Some(expr)`, `None`, or `Color::Red`.
    Variant {
        id: AstId,
        enum_name: Option<Astr>,
        tag: Astr,
        payload: Option<Box<Expr<S>>>,
        span: Span,
    },
    /// `expr as T`, whose value is Rust's `as` at `target`'s type
    /// (RFC-0049).
    Cast {
        id: AstId,
        expr: Box<Expr<S>>,
        target: CastTarget,
        target_span: Span,
        span: Span,
    },
    /// `inner?`: the `Ok` or `Some` payload, or an early return of the
    /// `Err` or `None` (RFC-0038).
    Try {
        id: AstId,
        inner: Box<Expr<S>>,
        span: Span,
    },
    /// `return value`: leave the enclosing body -- a script or a lambda --
    /// with `value`, from any depth. Its own type is `!`.
    Return {
        id: AstId,
        value: Box<Expr<S>>,
        span: Span,
    },

    // -- Script mode expressions -------------------------------------
    /// `if cond { body; tail } else { ... }` - conditional expression (Script mode).
    If {
        id: AstId,
        cond: Box<Expr<S>>,
        then_body: Vec<Stmt<S>>,
        then_tail: Option<Box<Expr<S>>>,
        else_branch: Option<Box<ElseBranch<S>>>,
        span: Span,
    },
    /// `match scrutinee { P => e, .. }` - one dispatch over the scrutinee
    /// (RFC-0051). The scrutinee is evaluated once; every arm has the type
    /// of the whole.
    Match {
        id: AstId,
        scrutinee: Box<Expr<S>>,
        arms: Vec<MatchExprArm<S>>,
        span: Span,
    },
    /// `if let pattern = source { body; tail } else { ... }` - pattern match expression (Script mode).
    IfLet {
        id: AstId,
        pattern: Pattern<S>,
        source: Box<Expr<S>>,
        then_body: Vec<Stmt<S>>,
        then_tail: Option<Box<Expr<S>>>,
        else_branch: Option<Box<ElseBranch<S>>>,
        span: Span,
    },
    Error(S),
}

/// One arm of a `match` expression: `P => e` or `P => { stmts; }`. An arm
/// with no tail is typed `Unit`, as an `if` branch with no tail is.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchExprArm<S = Clean> {
    pub id: AstId,
    pub pattern: Pattern<S>,
    pub body: Vec<Stmt<S>>,
    pub tail: Option<Box<Expr<S>>>,
    pub span: Span,
}

/// An else branch in an `if` / `if let` expression.
#[derive(Debug, Clone, PartialEq)]
pub enum ElseBranch<S = Clean> {
    /// `else if ...` or `else if let ...` - chains to another conditional.
    ElseIf(Expr<S>),
    /// `else { body; tail }` - terminal else block.
    Else {
        body: Vec<Stmt<S>>,
        tail: Option<Box<Expr<S>>>,
        span: Span,
    },
}

/// An element in a tuple expression: either a real expression or a wildcard `_`.
#[derive(Debug, Clone, PartialEq)]
pub enum TupleElem<S = Clean> {
    Expr(Expr<S>),
    Wildcard(Span),
}

impl<S> Expr<S>
where
    S: Slot,
{
    pub fn id(&self) -> AstId {
        match self {
            Expr::Ident { id, .. }
            | Expr::Literal { id, .. }
            | Expr::BinaryOp { id, .. }
            | Expr::UnaryOp { id, .. }
            | Expr::FieldAccess { id, .. }
            | Expr::Index { id, .. }
            | Expr::FuncCall { id, .. }
            | Expr::MethodCall { id, .. }
            | Expr::Pipe { id, .. }
            | Expr::Lambda { id, .. }
            | Expr::Paren { id, .. }
            | Expr::Cast { id, .. }
            | Expr::Try { id, .. }
            | Expr::Return { id, .. }
            | Expr::Borrow { id, .. }
            | Expr::List { id, .. }
            | Expr::Group { id, .. }
            | Expr::Object { id, .. }
            | Expr::Struct { id, .. }
            | Expr::Tuple { id, .. }
            | Expr::ContextRef { id, .. }
            | Expr::Variant { id, .. }
            | Expr::Block { id, .. }
            | Expr::If { id, .. }
            | Expr::Match { id, .. }
            | Expr::IfLet { id, .. } => *id,
            Expr::Error(node) => node.node().id,
        }
    }

    pub fn span(&self) -> Span {
        match self {
            Expr::Ident { span, .. }
            | Expr::Literal { span, .. }
            | Expr::BinaryOp { span, .. }
            | Expr::UnaryOp { span, .. }
            | Expr::FieldAccess { span, .. }
            | Expr::Index { span, .. }
            | Expr::FuncCall { span, .. }
            | Expr::MethodCall { span, .. }
            | Expr::Pipe { span, .. }
            | Expr::Lambda { span, .. }
            | Expr::Paren { span, .. }
            | Expr::Cast { span, .. }
            | Expr::Try { span, .. }
            | Expr::Return { span, .. }
            | Expr::Borrow { span, .. }
            | Expr::List { span, .. }
            | Expr::Group { span, .. }
            | Expr::Object { span, .. }
            | Expr::Struct { span, .. }
            | Expr::Tuple { span, .. }
            | Expr::ContextRef { span, .. }
            | Expr::Variant { span, .. }
            | Expr::Block { span, .. }
            | Expr::If { span, .. }
            | Expr::Match { span, .. }
            | Expr::IfLet { span, .. } => *span,
            Expr::Error(node) => node.node().span,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Binder {
    pub id: AstId,
    pub name: Astr,
    pub span: Span,
}

/// A call's arguments: all by position, or all by name (programs §1, §2).
#[derive(Debug, Clone, PartialEq)]
pub enum Args<S = Clean> {
    Positional(Vec<Expr<S>>),
    Named(Vec<(Binder, Expr<S>)>),
}

impl<S> Args<S> {
    /// Every argument's expression, in the order written.
    pub fn exprs(&self) -> Box<dyn Iterator<Item = &Expr<S>> + '_> {
        match self {
            Args::Positional(args) => Box::new(args.iter()),
            Args::Named(args) => Box::new(args.iter().map(|(_, arg)| arg)),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Args::Positional(args) => args.len(),
            Args::Named(args) => args.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// A field in an object expression.
/// Shorthand `{ name }` -> key="name", value=Ident("name", Value).
/// Shorthand `{ $name }` -> key="name", value=Ident("name", ExternParam).
/// Shorthand `{ @name }` -> key="name", value=ContextRef("name").
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectExprField<S = Clean> {
    pub id: AstId,
    pub key: Astr,
    pub value: Expr<S>,
    pub span: Span,
}

/// A pattern used on the LHS of `=` in a match block.
#[derive(Debug, Clone, PartialEq)]
pub enum Pattern<S = Clean> {
    /// A binding that captures a value: `item` or `$name`.
    Binding {
        id: AstId,
        name: Astr,
        ref_kind: RefKind,
        span: Span,
    },
    /// A context binding: `@name`.
    ContextBind {
        id: AstId,
        name: QualifiedRef,
        span: Span,
    },
    /// A literal pattern that filters: `true`, `"admin"`, `42`.
    Literal {
        id: AstId,
        value: Literal,
        span: Span,
    },
    /// A list pattern: `[a, b, c]`, `[a, b, ..]`, `[.., a, b]`, `[a, .., b]`.
    /// Same structure as `Expr::List`: `head` before `..`, `tail` after.
    List {
        id: AstId,
        head: Vec<Pattern<S>>,
        rest: Option<Span>,
        tail: Vec<Pattern<S>>,
        span: Span,
    },
    /// An object pattern: `{ name, $value, status: "active" }`.
    Object {
        id: AstId,
        fields: Vec<ObjectPatternField<S>>,
        span: Span,
    },
    /// A tuple pattern: `(a, b, c)`.
    Tuple {
        id: AstId,
        elements: Vec<TuplePatternElem<S>>,
        span: Span,
    },
    /// `_`: the position is not read and nothing binds. A `match` arm that
    /// is a bare `_` is the catch-all (RFC-0051).
    Wildcard {
        id: AstId,
        span: Span,
    },
    /// A variant pattern: `Some(inner)`, `None`, or `Color::Red`.
    Variant {
        id: AstId,
        enum_name: Option<Astr>,
        tag: Astr,
        payload: Option<Box<Pattern<S>>>,
        span: Span,
    },
    Error(S),
}

impl<S> Pattern<S>
where
    S: Slot,
{
    pub fn id(&self) -> AstId {
        match self {
            Pattern::Binding { id, .. }
            | Pattern::Wildcard { id, .. }
            | Pattern::ContextBind { id, .. }
            | Pattern::Literal { id, .. }
            | Pattern::List { id, .. }
            | Pattern::Object { id, .. }
            | Pattern::Tuple { id, .. }
            | Pattern::Variant { id, .. } => *id,
            Pattern::Error(node) => node.node().id,
        }
    }

    pub fn span(&self) -> Span {
        match self {
            Pattern::Binding { span, .. }
            | Pattern::Wildcard { span, .. }
            | Pattern::ContextBind { span, .. }
            | Pattern::Literal { span, .. }
            | Pattern::List { span, .. }
            | Pattern::Object { span, .. }
            | Pattern::Tuple { span, .. }
            | Pattern::Variant { span, .. } => *span,
            Pattern::Error(node) => node.node().span,
        }
    }
}

/// An element in a tuple pattern.
#[derive(Debug, Clone, PartialEq)]
pub enum TuplePatternElem<S = Clean> {
    /// A sub-pattern.
    Pattern(Pattern<S>),
    /// A wildcard `_` that ignores the element.
    Wildcard(Span),
}

/// A field in an object pattern: `{ key: pattern }` or shorthand `{ name }` / `{ $name }`.
#[derive(Debug, Clone, PartialEq)]
pub struct ObjectPatternField<S = Clean> {
    pub id: AstId,
    pub key: Astr,
    pub pattern: Pattern<S>,
    pub span: Span,
}

/// A binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Eq,
    Neq,
    Lt,
    Gt,
    Lte,
    Gte,
    And,
    Or,
    Xor,
    BitAnd,
    Shl,
    Shr,
    Mod,
}

/// A unary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
    /// `*r`: the primitive a reference names (RFC-0018).
    Deref,
}

/// The kind of reference for an identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefKind {
    /// A bare name: `x`.
    Value,
    /// An extern parameter: `$x` (immutable, externally injected).
    ExternParam,
}

/// A literal value.
#[derive(Debug, Clone, PartialEq)]
pub enum Literal {
    String(String),
    Int(i128),
    /// `10u64` (RFC-0058).
    IntOf(SuffixedInt),
    Float(f64),
    /// `'c'` (RFC-0058).
    Char(char),
    /// `b"…"` (RFC-0058).
    Bytes(Vec<u8>),
    Bool(bool),
    List(Vec<Literal>),
    Unit,
}

impl Literal {
    /// The same value in the literal forms that predate RFC-0058: a
    /// suffixed integer as its value, a byte string as the list of its
    /// bytes. A `Char` is already such a form and stays one.
    ///
    /// The width a suffix named and the `u8` a byte string's elements
    /// have are the literal's *type*, which RFC-0037 keeps beside the
    /// value rather than in it; a reader that has the type has no use for
    /// the suffix, and the ones that do not are below the checker.
    pub fn desugared(&self) -> Literal {
        match self {
            Literal::IntOf(suffixed) => Literal::Int(suffixed.value),
            Literal::Bytes(bytes) => {
                Literal::List(bytes.iter().map(|b| Literal::Int(i128::from(*b))).collect())
            }
            already => already.clone(),
        }
    }
}

// -- AST walk: context reference extraction --------------------------

/// Extract all `@name` context references from a Script AST.
pub fn extract_script_context_refs<S>(script: &Script<S>) -> rustc_hash::FxHashSet<QualifiedRef> {
    script_context_refs(script, true)
}

pub fn direct_script_context_refs<S>(script: &Script<S>) -> rustc_hash::FxHashSet<QualifiedRef> {
    script_context_refs(script, false)
}

pub fn direct_expr_context_refs<S>(expr: &Expr<S>) -> rustc_hash::FxHashSet<QualifiedRef> {
    let mut refs = ContextRefs::new(false);
    walk_expr(expr, &mut refs);
    refs.set
}

fn script_context_refs<S>(
    script: &Script<S>,
    into_lambdas: bool,
) -> rustc_hash::FxHashSet<QualifiedRef> {
    let mut refs = ContextRefs::new(into_lambdas);
    walk_stmts(&script.stmts, &mut refs);
    if let Some(tail) = &script.tail {
        walk_expr(tail, &mut refs);
    }
    refs.set
}

struct ContextRefs {
    set: rustc_hash::FxHashSet<QualifiedRef>,
    into_lambdas: bool,
}

impl ContextRefs {
    fn new(into_lambdas: bool) -> Self {
        Self {
            set: rustc_hash::FxHashSet::default(),
            into_lambdas,
        }
    }
}

fn walk_stmts<S>(stmts: &[Stmt<S>], refs: &mut ContextRefs) {
    acvus_utils::grow(|| walk_stmts_level::<S>(stmts, refs))
}

fn walk_stmts_level<S>(stmts: &[Stmt<S>], refs: &mut ContextRefs) {
    for stmt in stmts {
        match stmt {
            Stmt::Store { place, expr, .. } => {
                walk_place(place, refs);
                walk_expr(expr, refs);
            }
            Stmt::DerefStore { target, expr, .. } => {
                walk_expr(target, refs);
                walk_expr(expr, refs);
            }
            Stmt::Expr(expr) => walk_expr(expr, refs),
            // Script mode statements
            Stmt::LetBind { expr, .. } | Stmt::Assign { expr, .. } => walk_expr(expr, refs),
            Stmt::LetUninit { .. } => {}
            Stmt::WhileLet {
                pattern,
                source,
                body,
                ..
            } => {
                walk_pattern(pattern, refs);
                walk_expr(source, refs);
                walk_stmts(body, refs);
            }
            Stmt::While { cond, body, .. } => {
                walk_expr(cond, refs);
                walk_stmts(body, refs);
            }
            Stmt::For { head, body, .. } => {
                match head {
                    ForHead::Value(e) => walk_expr(e, refs),
                    ForHead::Range { lo, hi } => {
                        walk_expr(lo, refs);
                        walk_expr(hi, refs);
                    }
                }
                walk_stmts(body, refs);
            }
            Stmt::Break { .. } | Stmt::Continue { .. } => {}
            Stmt::Anyorder { body, .. } => walk_stmts(body, refs),
            // A `fn`'s body is a function of its own and names no context
            // (RFC-0100 rule 2): nothing of it is the enclosing body's.
            Stmt::FnDecl(_) => {}
            Stmt::Append { expr, .. } => walk_expr(expr, refs),
            Stmt::Text { .. } | Stmt::Error(_) => {}
        }
    }
}

/// Extract all `@name` context references from a Template AST.
pub fn extract_template_context_refs<S>(
    template: &Template<S>,
) -> rustc_hash::FxHashSet<QualifiedRef> {
    template_context_refs(template, true)
}

pub fn direct_template_context_refs<S>(
    template: &Template<S>,
) -> rustc_hash::FxHashSet<QualifiedRef> {
    template_context_refs(template, false)
}

fn template_context_refs<S>(
    template: &Template<S>,
    into_lambdas: bool,
) -> rustc_hash::FxHashSet<QualifiedRef> {
    let mut refs = ContextRefs::new(into_lambdas);
    walk_stmts(&template.body, &mut refs);
    refs.set
}

fn walk_pattern<S>(pattern: &Pattern<S>, refs: &mut ContextRefs) {
    acvus_utils::grow(|| walk_pattern_level::<S>(pattern, refs))
}

fn walk_pattern_level<S>(pattern: &Pattern<S>, refs: &mut ContextRefs) {
    match pattern {
        Pattern::ContextBind { name, .. } => {
            refs.set.insert(*name);
        }
        Pattern::Binding { .. }
        | Pattern::Wildcard { .. }
        | Pattern::Literal { .. }
        | Pattern::Error(_) => {}
        Pattern::List { head, tail, .. } => {
            for p in head {
                walk_pattern(p, refs);
            }
            for p in tail {
                walk_pattern(p, refs);
            }
        }
        Pattern::Object { fields, .. } => {
            for f in fields {
                walk_pattern(&f.pattern, refs);
            }
        }
        Pattern::Tuple { elements, .. } => {
            for e in elements {
                match e {
                    TuplePatternElem::Pattern(p) => walk_pattern(p, refs),
                    TuplePatternElem::Wildcard(_) => {}
                }
            }
        }
        Pattern::Variant { payload, .. } => {
            if let Some(p) = payload {
                walk_pattern(p, refs);
            }
        }
    }
}

fn walk_place<S>(place: &Place<S>, refs: &mut ContextRefs) {
    acvus_utils::grow(|| walk_place_level::<S>(place, refs))
}

fn walk_place_level<S>(place: &Place<S>, refs: &mut ContextRefs) {
    match place {
        Place::Field { object, .. } => walk_place(object, refs),
        Place::Base(PlaceBase::Root {
            root: Root::Context(name),
            ..
        }) => {
            refs.set.insert(QualifiedRef::root(*name));
        }
        Place::Base(PlaceBase::Root { .. }) => {}
        Place::Base(PlaceBase::Element {
            container, index, ..
        }) => {
            walk_expr(container.expr(), refs);
            walk_expr(index, refs);
        }
    }
}

fn walk_expr<S>(expr: &Expr<S>, refs: &mut ContextRefs) {
    acvus_utils::grow(|| walk_expr_level::<S>(expr, refs))
}

fn walk_expr_level<S>(expr: &Expr<S>, refs: &mut ContextRefs) {
    match expr {
        Expr::ContextRef { name, .. } => {
            refs.set.insert(*name);
        }
        Expr::Ident { .. } | Expr::Literal { .. } | Expr::Error(_) => {}
        Expr::Variant { payload, .. } => {
            if let Some(payload) = payload {
                walk_expr(payload, refs);
            }
        }
        Expr::BinaryOp { left, right, .. } | Expr::Pipe { left, right, .. } => {
            walk_expr(left, refs);
            walk_expr(right, refs);
        }
        Expr::UnaryOp { operand, .. }
        | Expr::Paren { inner: operand, .. }
        | Expr::Cast { expr: operand, .. }
        | Expr::Try { inner: operand, .. }
        | Expr::Return { value: operand, .. }
        | Expr::Borrow { place: operand, .. } => {
            walk_expr(operand, refs);
        }
        Expr::FieldAccess { object, .. } => walk_expr(object, refs),
        Expr::Index { object, index, .. } => {
            walk_expr(object, refs);
            walk_expr(index, refs);
        }
        Expr::MethodCall { receiver, args, .. } => {
            walk_expr(receiver, refs);
            for a in args {
                walk_expr(a, refs);
            }
        }
        Expr::FuncCall { func, args, .. } => {
            walk_expr(func, refs);
            for arg in args.exprs() {
                walk_expr(arg, refs);
            }
        }
        Expr::Lambda { body, .. } => {
            if refs.into_lambdas {
                walk_expr(body, refs);
            }
        }
        Expr::List { head, tail, .. } => {
            for e in head {
                walk_expr(e, refs);
            }
            for e in tail {
                walk_expr(e, refs);
            }
        }
        Expr::Group { elements, .. } => {
            for e in elements {
                walk_expr(e, refs);
            }
        }
        Expr::Object { fields, .. } | Expr::Struct { fields, .. } => {
            for f in fields {
                walk_expr(&f.value, refs);
            }
        }
        Expr::Tuple { elements, .. } => {
            for e in elements {
                if let TupleElem::Expr(expr) = e {
                    walk_expr(expr, refs);
                }
            }
        }
        Expr::Block { stmts, tail, .. } => {
            walk_stmts(stmts, refs);
            walk_expr(tail, refs);
        }
        Expr::If {
            cond,
            then_body,
            then_tail,
            else_branch,
            ..
        } => {
            walk_expr(cond, refs);
            walk_stmts(then_body, refs);
            if let Some(tail) = then_tail {
                walk_expr(tail, refs);
            }
            if let Some(eb) = else_branch {
                walk_else_branch(eb, refs);
            }
        }
        Expr::Match {
            scrutinee, arms, ..
        } => {
            walk_expr(scrutinee, refs);
            for arm in arms {
                walk_pattern(&arm.pattern, refs);
                walk_stmts(&arm.body, refs);
                if let Some(tail) = &arm.tail {
                    walk_expr(tail, refs);
                }
            }
        }
        Expr::IfLet {
            pattern,
            source,
            then_body,
            then_tail,
            else_branch,
            ..
        } => {
            walk_pattern(pattern, refs);
            walk_expr(source, refs);
            walk_stmts(then_body, refs);
            if let Some(tail) = then_tail {
                walk_expr(tail, refs);
            }
            if let Some(eb) = else_branch {
                walk_else_branch(eb, refs);
            }
        }
    }
}

fn walk_else_branch<S>(eb: &ElseBranch<S>, refs: &mut ContextRefs) {
    match eb {
        ElseBranch::ElseIf(expr) => walk_expr(expr, refs),
        ElseBranch::Else { body, tail, .. } => {
            walk_stmts(body, refs);
            if let Some(tail) = tail {
                walk_expr(tail, refs);
            }
        }
    }
}

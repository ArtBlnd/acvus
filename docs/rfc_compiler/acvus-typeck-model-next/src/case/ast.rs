//! Abstract syntax tree of `.case` files.

use crate::primitive::Name;
use crate::primitive::refusal::RefusalKind;
use crate::primitive::ty::{Mutability, Scalar, Type};

/// Source span (1-based line and column) for diagnostics.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug, Default)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

/// Complete parsed `.case` file.
#[derive(Clone, Debug)]
pub struct CaseFile {
    pub check_orders: usize,
    pub items: Vec<Item>,
    pub script_return: Option<Type>,
    pub script_stmts: Vec<Stmt>,
    pub script_tail: Option<Expr>,
    pub script_decl_errors: Vec<(Span, Option<String>, String)>,
    pub assertions: Vec<Assertion>,
}

/// Top-level declaration item.
#[derive(Clone, Debug)]
pub struct Item {
    pub label: Option<String>,
    pub span: Span,
    pub decl_errors: Vec<String>,
    pub kind: ItemKind,
}

#[derive(Clone, Debug)]
pub enum ItemKind {
    ExternType {
        name: Name,
        type_params: Vec<Name>,
        brand_param: Option<Name>,
    },
    Enum {
        name: Name,
        variants: Vec<(Name, Type)>,
    },
    Context {
        name: Name,
        ty: Type,
    },
    ExternFn {
        is_conversion: bool,
        assoc_type: Option<Name>,
        name: Name,
        type_params: Vec<Name>,
        brand_params: Vec<Name>,
        params: Vec<Type>,
        result: Type,
        where_reqs: Vec<AstWhereReq>,
    },
    Struct {
        name: Name,
        type_params: Vec<Name>,
        where_reqs: Vec<AstWhereReq>,
        fields: Vec<(Name, Type)>,
    },
    Impl {
        type_params: Vec<Name>,
        brand_params: Vec<Name>,
        struct_name: Name,
        struct_args: Vec<Type>,
        struct_brand: Option<Type>,
        where_reqs: Vec<AstWhereReq>,
        methods: Vec<FnItem>,
    },
    Fn(FnItem),
}

#[derive(Clone, Debug)]
pub struct AstWhereReq {
    pub label: Option<String>,
    pub span: Span,
    pub func: Name,
    pub args: Vec<Type>,
    pub result: Type,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SelfReceiver {
    Value,
    Shared,
    Exclusive,
}

#[derive(Clone, Debug)]
pub struct FnItem {
    pub label: Option<String>,
    pub span: Span,
    pub decl_errors: Vec<String>,
    pub name: Name,
    pub type_params: Vec<Name>,
    pub brand_params: Vec<Name>,
    pub self_receiver: Option<SelfReceiver>,
    pub params: Vec<(Name, Type)>,
    pub result: Type,
    pub where_reqs: Vec<AstWhereReq>,
    pub body: Block,
}

#[derive(Clone, Debug)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct Stmt {
    pub label: Option<String>,
    pub span: Span,
    pub kind: StmtKind,
}

#[derive(Clone, Debug)]
pub enum StmtKind {
    Let {
        pat: Pat,
        ty: Option<Type>,
        init: Option<Expr>,
    },
    Expr(Expr),
}

#[derive(Clone, Debug)]
pub struct Pat {
    pub span: Span,
    pub kind: PatKind,
}

#[derive(Clone, Debug)]
pub enum PatKind {
    Wildcard,
    Bind(Name),
    Unit,
    Tuple(Vec<Pat>),
    Some(Box<Pat>),
    None,
    Ok(Box<Pat>),
    Err(Box<Pat>),
    ErrorVariant(Name, Box<Pat>),
    EnumVariant(Name, Name, Option<Box<Pat>>),
}

#[derive(Clone, Debug)]
pub struct Expr {
    pub label: Option<String>,
    pub span: Span,
    pub kind: ExprKind,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Eq,
    Ne,
    Lt,
    Le,
}

impl BinOp {
    pub fn candidate_name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
        }
    }
}

#[derive(Clone, Debug)]
pub enum Lit {
    IntUnsuffixed { value: u128, negative: bool },
    IntSuffixed(Scalar),
    FloatUnsuffixed,
    FloatSuffixed(Scalar),
    Bool,
    Char,
    String,
    Unit,
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Paren(Box<Expr>),
    Lit(Lit),
    Var(Name),
    Context(Name),
    Tuple(Vec<Expr>),
    ArrayList(Vec<Expr>),
    ArrayRepeat(Box<Expr>, usize),
    Object(Vec<(Name, Expr)>),
    StructLit {
        name: Name,
        fields: Vec<(Name, Expr)>,
    },
    Some(Box<Expr>),
    None,
    Ok(Box<Expr>),
    Err(Box<Expr>),
    ErrorVariant(Name, Box<Expr>),
    AnonError(Box<Expr>),
    EnumVariant {
        enum_name: Name,
        variant: Name,
        payload: Option<Box<Expr>>,
    },
    Ref(Mutability, Box<Expr>),
    Deref(Box<Expr>),
    Field(Box<Expr>, Name),
    TupleIndex(Box<Expr>, usize),
    AsUnderscore(Box<Expr>),
    Try(Box<Expr>),
    Assign {
        place: Box<Expr>,
        value: Box<Expr>,
    },
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    AssocCall {
        owner: Name,
        func: Name,
        args: Vec<Expr>,
    },
    MethodCall {
        receiver: Box<Expr>,
        method: Name,
        args: Vec<Expr>,
    },
    Block(Block),
    If {
        cond: Box<Expr>,
        then_block: Block,
        else_expr: Option<Box<Expr>>,
    },
    While {
        cond: Box<Expr>,
        body: Block,
    },
    Loop(Block),
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<(Pat, Expr)>,
    },
    Return(Option<Box<Expr>>),
    Lambda {
        params: Vec<(Name, Option<Type>)>,
        body: Box<Expr>,
    },
}

/// Top-level expectation in a `.case` file.
#[derive(Clone, Debug)]
pub enum Assertion {
    Accepted(Span),
    RefusedAny(Span),
    Refused {
        kinds: Vec<RefusalKind>,
        allow_others: bool,
        site_label: Option<String>,
        cause_labels: Option<Vec<String>>,
        span: Span,
    },
    TypeOf {
        target: String,
        expected: Type,
        span: Span,
    },
    IsScheme {
        target: String,
        span: Span,
    },
    FnSig {
        assoc_type: Option<Name>,
        name: Name,
        type_params: Vec<Name>,
        brand_params: Vec<Name>,
        params: Vec<Type>,
        result: Type,
        span: Span,
    },
}

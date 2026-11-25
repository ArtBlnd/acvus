//! The surface the model reads. It exists to write down the programs of the
//! definition; it is not part of what the definition defines.

use std::rc::Rc;

use crate::order::{RefKind, Scalar};

#[derive(Clone, Debug, PartialEq)]
pub enum Ty {
    /// `_`
    Infer,
    Never,
    Unit,
    /// A scalar, a type parameter, a brand parameter, or a declared type.
    Named { name: String, args: Vec<Ty>, brands: Vec<String> },
    Ref(RefKind, Box<Ty>),
    Tuple(Vec<Ty>),
    Array(Box<Ty>, u64),
    Slice(Box<Ty>),
    Option(Box<Ty>),
    Result(Box<Ty>, Box<Ty>),
    Fn(Vec<Ty>, Box<Ty>),
    Record(Vec<(String, Ty)>),
    /// `Error<E>`
    AnonError(Box<Ty>),
    /// `Error{A(T), B(U)}`
    VariantError(Vec<(String, Ty)>),
    /// The head of an `enum` narrowed to some variants; only the
    /// signatures of variant constructors use it.
    EnumOf { name: String, variants: Vec<String> },
}

impl Ty {
    pub fn named(name: &str) -> Ty {
        Ty::Named { name: name.to_string(), args: Vec::new(), brands: Vec::new() }
    }

    pub fn scalar(scalar: Scalar) -> Ty {
        Ty::named(scalar.name())
    }
}

/// `f(B1, .., Bk) -> R` in a `where` clause (P8).
#[derive(Clone, Debug, PartialEq)]
pub struct Req {
    pub name: String,
    pub params: Vec<Ty>,
    pub ret: Ty,
    pub text: Rc<str>,
}

#[derive(Clone, Debug)]
pub struct Sig {
    pub name: String,
    pub generics: Vec<String>,
    pub brands: Vec<String>,
    pub params: Vec<Ty>,
    pub ret: Ty,
    pub wheres: Vec<Req>,
    /// B2: declared as a conversion.
    pub conversion: bool,
    pub text: Rc<str>,
}

#[derive(Clone, Debug)]
pub struct FnDecl {
    pub sig: Sig,
    pub param_names: Vec<String>,
    /// `None` for an external function.
    pub body: Option<Block>,
}

#[derive(Clone, Debug)]
pub enum Item {
    ExternType { name: String, params: Vec<String>, brands: Vec<String> },
    Struct { name: String, params: Vec<String>, fields: Vec<(String, Ty)>, wheres: Vec<Req>, text: Rc<str> },
    Enum { name: String, variants: Vec<(String, Option<Ty>)> },
    Context { name: String, ty: Ty, text: Rc<str> },
    Fn(FnDecl),
    Impl {
        generics: Vec<String>,
        brands: Vec<String>,
        target: Ty,
        wheres: Vec<Req>,
        methods: Vec<FnDecl>,
        text: Rc<str>,
    },
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub items: Vec<Item>,
    pub script: Block,
}

#[derive(Clone, Debug, Default)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub tail: Option<Box<Expr>>,
}

#[derive(Clone, Debug)]
pub enum Pat {
    /// A new variable, or — where the name is a variant without a payload,
    /// as `None` — that variant.
    Name(String),
    Wild,
    Tuple(Vec<Pat>),
    /// `Some(p)`, `E::A(p)`, `E::B`.
    Variant(String, Option<Box<Pat>>),
}

#[derive(Clone, Debug)]
pub enum Stmt {
    Let { pat: Pat, ty: Option<Ty>, init: Option<Expr>, text: Rc<str> },
    Assign { place: Expr, value: Expr, text: Rc<str> },
    Return { value: Option<Expr>, text: Rc<str> },
    Expr(Expr),
}

#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub text: Rc<str>,
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Int(i128, Option<Scalar>),
    Float(Option<Scalar>),
    Bool,
    Str,
    Unit,
    Path(String),
    Context(String),
    Ref(RefKind, Box<Expr>),
    Deref(Box<Expr>),
    Tuple(Vec<Expr>),
    Repeat(Box<Expr>, u64),
    Record(Vec<(String, Expr)>),
    StructLit(String, Vec<(String, Expr)>),
    Call(Box<Expr>, Vec<Expr>),
    Method(Box<Expr>, String, Vec<Expr>),
    Field(Box<Expr>, String),
    Try(Box<Expr>),
    As(Box<Expr>),
    /// An operator is a call of the function with the operator's name.
    Binary(&'static str, Box<Expr>, Box<Expr>),
    If(Box<Expr>, Block, Block),
    Match(Box<Expr>, Vec<(Pat, Expr)>),
    While(Box<Expr>, Block),
    Loop(Block),
    Block(Block),
    Lambda(Vec<String>, Box<Expr>),
}

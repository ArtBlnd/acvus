//! Text to `ast`, by the LALRPOP grammar in `syntax/grammar.lalrpop`. Only
//! as much grammar as the programs of the definition use.

use std::rc::Rc;

use lalrpop_util::{ParseError, lalrpop_mod};

use crate::ast::{Block, Expr, ExprKind, FnDecl, Item, Program, Req, Sig, Stmt, Ty};
use crate::order::Scalar;

lalrpop_mod!(
    #[allow(clippy::all, unused)]
    grammar,
    "/syntax/grammar.rs"
);

#[derive(Debug)]
pub struct SyntaxError(pub String);

/// One thing at the top of a program: a declaration, or a statement of
/// the script.
pub enum Entry {
    Item(Item),
    Stmt(Stmt),
}

/// A function's signature as written, before it is known whether a body
/// follows.
pub struct Head {
    pub name: String,
    pub generics: (Vec<String>, Vec<String>),
    pub params: Vec<(Option<String>, Ty)>,
    pub ret: Option<Ty>,
    pub wheres: Vec<Req>,
}

impl Head {
    pub fn declared(self, conversion: bool, text: Rc<str>, body: Option<Block>) -> FnDecl {
        let param_names = self.params.iter().filter_map(|(name, _)| name.clone()).collect();
        let sig = Sig {
            name: self.name,
            generics: self.generics.0,
            brands: self.generics.1,
            params: self.params.into_iter().map(|(_, ty)| ty).collect(),
            ret: self.ret.unwrap_or(Ty::Unit),
            wheres: self.wheres,
            conversion,
            text,
        };
        FnDecl { sig, param_names, body }
    }
}

/// The source between two offsets, with every run of blanks as one space.
pub fn text(src: &str, from: usize, to: usize) -> Rc<str> {
    Rc::from(src[from..to].split_whitespace().collect::<Vec<_>>().join(" "))
}

/// An expression with the offset its text starts at.
pub fn node(src: &str, from: usize, to: usize, kind: ExprKind) -> (usize, Expr) {
    (from, Expr { kind, text: text(src, from, to) })
}

/// A number as written: digits, a fraction for a float, and a suffix.
pub fn literal<L, T>(written: &str) -> Result<ExprKind, ParseError<L, T, String>> {
    let error = |error: String| ParseError::User { error };
    let digits = written.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(written.len());
    let suffix = match &written[digits..] {
        "" => None,
        name => Some(Scalar::from_name(name).ok_or_else(|| error(format!("`{name}` is no suffix")))?),
    };
    if written.contains('.') {
        return Ok(ExprKind::Float(suffix));
    }
    let value = written[..digits]
        .parse()
        .map_err(|_| error(format!("`{written}` is too large a number")))?;
    Ok(ExprKind::Int(value, suffix))
}

pub fn parse(src: &str) -> Result<Program, SyntaxError> {
    let (entries, tail) = grammar::ProgramParser::new()
        .parse(src, src)
        .map_err(|error| SyntaxError(error.to_string()))?;
    let mut program = Program::default();
    for entry in entries {
        match entry {
            Entry::Item(item) => program.items.push(item),
            Entry::Stmt(stmt) => program.script.stmts.push(stmt),
        }
    }
    program.script.tail = tail.map(Box::new);
    Ok(program)
}

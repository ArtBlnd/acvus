use acvus_utils::{Astr, Interner};
use logos::Logos;
use std::fmt;

use crate::literal::{IntWidth, SuffixedInt};

/// The text a quoted literal encloses: the slice without its `open`-byte
/// prefix and its one-byte closing quote.
fn inner_text(lex: &mut logos::Lexer<'_, Token>, open: usize) -> String {
    let slice = lex.slice();
    slice[open..slice.len() - 1].to_owned()
}

/// `10u64`: the digits and the width the suffix names.
fn suffixed_int(lex: &mut logos::Lexer<'_, Token>) -> Option<SuffixedInt> {
    let slice = lex.slice();
    let at = slice.find(|c: char| !c.is_ascii_digit())?;
    let width = IntWidth::of_name(&slice[at..])?;
    Some(SuffixedInt {
        value: slice[..at].parse().ok()?,
        width,
    })
}

/// Tokens produced by the expression tokenizer, driven by logos.
#[derive(Logos, Debug, Clone, PartialEq)]
#[logos(skip r"[ \t\n\r]+")]
#[logos(skip r"//[^\n]*")]
#[logos(extras = Interner)]
pub enum Token {
    // -- Keywords (exact match, higher priority than ident regex) --
    #[token("true")]
    True,
    #[token("false")]
    False,
    #[token("_", priority = 3)]
    Underscore,
    #[token("Some", priority = 3)]
    Some,
    #[token("None", priority = 3)]
    None,
    #[token("Ok", priority = 3)]
    Ok,
    #[token("Err", priority = 3)]
    Err,

    // -- Script mode keywords --
    #[token("let", priority = 3)]
    Let,
    #[token("if", priority = 3)]
    If,
    #[token("else", priority = 3)]
    Else,
    #[token("while", priority = 3)]
    While,
    #[token("for", priority = 3)]
    For,
    #[token("in", priority = 3)]
    In,
    #[token("break", priority = 3)]
    Break,
    #[token("continue", priority = 3)]
    Continue,
    #[token("return", priority = 3)]
    Return,
    #[token("anyorder", priority = 3)]
    Anyorder,
    #[token("fn", priority = 3)]
    Fn,
    #[token("match", priority = 3)]
    Match,
    #[token("mut", priority = 3)]
    Mut,
    #[token("move", priority = 3)]
    Move,
    #[token("as", priority = 3)]
    As,

    // -- Module keywords (programs §3) --
    #[token("struct", priority = 3)]
    Struct,
    #[token("impl", priority = 3)]
    Impl,
    /// A method's receiver, and the name its body reads it by.
    #[token("self", priority = 3)]
    SelfValue,
    /// The module's struct, as `Self { f: e }` builds its value.
    #[token("Self", priority = 3)]
    SelfType,
    /// What a declaration requires of its type parameters (programs §3).
    #[token("where", priority = 3)]
    Where,
    /// A named set of requirements (programs §3).
    #[token("bound", priority = 3)]
    Bound,
    /// A name brought into a unit's or a bound's scope.
    #[token("use", priority = 3)]
    Use,

    // -- Identifiers --
    #[regex(r"[\p{L}_][\p{L}\p{N}_]*", |lex| lex.extras.intern(lex.slice()), priority = 2)]
    Ident(Astr),

    // -- Extern parameter: $name --
    #[regex(r"\$[\p{L}_][\p{L}\p{N}_]*", |lex| lex.extras.intern(&lex.slice()[1..]))]
    ParamRef(Astr),

    // -- Context reference: @name --
    #[regex(r"@[\p{L}_][\p{L}\p{N}_]*", |lex| lex.extras.intern(&lex.slice()[1..]))]
    ContextRef(Astr),

    // -- Literals --
    #[regex(r"[0-9]+\.[0-9]+", |lex| lex.slice().parse::<f64>().ok())]
    FloatLit(f64),
    #[regex(r"[0-9]+(i8|i16|i32|i64|u8|u16|u32|u64)", suffixed_int, priority = 4)]
    IntLitOf(SuffixedInt),
    #[regex(r"[0-9]+", |lex| lex.slice().parse::<i128>().ok())]
    IntLit(i128),
    /// The text between the quotes of `"…"`, undecoded, as `'…'` and
    /// `b"…"` are: the grammar decodes it against the one escape table, so
    /// an escape the table does not name is a parse error carrying the
    /// literal's span. Undecoded text is also what the format-string
    /// scanner needs, because a `{{ }}` tag inside it is then at the
    /// offsets the source has.
    #[regex(r#""([^"\\]|\\.)*""#, |lex| inner_text(lex, 1))]
    StringLit(String),
    /// The text between the quotes of `'…'`, undecoded: the grammar
    /// decodes it, so a bad escape is a parse error carrying the
    /// literal's span rather than an unexpected character. The content
    /// admits no bare `'` and no newline, so a literal ends at the first
    /// quote that is not escaped and `'a' == 'b'` is three tokens.
    #[regex(r"'([^'\\\n]|\\[^\n])*'", |lex| inner_text(lex, 1))]
    CharLit(String),
    /// The text between the quotes of `b'…'`, undecoded.
    #[regex(r"b'([^'\\\n]|\\[^\n])*'", |lex| inner_text(lex, 2))]
    ByteLit(String),
    /// The text between the quotes of `b"…"`, undecoded.
    #[regex(r#"b"([^"\\]|\\.)*""#, |lex| inner_text(lex, 2))]
    ByteStrLit(String),

    // -- Two-char operators --
    #[token("::")]
    DoubleColon,
    #[token("&&")]
    AndAnd,
    #[token("||")]
    OrOr,
    #[token("==")]
    Eq,
    #[token("!=")]
    Neq,
    #[token("<=")]
    Lte,
    #[token(">=")]
    Gte,
    #[token("->")]
    Arrow,
    #[token("=>")]
    FatArrow,
    #[token("..")]
    DotDot,
    #[token("<<")]
    Shl,
    #[token(">>")]
    Shr,

    // -- Single-char operators --
    #[token("+")]
    Plus,
    #[token("-")]
    Minus,
    #[token("*")]
    Star,
    #[token("/")]
    Slash,
    #[token("%")]
    Percent,
    #[token("^")]
    Caret,
    #[token("!")]
    Bang,
    #[token("?")]
    Question,
    #[token("&")]
    Amp,
    #[token("<")]
    Lt,
    #[token(">")]
    Gt,
    #[token("=")]
    Assign,
    #[token(".")]
    Dot,
    #[token("|")]
    Pipe,

    // -- Delimiters --
    #[token("(")]
    LParen,
    #[token(")")]
    RParen,
    #[token("[")]
    LBracket,
    #[token("]")]
    RBracket,
    #[token("{")]
    LBrace,
    #[token("}")]
    RBrace,
    #[token(",")]
    Comma,
    #[token(":")]
    Colon,
    #[token(";")]
    Semicolon,

    // -- Format string segments (emitted by ExprTokenizer, not by logos) --
    FmtStringStart(String),
    FmtStringMid(String),
    FmtStringEnd(String),

    /// A character no token begins with. No rule of the grammar reads it, so
    /// the parse reports it where it stands and recovers past it
    /// (RFC-0078 rule 2).
    Unreadable(char),
}

/// Every word the lexer reserves, each as `Token::keyword` names it.
pub const KEYWORDS: &[&str] = &[
    "true", "false", "_", "Some", "None", "Ok", "Err", "let", "if", "else", "while", "for", "in",
    "break", "continue", "return", "anyorder", "fn", "match", "mut", "move", "as", "struct",
    "impl", "self", "Self", "where", "bound", "use",
];

impl Token {
    /// The word a keyword token is written as.
    pub fn keyword(&self) -> Option<&'static str> {
        match self {
            Token::True => Some("true"),
            Token::False => Some("false"),
            Token::Underscore => Some("_"),
            Token::Some => Some("Some"),
            Token::None => Some("None"),
            Token::Ok => Some("Ok"),
            Token::Err => Some("Err"),
            Token::Let => Some("let"),
            Token::If => Some("if"),
            Token::Else => Some("else"),
            Token::While => Some("while"),
            Token::For => Some("for"),
            Token::In => Some("in"),
            Token::Break => Some("break"),
            Token::Continue => Some("continue"),
            Token::Return => Some("return"),
            Token::Anyorder => Some("anyorder"),
            Token::Fn => Some("fn"),
            Token::Match => Some("match"),
            Token::Mut => Some("mut"),
            Token::Move => Some("move"),
            Token::As => Some("as"),
            Token::Struct => Some("struct"),
            Token::Impl => Some("impl"),
            Token::SelfValue => Some("self"),
            Token::SelfType => Some("Self"),
            Token::Where => Some("where"),
            Token::Bound => Some("bound"),
            Token::Use => Some("use"),
            Token::Ident(_)
            | Token::ParamRef(_)
            | Token::ContextRef(_)
            | Token::FloatLit(_)
            | Token::IntLitOf(_)
            | Token::IntLit(_)
            | Token::StringLit(_)
            | Token::CharLit(_)
            | Token::ByteLit(_)
            | Token::ByteStrLit(_)
            | Token::DoubleColon
            | Token::AndAnd
            | Token::OrOr
            | Token::Eq
            | Token::Neq
            | Token::Lte
            | Token::Gte
            | Token::Arrow
            | Token::FatArrow
            | Token::DotDot
            | Token::Plus
            | Token::Minus
            | Token::Star
            | Token::Slash
            | Token::Percent
            | Token::Caret
            | Token::Shl
            | Token::Shr
            | Token::Bang
            | Token::Question
            | Token::Amp
            | Token::Lt
            | Token::Gt
            | Token::Assign
            | Token::Dot
            | Token::Pipe
            | Token::LParen
            | Token::RParen
            | Token::LBracket
            | Token::RBracket
            | Token::LBrace
            | Token::RBrace
            | Token::Comma
            | Token::Colon
            | Token::Semicolon
            | Token::FmtStringStart(_)
            | Token::FmtStringMid(_)
            | Token::FmtStringEnd(_)
            | Token::Unreadable(_) => None,
        }
    }
}

impl fmt::Display for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Token::IntLit(n) => write!(f, "{n}"),
            Token::IntLitOf(lit) => write!(f, "{}{}", lit.value, lit.width.name()),
            Token::CharLit(s) => write!(f, "'{s}'"),
            Token::ByteLit(s) => write!(f, "b'{s}'"),
            Token::ByteStrLit(s) => write!(f, "b\"{s}\""),
            Token::FloatLit(n) => write!(f, "{n}"),
            Token::StringLit(s) => write!(f, "\"{s}\""),
            Token::Ident(_) => write!(f, "<ident>"),
            Token::ParamRef(_) => write!(f, "$<param>"),
            Token::ContextRef(_) => write!(f, "@<ref>"),
            Token::True => write!(f, "true"),
            Token::False => write!(f, "false"),
            Token::Underscore => write!(f, "_"),
            Token::Some => write!(f, "Some"),
            Token::None => write!(f, "None"),
            Token::Ok => write!(f, "Ok"),
            Token::Err => write!(f, "Err"),
            Token::Let => write!(f, "let"),
            Token::If => write!(f, "if"),
            Token::Else => write!(f, "else"),
            Token::While => write!(f, "while"),
            Token::For => write!(f, "for"),
            Token::In => write!(f, "in"),
            Token::Break => write!(f, "break"),
            Token::Continue => write!(f, "continue"),
            Token::Return => write!(f, "return"),
            Token::Anyorder => write!(f, "anyorder"),
            Token::Fn => write!(f, "fn"),
            Token::Match => write!(f, "match"),
            Token::Mut => write!(f, "mut"),
            Token::Move => write!(f, "move"),
            Token::As => write!(f, "as"),
            Token::Struct => write!(f, "struct"),
            Token::Impl => write!(f, "impl"),
            Token::SelfValue => write!(f, "self"),
            Token::SelfType => write!(f, "Self"),
            Token::Where => write!(f, "where"),
            Token::Bound => write!(f, "bound"),
            Token::Use => write!(f, "use"),
            Token::Amp => write!(f, "&"),
            Token::DoubleColon => write!(f, "::"),
            Token::Plus => write!(f, "+"),
            Token::Minus => write!(f, "-"),
            Token::Star => write!(f, "*"),
            Token::Slash => write!(f, "/"),
            Token::Percent => write!(f, "%"),
            Token::Caret => write!(f, "^"),
            Token::Shl => write!(f, "<<"),
            Token::Shr => write!(f, ">>"),
            Token::Bang => write!(f, "!"),
            Token::Question => write!(f, "?"),
            Token::AndAnd => write!(f, "&&"),
            Token::OrOr => write!(f, "||"),
            Token::Eq => write!(f, "=="),
            Token::Neq => write!(f, "!="),
            Token::Lt => write!(f, "<"),
            Token::Gt => write!(f, ">"),
            Token::Lte => write!(f, "<="),
            Token::Gte => write!(f, ">="),
            Token::Assign => write!(f, "="),
            Token::Arrow => write!(f, "->"),
            Token::FatArrow => write!(f, "=>"),
            Token::DotDot => write!(f, ".."),
            Token::Dot => write!(f, "."),
            Token::Pipe => write!(f, "|"),
            Token::LParen => write!(f, "("),
            Token::RParen => write!(f, ")"),
            Token::LBracket => write!(f, "["),
            Token::RBracket => write!(f, "]"),
            Token::LBrace => write!(f, "{{"),
            Token::RBrace => write!(f, "}}"),
            Token::Comma => write!(f, ","),
            Token::Colon => write!(f, ":"),
            Token::Semicolon => write!(f, ";"),
            Token::FmtStringStart(s) => write!(f, "fmt_start({s:?})"),
            Token::FmtStringMid(s) => write!(f, "fmt_mid({s:?})"),
            Token::FmtStringEnd(s) => write!(f, "fmt_end({s:?})"),
            Token::Unreadable(c) => write!(f, "{c}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_listed_keyword_lexes_to_its_token() {
        for &word in KEYWORDS {
            let tokens: Vec<Token> = Token::lexer_with_extras(word, Interner::new())
                .collect::<Result<_, _>>()
                .unwrap_or_else(|()| panic!("`{word}` does not lex"));
            let [token] = tokens.as_slice() else {
                panic!("`{word}` lexes to {} tokens", tokens.len());
            };
            assert_eq!(token.keyword(), Some(word), "`{word}` lexes to {token}");
        }
    }

    /// A keyword is an exact `#[token]` whose text an identifier could
    /// spell, so the definitions above name every one there is.
    #[test]
    fn every_keyword_token_is_listed() {
        let spelled_as_identifiers: Vec<&str> = include_str!("token.rs")
            .lines()
            .filter_map(|line| line.trim().strip_prefix("#[token(\""))
            .filter_map(|rest| rest.split_once('"').map(|(text, _)| text))
            .filter(|text| text.chars().all(|c| c.is_alphanumeric() || c == '_'))
            .collect();
        assert!(!spelled_as_identifiers.is_empty());
        for text in &spelled_as_identifiers {
            assert!(KEYWORDS.contains(text), "`{text}` is not in KEYWORDS");
        }
        assert_eq!(spelled_as_identifiers.len(), KEYWORDS.len());
    }
}

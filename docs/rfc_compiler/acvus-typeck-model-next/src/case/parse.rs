//! LALRPOP parser wrapper and post-parse named-type resolver for `.case` files.

use std::collections::{BTreeMap, BTreeSet};

use lalrpop_util::lalrpop_mod;

use crate::case::ast::{
    Assertion, AstWhereReq, Block, CaseFile, Expr, ExprKind, FnItem, Item, ItemKind, Lit, Span,
    Stmt, StmtKind,
};
use crate::primitive::Name;
use crate::primitive::ty::{Scalar, Type};

// Helper enum used inside `grammar.lalrpop` top-level list reduction.
pub(crate) enum TopEntryKind {
    Item(Item),
    Script(Option<Type>, Block),
    Stmt(Stmt),
    Assertion(Assertion),
}

lalrpop_mod!(
    #[allow(clippy::all, clippy::pedantic, unused)]
    grammar,
    "/case/grammar.rs"
);

/// Maps byte offsets in `.case` source text to 1-based `(line, col)` [`Span`]s.
pub struct LineIndex {
    line_starts: Vec<usize>,
}

impl LineIndex {
    pub fn new(src: &str) -> Self {
        let mut line_starts = vec![0];
        for (idx, b) in src.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push(idx + 1);
            }
        }
        Self { line_starts }
    }

    pub fn span(&self, offset: usize) -> Span {
        let line_idx = match self.line_starts.binary_search(&offset) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let col = offset.saturating_sub(self.line_starts[line_idx]) + 1;
        Span {
            line: line_idx + 1,
            col,
        }
    }
}

/// Parses an integer token matched by LALRPOP's lexer.
pub(crate) fn parse_int_token(raw: &str, negative: bool) -> Result<Lit, String> {
    let suffix_pos = raw
        .find(|c: char| c.is_ascii_alphabetic())
        .unwrap_or(raw.len());
    let digits: String = raw[..suffix_pos].chars().filter(|&c| c != '_').collect();
    let suffix_str = &raw[suffix_pos..];
    let value = digits
        .parse::<u128>()
        .map_err(|e| format!("integer literal overflow in `{raw}`: {e}"))?;
    let suffix = match suffix_str {
        "" => None,
        "i8" => Some(Scalar::I8),
        "i16" => Some(Scalar::I16),
        "i32" => Some(Scalar::I32),
        "i64" => Some(Scalar::I64),
        "u8" => Some(Scalar::U8),
        "u16" => Some(Scalar::U16),
        "u32" => Some(Scalar::U32),
        "u64" => Some(Scalar::U64),
        "usize" => Some(Scalar::Usize),
        other => return Err(format!("invalid integer suffix `{other}`")),
    };
    Ok(match suffix {
        Some(sc) => Lit::IntSuffixed(sc),
        None => Lit::IntUnsuffixed { value, negative },
    })
}

/// Parses a floating-point token matched by LALRPOP's lexer.
pub(crate) fn parse_float_token(raw: &str) -> Result<Lit, String> {
    if raw.ends_with("f32") {
        Ok(Lit::FloatSuffixed(Scalar::F32))
    } else if raw.ends_with("f64") {
        Ok(Lit::FloatSuffixed(Scalar::F64))
    } else {
        let suffix_pos = raw
            .find(|c: char| c.is_ascii_alphabetic())
            .unwrap_or(raw.len());
        if suffix_pos < raw.len() {
            return Err(format!("invalid float suffix `{}`", &raw[suffix_pos..]));
        }
        Ok(Lit::FloatUnsuffixed)
    }
}

/// Parses a `.case` source string into a [`CaseFile`] using the LALRPOP grammar.
pub fn parse_case(src: &str) -> Result<CaseFile, String> {
    let check_orders = parse_directives(src)?;
    let lines = LineIndex::new(src);
    let mut file = grammar::CaseFileParser::new()
        .parse(&lines, src)
        .map_err(|err| {
            err.map_location(|offset| {
                let sp = lines.span(offset.min(src.len()));
                format!("{}:{}", sp.line, sp.col)
            })
            .to_string()
        })?;
    file.check_orders = check_orders;
    resolve_file_types(&mut file)?;
    Ok(file)
}

fn parse_directives(src: &str) -> Result<usize, String> {
    let mut check_orders = 4usize;
    for (idx, line) in src.lines().enumerate() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("//@") {
            let directive = rest.trim();
            if let Some(val) = directive.strip_prefix("check_orders:") {
                check_orders = val
                    .trim()
                    .parse::<usize>()
                    .map_err(|e| format!("{}:1: invalid `check_orders` directive: {e}", idx + 1))?;
            } else {
                return Err(format!("{}:1: unknown directive `//@{directive}`", idx + 1));
            }
        }
    }
    Ok(check_orders)
}

fn resolve_file_types(file: &mut CaseFile) -> Result<(), String> {
    let mut extern_types: BTreeMap<Name, (usize, bool)> = BTreeMap::new();
    let mut structs: BTreeMap<Name, usize> = BTreeMap::new();
    let mut enums: BTreeMap<Name, Vec<(Name, Type)>> = BTreeMap::new();

    for item in &file.items {
        match &item.kind {
            ItemKind::ExternType {
                name,
                type_params,
                brand_param,
            } => {
                extern_types.insert(name.clone(), (type_params.len(), brand_param.is_some()));
            }
            ItemKind::Struct {
                name, type_params, ..
            } => {
                structs.insert(name.clone(), type_params.len());
            }
            ItemKind::Enum { name, variants } => {
                enums.insert(name.clone(), variants.clone());
            }
            _ => {}
        }
    }

    let ctx = TypeResolveCtx {
        extern_types,
        structs,
        enums,
    };

    let mut resolved_enums = BTreeMap::new();
    for (ename, variants) in &ctx.enums {
        let empty = BTreeSet::new();
        let mut rvars = Vec::with_capacity(variants.len());
        let mut dummy_errs = Vec::new();
        for (vname, vty) in variants {
            let mut t = vty.clone();
            ctx.resolve_type(&mut t, &empty, &mut dummy_errs);
            rvars.push((vname.clone(), t));
        }
        resolved_enums.insert(ename.clone(), rvars);
    }
    let ctx = TypeResolveCtx {
        enums: resolved_enums,
        ..ctx
    };

    for item in &mut file.items {
        ctx.resolve_item(item);
    }

    let empty = BTreeSet::new();
    if let Some(sr) = &mut file.script_return {
        let mut errs = Vec::new();
        ctx.resolve_type(sr, &empty, &mut errs);
        for msg in errs {
            file.script_decl_errors
                .push((Span { line: 1, col: 1 }, None, msg));
        }
    }
    for stmt in &mut file.script_stmts {
        let mut errs = Vec::new();
        ctx.resolve_stmt(stmt, &empty, &mut errs);
        for msg in errs {
            file.script_decl_errors
                .push((stmt.span, stmt.label.clone(), msg));
        }
    }
    if let Some(tail) = &mut file.script_tail {
        let mut errs = Vec::new();
        ctx.resolve_expr(tail, &empty, &mut errs);
        for msg in errs {
            file.script_decl_errors
                .push((tail.span, tail.label.clone(), msg));
        }
    }

    for assertion in &mut file.assertions {
        let mut errs = Vec::new();
        match assertion {
            Assertion::TypeOf { expected, .. } => {
                ctx.resolve_type(expected, &empty, &mut errs);
            }
            Assertion::FnSig {
                type_params,
                brand_params,
                params,
                result,
                ..
            } => {
                let bound: BTreeSet<Name> = type_params
                    .iter()
                    .chain(brand_params.iter())
                    .cloned()
                    .collect();
                for p in params {
                    ctx.resolve_type(p, &bound, &mut errs);
                }
                ctx.resolve_type(result, &bound, &mut errs);
            }
            _ => {}
        }
        if let Some(first_err) = errs.into_iter().next() {
            return Err(first_err);
        }
    }
    Ok(())
}

struct TypeResolveCtx {
    extern_types: BTreeMap<Name, (usize, bool)>,
    structs: BTreeMap<Name, usize>,
    enums: BTreeMap<Name, Vec<(Name, Type)>>,
}

impl TypeResolveCtx {
    fn resolve_item(&self, item: &mut Item) {
        let errors = &mut item.decl_errors;
        match &mut item.kind {
            ItemKind::ExternType { .. } => {}
            ItemKind::Enum { variants, .. } => {
                let empty = BTreeSet::new();
                for (_, pty) in variants {
                    self.resolve_type(pty, &empty, errors);
                }
            }
            ItemKind::Context { ty, .. } => {
                let empty = BTreeSet::new();
                self.resolve_type(ty, &empty, errors);
            }
            ItemKind::ExternFn {
                type_params,
                brand_params,
                params,
                result,
                where_reqs,
                ..
            } => {
                let bound: BTreeSet<Name> = type_params
                    .iter()
                    .chain(brand_params.iter())
                    .cloned()
                    .collect();
                for p in params {
                    self.resolve_type(p, &bound, errors);
                }
                self.resolve_type(result, &bound, errors);
                for req in where_reqs {
                    self.resolve_where(req, &bound, errors);
                }
            }
            ItemKind::Struct {
                type_params,
                where_reqs,
                fields,
                ..
            } => {
                let bound: BTreeSet<Name> = type_params.iter().cloned().collect();
                for req in where_reqs {
                    self.resolve_where(req, &bound, errors);
                }
                for (_, fty) in fields {
                    self.resolve_type(fty, &bound, errors);
                }
            }
            ItemKind::Impl {
                type_params,
                brand_params,
                struct_name,
                struct_args,
                struct_brand,
                where_reqs,
                methods,
            } => {
                let impl_bound: BTreeSet<Name> = type_params
                    .iter()
                    .chain(brand_params.iter())
                    .cloned()
                    .collect();
                for a in struct_args.iter_mut() {
                    self.resolve_type(a, &impl_bound, errors);
                }
                if let Some(sb) = struct_brand.as_mut() {
                    self.resolve_type(sb, &impl_bound, errors);
                }
                if let Some(&arity) = self.structs.get(struct_name) {
                    if struct_brand.is_some() {
                        errors.push(format!("struct `{struct_name}` cannot carry a brand argument"));
                    }
                    if struct_args.len() != arity {
                        errors.push(format!(
                            "struct `{struct_name}` expects {arity} type arguments, got {}",
                            struct_args.len()
                        ));
                    }
                } else if let Some(&(arity, branded)) = self.extern_types.get(struct_name) {
                    if struct_args.len() != arity || struct_brand.is_some() != branded {
                        errors.push(format!(
                            "extern type `{struct_name}` arity/brand mismatch in `impl`"
                        ));
                    }
                } else {
                    errors.push(format!("undeclared `impl` target `{struct_name}`"));
                }
                for req in where_reqs {
                    self.resolve_where(req, &impl_bound, errors);
                }
                for m in methods {
                    let mut mbound = impl_bound.clone();
                    mbound.extend(m.type_params.iter().cloned());
                    mbound.extend(m.brand_params.iter().cloned());
                    self.resolve_fn_item(m, &mbound);
                }
            }
            ItemKind::Fn(f) => {
                let bound: BTreeSet<Name> = f
                    .type_params
                    .iter()
                    .chain(f.brand_params.iter())
                    .cloned()
                    .collect();
                self.resolve_fn_item(f, &bound);
            }
        }
    }

    fn resolve_fn_item(&self, f: &mut FnItem, bound: &BTreeSet<Name>) {
        let errors = &mut f.decl_errors;
        for (_, pty) in &mut f.params {
            self.resolve_type(pty, bound, errors);
        }
        self.resolve_type(&mut f.result, bound, errors);
        for req in &mut f.where_reqs {
            self.resolve_where(req, bound, errors);
        }
        self.resolve_block(&mut f.body, bound, errors);
    }

    fn resolve_where(
        &self,
        req: &mut AstWhereReq,
        bound: &BTreeSet<Name>,
        errors: &mut Vec<String>,
    ) {
        for a in &mut req.args {
            self.resolve_type(a, bound, errors);
        }
        self.resolve_type(&mut req.result, bound, errors);
    }

    fn resolve_block(&self, blk: &mut Block, bound: &BTreeSet<Name>, errors: &mut Vec<String>) {
        for s in &mut blk.stmts {
            self.resolve_stmt(s, bound, errors);
        }
        if let Some(t) = &mut blk.tail {
            self.resolve_expr(t, bound, errors);
        }
    }

    fn resolve_stmt(&self, stmt: &mut Stmt, bound: &BTreeSet<Name>, errors: &mut Vec<String>) {
        match &mut stmt.kind {
            StmtKind::Let { ty, init, .. } => {
                if let Some(t) = ty {
                    self.resolve_type(t, bound, errors);
                }
                if let Some(e) = init {
                    self.resolve_expr(e, bound, errors);
                }
            }
            StmtKind::Expr(e) => self.resolve_expr(e, bound, errors),
        }
    }

    fn resolve_expr(&self, expr: &mut Expr, bound: &BTreeSet<Name>, errors: &mut Vec<String>) {
        match &mut expr.kind {
            ExprKind::Lit(_) | ExprKind::Var(_) | ExprKind::Context(_) | ExprKind::None => {}
            ExprKind::Tuple(es) | ExprKind::ArrayList(es) => {
                for e in es {
                    self.resolve_expr(e, bound, errors);
                }
            }
            ExprKind::Paren(e)
            | ExprKind::ArrayRepeat(e, _)
            | ExprKind::Some(e)
            | ExprKind::Ok(e)
            | ExprKind::Err(e)
            | ExprKind::ErrorVariant(_, e)
            | ExprKind::AnonError(e)
            | ExprKind::Ref(_, e)
            | ExprKind::Deref(e)
            | ExprKind::Field(e, _)
            | ExprKind::TupleIndex(e, _)
            | ExprKind::AsUnderscore(e)
            | ExprKind::Try(e) => self.resolve_expr(e, bound, errors),
            ExprKind::Object(fs) | ExprKind::StructLit { fields: fs, .. } => {
                for (_, e) in fs {
                    self.resolve_expr(e, bound, errors);
                }
            }
            ExprKind::EnumVariant { payload, .. } | ExprKind::Return(payload) => {
                if let Some(e) = payload {
                    self.resolve_expr(e, bound, errors);
                }
            }
            ExprKind::Assign { place, value } => {
                self.resolve_expr(place, bound, errors);
                self.resolve_expr(value, bound, errors);
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.resolve_expr(lhs, bound, errors);
                self.resolve_expr(rhs, bound, errors);
            }
            ExprKind::Call { callee, args } => {
                self.resolve_expr(callee, bound, errors);
                for a in args {
                    self.resolve_expr(a, bound, errors);
                }
            }
            ExprKind::AssocCall { args, .. } => {
                for a in args {
                    self.resolve_expr(a, bound, errors);
                }
            }
            ExprKind::MethodCall { receiver, args, .. } => {
                self.resolve_expr(receiver, bound, errors);
                for a in args {
                    self.resolve_expr(a, bound, errors);
                }
            }
            ExprKind::Block(b) | ExprKind::Loop(b) => self.resolve_block(b, bound, errors),
            ExprKind::While { cond, body } => {
                self.resolve_expr(cond, bound, errors);
                self.resolve_block(body, bound, errors);
            }
            ExprKind::If {
                cond,
                then_block,
                else_expr,
            } => {
                self.resolve_expr(cond, bound, errors);
                self.resolve_block(then_block, bound, errors);
                if let Some(el) = else_expr {
                    self.resolve_expr(el, bound, errors);
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                self.resolve_expr(scrutinee, bound, errors);
                for (_, ae) in arms {
                    self.resolve_expr(ae, bound, errors);
                }
            }
            ExprKind::Lambda { params, body } => {
                for (_, pty) in params {
                    if let Some(t) = pty {
                        self.resolve_type(t, bound, errors);
                    }
                }
                self.resolve_expr(body, bound, errors);
            }
        }
    }

    fn resolve_type(&self, ty: &mut Type, bound: &BTreeSet<Name>, errors: &mut Vec<String>) {
        match ty {
            Type::Param(name) => {
                if bound.contains(name) {
                    return;
                }
                if let Some(&arity) = self.structs.get(name) {
                    if arity != 0 {
                        errors.push(format!("struct `{name}` expects {arity} type arguments"));
                        *ty = Type::Infer;
                        return;
                    }
                    *ty = Type::Struct(name.clone(), Vec::new());
                    return;
                }
                if let Some(&(arity, branded)) = self.extern_types.get(name) {
                    if arity != 0 || branded {
                        errors.push(format!(
                            "extern type `{name}` expects {arity} type arguments (branded={branded})"
                        ));
                        *ty = Type::Infer;
                        return;
                    }
                    *ty = Type::Extern {
                        name: name.clone(),
                        args: Vec::new(),
                        brand: None,
                    };
                    return;
                }
                if let Some(variants) = self.enums.get(name) {
                    let mut map = BTreeMap::new();
                    for (vn, vt) in variants {
                        if !map.contains_key(vn) || *vt != Type::Unit {
                            map.insert(vn.clone(), vt.clone());
                        }
                    }
                    *ty = Type::Enum(name.clone(), map);
                    return;
                }
                errors.push(format!("undeclared type or type parameter `{name}`"));
                *ty = Type::Infer;
            }
            Type::Extern { name, args, brand } => {
                for a in args.iter_mut() {
                    self.resolve_type(a, bound, errors);
                }
                if let Some(b) = brand.as_mut() {
                    self.resolve_type(b, bound, errors);
                }
                if let Some(&arity) = self.structs.get(name) {
                    if brand.is_some() {
                        errors.push(format!("struct `{name}` cannot carry a brand argument"));
                        *ty = Type::Infer;
                        return;
                    }
                    if args.len() != arity {
                        errors.push(format!(
                            "struct `{name}` expects {arity} type arguments, got {}",
                            args.len()
                        ));
                        *ty = Type::Infer;
                        return;
                    }
                    *ty = Type::Struct(name.clone(), args.clone());
                    return;
                }
                if let Some(&(arity, branded)) = self.extern_types.get(name) {
                    if args.len() != arity || brand.is_some() != branded {
                        errors.push(format!(
                            "extern type `{name}` arity/brand mismatch (expected {arity} args, branded={branded})"
                        ));
                        *ty = Type::Infer;
                    }
                    return;
                }
                errors.push(format!("undeclared generic type `{name}`"));
                *ty = Type::Infer;
            }
            Type::Infer
            | Type::Never
            | Type::Unit
            | Type::Scalar(_)
            | Type::String
            | Type::Str
            | Type::Scheme(_)
            | Type::Brand(_)
            | Type::Rigid(_, _) => {}
            Type::Ref(_, inner)
            | Type::Array(_, inner)
            | Type::Slice(inner)
            | Type::Option(inner)
            | Type::AnonError(inner) => self.resolve_type(inner, bound, errors),
            Type::Result(ok, err) => {
                self.resolve_type(ok, bound, errors);
                self.resolve_type(err, bound, errors);
            }
            Type::Tuple(items) | Type::Struct(_, items) => {
                for item in items {
                    self.resolve_type(item, bound, errors);
                }
            }
            Type::VariantError(map) | Type::Object(map) | Type::Enum(_, map) => {
                for v in map.values_mut() {
                    self.resolve_type(v, bound, errors);
                }
            }
            Type::Fn(params, ret) => {
                for p in params {
                    self.resolve_type(p, bound, errors);
                }
                self.resolve_type(ret, bound, errors);
            }
        }
    }
}

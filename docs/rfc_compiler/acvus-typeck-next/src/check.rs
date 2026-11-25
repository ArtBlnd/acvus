//! From text to the verdict: declarations (P6, P8, P9), the body-only
//! solves that replace `_` (P7), each remaining body, and the script.

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use crate::ast::{Block, Expr, ExprKind, Program, Sig, Stmt, Ty};
use crate::decl::{self, Decls, Function};
use crate::graph::{Decision, Stage, V};
use crate::ir::Lowered;
use crate::lower;
use crate::order::{Ctor, Head, Index, Position, RefKind, Scopes};
use crate::quotient::components;
use crate::reject::Rejection;
use crate::schedule::Schedule;
use crate::solve::Solver;

#[derive(Clone, Debug, Default)]
pub struct Report {
    pub rejections: Vec<Rejection>,
    /// The type of each named variable outside lambdas; a variable of a
    /// function `f` is `f::name`.
    pub types: BTreeMap<String, String>,
    /// P7: the signature of each function after `_` is replaced.
    pub signatures: BTreeMap<String, String>,
    /// G2: the most times any one property was settled or rule chose.
    pub most_settled: u32,
    /// What each solve did, in order (`trace`), where it was asked for.
    pub trace: Vec<String>,
}

impl Report {
    pub fn passes(&self) -> bool {
        self.rejections.is_empty()
    }

    /// Adds the trace of one solve, where it kept one.
    fn traced(&mut self, solver: &Solver, what: &str) {
        let Some(events) = &solver.g.trace else {
            return;
        };
        self.trace.push(format!("==== {what}"));
        self.trace.extend(crate::trace::render(&solver.g, events));
    }

    fn absorb(&mut self, solver: &Solver, lowered: &Lowered) {
        self.rejections.extend(solver.rejections.iter().cloned());
        self.rejections.extend(lowered.rejections.iter().cloned());
        for (name, tv) in &lowered.names {
            self.types.insert(name.clone(), render(solver, solver.env[tv]));
        }
        let most = solver.settled.values().copied().max().unwrap_or(0);
        self.most_settled = self.most_settled.max(most);
    }
}

fn head_of(solver: &Solver, v: V) -> Option<Head> {
    solver.g.decision(v).and_then(Decision::head).cloned()
}

/// The decided type below a vertex, as text.
///
/// The walk ends because types are finite trees: every cycle of child
/// vertices holds a vertex S7 rejected, which is written `?`.
pub fn render(solver: &Solver, v: V) -> String {
    // S7: a vertex on a rejected cycle has no finite type, and neither
    // has one that takes its lower bounds from such a vertex; how far S8
    // had unfolded them is not a type.
    let on_cycle = |v: V| solver.on_cycle(v);
    let mut seen = std::collections::HashSet::new();
    let mut work = vec![solver.g.find(v)];
    let mut infinite = false;
    while let Some(at) = work.pop().filter(|_| !infinite) {
        infinite = on_cycle(at);
        if seen.insert(at) {
            let data = solver.g.vertex(at);
            work.extend(data.lowers.iter().map(|e| solver.g.find(e.other)));
            work.extend(data.as_operands.iter().map(|i| solver.g.find(*i)));
        }
    }
    let Some(head) = head_of(solver, v).filter(|_| !infinite) else {
        return "?".into();
    };
    let child = |k: Position| match solver.g.existing_child(v, &k) {
        Some(c) => render(solver, c),
        None => "?".into(),
    };
    let list = |ks: Vec<Position>| ks.into_iter().map(&child).collect::<Vec<_>>().join(", ");
    let Head::Of { ctor, index } = &head else {
        return "!".into();
    };
    match (ctor, index) {
        (Ctor::Scalar(s), _) => s.name().into(),
        (Ctor::Ref, Index::Ref(RefKind::Mut)) => format!("&mut {}", child(Position::Target)),
        (Ctor::Ref, _) => format!("&{}", child(Position::Target)),
        (Ctor::Tuple(_), _) => format!("({})", list(head.positions())),
        (Ctor::Array(n), _) => format!("[{}; {n}]", child(Position::Elem)),
        (Ctor::Slice, _) => format!("[{}]", child(Position::Elem)),
        (Ctor::AnonError, _) => format!("Error<{}>", child(Position::Elem)),
        (Ctor::Option, _) => format!("Option<{}>", list(head.positions())),
        (Ctor::Result, _) => format!("Result<{}>", list(head.positions())),
        (Ctor::Fn(n), _) => {
            format!("Fn({}) -> {}", list((0..*n).map(Position::Param).collect()), child(Position::Ret))
        }
        (Ctor::Record, Index::Names(names)) => {
            let fields = names.iter().map(|n| format!("{n}: {}", child(Position::Field(n.clone()))));
            format!("{{{}}}", fields.collect::<Vec<_>>().join(", "))
        }
        (Ctor::VariantError, Index::Names(names)) => {
            let variants = names.iter().map(|n| format!("{n}({})", child(Position::Payload(n.clone()))));
            format!("Error{{{}}}", variants.collect::<Vec<_>>().join(", "))
        }
        (Ctor::Enum(name, _), Index::Names(names)) => {
            format!("{name}{{{}}}", names.iter().cloned().collect::<Vec<_>>().join(", "))
        }
        (Ctor::Struct { name, .. }, _) | (Ctor::Extern { name, .. }, _) => {
            let args: Vec<Position> =
                head.positions().into_iter().filter(|k| matches!(k, Position::TypeParam(_))).collect();
            let brands: Vec<Position> =
                head.positions().into_iter().filter(|k| matches!(k, Position::BrandParam(_))).collect();
            match (args.is_empty(), brands.is_empty()) {
                (true, true) => name.clone(),
                (_, true) => format!("{name}<{}>", list(args)),
                _ => format!("{name}<{}; {}>", list(args), list(brands)),
            }
        }
        (Ctor::Brand(id), _) => format!("brand#{}", id.0),
        (Ctor::Rigid(name), _) => name.rsplit("::").next().unwrap_or(name).to_string(),
        (Ctor::Scheme, Index::Closures(set)) => {
            let ids = set.iter().map(|c| format!("#{}", c.0)).collect::<Vec<_>>();
            format!("closure{{{}}}", ids.join(", "))
        }
        _ => "?".into(),
    }
}

/// P7-3: the type a `_` vertex is replaced by. A vertex that has no
/// lower bound, no upper bound and no domain — which is why stage 3
/// decides it `!` — becomes a new type parameter; a vertex with a domain
/// is decided to the default of the domain (S6), and every other vertex
/// is replaced by its decision. A vertex whose lower bounds are decided
/// `!` has lower bounds, and is replaced by its decision, `!`.
///
/// `taken`: the type parameters the declaration writes; a new parameter
/// is none of them.
fn ty_of(solver: &Solver, v: V, own: &str, taken: &[String], params: &mut HashMap<V, String>) -> Ty {
    let v = solver.g.find(v);
    let data = solver.g.vertex(v);
    let child = |k: Position, params: &mut HashMap<V, String>| match solver.g.existing_child(v, &k) {
        Some(c) => Box::new(ty_of(solver, c, own, taken, params)),
        None => Box::new(Ty::Infer),
    };
    let fresh = |params: &mut HashMap<V, String>| {
        let next = new_name(taken, params.values());
        Ty::named(params.entry(v).or_insert(next))
    };
    let (head, stage) = match data.decision.get() {
        Some(Decision::Head(head, stage)) => (head.clone(), *stage),
        _ => return fresh(params),
    };
    let Head::Of { ctor, index } = &head else {
        // Stage 3 is reached with no upper bound (S6).
        let bounded = data.lowers.iter().any(|edge| solver.g.find(edge.other) != v) || !data.as_operands.is_empty();
        let nothing = stage == Stage::Default && data.domains.is_empty() && !bounded;
        return if nothing { fresh(params) } else { Ty::Never };
    };
    let children = |params: &mut HashMap<V, String>| -> Vec<Ty> {
        head.positions().into_iter().map(|k| *child(k, params)).collect()
    };
    match (ctor, index) {
        (Ctor::Scalar(s), _) if *s == crate::order::Scalar::Unit => Ty::Unit,
        (Ctor::Scalar(s), _) => Ty::scalar(*s),
        (Ctor::Ref, Index::Ref(kind)) => Ty::Ref(*kind, child(Position::Target, params)),
        (Ctor::Tuple(_), _) => Ty::Tuple(children(params)),
        (Ctor::Array(n), _) => Ty::Array(child(Position::Elem, params), *n),
        (Ctor::Slice, _) => Ty::Slice(child(Position::Elem, params)),
        (Ctor::AnonError, _) => Ty::AnonError(child(Position::Elem, params)),
        (Ctor::Option, _) => Ty::Option(child(Position::Payload("Some".into()), params)),
        (Ctor::Result, _) => Ty::Result(
            child(Position::Payload("Ok".into()), params),
            child(Position::Payload("Err".into()), params),
        ),
        (Ctor::Fn(n), _) => {
            let args = (0..*n).map(|i| *child(Position::Param(i), params)).collect();
            Ty::Fn(args, child(Position::Ret, params))
        }
        (Ctor::Record, Index::Names(names)) => Ty::Record(
            names.iter().map(|n| (n.clone(), *child(Position::Field(n.clone()), params))).collect(),
        ),
        (Ctor::VariantError, Index::Names(names)) => Ty::VariantError(
            names.iter().map(|n| (n.clone(), *child(Position::Payload(n.clone()), params))).collect(),
        ),
        (Ctor::Enum(name, _), Index::Names(names)) => {
            let all = solver.decls.enums.get(name).is_some_and(|vs| vs.len() == names.len());
            match all {
                true => Ty::named(name),
                false => Ty::EnumOf { name: name.clone(), variants: names.iter().cloned().collect() },
            }
        }
        (Ctor::Struct { name, .. }, _) | (Ctor::Extern { name, .. }, _) => {
            let args = head
                .positions()
                .into_iter()
                .filter(|k| matches!(k, Position::TypeParam(_)))
                .map(|k| *child(k, params))
                .collect();
            // A brand that is decided inside a body that passed is one of
            // the declaration's own brand parameters: a brand a call made
            // does not reach a signature vertex (T6), and a brand vertex
            // with no head has no default (T5).
            let brand = |position: Position| {
                let brand = solver.g.existing_child(v, &position)?;
                match head_of(solver, brand)?.ctor()? {
                    Ctor::Rigid(name) => Some(name.strip_prefix(own).unwrap_or(name).to_string()),
                    _ => None,
                }
            };
            let brands = head
                .positions()
                .into_iter()
                .filter(|k| matches!(k, Position::BrandParam(_)))
                .map(|k| brand(k).unwrap_or_else(|| "?".into()))
                .collect();
            Ty::Named { name: name.clone(), args, brands }
        }
        (Ctor::Rigid(name), _) => Ty::named(name.strip_prefix(own).unwrap_or(name)),
        _ => fresh(params),
    }
}

/// The first name `X1`, `X2`, .. that is none of the declared type
/// parameters and none of the new ones so far.
fn new_name<'n, I>(taken: &[String], new: I) -> String
where
    I: IntoIterator<Item = &'n String>,
{
    let new: Vec<&String> = new.into_iter().collect();
    (1..)
        .map(|k| format!("X{k}"))
        .find(|name| !taken.contains(name) && !new.contains(&name))
        .expect("there is no end of names")
}

/// The declared type with each `_` as a parameter of its own.
fn open_infer(ty: &Ty, taken: &[String], opened: &mut Vec<String>) -> Ty {
    let fresh = |opened: &mut Vec<String>| {
        opened.push(new_name(taken, opened.iter()));
        opened.last().expect("just pushed").clone()
    };
    let go = |t: &Ty, opened: &mut Vec<String>| open_infer(t, taken, opened);
    let each = |ts: &[Ty], opened: &mut Vec<String>| ts.iter().map(|t| open_infer(t, taken, opened)).collect();
    let named = |fs: &[(String, Ty)], opened: &mut Vec<String>| {
        fs.iter().map(|(n, t)| (n.clone(), open_infer(t, taken, opened))).collect()
    };
    match ty {
        Ty::Infer => Ty::named(&fresh(opened)),
        Ty::Named { name, args, brands } => Ty::Named {
            name: name.clone(),
            args: each(args, opened),
            brands: brands.iter().map(|b| if b == "_" { fresh(opened) } else { b.clone() }).collect(),
        },
        Ty::Ref(kind, t) => Ty::Ref(*kind, Box::new(go(t, opened))),
        Ty::Array(t, n) => Ty::Array(Box::new(go(t, opened)), *n),
        Ty::Slice(t) => Ty::Slice(Box::new(go(t, opened))),
        Ty::Option(t) => Ty::Option(Box::new(go(t, opened))),
        Ty::AnonError(t) => Ty::AnonError(Box::new(go(t, opened))),
        Ty::Result(a, b) => {
            let ok = go(a, opened);
            Ty::Result(Box::new(ok), Box::new(go(b, opened)))
        }
        Ty::Tuple(items) => Ty::Tuple(each(items, opened)),
        Ty::Fn(params, ret) => {
            let params = each(params, opened);
            Ty::Fn(params, Box::new(go(ret, opened)))
        }
        Ty::Record(fields) => Ty::Record(named(fields, opened)),
        Ty::VariantError(fields) => Ty::VariantError(named(fields, opened)),
        Ty::Never | Ty::Unit | Ty::EnumOf { .. } => ty.clone(),
    }
}

fn show(ty: &Ty) -> String {
    let list = |items: &[Ty]| items.iter().map(show).collect::<Vec<_>>().join(", ");
    match ty {
        Ty::Infer => "_".into(),
        Ty::Never => "!".into(),
        Ty::Unit => "()".into(),
        Ty::Named { name, args, brands } if args.is_empty() && brands.is_empty() => name.clone(),
        Ty::Named { name, args, brands } if brands.is_empty() => format!("{name}<{}>", list(args)),
        Ty::Named { name, args, brands } => format!("{name}<{}; {}>", list(args), brands.join(", ")),
        Ty::Ref(RefKind::Mut, t) => format!("&mut {}", show(t)),
        Ty::Ref(RefKind::Shared, t) => format!("&{}", show(t)),
        Ty::Tuple(items) => format!("({})", list(items)),
        Ty::Array(t, n) => format!("[{}; {n}]", show(t)),
        Ty::Slice(t) => format!("[{}]", show(t)),
        Ty::Option(t) => format!("Option<{}>", show(t)),
        Ty::AnonError(t) => format!("Error<{}>", show(t)),
        Ty::Result(a, b) => format!("Result<{}, {}>", show(a), show(b)),
        Ty::Fn(params, ret) => format!("Fn({}) -> {}", list(params), show(ret)),
        Ty::Record(fields) => {
            let fields = fields.iter().map(|(n, t)| format!("{n}: {}", show(t))).collect::<Vec<_>>();
            format!("{{{}}}", fields.join(", "))
        }
        Ty::VariantError(fields) => {
            let fields = fields.iter().map(|(n, t)| format!("{n}({})", show(t))).collect::<Vec<_>>();
            format!("Error{{{}}}", fields.join(", "))
        }
        Ty::EnumOf { name, variants } => format!("{name}{{{}}}", variants.join(", ")),
    }
}

/// P10: a requirement as the call that checks it — the name over the
/// argument types.
pub fn show_requirement(name: &str, args: &[crate::assign::Term]) -> String {
    use crate::assign::Term;
    fn show(term: &Term) -> String {
        let Term::Node { ctor, index, children } = term else {
            return if *term == Term::Bottom { "!".into() } else { "_".into() };
        };
        let child = |k: Position| children.get(&k).map_or_else(|| "_".into(), show);
        let all = || children.values().map(show).collect::<Vec<_>>().join(", ");
        let names = || match index {
            Some(Index::Names(names)) => names.iter().cloned().collect::<Vec<_>>(),
            _ => Vec::new(),
        };
        match ctor {
            Ctor::Scalar(scalar) => scalar.name().into(),
            Ctor::Ref if *index == Some(Index::Ref(RefKind::Mut)) => format!("&mut {}", child(Position::Target)),
            Ctor::Ref => format!("&{}", child(Position::Target)),
            Ctor::Tuple(_) => format!("({})", all()),
            Ctor::Array(n) => format!("[{}; {n}]", child(Position::Elem)),
            Ctor::Slice => format!("[{}]", child(Position::Elem)),
            Ctor::AnonError => format!("Error<{}>", child(Position::Elem)),
            Ctor::Option => format!("Option<{}>", all()),
            Ctor::Result => {
                format!("Result<{}, {}>", child(Position::Payload("Ok".into())), child(Position::Payload("Err".into())))
            }
            Ctor::Fn(n) => {
                let params = (0..*n).map(|i| child(Position::Param(i))).collect::<Vec<_>>();
                format!("Fn({}) -> {}", params.join(", "), child(Position::Ret))
            }
            Ctor::Record => {
                let fields = names().into_iter().map(|n| format!("{n}: {}", child(Position::Field(n.clone()))));
                format!("{{{}}}", fields.collect::<Vec<_>>().join(", "))
            }
            Ctor::VariantError => {
                let variants = names().into_iter().map(|n| format!("{n}({})", child(Position::Payload(n.clone()))));
                format!("Error{{{}}}", variants.collect::<Vec<_>>().join(", "))
            }
            Ctor::Enum(name, _) => format!("{name}{{{}}}", names().join(", ")),
            Ctor::Struct { name, .. } | Ctor::Extern { name, .. } if children.is_empty() => name.clone(),
            Ctor::Struct { name, .. } | Ctor::Extern { name, .. } => format!("{name}<{}>", all()),
            Ctor::Brand(id) => format!("brand#{}", id.0),
            Ctor::Rigid(name) => name.rsplit("::").next().unwrap_or(name).to_string(),
            Ctor::Scheme => "closure".into(),
        }
    }
    format!("{name}({})", args.iter().map(show).collect::<Vec<_>>().join(", "))
}

pub fn show_sig(sig: &Sig) -> String {
    let params = sig.params.iter().map(show).collect::<Vec<_>>().join(", ");
    let generics = match (sig.generics.is_empty(), sig.brands.is_empty()) {
        (true, true) => String::new(),
        (_, true) => format!("<{}>", sig.generics.join(", ")),
        _ => format!("<{}; {}>", sig.generics.join(", "), sig.brands.join(", ")),
    };
    format!("{}{generics}({params}) -> {}", sig.name, show(&sig.ret))
}

// ---- P7: which functions are solved together, and in what order ----------

fn bound_names(pat: &crate::ast::Pat, out: &mut Vec<String>) {
    use crate::ast::Pat;
    match pat {
        Pat::Name(name) => out.push(name.clone()),
        Pat::Wild => {}
        Pat::Tuple(items) => items.iter().for_each(|p| bound_names(p, out)),
        Pat::Variant(_, inner) => inner.iter().for_each(|p| bound_names(p, out)),
    }
}

/// The declared names a body calls: a name is looked up as the body
/// looks it up, so a variable that happens to be named like a function is
/// no call of that function (§1.3 "following calls"). `bound` holds the
/// variables in scope.
fn called_names(block: &Block, bound: &mut Vec<String>, out: &mut Vec<String>) {
    fn expr(e: &Expr, bound: &mut Vec<String>, out: &mut Vec<String>) {
        fn each(es: &[Expr], bound: &mut Vec<String>, out: &mut Vec<String>) {
            for e in es {
                expr(e, bound, out);
            }
        }
        match &e.kind {
            ExprKind::Path(name) if !bound.contains(name) => out.push(name.clone()),
            ExprKind::Method(receiver, name, args) => {
                out.push(name.clone());
                expr(receiver, bound, out);
                each(args, bound, out);
            }
            ExprKind::Call(callee, args) => {
                expr(callee, bound, out);
                each(args, bound, out);
            }
            ExprKind::Lambda(params, body) => {
                let outer = bound.len();
                bound.extend(params.iter().cloned());
                expr(body, bound, out);
                bound.truncate(outer);
            }
            ExprKind::Ref(_, inner)
            | ExprKind::Deref(inner)
            | ExprKind::Field(inner, _)
            | ExprKind::Try(inner)
            | ExprKind::As(inner)
            | ExprKind::Repeat(inner, _) => expr(inner, bound, out),
            ExprKind::Tuple(items) => each(items, bound, out),
            ExprKind::Record(fields) | ExprKind::StructLit(_, fields) => {
                fields.iter().for_each(|(_, a)| expr(a, bound, out))
            }
            ExprKind::Binary(name, left, right) => {
                out.push((*name).to_string());
                expr(left, bound, out);
                expr(right, bound, out);
            }
            ExprKind::If(cond, then, otherwise) => {
                expr(cond, bound, out);
                called_names(then, bound, out);
                called_names(otherwise, bound, out);
            }
            ExprKind::Match(scrutinee, arms) => {
                expr(scrutinee, bound, out);
                for (pat, body) in arms {
                    let outer = bound.len();
                    bound_names(pat, bound);
                    expr(body, bound, out);
                    bound.truncate(outer);
                }
            }
            ExprKind::While(cond, body) => {
                expr(cond, bound, out);
                called_names(body, bound, out);
            }
            ExprKind::Loop(body) | ExprKind::Block(body) => called_names(body, bound, out),
            _ => {}
        }
    }
    // Every `let` of a block is in scope throughout the block.
    let outer = bound.len();
    for stmt in &block.stmts {
        if let Stmt::Let { pat, .. } = stmt {
            bound_names(pat, bound);
        }
    }
    for stmt in &block.stmts {
        match stmt {
            Stmt::Let { init, .. } => init.iter().for_each(|e| expr(e, bound, out)),
            Stmt::Assign { place, value, .. } => {
                expr(place, bound, out);
                expr(value, bound, out);
            }
            Stmt::Return { value, .. } => value.iter().for_each(|e| expr(e, bound, out)),
            Stmt::Expr(e) => expr(e, bound, out),
        }
    }
    block.tail.iter().for_each(|e| expr(e, bound, out));
    bound.truncate(outer);
}

/// §1.3: the recursive groups among the functions with `_`, callees
/// first, each with whether it is recursive.
fn groups(functions: &[Function]) -> Vec<(Vec<usize>, bool)> {
    let open: Vec<usize> =
        (0..functions.len()).filter(|i| decl::has_infer(&functions[*i].sig)).collect();
    let calls: Vec<Vec<usize>> = open
        .iter()
        .map(|i| {
            let mut names = Vec::new();
            called_names(&functions[*i].body, &mut functions[*i].param_names.clone(), &mut names);
            (0..open.len()).filter(|j| names.contains(&functions[open[*j]].sig.name)).collect()
        })
        .collect();
    components(&calls)
        .into_iter()
        .map(|group| {
            let recursive = group.len() > 1 || calls[group[0]].contains(&group[0]);
            (group.into_iter().map(|j| open[j]).collect(), recursive)
        })
        .collect()
}

fn solve<'a>(
    decls: &'a Decls,
    lowered: &'a Lowered,
    scopes: Scopes,
    schedule: &Schedule,
    traced: bool,
) -> Solver<'a> {
    let mut solver = Solver::new(decls, lowered, scopes, schedule.clone());
    solver.g.trace = traced.then(Vec::new);
    let mut env = HashMap::new();
    solver.replay(crate::ir::BodyId(0), false, &mut env, &Rc::new(Vec::new()));
    solver.env = env;
    solver.run();
    solver
}

/// Checks a program. `seed` picks one of the orders G3 leaves open.
pub fn check_with(src: &str, seed: Option<u64>) -> Result<Report, String> {
    run(src, seed, false)
}

/// Checks a program and keeps what each solve did, in order
/// (`Report::trace`).
pub fn check_traced(src: &str, seed: Option<u64>) -> Result<Report, String> {
    run(src, seed, true)
}

fn run(src: &str, seed: Option<u64>, traced: bool) -> Result<Report, String> {
    let program: Program = crate::syntax::parse(src).map_err(|e| e.0)?;
    let (mut decls, rejections) = decl::collect(&program);
    let mut report = Report { rejections, ..Report::default() };
    let mut schedule = seed.map(Schedule::seeded).unwrap_or_default();
    let lower_error = |e: lower::LowerError| e.0;

    // P7-2: the functions with `_`, a recursive group together (P5) and a
    // called group before its caller, each from its declaration and body
    // alone (P7).
    let functions = decls.functions.clone();
    let mut replaced = vec![false; functions.len()];
    for (group, recursive) in groups(&functions) {
        let members: Vec<&Function> = group.iter().map(|i| &decls.functions[*i]).collect();
        let (lowered, scopes) =
            lower::lower_functions(&decls, &members, recursive, &mut schedule).map_err(lower_error)?;
        let solver = solve(&decls, &lowered, scopes, &schedule, traced);
        let names: Vec<&str> = members.iter().map(|f| f.sig.name.as_str()).collect();
        report.traced(&solver, &format!("the functions with `_` solved together (P7): {}", names.join(", ")));
        report.absorb(&solver, &lowered);
        // P7-3, P7-4: from here the functions are called by these
        // signatures.
        let mut substituted = Vec::new();
        for (i, (_, params, result)) in group.iter().zip(&lowered.signatures) {
            let old = &decls.functions[*i].sig;
            let mut fresh = HashMap::new();
            let mut opened = Vec::new();
            // P7-3: a `_` is replaced by the type it is decided to — also
            // where that is the rigid type parameter of another function
            // of the group, which stays the constructor it is (P7-1).
            let function = &decls.functions[*i];
            let own = format!("'{}::", function.sig.name);
            let solved = solver.rejections.is_empty();
            let mut replace = |declared: &Ty, tv: &crate::ir::Tv| match solved {
                true => ty_of(&solver, solver.env[tv], &own, &old.generics, &mut fresh),
                // A rejected solve decided nothing to substitute: each `_`
                // is left open as a parameter of its own.
                false => open_infer(declared, &old.generics, &mut opened),
            };
            let params = params.iter().zip(&old.params).map(|(p, declared)| replace(declared, p)).collect();
            let ret = replace(&old.ret, result);
            let mut names: Vec<String> = fresh.into_values().chain(opened).collect();
            names.sort();
            let generics = old.generics.iter().cloned().chain(names).collect();
            substituted.push((*i, Rc::new(Sig { params, ret, generics, ..(**old).clone() })));
        }
        drop(solver);
        for (i, sig) in substituted {
            let old = decls.functions[i].sig.clone();
            for slot in decls.sigs.iter_mut().filter(|s| Rc::ptr_eq(s, &old)) {
                *slot = sig.clone();
            }
            report.signatures.insert(sig.name.clone(), show_sig(&sig));
            decls.functions[i].sig = sig;
            replaced[i] = true;
        }
    }
    // P7-1: the body of a function without `_` is checked against its
    // declared signature, its type parameters rigid; its calls of the
    // functions above use their substituted signatures (P7-4).
    for (i, function) in decls.functions.iter().enumerate().filter(|(i, _)| !replaced[*i]) {
        let _ = i;
        let (lowered, scopes) =
            lower::lower_functions(&decls, &[function], false, &mut schedule).map_err(lower_error)?;
        let solver = solve(&decls, &lowered, scopes, &schedule, traced);
        report.traced(&solver, &format!("the body of {} against its signature", function.sig.name));
        report.absorb(&solver, &lowered);
    }
    let (lowered, scopes) = lower::lower_script(&decls, &program.script, &mut schedule).map_err(lower_error)?;
    let solver = solve(&decls, &lowered, scopes, &schedule, traced);
    report.traced(&solver, "the script");
    report.absorb(&solver, &lowered);
    report.rejections.sort();
    report.rejections.dedup();
    Ok(report)
}

pub fn check(src: &str) -> Result<Report, String> {
    check_with(src, None)
}

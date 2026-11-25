//! Dimension 3, §5.1: assignability as a relation between a (possibly
//! partial) type and a parameter type — exact match, coercion (B1) and
//! declared conversion (B2) — over terms, apart from any graph.
//!
//! B7-2 asks whether *some* extension of what is settled is assignable; a
//! term keeps the unsettled places as `Any`, and every judgment here is
//! existential over them.

use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

use crate::ast::{Sig, Ty};
use crate::decl::Decls;
use crate::order::{Ctor, Domain, Head, Index, Position, RefKind, Variance};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Term {
    /// Nothing is settled here beyond the registered domains.
    Any(Vec<Domain>),
    /// A type parameter of a signature.
    Var(u32),
    Bottom,
    /// `index` is `None` while only the constructor is settled.
    Node { ctor: Ctor, index: Option<Index>, children: BTreeMap<Position, Term> },
}

/// §1.3: the grades of assignability, lowest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Grade {
    Conversion,
    Coercion,
    Exact,
}

impl Term {
    pub fn node(head: &Head, children: BTreeMap<Position, Term>) -> Term {
        match head {
            Head::Bottom => Term::Bottom,
            Head::Of { ctor, index } => {
                Term::Node { ctor: ctor.clone(), index: Some(index.clone()), children }
            }
        }
    }

    pub fn head(&self) -> Option<Head> {
        match self {
            Term::Bottom => Some(Head::Bottom),
            Term::Node { ctor, index, .. } => Some(Head::Of {
                ctor: ctor.clone(),
                index: index.clone().unwrap_or(Index::Unit),
            }),
            Term::Any(_) | Term::Var(_) => None,
        }
    }

    /// Whether nothing of the type is left open.
    pub fn is_ground(&self) -> bool {
        match self {
            Term::Bottom => true,
            Term::Any(_) | Term::Var(_) => false,
            Term::Node { index, children, .. } => index.is_some() && children.values().all(Term::is_ground),
        }
    }

    /// The term with every variable left unbound as an open part.
    fn opened(&self) -> Term {
        match self {
            Term::Var(_) => Term::Any(Vec::new()),
            Term::Node { ctor, index, children } => Term::Node {
                ctor: ctor.clone(),
                index: index.clone(),
                children: children.iter().map(|(k, t)| (k.clone(), t.opened())).collect(),
            },
            other => other.clone(),
        }
    }

    fn shift(&self, offset: u32) -> Term {
        match self {
            Term::Var(n) => Term::Var(n + offset),
            Term::Node { ctor, index, children } => Term::Node {
                ctor: ctor.clone(),
                index: index.clone(),
                children: children.iter().map(|(k, t)| (k.clone(), t.shift(offset))).collect(),
            },
            other => other.clone(),
        }
    }

    fn max_var(&self) -> u32 {
        match self {
            Term::Var(n) => n + 1,
            Term::Node { children, .. } => children.values().map(Term::max_var).max().unwrap_or(0),
            _ => 0,
        }
    }
}

type Subst = HashMap<u32, Term>;

fn resolve(term: &Term, subst: &Subst) -> Term {
    match term {
        Term::Var(n) => subst.get(n).map_or_else(|| term.clone(), |t| resolve(t, subst)),
        Term::Node { ctor, index, children } => Term::Node {
            ctor: ctor.clone(),
            index: index.clone(),
            children: children.iter().map(|(k, t)| (k.clone(), resolve(t, subst))).collect(),
        },
        other => other.clone(),
    }
}

/// Lexical scopes are a matter of the graph; a term judges a brand domain
/// as open.
fn admitted(domains: &[Domain], head: &Head) -> bool {
    let scopes = crate::order::Scopes::default();
    domains.iter().all(|d| matches!(d, Domain::Brand(_)) || d.admits(head, &scopes))
}

fn unify(a: &Term, b: &Term, subst: &mut Subst) -> bool {
    let (a, b) = (resolve(a, subst), resolve(b, subst));
    match (&a, &b) {
        (Term::Var(x), Term::Var(y)) if x == y => true,
        (Term::Var(x), other) | (other, Term::Var(x)) => {
            subst.insert(*x, other.clone());
            true
        }
        (Term::Any(domains), other) | (other, Term::Any(domains)) => {
            other.head().is_none_or(|head| admitted(domains, &head))
        }
        (Term::Bottom, Term::Bottom) => true,
        (
            Term::Node { ctor: c1, index: i1, children: k1 },
            Term::Node { ctor: c2, index: i2, children: k2 },
        ) => {
            c1 == c2
                && i1.as_ref().zip(i2.as_ref()).is_none_or(|(x, y)| x == y)
                && k1.iter().all(|(k, t1)| k2.get(k).is_none_or(|t2| unify(t1, t2, subst)))
        }
        _ => false,
    }
}

fn index_grade(ctor: &Ctor, from: &Index, to: &Index) -> Option<Grade> {
    if from == to {
        return Some(Grade::Exact);
    }
    // B1-1 `(&mut T) -> &T`, and B1-2: more variants of an `enum` or of a
    // variant `Error`, fewer fields of a record, more closures of a scheme.
    let coerces = match (ctor, from, to) {
        (Ctor::Ref, Index::Ref(RefKind::Mut), Index::Ref(RefKind::Shared)) => true,
        (Ctor::Enum(..) | Ctor::VariantError, Index::Names(a), Index::Names(b)) => a.is_subset(b),
        (Ctor::Record, Index::Names(a), Index::Names(b)) => b.is_subset(a),
        (Ctor::Scheme, Index::Closures(a), Index::Closures(b)) => a.is_subset(b),
        _ => false,
    };
    coerces.then_some(Grade::Coercion)
}

/// Whether some extension of `a` is an exact match of `p` or coerces to
/// it (B1), and the highest grade at which it can. `exact` forbids
/// coercion, as below an invariant position.
pub fn direct(a: &Term, p: &Term, exact: bool) -> Option<Grade> {
    match (a, p) {
        (_, Term::Var(_) | Term::Any(_)) | (Term::Var(_), _) => Some(Grade::Exact),
        (Term::Any(domains), _) => {
            p.head().is_none_or(|head| admitted(domains, &head)).then_some(Grade::Exact)
        }
        (Term::Bottom, Term::Bottom) => Some(Grade::Exact),
        // B1-1 `(!) -> T`.
        (Term::Bottom, _) => (!exact).then_some(Grade::Coercion),
        (_, Term::Bottom) => None,
        (
            Term::Node { ctor: c1, index: i1, children: k1 },
            Term::Node { ctor: c2, index: i2, children: k2 },
        ) => {
            // B1-3.
            if matches!((c1, c2), (Ctor::Scheme, Ctor::Fn(_))) {
                return (!exact).then_some(Grade::Coercion);
            }
            if c1 != c2 {
                return None;
            }
            let at_index = match i1.as_ref().zip(i2.as_ref()) {
                Some((x, y)) => index_grade(c1, x, y)?,
                None => Grade::Exact,
            };
            if exact && at_index != Grade::Exact {
                return None;
            }
            let head = p.head().expect("a node has a head");
            let below = exact || head.variance() == Variance::Invariant;
            let mut grade = at_index;
            for (position, pk) in k2 {
                let Some(ak) = k1.get(position) else {
                    continue;
                };
                let at_child = match slice_of_array(c1, ak, pk) {
                    // B1-1 `(&[T; n]) -> &[T]` and its `&mut` form.
                    Some((a_elem, p_elem)) if !exact => {
                        direct(a_elem, p_elem, below)?;
                        Grade::Coercion
                    }
                    // B1-1 `(&&T) -> &T`: what the reference below holds,
                    // against the parameter again.
                    _ if !exact && *c1 == Ctor::Ref && is_ref(ak) && is_node(pk) && !is_ref(pk) => {
                        let kind = match i2 {
                            Some(Index::Ref(kind)) => Some(*kind),
                            _ => None,
                        };
                        direct(&dereferenced(ak, kind)?, p, false)?;
                        Grade::Coercion
                    }
                    _ => direct(ak, pk, below)?,
                };
                grade = grade.min(at_child);
            }
            Some(grade)
        }
    }
}

fn is_node(term: &Term) -> bool {
    matches!(term, Term::Node { .. })
}

fn is_ref(term: &Term) -> bool {
    matches!(term, Term::Node { ctor: Ctor::Ref, .. })
}

/// B1-1 `(&&T) -> &T`: the reference of `kind` to what the reference
/// `inner` refers to. To `&mut` the inner reference is `&mut` (or not
/// settled yet); to `&`, or where the kind is open, it is of either kind.
fn dereferenced(inner: &Term, kind: Option<RefKind>) -> Option<Term> {
    let Term::Node { ctor: Ctor::Ref, index, children } = inner else {
        return None;
    };
    let shared_inner = *index == Some(Index::Ref(RefKind::Shared));
    if kind == Some(RefKind::Mut) && shared_inner {
        return None;
    }
    Some(Term::Node { ctor: Ctor::Ref, index: kind.map(Index::Ref), children: children.clone() })
}

/// The element terms when `a` is an array and `p` a slice directly below
/// a reference.
fn slice_of_array<'t>(parent: &Ctor, a: &'t Term, p: &'t Term) -> Option<(&'t Term, &'t Term)> {
    let (Term::Node { ctor: Ctor::Array(_), children: ka, .. }, Term::Node { ctor: Ctor::Slice, children: kp, .. }) =
        (a, p)
    else {
        return None;
    };
    if *parent != Ctor::Ref {
        return None;
    }
    Some((ka.get(&Position::Elem)?, kp.get(&Position::Elem)?))
}

/// A declared conversion `P -> R` as terms over its own variables.
#[derive(Clone, Debug)]
pub struct Conversion {
    pub sig: Rc<Sig>,
    pub param: Term,
    pub ret: Term,
}

/// B2-2: one way from an argument type to a parameter type.
#[derive(Clone, Debug)]
pub struct Path {
    pub coercion: Option<Coercion>,
    pub steps: Vec<Rc<Sig>>,
    pub result: Term,
}

/// B1: the coercion that may be applied once before the declared
/// conversions (B2-2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Coercion {
    /// B1-1 `(&mut T) -> &T`
    Shared,
    /// B1-1 `(&[T; n]) -> &[T]` and `(&mut [T; n]) -> &mut [T]`, for this
    /// `n`; the kind of reference where the argument's is settled.
    Slice(u64, Option<RefKind>),
    /// B1-2: to this index of this constructor — more variants of an
    /// `enum` or a variant `Error`, fewer fields of a record.
    Index(Ctor, Index),
    /// B1-3: a scheme to `Fn` of this many parameters.
    Fn(usize),
    /// B1-1 `(&&T) -> &T`, to this kind of reference.
    Deref(RefKind),
}

/// B1 at the root, as the one coercion that may precede a conversion.
///
/// B1-1 `(!) -> T` is left out: `!` coerces to the parameter itself, so
/// B8 never comes to a conversion for it. A scheme has no superset of
/// closures to coerce to here, since no conversion's parameter is a scheme.
///
/// B1-2 and B1-3 have no end of targets — every superset of variants,
/// every `Fn` — but the coerced type must be the argument of the first
/// conversion of the path, so only the indices and arities written at the
/// root of a declared conversion's parameter are tried: as many as there
/// are declarations. "Exactly one path" is counted over those.
fn root_coercions(a: &Term, conversions: &[Conversion], scheme_arity: Option<usize>) -> Vec<(Coercion, Term)> {
    let Term::Node { ctor, index, children } = a else {
        return Vec::new();
    };
    let mut out = Vec::new();
    if *ctor == Ctor::Ref {
        if *index != Some(Index::Ref(RefKind::Shared)) {
            let shared = Term::Node {
                ctor: Ctor::Ref,
                index: Some(Index::Ref(RefKind::Shared)),
                children: children.clone(),
            };
            out.push((Coercion::Shared, shared));
        }
        if let Some(Term::Node { ctor: Ctor::Array(n), children: elem, .. }) = children.get(&Position::Target) {
            let slice = Term::Node { ctor: Ctor::Slice, index: Some(Index::Unit), children: elem.clone() };
            let children = BTreeMap::from([(Position::Target, slice)]);
            let kind = match index {
                Some(Index::Ref(kind)) => Some(*kind),
                _ => None,
            };
            out.push((Coercion::Slice(*n, kind), Term::Node { ctor: Ctor::Ref, index: index.clone(), children }));
        }
        // `(&&T) -> &T` and `(&&mut T) -> &T` from a shared reference,
        // `(&mut &mut T) -> &mut T` from `&mut`: one coercion each. A
        // `&mut` to a shared reference of the target would be two.
        if let Some(inner) = children.get(&Position::Target).filter(|inner| is_ref(inner)) {
            let outer_mut = *index == Some(Index::Ref(RefKind::Mut));
            let both_mut = outer_mut && matches!(inner, Term::Node { index: Some(Index::Ref(RefKind::Mut)), .. });
            let kinds = [(!outer_mut).then_some(RefKind::Shared), both_mut.then_some(RefKind::Mut)];
            for kind in kinds.into_iter().flatten() {
                if let Some(term) = dereferenced(inner, Some(kind)) {
                    out.push((Coercion::Deref(kind), term));
                }
            }
        }
    }
    for conversion in conversions {
        let Term::Node { ctor: to_ctor, index: Some(to), .. } = &conversion.param else {
            continue;
        };
        let coerced = match (ctor, to_ctor) {
            (Ctor::Scheme, Ctor::Fn(n)) if scheme_arity.is_none_or(|arity| arity == *n) => {
                let function = Term::Node { ctor: to_ctor.clone(), index: Some(Index::Unit), children: BTreeMap::new() };
                Some((Coercion::Fn(*n), function))
            }
            (Ctor::Record | Ctor::Enum(..) | Ctor::VariantError, _) if ctor == to_ctor => {
                let coerces = index.as_ref().is_none_or(|from| index_grade(ctor, from, to) == Some(Grade::Coercion));
                // A record keeps the fields it is coerced to.
                let kept = |position: &Position| match (position, to) {
                    (Position::Field(name), Index::Names(names)) => names.contains(name),
                    _ => true,
                };
                let children = children.iter().filter(|(k, _)| kept(k)).map(|(k, t)| (k.clone(), t.clone())).collect();
                let coerced = Term::Node { ctor: ctor.clone(), index: Some(to.clone()), children };
                coerces.then(|| (Coercion::Index(ctor.clone(), to.clone()), coerced))
            }
            _ => None,
        };
        if let Some(coerced) = coerced.filter(|new| !out.iter().any(|(old, _)| *old == new.0)) {
            out.push(coerced);
        }
    }
    out
}

/// B2-2: every simple path of declared conversions, after at most one
/// coercion, from some extension of `a` to `p`.
///
/// `scheme_arity`: the number of parameters of the closures of `a`, where
/// `a` is a scheme and that is known (B1-3).
pub fn conversion_paths(
    a: &Term,
    p: &Term,
    conversions: &[Conversion],
    scheme_arity: Option<usize>,
) -> Vec<Path> {
    let mut found = Vec::new();
    let starts = std::iter::once((None, a.clone())).chain(
        root_coercions(a, conversions, scheme_arity).into_iter().map(|(coercion, term)| (Some(coercion), term)),
    );
    for (coercion, start) in starts {
        let mut next_var = start.max_var().max(p.max_var());
        let mut seen = vec![start.clone()];
        walk(&start, p, conversions, &coercion, &mut Vec::new(), &mut seen, &mut next_var, &mut found);
    }
    found
}

/// The simple paths from `at`: no type twice (B2-2).
///
/// G1: a path ends because its types are different and finitely many. A
/// conversion's result is built from what its argument holds and from the
/// constructors its declaration writes (B2: every type parameter of `R`
/// appears in `P`), and no chain of the declarations deepens a type (B2;
/// `deepening` finds the ones that would, and they are not passed here).
/// A part left open by the argument stays one open part (`Any`), so two
/// types that differ only there are the same type; and from a type that is
/// wholly open no path goes on — it has no constructor to convert from.
#[allow(clippy::too_many_arguments)]
fn walk(
    at: &Term,
    goal: &Term,
    conversions: &[Conversion],
    coercion: &Option<Coercion>,
    steps: &mut Vec<usize>,
    seen: &mut Vec<Term>,
    next_var: &mut u32,
    found: &mut Vec<Path>,
) {
    for (i, conversion) in conversions.iter().enumerate() {
        let offset = *next_var;
        *next_var += conversion.param.max_var().max(conversion.ret.max_var());
        let mut subst = Subst::new();
        if !unify(at, &conversion.param.shift(offset), &mut subst) {
            continue;
        }
        let result = resolve(&conversion.ret.shift(offset), &subst).opened();
        if seen.contains(&result) {
            continue;
        }
        steps.push(i);
        seen.push(result.clone());
        if direct(&result, goal, true).is_some() {
            let steps = steps.iter().map(|i| conversions[*i].sig.clone()).collect();
            found.push(Path { coercion: coercion.clone(), steps, result: result.clone() });
        }
        if matches!(result, Term::Node { .. }) {
            walk(&result, goal, conversions, coercion, steps, seen, next_var, found);
        }
        seen.pop();
        steps.pop();
    }
}

fn depth(term: &Term) -> usize {
    match term {
        Term::Node { children, .. } => 1 + children.values().map(depth).max().unwrap_or(0),
        Term::Bottom => 1,
        Term::Any(_) | Term::Var(_) => 0,
    }
}

/// B2: the declared conversions on a chain that leads from a conversion
/// back to itself and, gone round once more, to a deeper type — "a
/// recursive chain that increases the depth of a type", which a
/// conversion declaration may not be on.
pub fn deepening(conversions: &[Conversion]) -> Vec<usize> {
    /// The type after applying the chain to `at`.
    fn round(at: &Term, chain: &[usize], conversions: &[Conversion], next_var: &mut u32) -> Option<Term> {
        chain.iter().try_fold(at.clone(), |at, i| {
            let conversion = &conversions[*i];
            let offset = *next_var;
            *next_var += conversion.param.max_var().max(conversion.ret.max_var());
            let mut subst = Subst::new();
            unify(&at, &conversion.param.shift(offset), &mut subst)
                .then(|| resolve(&conversion.ret.shift(offset), &subst))
        })
    }
    fn follow(
        at: &Term,
        start: usize,
        conversions: &[Conversion],
        used: &mut Vec<usize>,
        next_var: &mut u32,
        found: &mut Vec<usize>,
    ) {
        let origin = &conversions[start].param;
        let again = origin.shift(*next_var);
        *next_var += origin.max_var();
        if unify(at, &again, &mut Subst::new()) {
            let deeper = round(at, used, conversions, next_var).is_some_and(|next| depth(&next) > depth(at));
            if deeper {
                found.extend(used.iter().copied());
            }
            return;
        }
        for (i, conversion) in conversions.iter().enumerate() {
            if used.contains(&i) {
                continue;
            }
            let offset = *next_var;
            *next_var += conversion.param.max_var().max(conversion.ret.max_var());
            let mut subst = Subst::new();
            if !unify(at, &conversion.param.shift(offset), &mut subst) {
                continue;
            }
            used.push(i);
            follow(&resolve(&conversion.ret.shift(offset), &subst), start, conversions, used, next_var, found);
            used.pop();
        }
    }
    let mut found = Vec::new();
    for (start, conversion) in conversions.iter().enumerate() {
        let mut next_var = conversion.param.max_var().max(conversion.ret.max_var());
        follow(&conversion.ret, start, conversions, &mut vec![start], &mut next_var, &mut found);
    }
    found.sort();
    found.dedup();
    found
}

/// B7-2, B7-3: the best grade at which some extension of `a` is
/// assignable to `p`.
pub fn grade(a: &Term, p: &Term, conversions: &[Conversion]) -> Option<Grade> {
    direct(a, p, false)
        .or_else(|| (!conversion_paths(a, p, conversions, None).is_empty()).then_some(Grade::Conversion))
}

/// A written type as a term; a type parameter of the signature becomes a
/// variable.
pub fn term_of(decls: &Decls, ty: &Ty, generics: &[String], vars: &mut HashMap<String, u32>) -> Term {
    fn var(vars: &mut HashMap<String, u32>, name: &str) -> Term {
        let next = vars.len() as u32;
        Term::Var(*vars.entry(name.to_string()).or_insert(next))
    }
    if let Ty::Named { name, args, .. } = ty
        && args.is_empty()
    {
        if generics.contains(name) {
            return var(vars, name);
        }
        if name.starts_with('\'') {
            let ctor = Ctor::Rigid(name.clone());
            return Term::Node { ctor, index: Some(Index::Unit), children: BTreeMap::new() };
        }
    }
    let Some((head, children)) = decls.head_of(ty) else {
        let fresh = format!("_{}", vars.len());
        return var(vars, &fresh);
    };
    let mut terms: BTreeMap<Position, Term> = children
        .iter()
        .map(|(k, t)| (k.clone(), term_of(decls, t, generics, vars)))
        .collect();
    if let Ty::Named { brands, .. } = ty {
        for (i, brand) in brands.iter().enumerate() {
            let term = match brand.as_str() {
                "_" => var(vars, &format!("_{}", vars.len())),
                rigid if rigid.starts_with('\'') => {
                    Term::Node { ctor: Ctor::Rigid(brand.clone()), index: Some(Index::Unit), children: BTreeMap::new() }
                }
                _ => var(vars, brand),
            };
            terms.insert(Position::BrandParam(i), term);
        }
    }
    Term::node(&head, terms)
}

pub fn conversions_of(decls: &Decls) -> Vec<Conversion> {
    // B2: a declaration that has not the form of a conversion is rejected
    // where it is declared (`decl::collect`) and is no conversion.
    decls
        .conversions()
        .filter(|sig| crate::decl::has_conversion_form(sig))
        .map(|sig| {
            let mut vars = HashMap::new();
            let param = term_of(decls, &sig.params[0], &sig.generics, &mut vars);
            let ret = term_of(decls, &sig.ret, &sig.generics, &mut vars);
            Conversion { sig: sig.clone(), param, ret }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::syntax::parse;

    fn setup(src: &str) -> (Decls, Vec<Conversion>) {
        let (decls, rejections) = crate::decl::collect(&parse(src).expect("parses"));
        assert!(rejections.is_empty());
        let conversions = conversions_of(&decls);
        (decls, conversions)
    }

    fn term(decls: &Decls, src: &str) -> Term {
        let program = parse(&format!("extern fn probe({src});")).expect("parses");
        let crate::ast::Item::Fn(f) = &program.items[0] else { unreachable!() };
        term_of(decls, &f.sig.params[0], &["U".to_string()], &mut HashMap::new())
    }

    const VEC: &str = "extern type Vec<T>; extern conv fn as_slice<T>(&Vec<T>) -> &[T];";

    #[test]
    fn a_mutable_reference_coerces_to_a_shared_one_and_not_back() {
        let (decls, _) = setup("");
        let (m, s) = (term(&decls, "&mut u8"), term(&decls, "&u8"));
        assert_eq!(direct(&m, &s, false), Some(Grade::Coercion));
        assert_eq!(direct(&s, &m, false), None);
        assert_eq!(direct(&s, &s, false), Some(Grade::Exact));
    }

    #[test]
    fn a_scheme_coerces_to_a_superset_of_its_closures_and_not_back() {
        // B1-2. No program writes a head of two closures for a scheme to
        // be passed under, so the sentence is read here, over terms.
        let scheme = |ids: &[u32]| Term::Node {
            ctor: Ctor::Scheme,
            index: Some(Index::Closures(ids.iter().map(|id| crate::order::ClosureId(*id)).collect())),
            children: BTreeMap::new(),
        };
        assert_eq!(direct(&scheme(&[0]), &scheme(&[0, 1]), false), Some(Grade::Coercion));
        assert_eq!(direct(&scheme(&[0]), &scheme(&[0]), false), Some(Grade::Exact));
        assert_eq!(direct(&scheme(&[0, 1]), &scheme(&[0]), false), None);
    }

    #[test]
    fn an_array_reference_coerces_to_a_slice_reference() {
        let (decls, _) = setup("");
        let (a, s) = (term(&decls, "&mut [u8; 4]"), term(&decls, "&mut [u8]"));
        assert_eq!(direct(&a, &s, false), Some(Grade::Coercion));
    }

    #[test]
    fn a_conversion_follows_one_coercion() {
        let (decls, conversions) = setup(VEC);
        let (a, p) = (term(&decls, "&mut Vec<u8>"), term(&decls, "&[U]"));
        assert_eq!(direct(&a, &p, false), None);
        let paths = conversion_paths(&a, &p, &conversions, None);
        assert_eq!(paths.len(), 1);
        assert_eq!(paths[0].result, term(&decls, "&[u8]"));
    }

    #[test]
    fn an_unsettled_argument_may_extend_to_either_side_of_a_conversion() {
        let (decls, conversions) = setup(VEC);
        let any = Term::Any(Vec::new());
        assert_eq!(grade(&any, &term(&decls, "&[u8]"), &conversions), Some(Grade::Exact));
        let reference = Term::Node {
            ctor: Ctor::Ref,
            index: None,
            children: BTreeMap::from([(Position::Target, Term::Any(Vec::new()))]),
        };
        assert_eq!(grade(&reference, &term(&decls, "&Vec<u8>"), &conversions), Some(Grade::Exact));
    }
}

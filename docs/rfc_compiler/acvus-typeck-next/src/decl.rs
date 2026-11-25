//! Dimension 4, §6.4–§6.5: what is declared, and the limits a declaration
//! must keep (P6, P8, P9, and the form B2 asks of a conversion).

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::ast::{FnDecl, Item, Program, Req, Sig, Ty};
use crate::order::{Ctor, Head, Scalar};
use crate::reject::{Cause, Rejection};

const PRELUDE: &str = "
extern fn Some<T>(T) -> Option<T>;
extern fn None<T>() -> Option<T>;
extern fn Ok<T, E>(T) -> Result<T, E>;
extern fn Err<T, E>(E) -> Result<T, E>;
";

#[derive(Clone, Debug)]
pub struct StructInfo {
    pub params: Vec<String>,
    pub fields: Vec<(String, Ty)>,
    pub wheres: Vec<Req>,
}

/// A `fn` or method with a body, and the declared type parameters that are
/// rigid while that body is solved (P7-1).
#[derive(Clone, Debug)]
pub struct Function {
    pub sig: Rc<Sig>,
    pub param_names: Vec<String>,
    pub body: crate::ast::Block,
    pub rigid: Vec<String>,
    /// The `where` signatures that are candidates inside the body.
    pub wheres: Vec<Rc<Sig>>,
    /// P6-2: the struct whose `impl` block the method is in; its fields
    /// are reached by `x.f` there and nowhere else.
    pub owner: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Decls {
    pub externs: BTreeMap<String, (usize, usize)>,
    pub structs: BTreeMap<String, StructInfo>,
    pub enums: BTreeMap<String, Vec<(String, Option<Ty>)>>,
    pub contexts: Vec<(String, Ty, Rc<str>)>,
    /// Every signature a call can name (§1.3 candidate).
    pub sigs: Vec<Rc<Sig>>,
    pub functions: Vec<Function>,
}

pub fn struct_ctor_name(name: &str) -> String {
    format!("{name}{{}}")
}

impl Decls {
    pub fn candidates(&self, name: &str) -> Vec<Rc<Sig>> {
        self.sigs.iter().filter(|s| s.name == name).cloned().collect()
    }

    pub fn conversions(&self) -> impl Iterator<Item = &Rc<Sig>> {
        self.sigs.iter().filter(|s| s.conversion)
    }

    /// §1.1: the head a written type names, with the types at its child
    /// positions. `None` for `_` and for a name bound by the caller.
    pub fn head_of(&self, ty: &Ty) -> Option<(Head, Vec<(crate::order::Position, Ty)>)> {
        use crate::order::Position as P;
        Some(match ty {
            Ty::Infer => return None,
            Ty::Never => (Head::Bottom, Vec::new()),
            Ty::Unit => (Head::scalar(Scalar::Unit), Vec::new()),
            Ty::Ref(kind, inner) => (Head::reference(*kind), vec![(P::Target, (**inner).clone())]),
            Ty::Tuple(items) => (
                Head::of(Ctor::Tuple(items.len())),
                items.iter().cloned().enumerate().map(|(i, t)| (P::Item(i), t)).collect(),
            ),
            Ty::Array(elem, n) => (Head::of(Ctor::Array(*n)), vec![(P::Elem, (**elem).clone())]),
            Ty::Slice(elem) => (Head::of(Ctor::Slice), vec![(P::Elem, (**elem).clone())]),
            Ty::AnonError(elem) => (Head::of(Ctor::AnonError), vec![(P::Elem, (**elem).clone())]),
            Ty::Option(inner) => {
                (Head::of(Ctor::Option), vec![(P::Payload("Some".into()), (**inner).clone())])
            }
            Ty::Result(ok, err) => (
                Head::of(Ctor::Result),
                vec![
                    (P::Payload("Ok".into()), (**ok).clone()),
                    (P::Payload("Err".into()), (**err).clone()),
                ],
            ),
            Ty::Fn(params, ret) => (
                Head::of(Ctor::Fn(params.len())),
                params
                    .iter()
                    .cloned()
                    .enumerate()
                    .map(|(i, t)| (P::Param(i), t))
                    .chain([(P::Ret, (**ret).clone())])
                    .collect(),
            ),
            Ty::Record(fields) => (
                Head::names(Ctor::Record, fields.iter().map(|(n, _)| n.clone())),
                fields.iter().map(|(n, t)| (P::Field(n.clone()), t.clone())).collect(),
            ),
            Ty::VariantError(variants) => (
                Head::names(Ctor::VariantError, variants.iter().map(|(n, _)| n.clone())),
                variants.iter().map(|(n, t)| (P::Payload(n.clone()), t.clone())).collect(),
            ),
            Ty::EnumOf { name, variants } => self.enum_head(name, Some(variants))?,
            Ty::Named { name, args, .. } => {
                if let Some(scalar) = Scalar::from_name(name) {
                    return Some((Head::scalar(scalar), Vec::new()));
                }
                if let Some((params, brands)) = self.externs.get(name) {
                    let ctor = Ctor::Extern { name: name.clone(), params: *params, brands: *brands };
                    let children =
                        args.iter().cloned().enumerate().map(|(i, t)| (P::TypeParam(i), t));
                    return Some((Head::of(ctor), children.collect()));
                }
                if let Some(info) = self.structs.get(name) {
                    let ctor = Ctor::Struct { name: name.clone(), params: info.params.len() };
                    let children =
                        args.iter().cloned().enumerate().map(|(i, t)| (P::TypeParam(i), t));
                    return Some((Head::of(ctor), children.collect()));
                }
                self.enum_head(name, None)?
            }
        })
    }

    fn enum_head(
        &self,
        name: &str,
        only: Option<&Vec<String>>,
    ) -> Option<(Head, Vec<(crate::order::Position, Ty)>)> {
        let variants = self.enums.get(name)?;
        let kept = variants.iter().filter(|(v, _)| only.is_none_or(|o| o.contains(v)));
        // §1.1: a variant has a payload position where the declaration
        // gives it a payload.
        let children = kept
            .clone()
            .filter_map(|(v, t)| Some((crate::order::Position::Payload(v.clone()), t.clone()?)));
        let with_payload = variants.iter().filter(|(_, t)| t.is_some()).map(|(v, _)| v.clone()).collect();
        Some((
            Head::names(Ctor::Enum(name.to_string(), Rc::new(with_payload)), kept.clone().map(|(v, _)| v.clone())),
            children.collect(),
        ))
    }
}

/// P7: `_` at a type position, a brand position included.
fn mentions_infer(ty: &Ty) -> bool {
    let mut found = false;
    walk(ty, &mut |t| {
        found |= match t {
            Ty::Infer => true,
            Ty::Named { brands, .. } => brands.iter().any(|b| b == "_"),
            _ => false,
        }
    });
    found
}

pub fn walk<F>(ty: &Ty, each: &mut F)
where
    F: FnMut(&Ty),
{
    each(ty);
    match ty {
        Ty::Named { args, .. } => args.iter().for_each(|t| walk(t, each)),
        Ty::Tuple(items) => items.iter().for_each(|t| walk(t, each)),
        Ty::Ref(_, t) | Ty::Array(t, _) | Ty::Slice(t) | Ty::Option(t) | Ty::AnonError(t) => {
            walk(t, each)
        }
        Ty::Result(a, b) => {
            walk(a, each);
            walk(b, each);
        }
        Ty::Fn(params, ret) => {
            params.iter().for_each(|t| walk(t, each));
            walk(ret, each);
        }
        Ty::Record(fields) | Ty::VariantError(fields) => {
            fields.iter().for_each(|(_, t)| walk(t, each))
        }
        Ty::Infer | Ty::Never | Ty::Unit | Ty::EnumOf { .. } => {}
    }
}

/// P6-1: a type is written in full — each declared type with as many type
/// arguments and brand arguments as its declaration has parameters.
///
/// `generics`: the type parameters the declaration names; such a name is
/// the parameter, whatever type is declared under the same name.
fn written_in_full(decls: &Decls, ty: &Ty, generics: &[String], brands: &[String]) -> bool {
    let mut full = true;
    walk(ty, &mut |t| match t {
        Ty::Named { name, args, .. } if args.is_empty() && generics.contains(name) => {}
        Ty::Named { name, args, brands: written } => {
            let declared = decls
                .externs
                .get(name)
                .copied()
                .or_else(|| decls.structs.get(name).map(|info| (info.params.len(), 0)))
                .or_else(|| decls.enums.contains_key(name).then_some((0, 0)));
            if let Some(declared) = declared {
                full &= declared == (args.len(), written.len());
            }
            // What stands at a brand position is a parameter the
            // declaration names: a brand it declares, or a type parameter.
            let named = |brand: &String| brands.contains(brand) || generics.contains(brand);
            full &= written.iter().all(|brand| brand == "_" || named(brand));
        }
        _ => {}
    });
    full
}

pub fn has_infer(sig: &Sig) -> bool {
    sig.params.iter().chain([&sig.ret]).any(mentions_infer)
}

fn params_in(ty: &Ty, generics: &[String]) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    walk(ty, &mut |t| {
        if let Ty::Named { name, args, .. } = t
            && args.is_empty()
            && generics.contains(name)
        {
            out.insert(name.clone());
        }
    });
    out
}

/// P9: the form of one requirement inside a declaration.
fn check_requirement(req: &Req, generics: &[String], declared: &[&Ty]) -> bool {
    let is_param = |t: &Ty| matches!(t, Ty::Named { name, args, .. } if args.is_empty() && generics.contains(name));
    let form_ok = req.params.iter().all(|b| match b {
        Ty::Ref(_, inner) if is_param(inner) => true,
        other => is_param(other) || params_in(other, generics).is_empty(),
    });
    let available: BTreeSet<String> =
        declared.iter().flat_map(|t| params_in(t, generics)).collect();
    let used: BTreeSet<String> = req.params.iter().flat_map(|t| params_in(t, generics)).collect();
    form_ok && used.is_subset(&available)
}

/// B2: a conversion is declared as `P -> R` — one parameter — with a type
/// constructor written at the root of `P` and every type parameter of `R`
/// appearing in `P`. (That it is on no chain that deepens a type is read
/// of all the conversions together, `assign::deepening`.)
pub fn has_conversion_form(sig: &Sig) -> bool {
    let [param] = &sig.params[..] else {
        return false;
    };
    let root_written = !matches!(param, Ty::Infer)
        && !matches!(param, Ty::Named { name, args, .. } if args.is_empty() && sig.generics.contains(name));
    root_written && params_in(&sig.ret, &sig.generics).is_subset(&params_in(param, &sig.generics))
}

fn requirement_sig(req: &Req) -> Rc<Sig> {
    Rc::new(Sig {
        name: req.name.clone(),
        generics: Vec::new(),
        brands: Vec::new(),
        params: req.params.clone(),
        ret: req.ret.clone(),
        wheres: Vec::new(),
        conversion: false,
        text: req.text.clone(),
    })
}

fn declaration(at: &Rc<str>, because: &Rc<str>) -> Rejection {
    Rejection::new(Cause::Declaration, [at.clone()], [because.clone()])
}

/// Collects the declarations and rejects the ones that break P6, P8, P9
/// or the form of a conversion (B2).
pub fn collect(program: &Program) -> (Decls, Vec<Rejection>) {
    let prelude = crate::syntax::parse(PRELUDE).expect("the prelude is well formed");
    let mut decls = Decls::default();
    let mut rejections = Vec::new();
    let items = || prelude.items.iter().chain(&program.items);

    for item in items() {
        match item {
            Item::ExternType { name, params, brands } => {
                decls.externs.insert(name.clone(), (params.len(), brands.len()));
            }
            Item::Struct { name, params, fields, wheres, .. } => {
                let info = StructInfo { params: params.clone(), fields: fields.clone(), wheres: wheres.clone() };
                decls.structs.insert(name.clone(), info);
            }
            Item::Enum { name, variants } => {
                decls.enums.insert(name.clone(), variants.clone());
            }
            _ => {}
        }
    }

    let add_fn = |decls: &mut Decls,
                  rejections: &mut Vec<Rejection>,
                  f: &FnDecl,
                  outer: (&[String], &[String]),
                  outer_wheres: &[Req],
                  impl_of: Option<String>,
                  owner: Option<String>| {
        let mut sig = f.sig.clone();
        // A function of an `impl` block without `self` is named by the
        // block's type: `S::new`.
        let associated = f.param_names.first().is_none_or(|first| first != "self") && !sig.name.contains("::");
        if let (Some(owner), true) = (&impl_of, associated) {
            sig.name = format!("{owner}::{}", sig.name);
        }
        // The type and brand parameters of the `impl` block are parameters
        // of each of its functions.
        sig.generics = outer.0.iter().chain(&f.sig.generics).cloned().collect();
        sig.brands = outer.1.iter().chain(&f.sig.brands).cloned().collect();
        sig.wheres = outer_wheres.iter().chain(&f.sig.wheres).cloned().collect();
        // P9-2: a requirement written on the function is held to the
        // function's own parameter types. One written on the `impl` block
        // is a requirement of that declaration, checked there.
        let declared: Vec<&Ty> = sig.params.iter().collect();
        for req in f.sig.wheres.iter().filter(|r| !check_requirement(r, &sig.generics, &declared)) {
            rejections.push(declaration(&sig.text, &req.text));
        }
        // P6-1: an external function writes no `_`, in its `where` clause
        // as elsewhere.
        let in_wheres = sig.wheres.iter().flat_map(|req| req.params.iter().chain([&req.ret])).any(mentions_infer);
        if f.body.is_none() && (has_infer(&sig) || in_wheres) {
            rejections.push(declaration(&sig.text, &"_".into()));
        }
        let required = sig.wheres.iter().flat_map(|req| req.params.iter().chain([&req.ret]));
        if !sig.params.iter().chain([&sig.ret]).chain(required).all(|ty| written_in_full(decls, ty, &sig.generics, &sig.brands)) {
            rejections.push(declaration(&sig.text, &sig.text));
        }
        let sig = Rc::new(sig);
        decls.sigs.push(sig.clone());
        if let Some(body) = &f.body {
            decls.functions.push(Function {
                wheres: sig.wheres.iter().map(requirement_sig).collect(),
                rigid: sig.generics.iter().chain(&sig.brands).cloned().collect(),
                sig,
                param_names: f.param_names.clone(),
                body: body.clone(),
                owner,
            });
        }
    };

    for item in items() {
        match item {
            Item::Fn(f) => add_fn(&mut decls, &mut rejections, f, (&[], &[]), &[], None, None),
            Item::Impl { generics, brands, target, wheres, methods, text } => {
                if let Ty::Named { name, args, .. } = target
                    && let Some(info) = decls.structs.get(name)
                {
                    // P8: every requirement of the struct, renamed to the
                    // impl's arguments, is written on the impl.
                    for req in &info.wheres {
                        let renamed = Req {
                            params: req.params.iter().map(|t| rename(t, &info.params, args)).collect(),
                            ret: rename(&req.ret, &info.params, args),
                            ..req.clone()
                        };
                        // §1.3: a requirement is a name and argument types.
                        let written =
                            wheres.iter().any(|w| w.name == renamed.name && w.params == renamed.params);
                        if !written {
                            rejections.push(declaration(text, &req.text));
                        }
                    }
                }
                for req in wheres.iter().filter(|r| !check_requirement(r, generics, &[target])) {
                    rejections.push(declaration(text, &req.text));
                }
                let owner = match target {
                    Ty::Named { name, .. } if decls.structs.contains_key(name) => Some(name.clone()),
                    _ => None,
                };
                let impl_of = match target {
                    Ty::Named { name, .. } => Some(name.clone()),
                    _ => None,
                };
                for method in methods {
                    let outer = (&generics[..], &brands[..]);
                    add_fn(&mut decls, &mut rejections, method, outer, wheres, impl_of.clone(), owner.clone());
                }
            }
            Item::Struct { name, params, fields, wheres, text } => {
                for (field, _) in fields.iter().filter(|(_, t)| mentions_infer(t)) {
                    rejections.push(declaration(text, &Rc::from(format!("{field}: _"))));
                }
                for (field, _) in fields.iter().filter(|(_, t)| !written_in_full(&decls, t, params, &[])) {
                    rejections.push(declaration(text, &Rc::from(field.as_str())));
                }
                let own: Vec<Ty> = params.iter().map(|p| Ty::named(p)).collect();
                let declared: Vec<&Ty> = own.iter().collect();
                for req in wheres.iter().filter(|r| !check_requirement(r, params, &declared)) {
                    rejections.push(declaration(text, &req.text));
                }
                let target = Ty::Named { name: name.clone(), args: own.clone(), brands: Vec::new() };
                decls.sigs.push(Rc::new(Sig {
                    name: struct_ctor_name(name),
                    generics: params.clone(),
                    brands: Vec::new(),
                    params: fields.iter().map(|(_, t)| t.clone()).collect(),
                    ret: target,
                    wheres: wheres.clone(),
                    conversion: false,
                    text: text.clone(),
                }));
            }
            Item::Enum { name, variants } => {
                // P6-1, P7: `_` is written in the declaration of a `fn` or
                // a method only.
                let payloads = variants.iter().filter_map(|(variant, payload)| Some((variant, payload.as_ref()?)));
                for (variant, _) in payloads.filter(|(_, t)| mentions_infer(t) || !written_in_full(&decls, t, &[], &[])) {
                    let at: Rc<str> = format!("enum {name}").into();
                    rejections.push(declaration(&at, &Rc::from(variant.as_str())));
                }
                for (variant, payload) in variants {
                    decls.sigs.push(Rc::new(Sig {
                        name: format!("{name}::{variant}"),
                        generics: Vec::new(),
                        brands: Vec::new(),
                        params: payload.iter().cloned().collect(),
                        ret: Ty::EnumOf { name: name.clone(), variants: vec![variant.clone()] },
                        wheres: Vec::new(),
                        conversion: false,
                        text: format!("{name}::{variant}").into(),
                    }));
                }
            }
            Item::Context { name, ty, text } => {
                if mentions_infer(ty) {
                    rejections.push(declaration(text, &"_".into()));
                }
                if !written_in_full(&decls, ty, &[], &[]) {
                    rejections.push(declaration(text, text));
                }
                decls.contexts.push((name.clone(), ty.clone(), text.clone()));
            }
            Item::ExternType { .. } => {}
        }
    }
    (decls, rejections)
}

/// Replaces each of `from` — a type parameter or a brand parameter — by
/// the type at the same place of `to`.
pub fn rename(ty: &Ty, from: &[String], to: &[Ty]) -> Ty {
    let go = |t: &Ty| rename(t, from, to);
    let boxed = |t: &Ty| Box::new(rename(t, from, to));
    let at = |name: &String| from.iter().position(|p| p == name).and_then(|i| to.get(i));
    match ty {
        Ty::Named { name, args, brands } if args.is_empty() && brands.is_empty() => {
            at(name).cloned().unwrap_or_else(|| ty.clone())
        }
        Ty::Named { name, args, brands } => {
            let brand = |b: &String| match at(b) {
                Some(Ty::Named { name, .. }) => name.clone(),
                _ => b.clone(),
            };
            Ty::Named { name: name.clone(), args: args.iter().map(go).collect(), brands: brands.iter().map(brand).collect() }
        }
        Ty::Ref(kind, t) => Ty::Ref(*kind, boxed(t)),
        Ty::Tuple(items) => Ty::Tuple(items.iter().map(go).collect()),
        Ty::Array(t, n) => Ty::Array(boxed(t), *n),
        Ty::Slice(t) => Ty::Slice(boxed(t)),
        Ty::Option(t) => Ty::Option(boxed(t)),
        Ty::AnonError(t) => Ty::AnonError(boxed(t)),
        Ty::Result(a, b) => Ty::Result(boxed(a), boxed(b)),
        Ty::Fn(params, ret) => Ty::Fn(params.iter().map(go).collect(), boxed(ret)),
        Ty::Record(fields) => Ty::Record(fields.iter().map(|(n, t)| (n.clone(), go(t))).collect()),
        Ty::VariantError(fields) => {
            Ty::VariantError(fields.iter().map(|(n, t)| (n.clone(), go(t))).collect())
        }
        Ty::Infer | Ty::Never | Ty::Unit | Ty::EnumOf { .. } => ty.clone(),
    }
}

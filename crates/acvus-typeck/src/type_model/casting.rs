//! Immutable declared casting table with O(1) root-constructor indexing and
//! cycle-free simple-path casting search over [`Template`].

use std::collections::HashMap;

use acvus_utils::{LocalFactory, LocalVec, QualifiedRef};

use super::{Context, ErrorId, Exact, Indexed, Mutability, Quotient, Template, TypeHead};
use crate::{ClassId, Read};

acvus_utils::declare_unordered_local_id!(pub CastId);

/// Coarse constructor key indexing casting declarations by their root head
/// (ignoring variable name-set indices so width/variant matching stays sound).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum HeadKey {
    Bottom,
    Exact(Exact),
    Ref(Mutability),
    Object,
    Enum(QualifiedRef),
    ErrorVariants,
}

impl HeadKey {
    pub(crate) fn of(head: TypeHead) -> Self {
        match head {
            TypeHead::Bottom => Self::Bottom,
            TypeHead::Exact(e) => Self::Exact(e),
            TypeHead::Indexed(Indexed::Ref(m)) => Self::Ref(m),
            TypeHead::Indexed(Indexed::Object(_)) => Self::Object,
            TypeHead::Indexed(Indexed::Enum(name, _)) => Self::Enum(name),
            TypeHead::Indexed(Indexed::ErrorVariants(_)) => Self::ErrorVariants,
        }
    }
}

/// One declared implicit casting rule `from -> to` (e.g.,
/// `as_slice<T>(&Vec<T>) -> &[T]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CastDecl {
    pub name: QualifiedRef,
    pub type_params: usize,
    pub from: Template,
    pub to: Template,
}

/// An immutable table of declared castings supplied to [`Context`] before
/// solving begins, indexed by root source and target constructor keys for O(1)
/// lookup.
#[derive(Debug, Clone)]
pub struct CastingTable {
    decls: LocalVec<CastId, CastDecl>,
    /// Castings grouped by the root constructor key of `decl.from`.
    by_from: HashMap<HeadKey, Box<[CastId]>>,
    /// Castings whose `decl.from` has no concrete root constructor (rare).
    wildcard_from: Box<[CastId]>,
    /// Root target constructor keys reachable as `decl.to` (or `any_target`).
    target_keys: HashMap<HeadKey, ()>,
    has_wildcard_target: bool,
}

impl Default for CastingTable {
    fn default() -> Self {
        Self {
            decls: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            by_from: HashMap::new(),
            wildcard_from: Box::new([]),
            target_keys: HashMap::new(),
            has_wildcard_target: false,
        }
    }
}

impl CastingTable {
    pub fn builder() -> CastingTableBuilder {
        CastingTableBuilder::default()
    }

    pub fn get(&self, id: CastId) -> &CastDecl {
        &self.decls[id]
    }

    pub fn is_empty(&self) -> bool {
        self.decls.len() == 0
    }

    /// Whether any declaration can produce `target` (O(1) lookup).
    pub fn has_casting_to(&self, target: TypeHead) -> bool {
        if self.is_empty() {
            return false;
        }
        if self.has_wildcard_target {
            return true;
        }
        let key = HeadKey::of(target);
        if self.target_keys.contains_key(&key) {
            return true;
        }
        // `&mut T` output can coerce to `&T`.
        matches!(key, HeadKey::Ref(Mutability::Shared))
            && self
                .target_keys
                .contains_key(&HeadKey::Ref(Mutability::Mut))
    }

    fn candidates_from(&self, head: TypeHead) -> (&[CastId], &[CastId]) {
        let exact = self
            .by_from
            .get(&HeadKey::of(head))
            .map_or(&[][..], |slice| slice.as_ref());
        (exact, &self.wildcard_from)
    }
}

/// Builder producing an immutable indexed [`CastingTable`].
#[derive(Default)]
pub struct CastingTableBuilder {
    decls: Vec<CastDecl>,
}

impl CastingTableBuilder {
    pub fn add(&mut self, decl: CastDecl) -> CastId {
        let index = self.decls.len();
        self.decls.push(decl);
        acvus_utils::LocalIdOps::from_raw(index)
    }

    pub fn build(self) -> CastingTable {
        let mut decls =
            LocalFactory::new().build_vec(|| unreachable!("the factory has allocated no id"));
        let mut by_from: HashMap<HeadKey, Vec<CastId>> = HashMap::new();
        let mut wildcard_from: Vec<CastId> = Vec::new();
        let mut target_keys: HashMap<HeadKey, ()> = HashMap::new();
        let mut has_wildcard_target = false;

        for decl in self.decls {
            let from_key = match &decl.from {
                Template::Head(head, _) => Some(HeadKey::of(*head)),
                Template::Param(_) | Template::Class(_) => None,
            };
            match &decl.to {
                Template::Head(head, _) => {
                    target_keys.insert(HeadKey::of(*head), ());
                }
                Template::Param(_) | Template::Class(_) => has_wildcard_target = true,
            }
            let id = decls.push(decl);
            match from_key {
                Some(key) => by_from.entry(key).or_default().push(id),
                None => wildcard_from.push(id),
            }
        }

        CastingTable {
            decls,
            by_from: by_from.into_iter().map(|(k, v)| (k, v.into())).collect(),
            wildcard_from: wildcard_from.into(),
            target_keys,
            has_wildcard_target,
        }
    }
}

/// Shallow constructor shape used to forbid cycles in casting chains.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ShapeKey {
    head: HeadKey,
    child_heads: Box<[Option<HeadKey>]>,
}

fn shape_key(tmpl: &Template) -> Option<ShapeKey> {
    match tmpl {
        Template::Head(head, parts) => Some(ShapeKey {
            head: HeadKey::of(*head),
            child_heads: parts
                .iter()
                .map(|part| match part {
                    Template::Head(child, _) => Some(HeadKey::of(*child)),
                    Template::Class(_) | Template::Param(_) => None,
                })
                .collect(),
        }),
        Template::Class(_) | Template::Param(_) => None,
    }
}

/// One step in a resolved casting chain paired with its bound type arguments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CastStepMatch {
    pub cast: CastId,
    pub type_args: Vec<Template>,
}

/// A complete simple-path casting chain from a source template to a target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CastChain {
    pub leading_mut_to_shared: bool,
    pub steps: Vec<CastStepMatch>,
    pub result: Template,
}

fn match_from(source: &Template, from: &Template, type_params: usize) -> Option<Vec<Template>> {
    let mut bindings: Vec<Option<Template>> = vec![None; type_params];
    if !match_rec(source, from, &mut bindings) {
        return None;
    }
    bindings.into_iter().collect()
}

fn match_rec(source: &Template, pattern: &Template, bindings: &mut [Option<Template>]) -> bool {
    match pattern {
        Template::Param(index) => match &bindings[*index] {
            None => {
                bindings[*index] = Some(source.clone());
                true
            }
            Some(existing) => existing == source,
        },
        Template::Class(class) => matches!(source, Template::Class(other) if other == class),
        Template::Head(pat_head, pat_parts) => {
            let Template::Head(src_head, src_parts) = source else {
                return false;
            };
            if src_head != pat_head || src_parts.len() != pat_parts.len() {
                return false;
            }
            src_parts
                .iter()
                .zip(pat_parts.iter())
                .all(|(s, p)| match_rec(s, p, bindings))
        }
    }
}

/// Whether what a chain comes to can be `target`: the two have the same head
/// wherever both have one.
///
/// A class that what was produced holds in place of a subtree is read from
/// the graph. One that has no head yet can be any, and is given the target's
/// when the chain is taken; one that failed is no reason to refuse.
fn matches_target_shape<'g, R>(produced: &Template, target: &Template, read: &mut R) -> bool
where
    R: Read<'g, super::Acvus>,
{
    match (produced, target) {
        (_, Template::Param(_) | Template::Class(_)) => true,
        (Template::Head(prod_head, prod_parts), Template::Head(target_head, target_parts)) => {
            prod_head == target_head
                && prod_parts.len() == target_parts.len()
                && prod_parts
                    .iter()
                    .zip(target_parts.iter())
                    .all(|(p, t)| matches_target_shape(p, t, read))
        }
        (Template::Class(class), Template::Head(target_head, target_parts)) => {
            match read.quotient(*class) {
                None | Some((Quotient::Error(_) | Quotient::Type(TypeHead::Bottom), _)) => true,
                Some((Quotient::Type(head), parts)) => {
                    head == target_head
                        && parts.len() == target_parts.len()
                        && parts
                            .iter()
                            .zip(target_parts.iter())
                            .all(|(part, t)| matches_target_shape(&Template::Class(*part), t, read))
                }
                Some((Quotient::Adjustment(_) | Quotient::Applied(_), _)) => false,
            }
        }
        (Template::Param(_), Template::Head(..)) => false,
    }
}

/// Result of matching a live graph class against a casting declaration's `from`
/// template: binds `Template::Param` directly to the original graph [`ClassId`]
/// without copying or cloning inner subtrees.
enum GraphMatch {
    Matched(Vec<Template>),
    NoMatch,
    Waiting,
    Error(ErrorId),
}

fn match_from_graph<'g, R>(
    id: ClassId,
    from: &Template,
    type_params: usize,
    read: &mut R,
) -> GraphMatch
where
    R: Read<'g, super::Acvus>,
{
    let mut bindings: Vec<Option<Template>> = vec![None; type_params];
    match match_graph_rec(id, from, &mut bindings, read) {
        GraphRec::Ok => match bindings.into_iter().collect::<Option<Vec<_>>>() {
            Some(bound) => GraphMatch::Matched(bound),
            None => GraphMatch::NoMatch,
        },
        GraphRec::NoMatch => GraphMatch::NoMatch,
        GraphRec::Waiting => GraphMatch::Waiting,
        GraphRec::Error(err) => GraphMatch::Error(err),
    }
}

enum GraphRec {
    Ok,
    NoMatch,
    Waiting,
    Error(ErrorId),
}

fn match_graph_rec<'g, R>(
    id: ClassId,
    pattern: &Template,
    bindings: &mut [Option<Template>],
    read: &mut R,
) -> GraphRec
where
    R: Read<'g, super::Acvus>,
{
    let class = read.find(id);
    match pattern {
        Template::Param(index) => {
            let value = Template::Class(class);
            match &bindings[*index] {
                None => {
                    bindings[*index] = Some(value);
                    GraphRec::Ok
                }
                Some(existing) if existing == &value => GraphRec::Ok,
                Some(_) => GraphRec::NoMatch,
            }
        }
        Template::Class(expected) => {
            if class == read.find(*expected) {
                GraphRec::Ok
            } else {
                GraphRec::NoMatch
            }
        }
        Template::Head(pat_head, pat_parts) => match read.quotient(class) {
            None => GraphRec::Waiting,
            Some((Quotient::Error(err), _)) => GraphRec::Error(*err),
            Some((Quotient::Type(src_head), src_parts)) => {
                if src_head != pat_head || src_parts.len() != pat_parts.len() {
                    return GraphRec::NoMatch;
                }
                let src_parts: Vec<ClassId> = src_parts.to_vec();
                for (src_part, pat_part) in src_parts.into_iter().zip(pat_parts.iter()) {
                    match match_graph_rec(src_part, pat_part, bindings, read) {
                        GraphRec::Ok => {}
                        other => return other,
                    }
                }
                GraphRec::Ok
            }
            Some((Quotient::Adjustment(_) | Quotient::Applied(_), _)) => GraphRec::NoMatch,
        },
    }
}

/// Outcome of searching declared casting chains directly from a graph class.
pub(crate) enum CastSearch {
    Found(Vec<CastChain>),
    Waiting,
    Error(ErrorId),
}

/// Finds all cycle-free declared casting chains from a live graph class `cur`
/// (optionally wrapped by `autoref`, and allowing a single leading `&mut -> &`
/// coercion) to `target`. Binds type parameters directly to original graph
/// [`ClassId`]s so inner equivalence classes stay unified with zero extra holes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_casting_chains_from_class<'g, R>(
    cur: ClassId,
    src_head: TypeHead,
    src_parts: &[ClassId],
    autoref: Option<Mutability>,
    target: &Template,
    read: &mut R,
    context: &Context,
) -> CastSearch
where
    R: Read<'g, super::Acvus>,
{
    let table = context.castings();
    if table.is_empty() {
        return CastSearch::Found(Vec::new());
    }

    let mut results = Vec::new();
    let mut any_waiting = false;

    // Helper: run first casting step against a root `(head, parts)` directly on the graph.
    let mut try_root = |root_head: TypeHead,
                        root_parts: &[ClassId],
                        leading_mut_to_shared: bool,
                        read: &mut R|
     -> Result<(), ErrorId> {
        let root_shape = ShapeKey {
            head: HeadKey::of(root_head),
            child_heads: Box::new([]),
        };
        let (indexed, wildcards) = table.candidates_from(root_head);
        for &cast_id in indexed.iter().chain(wildcards) {
            let decl = table.get(cast_id);
            let matched_bindings = match &decl.from {
                Template::Head(pat_head, pat_parts) => {
                    if *pat_head != root_head || pat_parts.len() != root_parts.len() {
                        continue;
                    }
                    let mut bindings: Vec<Option<Template>> = vec![None; decl.type_params];
                    let mut status = GraphRec::Ok;
                    for (part_id, pat_part) in root_parts.iter().zip(pat_parts.iter()) {
                        status = match_graph_rec(*part_id, pat_part, &mut bindings, read);
                        if !matches!(status, GraphRec::Ok) {
                            break;
                        }
                    }
                    match status {
                        GraphRec::Ok => match bindings.into_iter().collect::<Option<Vec<_>>>() {
                            Some(b) => b,
                            None => continue,
                        },
                        GraphRec::NoMatch => continue,
                        GraphRec::Waiting => {
                            any_waiting = true;
                            continue;
                        }
                        GraphRec::Error(err) => return Err(err),
                    }
                }
                other => match match_from_graph(cur, other, decl.type_params, read) {
                    GraphMatch::Matched(b) => b,
                    GraphMatch::NoMatch => continue,
                    GraphMatch::Waiting => {
                        any_waiting = true;
                        continue;
                    }
                    GraphMatch::Error(err) => return Err(err),
                },
            };

            let next = decl.to.substitute(&matched_bindings);
            let mut path = vec![CastStepMatch {
                cast: cast_id,
                type_args: matched_bindings,
            }];
            let mut visited_casts = vec![cast_id];
            let mut visited_shapes = vec![root_shape.clone()];
            if let Some(key) = shape_key(&next) {
                visited_shapes.push(key);
            }

            if matches_target_shape(&next, target, read) {
                results.push(CastChain {
                    leading_mut_to_shared,
                    steps: path,
                    result: next,
                });
            } else {
                dfs_chains(
                    &next,
                    target,
                    leading_mut_to_shared,
                    &mut path,
                    &mut visited_casts,
                    &mut visited_shapes,
                    table,
                    &mut results,
                    read,
                );
            }
        }
        Ok(())
    };

    let (eff_head, eff_parts): (TypeHead, &[ClassId]) = match autoref {
        Some(m) => (
            TypeHead::Indexed(Indexed::Ref(m)),
            std::slice::from_ref(&cur),
        ),
        None => (src_head, src_parts),
    };

    if let Err(err) = try_root(eff_head, eff_parts, false, read) {
        return CastSearch::Error(err);
    }

    if matches!(eff_head, TypeHead::Indexed(Indexed::Ref(Mutability::Mut)))
        && let Err(err) = try_root(
            TypeHead::Indexed(Indexed::Ref(Mutability::Shared)),
            eff_parts,
            true,
            read,
        )
    {
        return CastSearch::Error(err);
    }

    if results.is_empty() && any_waiting {
        CastSearch::Waiting
    } else {
        CastSearch::Found(results)
    }
}

#[allow(clippy::too_many_arguments)]
fn dfs_chains<'g, R>(
    current: &Template,
    target: &Template,
    leading_mut_to_shared: bool,
    path: &mut Vec<CastStepMatch>,
    visited_casts: &mut Vec<CastId>,
    visited_shapes: &mut Vec<ShapeKey>,
    table: &CastingTable,
    results: &mut Vec<CastChain>,
    read: &mut R,
) where
    R: Read<'g, super::Acvus>,
{
    let Template::Head(cur_head, _) = current else {
        return;
    };
    let (indexed, wildcards) = table.candidates_from(*cur_head);
    for &cast_id in indexed.iter().chain(wildcards) {
        if visited_casts.contains(&cast_id) {
            continue;
        }
        let decl = table.get(cast_id);
        let Some(bindings) = match_from(current, &decl.from, decl.type_params) else {
            continue;
        };
        let next = decl.to.substitute(&bindings);
        let next_shape = shape_key(&next);
        if let Some(ref key) = next_shape
            && visited_shapes.contains(key)
        {
            continue;
        }

        path.push(CastStepMatch {
            cast: cast_id,
            type_args: bindings,
        });
        visited_casts.push(cast_id);
        if let Some(ref key) = next_shape {
            visited_shapes.push(key.clone());
        }

        if matches_target_shape(&next, target, read) {
            results.push(CastChain {
                leading_mut_to_shared,
                steps: path.clone(),
                result: next,
            });
        } else {
            dfs_chains(
                &next,
                target,
                leading_mut_to_shared,
                path,
                visited_casts,
                visited_shapes,
                table,
                results,
                read,
            );
        }

        if next_shape.is_some() {
            visited_shapes.pop();
        }
        visited_casts.pop();
        path.pop();
    }
}

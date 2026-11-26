//! Domains, vertex classifications, and default types (`T5`, `T6`, `P1`).

use std::collections::BTreeSet;

use super::scope::Scopes;
use super::ty::{Constructor, Head, Scalar};
use super::{OriginId, ScopeId};
use crate::store::union_find::Merge;

/// Classification of a vertex into `타입 정점` or `스킴 정점` (`§1.2`, `P1`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum VertexKind {
    /// May hold a monotype or a polymorphic function scheme.
    SchemeVertex,
    /// Restricted strictly to monotypes (`타입`, `P1`).
    TypeVertex,
}

impl Merge for VertexKind {
    fn merge(&mut self, other: Self) {
        if other == Self::TypeVertex {
            *self = Self::TypeVertex;
        }
    }
}

/// A single domain constraint registered on a vertex (`T5`, `T6`).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum DomainConstraint {
    /// Unsuffixed integer literal domain admitting `scalars`, with default `i32`.
    IntLiteral(BTreeSet<Scalar>),
    /// Unsuffixed floating-point literal domain admitting `{f32, f64}`, with default `f64`.
    FloatLiteral,
    /// Brand child vertex belonging to lexical scope `scope` (`T6`).
    BrandScope(ScopeId),
}

/// Accumulated domain restrictions on one vertex equivalence class (`T5`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct DomainState {
    pub kind: VertexKind,
    pub entries: Vec<(DomainConstraint, OriginId)>,
}

impl DomainState {
    pub fn new(kind: VertexKind) -> Self {
        Self {
            kind,
            entries: Vec::new(),
        }
    }

    pub fn add(&mut self, constraint: DomainConstraint, origin: OriginId) {
        let entry = (constraint, origin);
        if !self.entries.contains(&entry) {
            self.entries.push(entry);
        }
    }

    pub fn is_unconstrained_entries(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns all provenance origins that registered domain constraints on `self`.
    pub fn origins(&self) -> BTreeSet<OriginId> {
        self.entries.iter().map(|(_, o)| *o).collect()
    }

    /// Returns whether the intersection of all registered domains on `self` is
    /// empty (`T5`).
    pub fn is_empty(&self, _scopes: &Scopes) -> bool {
        let mut int_set: Option<BTreeSet<Scalar>> = None;
        let mut has_float = false;
        let mut has_brand = false;

        for (entry, _) in &self.entries {
            match entry {
                DomainConstraint::IntLiteral(allowed) => {
                    int_set = Some(match int_set {
                        None => allowed.clone(),
                        Some(prev) => prev.intersection(allowed).copied().collect(),
                    });
                }
                DomainConstraint::FloatLiteral => {
                    has_float = true;
                }
                DomainConstraint::BrandScope(_) => {
                    has_brand = true;
                }
            }
        }

        let family_count = usize::from(int_set.is_some())
            + usize::from(has_float)
            + usize::from(has_brand);
        if family_count >= 2 {
            return true;
        }
        if let Some(allowed) = int_set
            && allowed.is_empty()
        {
            return true;
        }
        false
    }

    /// Returns whether `head` belongs to the intersected domain of `self` (`T5`, `T6`, `P1`).
    pub fn admits_head(&self, head: &Head, scopes: &Scopes) -> bool {
        if self.kind == VertexKind::TypeVertex && !head.is_monotype_head() {
            return false;
        }
        let mut merged_brand_scope: Option<ScopeId> = None;
        for (entry, _) in &self.entries {
            match entry {
                DomainConstraint::IntLiteral(allowed) => {
                    let Head::Scalar(s) = head else {
                        return false;
                    };
                    if !allowed.contains(s) {
                        return false;
                    }
                }
                DomainConstraint::FloatLiteral => {
                    if !matches!(head, Head::Scalar(Scalar::F32 | Scalar::F64)) {
                        return false;
                    }
                }
                DomainConstraint::BrandScope(s) => {
                    merged_brand_scope = Some(match merged_brand_scope {
                        None => *s,
                        Some(prev) => scopes.outer(prev, *s),
                    });
                }
            }
        }
        if let Some(req_scope) = merged_brand_scope {
            match head {
                Head::Brand(brand) => {
                    if !scopes.lies_within(req_scope, scopes.brand_scope(*brand)) {
                        return false;
                    }
                }
                Head::Rigid(_, _) => {}
                _ => return false,
            }
        }
        true
    }

    /// Returns whether some head with `constructor` belongs to `self`'s domain
    /// (`B7-2`).
    pub fn admits_constructor(&self, constructor: &Constructor, scopes: &Scopes) -> bool {
        if self.kind == VertexKind::TypeVertex && *constructor == Constructor::Scheme {
            return false;
        }
        if self.is_empty(scopes) {
            return false;
        }
        let mut merged_brand_scope: Option<ScopeId> = None;
        for (entry, _) in &self.entries {
            match entry {
                DomainConstraint::IntLiteral(allowed) => {
                    let Constructor::Scalar(s) = constructor else {
                        return false;
                    };
                    if !allowed.contains(s) {
                        return false;
                    }
                }
                DomainConstraint::FloatLiteral => {
                    if !matches!(constructor, Constructor::Scalar(Scalar::F32 | Scalar::F64)) {
                        return false;
                    }
                }
                DomainConstraint::BrandScope(s) => {
                    merged_brand_scope = Some(match merged_brand_scope {
                        None => *s,
                        Some(prev) => scopes.outer(prev, *s),
                    });
                }
            }
        }
        if let Some(req_scope) = merged_brand_scope {
            match constructor {
                Constructor::Brand(brand) => {
                    if !scopes.lies_within(req_scope, scopes.brand_scope(*brand)) {
                        return false;
                    }
                }
                Constructor::Rigid(_, _) => {}
                _ => return false,
            }
        }
        true
    }

    /// Returns the candidate default head designated for `self`'s domain (`T5`),
    /// if one exists and belongs to `self` (`S6` Stage 3).
    pub fn default_head(&self, scopes: &Scopes) -> Option<Head> {
        if self.is_empty(scopes) {
            return None;
        }
        let candidate = if self.entries.is_empty() {
            Head::Never
        } else if self
            .entries
            .iter()
            .all(|(e, _)| matches!(e, DomainConstraint::IntLiteral(_)))
        {
            Head::Scalar(Scalar::I32)
        } else if self
            .entries
            .iter()
            .all(|(e, _)| matches!(e, DomainConstraint::FloatLiteral))
        {
            Head::Scalar(Scalar::F64)
        } else {
            return None;
        };
        self.admits_head(&candidate, scopes).then_some(candidate)
    }
}

impl Merge for DomainState {
    fn merge(&mut self, other: Self) {
        self.kind.merge(other.kind);
        self.entries.extend(other.entries);
    }
}

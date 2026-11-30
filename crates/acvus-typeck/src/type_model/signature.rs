//! Signatures, type templates, overload candidates, and generalized `where`
//! requirements.

use acvus_utils::QualifiedRef;

use super::{AdaptPolicy, Exact, Indexed, Mutability, OpenId, Scalar, SigId, TypeDomain, TypeHead};
use crate::ClassId;

/// An opaque identifier assigned by the caller to a candidate signature,
/// recorded in [`super::Applied`] when selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CandidateId(pub u32);

/// The single type-tree representation used across signatures, declared
/// castings, adaptation matching, and template materialization.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Template {
    /// A type parameter of the enclosing signature or casting (`0..type_params`).
    Param(usize),
    /// An existing graph class (e.g., a captured variable or concrete class).
    Class(ClassId),
    /// A constructor head applied to child templates in the head's part order.
    Head(TypeHead, Box<[Template]>),
}

impl Template {
    /// Convenience constructor for a zero-part head template.
    pub fn leaf(head: TypeHead) -> Self {
        Self::Head(head, Box::new([]))
    }

    /// Convenience constructor for a constructor head with child templates.
    pub fn head<I>(head: TypeHead, parts: I) -> Self
    where
        I: IntoIterator<Item = Template>,
    {
        Self::Head(head, parts.into_iter().collect())
    }

    pub fn param(index: usize) -> Self {
        Self::Param(index)
    }

    pub fn class(id: ClassId) -> Self {
        Self::Class(id)
    }

    pub fn bottom() -> Self {
        Self::leaf(TypeHead::Bottom)
    }

    pub fn scalar(scalar: Scalar) -> Self {
        Self::leaf(TypeHead::Exact(Exact::Scalar(scalar)))
    }

    pub fn reference(mutability: Mutability, inner: Template) -> Self {
        Self::head(TypeHead::Indexed(Indexed::Ref(mutability)), [inner])
    }

    pub fn tuple<I>(elements: I) -> Self
    where
        I: IntoIterator<Item = Template>,
    {
        let elements: Box<[Template]> = elements.into_iter().collect();
        Self::Head(TypeHead::Exact(Exact::Tuple(elements.len())), elements)
    }

    pub fn array(len: usize, element: Template) -> Self {
        Self::head(TypeHead::Exact(Exact::Array(len)), [element])
    }

    pub fn slice(element: Template) -> Self {
        Self::head(TypeHead::Exact(Exact::Slice), [element])
    }

    pub fn option(inner: Template) -> Self {
        Self::head(TypeHead::Exact(Exact::Option), [inner])
    }

    pub fn result(ok: Template, err: Template) -> Self {
        Self::head(TypeHead::Exact(Exact::Result), [ok, err])
    }

    pub fn fn_ty<I>(params: I, ret: Template) -> Self
    where
        I: IntoIterator<Item = Template>,
    {
        let mut parts: Vec<Template> = params.into_iter().collect();
        let arity = parts.len();
        parts.push(ret);
        Self::Head(TypeHead::Exact(Exact::Fn(arity)), parts.into())
    }

    pub fn struct_ty<I>(name: QualifiedRef, type_args: I) -> Self
    where
        I: IntoIterator<Item = Template>,
    {
        Self::head(TypeHead::Exact(Exact::Struct(name)), type_args)
    }

    pub fn extern_ty<I>(name: QualifiedRef, args: I) -> Self
    where
        I: IntoIterator<Item = Template>,
    {
        Self::head(TypeHead::Exact(Exact::Extern(name)), args)
    }

    pub fn error(inner: Template) -> Self {
        Self::head(TypeHead::Exact(Exact::Error), [inner])
    }

    /// Substitutes every `Template::Param(i)` using `bindings[i]`.
    pub fn substitute(&self, bindings: &[Template]) -> Template {
        match self {
            Template::Param(index) => bindings[*index].clone(),
            Template::Class(class) => Template::Class(*class),
            Template::Head(head, parts) => Template::Head(
                *head,
                parts.iter().map(|p| p.substitute(bindings)).collect(),
            ),
        }
    }

    /// Whether any `Template::Param` occurs anywhere in this template.
    pub fn has_param(&self) -> bool {
        match self {
            Template::Param(_) => true,
            Template::Class(_) => false,
            Template::Head(_, parts) => parts.iter().any(Template::has_param),
        }
    }

    /// Counts how many fresh graph classes are needed to materialize this
    /// template as a standalone class (one per `Head` node).
    pub(crate) fn count_head_nodes(&self) -> usize {
        match self {
            Template::Param(_) | Template::Class(_) => 0,
            Template::Head(_, parts) => {
                1 + parts.iter().map(Template::count_head_nodes).sum::<usize>()
            }
        }
    }

    /// Counts how many auxiliary classes are needed for *inner* `Head` nodes
    /// when the root is asserted directly onto an existing class.
    pub(crate) fn count_inner_head_nodes(&self) -> usize {
        match self {
            Template::Param(_) | Template::Class(_) => 0,
            Template::Head(_, parts) => parts.iter().map(Template::count_head_nodes).sum(),
        }
    }
}

/// A deferred requirement attached to a [`Candidate`] — either declared in a
/// `where` clause or lifted from pending constraints in a lambda body during
/// generalization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WhereRequirement {
    /// A signature/overload application requirement (e.g., `where add(x, y) -> z`
    /// lifted from `|x, y| x + y`).
    Apply {
        label: Option<QualifiedRef>,
        candidates: Box<[SigId]>,
        args: Box<[(Template, AdaptPolicy)]>,
        ret: Template,
    },
    /// A boundary adaptation requirement (e.g., `e?` error wrapping or a
    /// capture write inside a lambda body).
    Adapt {
        src: Template,
        dst: Template,
        policy: AdaptPolicy,
    },
}

impl WhereRequirement {
    pub(crate) fn count_head_nodes(&self) -> usize {
        match self {
            WhereRequirement::Apply { args, ret, .. } => {
                let arg_nodes: usize = args.iter().map(|(t, _)| t.count_head_nodes()).sum();
                arg_nodes + ret.count_head_nodes()
            }
            WhereRequirement::Adapt { src, dst, .. } => {
                src.count_head_nodes() + dst.count_head_nodes()
            }
        }
    }
}

/// One applicable signature candidate (single declaration, generalized lambda,
/// or overload member). Stored in [`super::Context`] under a [`SigId`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub id: CandidateId,
    pub name: Option<QualifiedRef>,
    /// The type parameters, each with the heads it may take. A use has a
    /// class of its own for each, made with that domain: a parameter that
    /// stands for an integer literal is one in every use.
    pub type_params: Box<[TypeDomain]>,
    pub params: Box<[Template]>,
    pub ret: Template,
    pub where_clauses: Box<[WhereRequirement]>,
}

impl Candidate {
    /// Creates a candidate signature of `type_params` type parameters that
    /// may each take any head, with no name and no `where` clauses.
    pub fn new<I>(id: CandidateId, type_params: usize, params: I, ret: Template) -> Self
    where
        I: IntoIterator<Item = Template>,
    {
        Self {
            id,
            name: None,
            type_params: vec![TypeDomain::Any; type_params].into(),
            params: params.into_iter().collect(),
            ret,
            where_clauses: Box::new([]),
        }
    }

    pub fn with_name(mut self, name: QualifiedRef) -> Self {
        self.name = Some(name);
        self
    }

    pub fn with_where<I>(mut self, clauses: I) -> Self
    where
        I: IntoIterator<Item = WhereRequirement>,
    {
        self.where_clauses = clauses.into_iter().collect();
        self
    }
}

/// What a generalized class exposes to classes above it in the solver graph.
///
/// Compact and `Copy`: candidate payloads live in append-only storage on
/// [`super::Context`] under [`SigId`], avoiding deep clones across polls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Signature {
    /// A settled value/type class (drives `Detach` / `Adapt` / value flow).
    Value(ClassId),
    /// A candidate signature set stored in [`super::Context`].
    Candidates(SigId),
    /// A vertex whose instance is made with constraints still open: they are
    /// stored in [`super::Context`], and are for the lambda above to take.
    Open(OpenId),
}

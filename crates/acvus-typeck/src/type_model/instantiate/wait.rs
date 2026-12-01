//! What an instance waits for, and how far down its waiting goes.
//!
//! An instance waits for what classes are. What it waits for is met in one of
//! three ways, in an order: the class has its value; or it is a literal, and
//! takes its default; or nothing more is to come of it, and it is taken as it
//! is, which of a hole is to leave the use open. A way further down is
//! taken only once nothing more is to come by the ways before it, and that is
//! the one thing the solver says by the stage it asks in.
//!
//! What a use waits for is a combination of those: all of some classes, or
//! whatever leaves one of several functions. How they are combined is the
//! use's to say; what is done about what is still not known is said here,
//! once, for every use.

use std::collections::HashSet;

use super::Said;
use crate::type_model::{Axiom, Constructor, TypeDomain, Types};
use crate::{ClassId, Node, Read, Same, Stage};

/// How far down waiting may go.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Depth {
    /// To what has its value.
    Values,
    /// To the default of a literal.
    Defaults,
    /// To what is there, as it is.
    Last,
}

impl Depth {
    /// How far down the solver lets waiting go when it asks in `stage`. This
    /// is the one place an instance reads the stage.
    pub(super) fn of(stage: Stage) -> Self {
        match stage {
            Stage::Infer => Depth::Values,
            Stage::Fixpoint => Depth::Defaults,
            Stage::AtLastFixpoint => Depth::Last,
        }
    }
}

/// What is done about what a use waits for and is not known.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Lowered {
    /// It is waited for.
    Wait,
    /// Nothing more is to come of it, and it is a hole: the use is left
    /// open.
    Open,
    /// Nothing is waited for, or nothing more is to come of it: the use is
    /// made of what is there.
    AsItIs,
}

/// What is to be done about `unknown`, the classes a use waits for that have
/// no value, when waiting may go down to `depth`.
pub(super) fn lower<'g, R>(
    read: &mut R,
    unknown: &[ClassId],
    depth: Depth,
    said: &mut Said,
) -> Lowered
where
    R: Read<'g, Types>,
{
    if unknown.is_empty() {
        return Lowered::AsItIs;
    }
    match depth {
        Depth::Values => Lowered::Wait,
        Depth::Defaults => {
            // A literal that is waited for takes its default: nothing that
            // is still to be asked says what it is.
            for id in unknown {
                if is_literal(read, *id) {
                    said.push((Same::from(*id), vec![Axiom::Default]));
                }
            }
            Lowered::Wait
        }
        Depth::Last => {
            let mut is_any_a_hole = false;
            for id in unknown {
                is_any_a_hole |= is_hole(read, *id);
            }
            if is_any_a_hole {
                Lowered::Open
            } else {
                Lowered::AsItIs
            }
        }
    }
}

/// The classes among `ids` that have no value.
pub(super) fn unknown_among<'g, R>(read: &mut R, ids: &[ClassId]) -> Vec<ClassId>
where
    R: Read<'g, Types>,
{
    let mut unknown = Vec::new();
    for id in ids {
        if read.quotient(*id).is_none() {
            unknown.push(*id);
        }
    }
    unknown
}

/// The classes among `ids` of which structure may still come: they have no
/// value, and are neither a literal nor never. A literal is a scalar,
/// whichever it comes to be, and never is nothing: what waits for references
/// and parts waits for neither, and so does not make a literal take its
/// default before it has met what it is used with.
pub(super) fn unstructured_among<'g, R>(read: &mut R, ids: &[ClassId]) -> Vec<ClassId>
where
    R: Read<'g, Types>,
{
    let mut unstructured = Vec::new();
    for id in ids {
        let is_structureless = read
            .nodes(*id)
            .any(|held| matches!(held.node, Node::Domain(domain) if domain.is_structureless()));
        if read.quotient(*id).is_none() && !is_structureless {
            unstructured.push(*id);
        }
    }
    unstructured
}

/// The classes among and within `ids` that have no value: what is still to
/// come of the types `ids` are.
pub(super) fn unknown_within<'g, R>(read: &mut R, ids: &[ClassId]) -> Vec<ClassId>
where
    R: Read<'g, Types>,
{
    let mut unknown = Vec::new();
    let mut seen = HashSet::new();
    let mut next: Vec<ClassId> = ids.iter().rev().copied().collect();
    while let Some(id) = next.pop() {
        if !seen.insert(read.find(id)) {
            continue;
        }
        let Some((_, parts)) = read.quotient(id) else {
            unknown.push(id);
            continue;
        };
        next.extend(parts.iter().rev().copied());
    }
    unknown
}

/// The classes among and within `ids` that are holes, each once, in the
/// order they are come to.
pub(super) fn holes_within<'g, R>(read: &mut R, ids: &[ClassId]) -> Vec<ClassId>
where
    R: Read<'g, Types>,
{
    let mut found = Vec::new();
    for id in unknown_within(read, ids) {
        if is_hole(read, id) {
            found.push(read.find(id));
        }
    }
    found
}

/// Whether `id` is a hole: it has no value, and a hole is of its class.
/// Nothing but an instance, of its own copy, ever decides it.
///
/// A metavariable that is of the class with the hole is found out by that:
/// it is the hole. A literal is not: a class a literal is of is the type the
/// literal takes, and is no hole.
pub(super) fn is_hole<'g, R>(read: &mut R, id: ClassId) -> bool
where
    R: Read<'g, Types>,
{
    if read.quotient(id).is_some() {
        return false;
    }
    let mut has_a_hole = false;
    let mut has_a_literal = false;
    for held in read.nodes(id) {
        match held.node {
            Node::Domain(TypeDomain::Hole) => has_a_hole = true,
            Node::Domain(domain) => has_a_literal |= domain.is_literal(),
            Node::Value(_) => {}
        }
    }
    has_a_hole && !has_a_literal
}

/// Whether `id` has no value and a literal is of its class.
pub(super) fn is_literal<'g, R>(read: &mut R, id: ClassId) -> bool
where
    R: Read<'g, Types>,
{
    read.quotient(id).is_none()
        && read
            .nodes(id)
            .any(|held| matches!(held.node, Node::Domain(domain) if domain.is_literal()))
}

/// Whether `id` is never: it was found to be, or it has no value and never
/// is of its class, so that it is unless something else comes into it.
pub(super) fn is_never<'g, R>(read: &mut R, id: ClassId) -> bool
where
    R: Read<'g, Types>,
{
    match read.quotient(id) {
        Some((value, _)) => value.constructor() == Some(Constructor::Never),
        None => read
            .nodes(id)
            .any(|held| matches!(held.node, Node::Domain(TypeDomain::Never))),
    }
}

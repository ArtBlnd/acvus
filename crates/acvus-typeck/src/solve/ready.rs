//! Whether what a vertex reads at a level has all arrived.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided*, or it
//!   has *taken a value*.
//! - A *relation* between two vertices, its *ends*, *brings* a kind set to
//!   each. A relation is *trivial* when its two ends have become one vertex
//!   of which it asks nothing.
//! - A *level* is a number. Every kind is *read at* one level or at none,
//!   as the domain declares. A vertex *reads a relation at*
//!   the lowest level at which a kind the relation brings to it is read, and
//!   does not read the relation when there is none.
//! - For every vertex there is a kind set of what may still be brought to
//!   it.
//! - Every undecided vertex is *at* a level. It starts at level 0.
//!
//! # Operations
//!
//! - `relations_read` lists the relations a vertex reads at a level or a
//!   lower one, each with the end the vertex is at and the vertex at the
//!   other end. It leaves out the trivial ones.
//! - `readiness` says, of an undecided vertex and a level, one of two
//!   things.
//! - `Levels` keeps the level every vertex is at.
//!
//! # What `readiness` says
//!
//! The first line that applies decides. "Below" means at the level asked
//! about or a lower one.
//!
//! | What is the case                                                   | Answer  |
//! |--------------------------------------------------------------------|---------|
//! | a kind read below may still be brought to the vertex               | not yet |
//! | a relation it reads below has an undecided vertex at its other end | not yet |
//! | otherwise                                                          | inputs  |
//!
//! With `inputs` it gives, for every relation the vertex reads below: the
//! relation, the end the vertex is at, and the value at the other end.
//!
//! A trivial relation is not read: it asks nothing of the vertex. A
//! relation whose two ends are this one vertex and that is not trivial is
//! read like any other; its other end is this vertex, which is undecided,
//! so the answer is "not yet".
//!
//! # What holds
//!
//! 1. `relations_read` and `readiness` change nothing.
//! 2. When `readiness` answers "inputs", every relation the vertex reads
//!    below has a decided vertex at its other end, and nothing of a kind
//!    read below may still be brought to the vertex.
//! 3. There is no third answer: nothing a vertex reads can have failed, so
//!    a vertex whose inputs have arrived is always given to the domain.
//! 4. A level kept by `Levels` changes only when it is set.
//!
//! # Panics
//!
//! `readiness` panics when the second line of the table applies and the
//! first does not. What a relation brings to a vertex is pending there while
//! the vertex at its other end is undecided, so the first line applies
//! wherever the second does.

use crate::declared::read_below;
use crate::domain::{Domain, End, Input, Relation};
use crate::graph::store::{Life, RelationId, Store, Vertex};
use acvus_utils::LocalIdOps;

/// One relation a vertex reads: the relation, the end of it the vertex is at,
/// and the vertex at its other end.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Read {
    pub relation: RelationId,
    pub end: End,
    pub other: Vertex,
}

/// The relations `vertex` reads at `level` or a lower one, but for the
/// trivial ones.
pub fn relations_read<D>(store: &Store<D>, vertex: Vertex, level: usize) -> Vec<Read>
where
    D: Domain,
{
    let vertex = store.named(vertex);
    let mut read = Vec::new();
    for (relation, end) in store.relations_of(vertex) {
        let label: Relation<D::Label> = store.relation(relation);
        if !read_below::<D>(D::brings(label, end), level) {
            continue;
        }
        if store.life(relation) == Life::Trivial {
            continue;
        }
        let (source, target) = store.ends(relation);
        let other = store.named(match end {
            End::Source => target,
            End::Target => source,
        });
        read.push(Read {
            relation,
            end,
            other,
        });
    }
    read
}

pub enum Ready<'a, D>
where
    D: Domain,
{
    NotYet,
    /// Every relation the vertex reads: the relation, the end the vertex is
    /// at, and the value at the other end.
    Inputs(Vec<Input<'a, D>>),
}

/// What is the case of the undecided vertex `vertex` at `level`.
pub fn readiness<D>(store: &Store<D>, vertex: Vertex, level: usize) -> Ready<'_, D>
where
    D: Domain,
{
    let vertex = store.named(vertex);
    if read_below::<D>(store.pending(vertex), level) {
        return Ready::NotYet;
    }
    let mut inputs = Vec::new();
    for Read {
        relation,
        end,
        other,
    } in relations_read(store, vertex, level)
    {
        let Some(entry) = store.decision(other) else {
            panic!(
                "what a relation brings to a vertex is pending there while its other end is undecided"
            );
        };
        inputs.push(Input {
            relation: store.relation(relation),
            end,
            value: store.value(entry),
        });
    }
    Ready::Inputs(inputs)
}

/// The level every vertex is at.
#[derive(Default)]
pub struct Levels {
    /// By the index of the vertex; a vertex beyond the end is at 0.
    levels: Vec<usize>,
}

impl Levels {
    pub fn new() -> Self {
        Self::default()
    }

    /// The level `vertex` is at.
    pub fn at(&self, vertex: Vertex) -> usize {
        self.levels.get(vertex.to_raw()).copied().unwrap_or(0)
    }

    /// Puts `vertex` at `level`.
    pub fn set(&mut self, vertex: Vertex, level: usize) {
        let index = vertex.to_raw();
        if self.levels.len() <= index {
            self.levels.resize(index + 1, 0);
        }
        self.levels[index] = level;
    }
}

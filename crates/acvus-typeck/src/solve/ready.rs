//! Whether what a vertex reads at a level has all arrived.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided*,
//!   or it has *taken a value*, or it was *refused*.
//! - A *relation* between two vertices, its *ends*, *brings* a kind set to
//!   each. A relation is *dropped* when it will never be handed down.
//! - A *level* is a number. Every kind is *read at* one level or at none,
//!   as the domain declares. A vertex *reads a relation at*
//!   the lowest level at which a kind the relation brings to it is read, and
//!   does not read the relation when there is none.
//! - For every vertex there is a kind set of what may still be brought to
//!   it, and a kind set of what rules that failed would have brought to it.
//! - Every undecided vertex is *at* a level. It starts at level 0.
//!
//! # Operations
//!
//! - `relations_read` lists the relations a vertex reads at a level or a lower one,
//!   each with the end the vertex is at and the vertex at the other
//!   end. It leaves out a dropped relation whose two ends are that one vertex.
//! - `readiness` says, of an undecided vertex and a level, one of three things.
//! - `Levels` keeps the level every vertex is at.
//!
//! # What `readiness` says
//!
//! The first line that applies decides. "Below" means at the level asked
//! about or a lower one.
//!
//! | What is the case                                                                 | Answer   |
//! |----------------------------------------------------------------------------------|----------|
//! | a kind read below may still be brought to the vertex                             | not yet  |
//! | a relation it reads below, not dropped, has an undecided vertex at its other end | not yet  |
//! | a rule that failed would have brought it a kind read below                       | absorbed |
//! | a relation it reads below has a refused vertex at its other end                  | absorbed |
//! | a relation it reads below was dropped                                            | absorbed |
//! | otherwise                                                                        | inputs   |
//!
//! With `inputs` it gives, for every relation the vertex reads below: the
//! relation, the end the vertex is at, and the value at the other end; and
//! the origins those relations were recorded with.
//!
//! A dropped relation whose two ends are this one vertex is not read: it
//! asked nothing of the vertex. A relation whose two ends are this one
//! vertex and that was not dropped is read like any other; its other end
//! is this vertex, which is undecided, so the answer is "not yet".
//!
//! # What holds
//!
//! 1. `relations_read` and `readiness` change nothing.
//! 2. When `readiness` answers anything but "not yet", every relation the vertex
//!    reads below has a decided vertex at its other end or was dropped,
//!    and nothing of a kind read below may still be brought to the vertex.
//! 3. A level kept by `Levels` changes only when it is set.

use crate::declared::read_below;
use crate::domain::{Domain, End, Input, Relation};
use crate::graph::store::{Decision, Life, RelationId, Store, Vertex};
use acvus_utils::LocalIdOps;

/// One relation a vertex reads: the relation, the end of it the vertex is at,
/// and the vertex at its other end.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Read {
    pub relation: RelationId,
    pub end: End,
    pub other: Vertex,
}

/// The relations `vertex` reads at `level` or a lower one, but for a dropped
/// relation whose two ends are `vertex`.
pub fn relations_read<D>(store: &Store<D>, vertex: Vertex, level: usize) -> Vec<Read>
where
    D: Domain,
{
    let vertex = store.named(vertex);
    let mut read = Vec::new();
    for (relation, end) in store.relations_of(vertex) {
        let label: Relation<D::Label> = store.relation(relation).relation;
        if !read_below::<D>(D::brings(label, end), level) {
            continue;
        }
        let (source, target) = store.ends(relation);
        let other = store.named(match end {
            End::Source => target,
            End::Target => source,
        });
        if other == vertex && store.life(relation) == Life::Dropped {
            continue;
        }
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
    /// Something the vertex reads failed: it is to be refused, and no
    /// refusal is to be met for it.
    Absorbed,
    Inputs {
        inputs: Vec<Input<'a, D>>,
        origins: Vec<D::Origin>,
    },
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
    let mut absorbed = read_below::<D>(store.failed(vertex), level);
    let (mut inputs, mut origins) = (Vec::new(), Vec::new());
    for Read {
        relation,
        end,
        other,
    } in relations_read(store, vertex, level)
    {
        let recorded = store.relation(relation);
        let label: Relation<D::Label> = recorded.relation;
        let dropped = store.life(relation) == Life::Dropped;
        match store.decision(other) {
            None if !dropped => return Ready::NotYet,
            None | Some(Decision::Refused) => absorbed = true,
            Some(Decision::Value(_)) if dropped => absorbed = true,
            Some(Decision::Value(entry)) => {
                inputs.push(Input {
                    relation: label,
                    end,
                    value: store.value(entry),
                });
                origins.push(recorded.origin);
            }
        }
    }
    if absorbed {
        Ready::Absorbed
    } else {
        Ready::Inputs { inputs, origins }
    }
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

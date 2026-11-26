//! A cycle for which what is recorded has no answer.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. A value has *parts*, each a
//!   vertex. A *relation* is recorded between two vertices. A *rule* is
//!   kept until it fires. A *class* is the vertices whose shared
//!   constructors are kept as one.
//! - A cycle is *through a part* when the value of a vertex on it would
//!   come from a value of which that vertex is, at some depth, a part: the
//!   value would hold itself.
//! - A cycle is *through a wait* when no vertex on it can be decided, no
//!   shared constructor on it can become known, and no rule on it can fire,
//!   before another of them is, does or has.
//!
//! No values can be given to the vertices on either: the first would have
//! no end to its parts, and the second has no first of its vertices to
//! decide. So the solve stops where one is found, and says which.
//!
//! This module keeps nothing and does nothing. It names what such a cycle
//! is made of, for the one who is told of it.

use crate::graph::store::{RelationId, RuleId, Vertex};

/// What makes a cycle one for which there is no answer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Through {
    Part,
    Wait,
}

/// A cycle for which there is no answer: what is on it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Cycle {
    pub through: Through,
    /// The vertices on it, each under the key every record keeps it under,
    /// in increasing order of key.
    pub vertices: Vec<Vertex>,
    /// The classes whose shared constructor is on it, each by the key it is
    /// kept under, in increasing order of key.
    pub classes: Vec<Vertex>,
    /// The rules on it, in increasing order of key.
    pub rules: Vec<RuleId>,
    /// The relations on it, in increasing order of key.
    pub relations: Vec<RelationId>,
}

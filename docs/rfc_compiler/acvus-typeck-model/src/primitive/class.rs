//! Equivalence classes.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use super::domain::Domain;
use super::scope::Scopes;
use super::ty::{PartKey, Shape};
use super::{ClassId, ItemId, ScopeId};

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Class {
    /// Where two classes are merged, the outer of their scopes.
    pub scope: ScopeId,
    pub state: State,
    /// Every connection that made this class of the classes it was: the two ids
    /// connected, as they were given, and the item it went by. Where two classes
    /// are merged, those of both. Nothing is taken out, and no rule reads it: it
    /// is kept to say, of a refusal, what made the classes meet.
    pub connections: Connections,
}

/// Connections, each the two ids connected and the item it went by.
pub type Connections = BTreeSet<(ClassId, ClassId, ItemId)>;

/// A class is undecided, holding what has been recorded on it, or decided,
/// holding its shape alone.
///
/// A decided class never changes: a constraint that reaches it afterwards is
/// checked against its shape at once and is not kept.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum State {
    Undecided(Undecided),
    Decided(Decided),
}

/// What has been recorded on an undecided class, each with what recorded it.
/// Deciding the class consumes them.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Undecided {
    /// The parts projections have named, each waiting for the class's head.
    /// They give the class no head by themselves. A name has one class, however many
    /// projections name it on either side.
    pub parts: BTreeMap<PartKey, Part>,
    /// Every domain registered. Their intersection is computed.
    pub domains: BTreeSet<(Domain, ItemId)>,
}

/// Constraints, each with the item that recorded it.
///
/// A constraint keeps the ids it was recorded with: they may name classes since
/// merged into others, and both may name one class, as a class can be its own
/// lower bound.
pub type Constraints<C> = BTreeSet<(C, ItemId)>;

/// How a part came to be named on a class.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Side {
    /// A projection writes into it.
    Lower,
    /// A projection reads it.
    Upper,
}

/// A part of an undecided class, and the items that named it.
///
/// A part is added only together with the item that names it, so `lower` and
/// `upper` are never both empty.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Part {
    pub class: ClassId,
    /// Items that named the part as a lower bound: a write into it.
    pub lower: BTreeSet<ItemId>,
    /// Items that named the part as an upper bound: a read of it.
    pub upper: BTreeSet<ItemId>,
}

/// A decided class: its constructor and members, and a class at each part.
///
/// A part is a class of its own, decided or not, so a decided class may hold
/// undecided ones: a signature's hole is an undecided class its decided
/// classes hold as a part.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Decided {
    pub shape: Shape<ClassId>,
    /// The items that decided it, for a refusal to name.
    pub by: BTreeSet<ItemId>,
    pub origin: Origin,
}

/// Where a decided class's head comes from. It outlasts the decision, so
/// a hole once decided stays apart from what a declaration writes. An undecided
/// class is free, so only a decided class holds this.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum Origin {
    /// Solving or the text decided it. A part that corresponds to it is
    /// unified with it.
    Free,
    /// A declaration or the host writes it. It never changes, so a part that
    /// corresponds to it is compared with it.
    External,
}

/// What [`Class::merge`] returns besides the merged class.
#[must_use = "whoever merged two classes merges the pairs and takes in the rest"]
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Merged {
    /// Pairs of classes that are one type because the merged classes are.
    pub pairs: Vec<(ClassId, ClassId)>,
    /// The domains of the undecided class, where the other class is decided.
    pub pending: BTreeSet<(Domain, ItemId)>,
    /// The parts of the undecided class whose key the shape of the decided
    /// class does not have, each with its key.
    pub unplaced: Vec<(PartKey, Part)>,
}

impl State {
    pub fn is_decided(&self) -> bool {
        matches!(self, State::Decided(_))
    }

    pub fn is_external(&self) -> bool {
        matches!(
            self,
            State::Decided(Decided {
                origin: Origin::External,
                ..
            })
        )
    }

    /// The class of the part `key` names, where the state has one: the
    /// shape's place for it, or the class the bounds of an undecided class
    /// have named it by.
    pub fn part(&self, key: &PartKey) -> Option<ClassId> {
        match self {
            State::Undecided(undecided) => undecided.parts.get(key).map(|part| part.class),
            State::Decided(decided) => decided.shape.part(key).copied(),
        }
    }

    /// The class of every part, with the key that names it.
    pub fn parts(&self) -> Vec<(PartKey, ClassId)> {
        match self {
            State::Undecided(undecided) => undecided.parts.iter().map(|(key, part)| (key.clone(), part.class)).collect(),
            State::Decided(decided) => decided.shape.parts().into_iter().map(|(key, class)| (key, *class)).collect(),
        }
    }
}

impl Class {
    pub fn map<F>(self, mut f: F) -> Self
    where
        F: FnMut(ClassId) -> ClassId,
    {
        let state = match self.state {
            State::Decided(decided) => State::Decided(Decided {
                shape: decided.shape.map(|class| f(*class)),
                ..decided
            }),
            State::Undecided(undecided) => State::Undecided(Undecided {
                parts: undecided
                    .parts
                    .into_iter()
                    .map(|(key, part)| (key, Part { class: f(part.class), ..part }))
                    .collect(),
                ..undecided
            }),
        };
        Class {
            state,
            connections: self.connections.into_iter().map(|(a, b, at)| (f(a), f(b), at)).collect(),
            ..self
        }
    }

    /// Merges `self` and `other`, two classes that are one type, into one class.
    ///
    /// The scope of the result is the innermost scope that contains the scopes of
    /// both, and its connections are those of both.
    ///
    /// | `self` and `other` | State of the result | `pairs` |
    /// |---|---|---|
    /// | both undecided | undecided, with the parts and the domains of both | for each part key both have, the two classes of that part |
    /// | both decided | decided, with the shape of `self`, the `by` of both, and the origin `External` where either has it | the two classes at each part of the two shapes |
    /// | one undecided, one decided | the state of the decided one | for each part of the undecided one whose key the shape has, the class the shape has at that key and the class of the part |
    ///
    /// The two classes of each pair are one type because `self` and `other` are.
    /// This function merges `self` and `other` only, and returns the pairs.
    ///
    /// A decided class has no parts by key and no domains. Where one class is
    /// undecided and the other decided, the domains of the undecided one are
    /// returned as `pending`, and its parts whose key the shape does not have are
    /// returned as `unplaced`.
    ///
    /// # Panics
    ///
    /// Panics where both are decided and their shapes differ in constructor or
    /// members ([`Shape::eq_ignore_parts`]). Such classes are not one type, so
    /// the caller must not merge them.
    pub fn merge(self, other: Self, scopes: &Scopes) -> (Self, Merged) {
        let scope = scopes.outer(self.scope, other.scope);
        let mut connections = self.connections;
        connections.extend(other.connections);
        let mut pairs = Vec::new();
        let mut pending = BTreeSet::new();
        let mut unplaced = Vec::new();
        let state = match (self.state, other.state) {
            (State::Undecided(mut mine), State::Undecided(theirs)) => {
                for (key, part) in theirs.parts {
                    match mine.parts.entry(key) {
                        Entry::Vacant(vacant) => {
                            vacant.insert(part);
                        }
                        Entry::Occupied(mut occupied) => {
                            let of_mine = occupied.get_mut();
                            pairs.push((of_mine.class, part.class));
                            of_mine.lower.extend(part.lower);
                            of_mine.upper.extend(part.upper);
                        }
                    }
                }
                mine.domains.extend(theirs.domains);
                State::Undecided(mine)
            }
            (State::Decided(mine), State::Decided(theirs)) => {
                assert!(
                    mine.shape.eq_ignore_parts(&theirs.shape),
                    "two decided classes whose shapes differ in constructor or members are merged: {:?} and {:?}",
                    mine.shape,
                    theirs.shape,
                );
                for ((_, of_mine), (_, of_theirs)) in mine.shape.parts().into_iter().zip(theirs.shape.parts()) {
                    pairs.push((*of_mine, *of_theirs));
                }
                let mut by = mine.by;
                by.extend(theirs.by);
                State::Decided(Decided {
                    shape: mine.shape,
                    by,
                    // `Origin` orders `Free` before `External`, so the greater
                    // is `External` where either is.
                    origin: mine.origin.max(theirs.origin),
                })
            }
            (State::Undecided(undecided), State::Decided(decided))
            | (State::Decided(decided), State::Undecided(undecided)) => {
                for (key, part) in undecided.parts {
                    match decided.shape.part(&key) {
                        Some(&in_shape) => pairs.push((in_shape, part.class)),
                        None => unplaced.push((key, part)),
                    }
                }
                pending = undecided.domains;
                State::Decided(decided)
            }
        };
        // The two classes may have a part in common, and one class is no pair.
        pairs.retain(|(of_mine, of_theirs)| of_mine != of_theirs);
        let class = Class {
            scope,
            state,
            connections,
        };
        let merged = Merged {
            pairs,
            pending,
            unplaced,
        };
        (class, merged)
    }
}

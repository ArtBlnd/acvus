//! The graph the classes of a program are: what lies between two classes, which
//! shapes of it make classes one, and what a class waits on.
//!
//! Each relation, law and path is here by the definition or the obligation of
//! `docs/transparency-constraint-type-system.md` it names, and nothing is here
//! by none.

use std::collections::BTreeMap;

use crate::primitive::class::{Decision, Items, Record};
use crate::primitive::ty::PartKey;
use crate::store::classes::{Class, Join, Law, Step, Toward};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Relation {
    /// From a class to its part of the key (*Equivalence classes*, "parts" and
    /// "structural constraints").
    Part,
    /// From a class to a class it is a lower bound of (O1, and O2 where the
    /// parameter is a hole).
    Enter,
}

impl Join for Items {
    fn join(&mut self, other: Self) {
        self.extend(other);
    }
}

/// Holds every key of both, each with what registered it in either.
fn unite<K>(into: &mut BTreeMap<K, Items>, from: BTreeMap<K, Items>)
where
    K: Ord,
{
    for (key, items) in from {
        into.entry(key).or_default().join(items);
    }
}

impl Join for Record {
    fn join(&mut self, other: Self) {
        unite(&mut self.written, other.written);
        unite(&mut self.domains, other.domains);
    }
}

impl Join for Decision {
    fn join(&mut self, other: Self) {
        unite(&mut self.heads, other.heads);
        unite(&mut self.refused, other.refused);
    }
}

impl Class for Record {
    type Decision = Decision;
    type Relation = Relation;
    /// The key of a part, and none between a class and one it enters.
    type Key = Option<PartKey>;
    type Label = Items;

    const WAITS: &'static [&'static [Step<Relation>]] = &[
        // A part waits on the class that has it. Deciding that class makes the
        // part one type with the corresponding part of each of its lower bounds
        // (*Lower bounds*, O9), and so may add to what enters the part.
        &[Step {
            relation: Relation::Part,
            toward: Toward::Source,
        }],
        // A class waits on its lower bounds: its head is the join of the heads
        // they give (O6, O18).
        &[Step {
            relation: Relation::Enter,
            toward: Toward::Source,
        }],
        // And on the classes it is a lower bound of: where nothing enters it,
        // they give it its head (O17, O19).
        &[Step {
            relation: Relation::Enter,
            toward: Toward::Target,
        }],
    ];

    fn law(relation: Relation) -> Law {
        match relation {
            // Two types are equal when their parts are (*Types*), so a class has
            // one part of one key.
            Relation::Part => Law {
                edge: false,
                key: true,
                cycle: false,
            },
            // Classes that enter one another are one class (O6).
            Relation::Enter => Law {
                edge: false,
                key: false,
                cycle: true,
            },
        }
    }
}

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
    ///
    /// A part of a class is a part of each class it is a lower bound of: each
    /// part of a lower bound is one type with the corresponding part of the
    /// class (*Lower bounds*, O9), and the join of heads keeps every part of
    /// each (*Joins*). So which classes are one by their parts is told by what
    /// is recorded, before any head is decided.
    Part,
    /// From a class to a class it is a lower bound of (O1, and O2 where the
    /// parameter is a hole).
    Enter,
    /// From a projection to its operand: the class whose head tells what the
    /// projection is of (*Adjustments*).
    Reads,
    /// From a projection to the class of the part it names (*Structural
    /// constraints*, `τ`).
    Gives,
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
        unite(&mut self.required, other.required);
        unite(&mut self.projections, other.projections);
    }
}

impl Join for Decision {
    fn join(&mut self, other: Self) {
        unite(&mut self.heads, other.heads);
        unite(&mut self.refused, other.refused);
        unite(&mut self.coerced, other.coerced);
        // A projection takes its adjustments once, so the two are the same
        // wherever both have them.
        for (at, adjustments) in other.adjusted {
            self.adjusted.entry(at).or_insert(adjustments);
        }
    }
}

impl Class for Record {
    type Decision = Decision;
    type Relation = Relation;
    /// The key of a part, and none between a class and one it enters.
    type Key = Option<PartKey>;
    type Label = Items;

    const WAITS: &'static [&'static [Step<Relation>]] = &[
        // A part waits on the class that has it. A class that takes its head
        // from its upper bounds (O19) has its parts only once it is decided,
        // and they are then one with the parts of each class it enters: so what
        // enters a part is told only once the class that has it, and the
        // classes that one waits on, are decided.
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
        // A projection waits on its operand: what it is of is told by the
        // operand's head (*Adjustments*).
        &[Step {
            relation: Relation::Reads,
            toward: Toward::Target,
        }],
        // The class a projection names waits on the projection: only then is
        // it the part of a class, and one with the part that class has.
        &[Step {
            relation: Relation::Gives,
            toward: Toward::Source,
        }],
        // A part of the operand waits on the projection, which may name it.
        &[
            Step {
                relation: Relation::Part,
                toward: Toward::Source,
            },
            Step {
                relation: Relation::Reads,
                toward: Toward::Source,
            },
        ],
        // And so does a part of the operand's target, which the projection is
        // of where the operand is a reference.
        &[
            Step {
                relation: Relation::Part,
                toward: Toward::Source,
            },
            Step {
                relation: Relation::Part,
                toward: Toward::Source,
            },
            Step {
                relation: Relation::Reads,
                toward: Toward::Source,
            },
        ],
    ];

    fn law(relation: Relation) -> Law<Relation> {
        match relation {
            // Two types are equal when their parts are (*Types*), so a class has
            // one part of one key.
            Relation::Part => Law {
                edge: false,
                key: true,
                cycle: false,
                along: &[Relation::Enter],
            },
            // Classes that enter one another are one class (O6).
            Relation::Enter => Law {
                edge: false,
                key: false,
                cycle: true,
                along: &[],
            },
            // A projection makes no classes one by what it reads or names.
            Relation::Reads | Relation::Gives => Law {
                edge: false,
                key: false,
                cycle: false,
                along: &[],
            },
        }
    }
}

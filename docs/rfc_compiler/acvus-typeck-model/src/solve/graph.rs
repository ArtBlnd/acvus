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
    /// From a class to what tells whether its values are owned or borrowed.
    ///
    /// A value that enters a class is held as the class is: nothing but the
    /// reborrow changes a reference within a class (O10), and the reborrow
    /// leaves it a reference. So the classes that enter one another have one
    /// such thing.
    Holding,
    /// From a projection or a lend to its operand.
    Of,
    /// From a projection or a lend to what tells whether its operand is
    /// borrowed: that tells what the projection or the lend is of
    /// (*Adjustments*, O23).
    Reads,
    /// From a projection to the class of the part it names (*Structural
    /// constraints*, `τ`), and from a lend to the class of the reference it
    /// gives.
    Gives,
}

const fn step(relation: Relation, toward: Toward) -> Step<Relation> {
    Step { relation, toward }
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
        unite(&mut self.lends, other.lends);
        unite(&mut self.held, other.held);
    }
}

impl Join for Decision {
    fn join(&mut self, other: Self) {
        unite(&mut self.heads, other.heads);
        unite(&mut self.refused, other.refused);
        unite(&mut self.coerced, other.coerced);
        unite(&mut self.held, other.held);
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
        &[step(Relation::Part, Toward::Source)],
        // A class waits on its lower bounds: its head is the join of the heads
        // they give (O6, O18).
        &[step(Relation::Enter, Toward::Source)],
        // And on the classes it is a lower bound of: where nothing enters it,
        // they give it its head (O17, O19).
        &[step(Relation::Enter, Toward::Target)],
        // A projection or a lend waits on what tells whether its operand is
        // borrowed (*Adjustments*, O23). It waits on no head.
        &[step(Relation::Reads, Toward::Target)],
        // The class a projection or a lend gives waits on it: only then is it
        // the part of a class, or written a reference.
        &[step(Relation::Gives, Toward::Source)],
        // The operand waits on it: a lend makes the operand, or its target, the
        // target of a reference, and one with the other targets of the classes
        // that reference enters.
        &[step(Relation::Of, Toward::Source)],
        // A part of the operand waits on it, as a projection may name that part,
        // and so does a part of the operand's target.
        &[step(Relation::Part, Toward::Source), step(Relation::Of, Toward::Source)],
        &[
            step(Relation::Part, Toward::Source),
            step(Relation::Part, Toward::Source),
            step(Relation::Of, Toward::Source),
        ],
        // Whether a class is borrowed is told once the class is one with every
        // class it is to be one with: so what tells it waits on what the class
        // waits on to be that. A class is made one with another by what gives
        // it, by the class it is a part of, and by what a part of that class
        // waits on.
        &[step(Relation::Holding, Toward::Source), step(Relation::Gives, Toward::Source)],
        &[step(Relation::Holding, Toward::Source), step(Relation::Part, Toward::Source)],
        &[
            step(Relation::Holding, Toward::Source),
            step(Relation::Part, Toward::Source),
            step(Relation::Of, Toward::Source),
        ],
        &[
            step(Relation::Holding, Toward::Source),
            step(Relation::Part, Toward::Source),
            step(Relation::Part, Toward::Source),
            step(Relation::Of, Toward::Source),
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
            // The classes that enter one another are held alike, so what tells
            // it of one tells it of the other.
            Relation::Holding => Law {
                edge: false,
                key: true,
                cycle: false,
                along: &[Relation::Enter],
            },
            // A projection or a lend makes no classes one by what it is of,
            // reads or gives.
            Relation::Of | Relation::Reads | Relation::Gives => Law {
                edge: false,
                key: false,
                cycle: false,
                along: &[],
            },
        }
    }
}

//! The graph the classes of a program are: what lies between two classes, which
//! shapes of it make classes one, and what a class waits on.
//!
//! Each relation, law and path is here by the definition or the obligation of
//! `docs/transparency-constraint-type-system.md` it names, and nothing is here
//! by none.

use std::collections::BTreeMap;

use crate::primitive::class::{Constraints, Decision, Items, Kind, Record};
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
    /// From a projection, a lend or a call on a receiver to its operand, or
    /// its receiver. The operand waits on it.
    Of,
    /// From what is decided by another node's decision to that node, which it
    /// waits on: from a projection, a lend or a call on a receiver to what
    /// tells whether its operand is borrowed (*Adjustments*, O23); from a type
    /// given to the class it is given, and to that class's target, by the key
    /// `Target`, where its class node reaches it; and from a call that takes
    /// its adjustment to its receiver, and its receiver's target likewise.
    Reads,
    /// From a projection to the class of the part it names (*Structural
    /// constraints*, `τ`), from a lend to the class of the reference it gives,
    /// and from a call on a receiver to the class of its result. That class
    /// waits on it.
    Gives,
    /// From a class to a type given it as an upper bound (*Upper bounds*, "the
    /// types given a class"): the type a boundary's class is passed to (O2),
    /// the external part that corresponds to a part (O9), and, of the target
    /// of a reference passed to a reference, the target of that one, as the
    /// class node of a reference reaches its target's constructor.
    ///
    /// It makes no classes one: what a signature writes stays as it is
    /// written, and no part of it is one with a part of the program by this.
    Given,
    /// Between two classes that are one type: a part and the free part that
    /// corresponds to it (O9).
    Same,
    /// From the class of `e as _` to the class of `e`: the first is a lower
    /// bound of the second, and their parts are not one class but related the
    /// same way, at every depth (`ANSWERS.md`, `as _`).
    As,
    /// From what tells whether a class is borrowed to what tells it of a type
    /// given that class: where nothing tells it of the class, the class is held
    /// as the type is, since it takes the type as it is given.
    Like,
    /// From a type given to the class whose parts correspond to the type's
    /// once it is reached, and to the external class whose parts those are.
    /// Also from a call on a receiver to the class whose parts lie below the
    /// receiver's class node: the receiver, or its target where it is a
    /// reference.
    Changes,
    To,
    /// From a use of several candidates to the boundary's class of each
    /// argument, by the place of its parameter, and to the target of that
    /// class, which its class node reaches where it is a reference.
    Passes,
    PassesTarget,
    /// From such a use to the class its common part has at each parameter and
    /// at the result (O14).
    Common,
    /// From such a use to each class its common part puts where the candidates
    /// differ, by the place of that class among them (*Common part*).
    Open,
    /// From such a use to each class that stands where its candidates differ:
    /// the class the common part puts there, and each part of an argument that
    /// corresponds to it, by the place of the difference. The head such a class
    /// is decided as is what a candidate writes there, or the candidate is not
    /// the use (O15).
    Fills,
    /// From a call on a receiver to each argument besides the receiver, by the
    /// place of its parameter. The call waits on none of them: its adjustment
    /// is taken by the receiver alone (*Adjustments*).
    Argument,
    /// From a call on a receiver that takes its adjustment to the receiver,
    /// whose class node it is taken by. Nothing waits by it.
    Receiver,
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

/// Holds every key of both. One node records what an item takes, calls or
/// chooses, once, so the two agree wherever both hold a key: where they do not,
/// the lesser is held, whichever is joined into which.
fn lesser<K, V>(into: &mut BTreeMap<K, V>, from: BTreeMap<K, V>)
where
    K: Ord,
    V: Ord,
{
    for (key, value) in from {
        match into.entry(key) {
            std::collections::btree_map::Entry::Vacant(free) => {
                free.insert(value);
            }
            std::collections::btree_map::Entry::Occupied(mut held) => {
                if value < *held.get() {
                    held.insert(value);
                }
            }
        }
    }
}

/// What is recorded once of a node no law makes one with another: the two are
/// the same wherever a node is recorded twice.
fn same<T>(held: &T, other: &T, of: &str)
where
    T: PartialEq + std::fmt::Debug,
{
    assert!(held == other, "{of} is recorded once: {held:?} is no {other:?}");
}

impl Join for Constraints {
    fn join(&mut self, other: Self) {
        unite(&mut self.written, other.written);
        unite(&mut self.given, other.given);
        unite(&mut self.domains, other.domains);
        unite(&mut self.required, other.required);
        self.unresolved.join(other.unresolved);
    }
}

impl Join for Record {
    /// # Panics
    ///
    /// Panics where the two are of two kinds: a node is made one only with
    /// nodes of its kind.
    fn join(&mut self, other: Self) {
        match (&mut *self, other) {
            (_, Record::Nothing) => {}
            (Record::Nothing, other) => *self = other,
            (Record::Class(held), Record::Class(other)) => held.join(other),
            (Record::Holding(held), Record::Holding(other)) => unite(held, other),
            (Record::Offer(held), Record::Offer(other)) => unite(held, other),
            (Record::Projection { key, by }, Record::Projection { key: other, by: of_other }) => {
                same(key, &other, "the key of a projection");
                by.join(of_other);
            }
            (Record::Lend { mutability, by }, Record::Lend { mutability: other, by: of_other }) => {
                same(mutability, &other, "the mutability of a lend");
                by.join(of_other);
            }
            (Record::Given { reached, ty, by }, Record::Given { reached: other, ty: other_ty, by: of_other }) => {
                same(&(&*reached, &*ty), &(&other, &other_ty), "a type given");
                by.join(of_other);
            }
            (Record::Use { candidates, by }, Record::Use { candidates: other, by: of_other })
            | (Record::Call { candidates, by }, Record::Call { candidates: other, by: of_other }) => {
                same(candidates, &other, "the candidates of a use");
                by.join(of_other);
            }
            (Record::Taking { candidates, borrowed, by }, Record::Taking { candidates: other, borrowed: other_borrowed, by: of_other }) => {
                same(&(&*candidates, &*borrowed), &(&other, &other_borrowed), "a call that takes its adjustment");
                by.join(of_other);
            }
            (held, other) => panic!("nodes of two kinds are made one: {held:?} and {other:?}"),
        }
    }
}

impl Join for Decision {
    /// # Panics
    ///
    /// Panics where the two are of two kinds.
    fn join(&mut self, other: Self) {
        unite(&mut self.refused, other.refused);
        match (&mut self.kind, other.kind) {
            (Kind::Class { heads, coerced }, Kind::Class { heads: other, coerced: other_coerced }) => {
                unite(heads, other);
                unite(coerced, other_coerced);
            }
            (Kind::Holding { held }, Kind::Holding { held: other }) => unite(held, other),
            (Kind::Offer { heads }, Kind::Offer { heads: other }) => unite(heads, other),
            (Kind::Given { coerced, called }, Kind::Given { coerced: other, called: other_called }) => {
                unite(coerced, other);
                lesser(called, other_called);
            }
            (Kind::Use { chose }, Kind::Use { chose: other }) => lesser(chose, other),
            (Kind::Projection { adjusted }, Kind::Projection { adjusted: other }) | (Kind::Taking { adjusted }, Kind::Taking { adjusted: other }) => {
                lesser(adjusted, other);
            }
            (Kind::Lend, Kind::Lend) | (Kind::Call, Kind::Call) => {}
            (held, other) => panic!("nodes of two kinds are made one: {held:?} and {other:?}"),
        }
    }
}

impl Class for Record {
    type Decision = Decision;
    type Relation = Relation;
    /// The key of a part. Also what tells the edges of one node apart where
    /// they are of no part: `Target` for what is read of a target, and the
    /// place of a parameter, of the result or of a difference for the edges of
    /// a use. None where one edge of the relation leaves a node, or the edges
    /// need not be told apart.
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
        // What is decided by another node's decision waits on that node. A
        // projection or a lend reads what tells whether its operand is borrowed
        // (*Adjustments*, O23), and waits on no head. A type given reads the
        // class it is given, and a call that takes its adjustment its receiver.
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
        // A class waits on the types given it: where nothing enters it, it
        // takes its head from them (O19).
        &[step(Relation::Given, Toward::Target)],
        // The class of `e` waits on the class of `e as _`, a lower bound of it.
        // The class of `e as _` waits on nothing of `e`: it is decided by what
        // it is given alone.
        &[step(Relation::As, Toward::Source)],
        // A part of a class a type is given waits on that: it is then made one
        // with the free part that corresponds to it, or given the external one
        // (O9). So does a part of the type, which is that free part.
        &[step(Relation::Part, Toward::Source), step(Relation::Changes, Toward::Source)],
        &[step(Relation::Part, Toward::Source), step(Relation::To, Toward::Source)],
        // Whether a class nothing tells of is borrowed is told by the type
        // given it, and what tells it of a part waits as the part does.
        &[step(Relation::Like, Toward::Target)],
        &[
            step(Relation::Holding, Toward::Source),
            step(Relation::Part, Toward::Source),
            step(Relation::Changes, Toward::Source),
        ],
        &[
            step(Relation::Holding, Toward::Source),
            step(Relation::Part, Toward::Source),
            step(Relation::To, Toward::Source),
        ],
        // What a call on a receiver passes waits on the call: the call is
        // recorded as a use only once its adjustment is taken, and what the use
        // gives its arguments it gives only then. So do the parts below the
        // receiver's class node, as the parts below a type given do.
        &[step(Relation::Argument, Toward::Source)],
    ];

    const WATCHES: &'static [&'static [Step<Relation>]] = &[
        // A use is decided by what is decided of its arguments and its result
        // (O15): it watches the boundary's class of each argument and that
        // class's target, and each class that stands where its candidates
        // differ. It waits on none, as each may itself be decided by the use.
        &[step(Relation::Passes, Toward::Target)],
        &[step(Relation::PassesTarget, Toward::Target)],
        &[step(Relation::Fills, Toward::Target)],
        // A class the common part of a use puts where its candidates differ
        // joins what enters it only once the use is decided (O14, O18), and
        // takes a head from above before that where one is given (O17): so it
        // watches the use, and does not wait on it.
        &[step(Relation::Open, Toward::Source)],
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
            // it of one tells it of the other. The class of `e as _` is a lower
            // bound of the class of `e` as a class that enters it is.
            Relation::Holding => Law {
                edge: false,
                key: true,
                cycle: false,
                along: &[Relation::Enter, Relation::As],
            },
            // Two classes that are one type are one class.
            Relation::Same => Law {
                edge: true,
                key: false,
                cycle: false,
                along: &[],
            },
            // A projection or a lend makes no classes one by what it is of,
            // reads or gives, and a type given makes none one with it.
            Relation::Of
            | Relation::Reads
            | Relation::Gives
            | Relation::Given
            | Relation::As
            | Relation::Like
            | Relation::Changes
            | Relation::To
            | Relation::Passes
            | Relation::PassesTarget
            | Relation::Common
            | Relation::Open
            | Relation::Fills
            | Relation::Argument
            | Relation::Receiver => Law {
                edge: false,
                key: false,
                cycle: false,
                along: &[],
            },
        }
    }
}

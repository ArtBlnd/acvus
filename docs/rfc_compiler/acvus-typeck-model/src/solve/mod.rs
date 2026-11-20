//! Solving: the classes of a program recorded as a graph, and decided group by
//! group.
//!
//! Recording gives the classes what the text gives, on no condition of what is
//! decided (O18), and reads nothing back. Solving then takes what is due,
//! decides it by what was taken alone, and puts it back, until nothing is due.
//! What a decision gives the classes, it gives once it is put back: nothing is
//! decided of classes that are not closed.

mod change;
mod common;
mod graph;
mod group;
mod report;
#[cfg(test)]
mod tests;

use crate::primitive::{ItemId, Name};
use crate::primitive::adjustment::{Adjustments, Subtyping};
use std::collections::BTreeMap;

use crate::primitive::class::{Candidate, Head, Held, Items, Reached, Record};
use crate::primitive::domain::Domain;
use crate::primitive::id::Id;
use crate::primitive::ty::{Mutability, PartKey, Shape, Ty};
use crate::store::classes::{Classes, Node, Snapshot};

pub use change::Conversion;
pub use graph::Relation;
pub use report::Refusal;

/// A class, as a handle.
pub type Class = Node<Record>;

/// The parts of a type that solving writes out no deeper than: a type is a
/// finite term (*Types*), and a class that is a part of itself (O5) has none.
const DEPTH: usize = 64;

#[derive(Clone, Debug, Default)]
pub struct Solving {
    classes: Classes<Record>,
    /// The conversions declared (*Changes*).
    conversions: Vec<Conversion>,
    /// The uses of several candidates recorded, counted.
    uses: usize,
    /// Each hole of a class a common part puts where candidates differ, with
    /// what the use gives there until it is decided, the use, and the place of
    /// the difference among the use's.
    differing: BTreeMap<Name, (Class, Class, usize)>,
}

impl Solving {
    /// A class nothing is recorded of.
    pub fn class(&mut self) -> Class {
        self.classes.add()
    }

    /// The text writes a type into `class`, as a lower bound of it (*Lower
    /// bounds*): the constructor and members of `shape`, and a part of `class`
    /// at each key of `shape`. The part is the class `shape` gives there, and
    /// a class of its own where it gives none: a type has every part its
    /// constructor has (*Types*), whether or not the text names it, as `None`
    /// has a payload.
    pub fn writes(&mut self, class: Class, shape: &Shape<Option<Class>>, at: ItemId) {
        let head: Head = shape.map(|_| ());
        self.tells_of(class, &head, at);
        self.classes.join(
            class,
            Record {
                written: [(head, Items::from([at]))].into(),
                ..Record::default()
            },
        );
        for (key, part) in shape.parts() {
            let part = part.unwrap_or_else(|| self.classes.add());
            self.classes.relate(Relation::Part, class, Some(key), part, Items::from([at]));
        }
    }

    /// A literal with no suffix registers `domain` in `class` (*Domains*). A
    /// domain holds scalars alone, so its values are owned.
    pub fn registers(&mut self, class: Class, domain: Domain, at: ItemId) {
        self.tells(class, Held::Owned, at);
        self.classes.join(
            class,
            Record {
                domains: [(domain, Items::from([at]))].into(),
                ..Record::default()
            },
        );
    }

    /// `lower` is a lower bound of `upper`: it meets in it (O1), or is passed
    /// to a hole it is the class of (O2).
    pub fn enters(&mut self, lower: Class, upper: Class, at: ItemId) {
        self.classes.relate(Relation::Enter, lower, None, upper, Items::from([at]));
    }

    /// `*reference`: a Deref records the structural constraint "a reference to
    /// `τ`" on its operand, and names `τ` (*Structural constraints*, O7).
    pub fn derefs(&mut self, reference: Class, at: ItemId) -> Class {
        self.tells(reference, Held::Borrowed, at);
        let target = self.classes.add();
        self.part(reference, PartKey::Target, target, at);
        target
    }

    /// `&operand` or `&mut operand`: a lend gives a reference whose target is
    /// the operand's type with the references above it taken off, exclusive
    /// where `mutability` and every reference taken off are (O23). Whether
    /// there is one to take off is told by whether the operand is borrowed, so
    /// the lend is recorded once that is decided, by what records the text it
    /// then is: the reference written, of an owned operand, and the operand
    /// entering the reference, which is the reborrow (O10), of a borrowed one.
    pub fn lends(&mut self, mutability: Mutability, operand: Class, at: ItemId) -> Class {
        let lend = self.classes.add();
        self.classes.join(
            lend,
            Record {
                lends: [(mutability, Items::from([at]))].into(),
                ..Record::default()
            },
        );
        self.of(lend, operand, at)
    }

    /// `operand.f`, `operand.0`, `operand[i]`, or the payload a pattern names:
    /// a projection that is no Deref names the class `τ` of the part of `key`,
    /// and records its structural constraint on its operand's target where the
    /// operand is a reference, and on its operand otherwise (*Adjustments*).
    /// Which it is, is told by whether the operand is borrowed, so the
    /// constraint is recorded once that is decided. It is then recorded as the
    /// text that
    /// writes it out is: `(*operand).f` as a Deref and a projection of its
    /// target.
    pub fn projects(&mut self, operand: Class, key: PartKey, at: ItemId) -> Class {
        assert!(key != PartKey::Target, "a Deref is recorded as it is written, and takes no adjustment");
        let projection = self.classes.add();
        self.classes.join(
            projection,
            Record {
                projections: [(key, Items::from([at]))].into(),
                ..Record::default()
            },
        );
        self.of(projection, operand, at)
    }

    /// Makes `node`, a projection or a lend, of `operand`: it reads whether
    /// the operand is borrowed, and gives the class returned.
    fn of(&mut self, node: Class, operand: Class, at: ItemId) -> Class {
        let (holding, given) = (self.holding(operand), self.classes.add());
        // Whether the class it gives is borrowed is told only once it is
        // decided: a lend writes that class a reference, and a projection makes
        // it one with a part. What tells it is made here, so that it waits on
        // this, and so does what tells it of each class that one enters.
        self.holding(given);
        self.classes.relate(Relation::Of, node, None, operand, Items::from([at]));
        self.classes.relate(Relation::Reads, node, None, holding, Items::from([at]));
        self.classes.relate(Relation::Gives, node, None, given, Items::from([at]));
        given
    }

    /// Declares a conversion: a function from `parameter` to `result`, called
    /// where a class is passed to a type it reaches through it (*Changes*, O12).
    pub fn converts(&mut self, name: Name, parameter: Ty, result: Ty) {
        self.conversions.push(Conversion { name, parameter, result });
    }

    /// A use of a declared function of one candidate, or of a context: its
    /// signature is made anew as classes, each argument is passed to its
    /// parameter, and the class of the result type is returned, as the use's
    /// result is that class (O2, O13, O16).
    ///
    /// # Panics
    ///
    /// Panics where the arguments are not as many as the parameters.
    pub fn uses(&mut self, parameters: &[Ty], result: &Ty, arguments: &[(Class, ItemId)], at: ItemId) -> Class {
        assert_eq!(parameters.len(), arguments.len(), "a use passes one argument to each parameter");
        let mut made = BTreeMap::new();
        for (parameter, (argument, of_argument)) in parameters.iter().zip(arguments) {
            let given = self.anew(parameter, &mut made, at);
            match parameter {
                // O2: the argument's class is a lower bound of a hole's class.
                Ty::Hole(_) => self.enters(*argument, given, *of_argument),
                // O2: of any other type, a class made anew, whose lower bound is
                // the argument's class and whose upper bound is that type.
                Ty::Node(_) => {
                    let boundary = self.classes.add();
                    self.enters(*argument, boundary, *of_argument);
                    self.gives(boundary, given, Reached::Boundary, parameter, &Items::from([*of_argument]));
                }
            }
        }
        self.anew(result, &mut made, at)
    }

    /// A use of a context `@x`, whose context type the host gives as `ty`: the
    /// type is made anew, every class of it external, and the class of the
    /// place `@x` is the one it makes (O13). Reading the context, taking from it
    /// and lending it are of that class, as of any place.
    ///
    /// # Panics
    ///
    /// Panics where `ty` is no context type: it has a hole, or holds a
    /// reference or a function (*Transparency*).
    pub fn context(&mut self, ty: &Ty, at: ItemId) -> Class {
        assert!(is_context_type(ty), "a context type has no hole, and holds neither a reference nor a function");
        self.anew(ty, &mut BTreeMap::new(), at)
    }

    /// `@x = value`: the value is committed into the context, whose context
    /// type is `ty`. It is passed to that type as an argument is to a parameter
    /// a declaration writes: a class made anew has it as its lower bound and
    /// the context type as its upper bound (O2).
    ///
    /// # Panics
    ///
    /// Panics where `ty` is no context type.
    pub fn commits(&mut self, value: Class, ty: &Ty, at: ItemId) {
        assert!(is_context_type(ty), "a context type has no hole, and holds neither a reference nor a function");
        let given = self.anew(ty, &mut BTreeMap::new(), at);
        let boundary = self.classes.add();
        self.enters(value, boundary, at);
        self.gives(boundary, given, Reached::Boundary, ty, &Items::from([at]));
    }

    /// A use of a function of several candidates. Until it is decided it is
    /// recorded as a use of their common part: each argument is passed to the
    /// common part's parameter, which gives it what each candidate writes
    /// there. It is decided as the one candidate its arguments reach, and that
    /// candidate is then recorded as at a use of it alone (O13, O14, O15).
    ///
    /// # Panics
    ///
    /// Panics where there is no candidate, or where the candidates or the
    /// arguments are not all of one number of parameters.
    pub fn uses_one_of(&mut self, candidates: &[Candidate], arguments: &[(Class, ItemId)], at: ItemId) -> Class {
        let [first, rest @ ..] = candidates else {
            panic!("a use has a candidate");
        };
        let count = arguments.len();
        assert!(candidates.iter().all(|candidate| candidate.parameters.len() == count), "a use passes one argument to each parameter");
        if rest.is_empty() {
            return self.uses(&first.parameters, &first.result, arguments, at);
        }
        let by = Items::from([at]);
        self.uses += 1;
        let common = common::common(candidates, &self.uses.to_string());
        let mut made = BTreeMap::new();
        let using = self.classes.add();
        self.classes.join(
            using,
            Record {
                uses: [(candidates.to_vec(), by.clone())].into(),
                ..Record::default()
            },
        );
        // What the use gives the class put where the candidates differ: what
        // each candidate writes there, every head where one writes a hole.
        for (place, (hole, written)) in common.differing.iter().enumerate() {
            let (offer, open) = (self.classes.add(), self.anew(&Ty::Hole(hole.clone()), &mut made, at));
            let heads = written.iter().map(|ty| match ty {
                Ty::Node(shape) => Some(shape.map(|_| ())),
                Ty::Hole(_) => None,
            });
            self.classes.join(
                offer,
                Record {
                    offers: heads.map(|head| (head, by.clone())).collect(),
                    ..Record::default()
                },
            );
            // The class is held as the candidates agree it is.
            let held: Vec<Held> = written
                .iter()
                .filter_map(|ty| match ty {
                    Ty::Node(shape) if matches!(**shape, Shape::Ref(..)) => Some(Held::Borrowed),
                    Ty::Node(shape) if matches!(**shape, Shape::Never) => None,
                    Ty::Node(_) => Some(Held::Owned),
                    Ty::Hole(_) => None,
                })
                .collect();
            if let [first, rest @ ..] = held.as_slice()
                && held.len() == written.len()
                && rest.iter().all(|other| other == first)
            {
                self.tells(offer, *first, at);
            }
            self.differing.insert(hole.clone(), (offer, using, place));
            // The class itself is given what the use gives, and takes a head
            // from above where one is given before the use is decided (O17).
            self.classes.relate(Relation::Open, using, Some(PartKey::Arg(place)), open, by.clone());
            self.classes.relate(Relation::Fills, using, Some(PartKey::Arg(place)), open, by.clone());
            self.classes.relate(Relation::Given, open, None, offer, by.clone());
            self.like(open, offer);
        }
        for (place, (parameter, (argument, of_argument))) in common.parameters.iter().zip(arguments).enumerate() {
            let class = self.anew(parameter, &mut made, at);
            self.classes.relate(Relation::Common, using, Some(PartKey::Param(place)), class, by.clone());
            let differs = match parameter {
                Ty::Hole(hole) => self.differing.get(hole).copied(),
                Ty::Node(_) => None,
            };
            // A hole every candidate writes is a hole of the use: the argument
            // enters its class (O2).
            if matches!(parameter, Ty::Hole(_)) && differs.is_none() {
                self.enters(*argument, class, *of_argument);
                continue;
            }
            let (boundary, of_boundary) = (self.classes.add(), Items::from([*of_argument]));
            self.enters(*argument, boundary, *of_argument);
            self.classes.relate(Relation::Passes, using, Some(PartKey::Param(place)), boundary, of_boundary.clone());
            // The class node of a reference reaches its target's constructor,
            // so the use watches the target where a candidate writes one.
            let of_reference = |ty: &Ty| matches!(ty, Ty::Node(shape) if matches!(&**shape, Shape::Ref(_, Ty::Node(_))));
            if candidates.iter().any(|candidate| of_reference(&candidate.parameters[place])) {
                let target = self.classes.add();
                self.classes.relate(Relation::Part, boundary, Some(PartKey::Target), target, of_boundary.clone());
                self.classes.relate(Relation::PassesTarget, using, Some(PartKey::Param(place)), target, of_boundary.clone());
            }
            match differs {
                // Where the candidates differ at the parameter itself, the
                // boundary is given what each writes.
                Some((offer, _, _)) => {
                    self.classes.relate(Relation::Given, boundary, None, offer, of_boundary);
                    self.like(boundary, offer);
                }
                // Where they share its constructor, the boundary is given the
                // common part's parameter as any type: it reaches it, and the
                // parts below correspond, down to where the candidates differ
                // (O14).
                None => self.gives(boundary, class, Reached::Common, parameter, &of_boundary),
            }
        }
        let result = self.anew(&common.result, &mut made, at);
        self.classes.relate(Relation::Common, using, Some(PartKey::Result), result, by);
        result
    }

    /// `receiver.name(arguments)`: the call of the function with the receiver
    /// passed first, as written, as its `&mut` or as its `&`: the first of the
    /// three that reaches a candidate (*Adjustments*). Which it is, is told by
    /// the receiver's class node, so the call is recorded once that is decided,
    /// by what records the call it then is: `name(receiver, ..)`,
    /// `name(&mut receiver, ..)` or `name(&receiver, ..)` written so.
    ///
    /// The candidates each take the receiver as their first parameter, and
    /// `arguments` are the others.
    pub fn calls_on(&mut self, receiver: (Class, ItemId), candidates: &[Candidate], arguments: &[(Class, ItemId)], at: ItemId) -> Class {
        let call = self.classes.add();
        self.classes.join(
            call,
            Record {
                receives: [((candidates.to_vec(), None), Items::from([at]))].into(),
                ..Record::default()
            },
        );
        let holding = self.holding(receiver.0);
        let result = self.classes.add();
        // As of what a projection or a lend gives: whether the result is
        // borrowed is told once the call is recorded as a use.
        self.holding(result);
        self.classes.relate(Relation::Of, call, None, receiver.0, Items::from([receiver.1]));
        self.classes.relate(Relation::Reads, call, None, holding, Items::from([at]));
        self.classes.relate(Relation::Gives, call, None, result, Items::from([at]));
        for (place, (argument, of_argument)) in arguments.iter().enumerate() {
            self.classes.relate(Relation::Argument, call, Some(PartKey::Param(place + 1)), *argument, Items::from([*of_argument]));
        }
        result
    }

    /// `operand as _`: a class of its own, which is a lower bound of the
    /// operand's class at every depth, and is decided by what it is given
    /// alone (`ANSWERS.md`, `as _`).
    pub fn taken_as(&mut self, operand: Class, at: ItemId) -> Class {
        let taken = self.classes.add();
        self.classes.relate(Relation::As, taken, None, operand, Items::from([at]));
        taken
    }

    /// The class of `ty` as a signature writes it, made anew with maximal
    /// sharing: one class of each type the signature writes, wherever it writes
    /// it. The class of a hole is free, and every other is external, with the
    /// head the signature writes (O13).
    fn anew(&mut self, ty: &Ty, made: &mut BTreeMap<Ty, Class>, at: ItemId) -> Class {
        if let Some(class) = made.get(ty) {
            return *class;
        }
        let class = self.classes.add();
        made.insert(ty.clone(), class);
        if let Ty::Node(shape) = ty {
            let head: Head = shape.map(|_| ());
            self.tells_of(class, &head, at);
            self.classes.join(
                class,
                Record {
                    given: [(head, Items::from([at]))].into(),
                    ..Record::default()
                },
            );
            for (key, part) in shape.parts() {
                let part = self.anew(part, made, at);
                self.classes.relate(Relation::Part, class, Some(key), part, Items::from([at]));
            }
        }
        class
    }

    /// Gives `lower` the type `ty`, whose class is `given`, as an upper bound.
    /// What `lower` is to reach is decided once `lower` is, and then the parts
    /// below are made to correspond.
    fn gives(&mut self, lower: Class, given: Class, reached: Reached, ty: &Ty, by: &Items) {
        self.classes.relate(Relation::Given, lower, None, given, by.clone());
        self.like(lower, given);
        let reach = self.classes.add();
        self.classes.join(
            reach,
            Record {
                reaches: [((reached, ty.clone()), by.clone())].into(),
                ..Record::default()
            },
        );
        self.classes.relate(Relation::Reads, reach, None, lower, by.clone());
        // At a boundary the class node of a reference reaches its target's
        // constructor (*Equivalence classes*): the target is given the type's
        // target, and it is the parts of the target that lie below.
        let target = match ty {
            Ty::Node(shape) => match &**shape {
                Shape::Ref(_, Ty::Node(_)) if reached != Reached::Part => Some(()),
                _ => None,
            },
            Ty::Hole(_) => None,
        };
        let (below, to) = match target {
            None => (lower, given),
            Some(()) => {
                let (of_lower, of_given) = (self.classes.add(), self.classes.add());
                self.classes.relate(Relation::Part, lower, Some(PartKey::Target), of_lower, by.clone());
                self.classes.relate(Relation::Part, given, Some(PartKey::Target), of_given, by.clone());
                self.classes.relate(Relation::Given, of_lower, None, of_given, by.clone());
                self.like(of_lower, of_given);
                self.classes.relate(Relation::Reads, reach, Some(PartKey::Target), of_lower, by.clone());
                (of_lower, of_given)
            }
        };
        self.classes.relate(Relation::Changes, reach, None, below, by.clone());
        self.classes.relate(Relation::To, reach, None, to, by.clone());
    }

    /// The class whose parts lie below the class node of `class`, which is of
    /// the type `ty`, with the shape those parts are of: the target of a
    /// reference to a type written out, and the class itself otherwise.
    fn below(&mut self, class: Class, ty: &Ty, by: &Items) -> Option<(Class, Shape<Ty>)> {
        let shape = change::below(ty)?.clone();
        let Ty::Node(written) = ty else {
            return None;
        };
        let class = match &**written {
            Shape::Ref(_, Ty::Node(_)) => {
                let target = self.classes.add();
                self.classes.relate(Relation::Part, class, Some(PartKey::Target), target, by.clone());
                target
            }
            _ => class,
        };
        Some((class, shape))
    }

    /// Makes each part of `lower` whose key is among `keys` correspond to the
    /// part of that key of `given`, an external class of the shape `shape`: one
    /// class with a free part, and given an external one as its upper bound at
    /// a part (O9).
    ///
    /// Where `in_class_node`, the parts are those of a reference whose target
    /// is of its class node: a change goes by that target, so it need not be
    /// what a candidate writes there, and a use is not decided by it as by a
    /// part.
    fn corresponds(&mut self, lower: Class, keys: &[PartKey], given: Class, shape: &Shape<Ty>, in_class_node: bool, by: &Items) {
        for (key, ty) in shape.parts() {
            if !keys.contains(&key) {
                continue;
            }
            let (of_lower, of_given) = (self.classes.add(), self.classes.add());
            self.classes.relate(Relation::Part, lower, Some(key.clone()), of_lower, by.clone());
            self.classes.relate(Relation::Part, given, Some(key), of_given, by.clone());
            let differs = match ty {
                Ty::Hole(hole) => self.differing.get(hole).copied(),
                Ty::Node(_) => None,
            };
            match (ty, differs) {
                // A class the common part of a use puts where its candidates
                // differ: the part is given what the use gives there, and
                // stands there for the use, which is decided by its head. It
                // is one with the class of the candidate once the use is
                // decided as it, and with no class before (O14).
                (_, Some((offer, using, place))) => {
                    self.classes.relate(Relation::Given, of_lower, None, offer, by.clone());
                    self.like(of_lower, offer);
                    if !in_class_node {
                        self.classes.relate(Relation::Fills, using, Some(PartKey::Arg(place)), of_lower, by.clone());
                    }
                }
                (Ty::Hole(_), None) => self.classes.relate(Relation::Same, of_lower, None, of_given, by.clone()),
                (Ty::Node(_), None) => self.gives(of_lower, of_given, Reached::Part, ty, by),
            }
        }
    }

    /// Where nothing tells whether `class` is borrowed, it is held as `given`,
    /// a type given it, is.
    fn like(&mut self, class: Class, given: Class) {
        let (of_class, of_given) = (self.holding(class), self.holding(given));
        self.classes.relate(Relation::Like, of_class, None, of_given, Items::new());
    }

    /// A type of the head `head` tells whether its values are borrowed, but for
    /// `!`, which enters every type.
    fn tells_of(&mut self, class: Class, head: &Head, at: ItemId) {
        match head {
            Shape::Never => {}
            Shape::Ref(..) => self.tells(class, Held::Borrowed, at),
            _ => self.tells(class, Held::Owned, at),
        }
    }

    /// What tells whether the values of `class` are owned or borrowed. A class
    /// has one, so each one made of it is that one.
    fn holding(&mut self, class: Class) -> Class {
        let holding = self.classes.add();
        self.classes.relate(Relation::Holding, class, None, holding, Items::new());
        holding
    }

    /// `at` tells that the values of `class` are `held`.
    fn tells(&mut self, class: Class, held: Held, at: ItemId) {
        let holding = self.holding(class);
        self.classes.join(
            holding,
            Record {
                held: [(held, Items::from([at]))].into(),
                ..Record::default()
            },
        );
    }

    /// The structural constraint that `class` has the part of `key`, which is
    /// `part` (*Structural constraints*, O7).
    fn part(&mut self, class: Class, key: PartKey, part: Class, at: ItemId) {
        self.classes.join(
            class,
            Record {
                required: [(key.clone(), Items::from([at]))].into(),
                ..Record::default()
            },
        );
        self.classes.relate(Relation::Part, class, Some(key), part, Items::from([at]));
    }

    /// Decides every class.
    pub fn solve(&mut self) {
        while let Some(taken) = self.classes.take() {
            let decided = group::decide(&taken, &self.conversions);
            self.classes.put(taken, |_, member| decided.decisions[&member.node].clone());
            // A class that took its head from its upper bounds has the parts of
            // that head from here on. They are the parts of the classes it
            // enters, as any part of a lower bound is.
            for (class, keys, by) in decided.took_from_above {
                for key in keys {
                    let part = self.classes.add();
                    self.classes.relate(Relation::Part, class, Some(key), part, by.clone());
                }
            }
            // A projection whose adjustment is taken is recorded as the text
            // that writes the adjustment out, by what records that text.
            for projected in decided.projected {
                let of = match projected.through {
                    true => self.derefs(projected.operand, projected.at),
                    false => projected.operand,
                };
                self.part(of, projected.key, projected.part, projected.at);
            }
            // A class that reached a type given it has the parts below made to
            // correspond to the type's (O9). Through a conversion its signature,
            // made anew here (O13), gives the correspondence: the parts
            // correspond to its parameter's, and its result's to what follows
            // (O12).
            for reach in decided.reached {
                let (mut lower, mut keys) = (reach.lower, reach.keys);
                let at = *reach.by.first().expect("a type is given by what recorded it");
                for index in &reach.change.converted {
                    let conversion = self.conversions[*index].clone();
                    let mut made = BTreeMap::new();
                    let parameter = self.anew(&conversion.parameter, &mut made, at);
                    let result = self.anew(&conversion.result, &mut made, at);
                    // A change goes through a conversion by the class nodes its
                    // parameter and its result write, so neither is a hole.
                    let (of_parameter, shape) =
                        self.below(parameter, &conversion.parameter, &reach.by).expect("a conversion's parameter writes a class node");
                    let (of_result, of_shape) =
                        self.below(result, &conversion.result, &reach.by).expect("a conversion's result writes a class node");
                    self.corresponds(lower, &keys, of_parameter, &shape, false, &reach.by);
                    keys = of_shape.parts().into_iter().map(|(key, _)| key).collect();
                    lower = of_result;
                }
                self.corresponds(lower, &keys, reach.given, &reach.shape, reach.target_in_class_node, &reach.by);
            }
            // A call on a receiver that was told whether its receiver is
            // borrowed takes its adjustment by the receiver's class node: its
            // head, or its mutability and its target's head.
            for (call, borrowed) in decided.receiving {
                let taking = self.classes.add();
                self.classes.join(
                    taking,
                    Record {
                        receives: [((call.candidates, Some(borrowed)), call.by.clone())].into(),
                        ..Record::default()
                    },
                );
                self.classes.relate(Relation::Reads, taking, None, call.receiver.0, call.by.clone());
                // The parts below the receiver's class node are the parts of
                // its target where it is a reference, and its own otherwise.
                let below = match borrowed {
                    false => call.receiver.0,
                    true => {
                        let target = self.classes.add();
                        self.classes.relate(Relation::Part, call.receiver.0, Some(PartKey::Target), target, call.receiver.1.clone());
                        self.classes.relate(Relation::Reads, taking, Some(PartKey::Target), target, call.by.clone());
                        target
                    }
                };
                self.classes.relate(Relation::Changes, taking, None, below, call.by.clone());
                self.classes.relate(Relation::Receiver, taking, None, call.receiver.0, call.receiver.1);
                self.classes.relate(Relation::Gives, taking, None, call.result, call.by.clone());
                for (place, (argument, of_argument)) in call.arguments {
                    self.classes.relate(Relation::Argument, taking, Some(PartKey::Param(place)), argument, of_argument);
                }
            }
            // A call whose adjustment is taken is recorded as the call that
            // writes the adjustment out, by what records that call: the lend,
            // and the use of the function with it passed first.
            for (call, passed_as) in decided.received {
                let (Some(at), Some(of_receiver)) = (call.by.first().copied(), call.receiver.1.first().copied()) else {
                    continue;
                };
                let receiver = match passed_as {
                    None => call.receiver.0,
                    Some(mutability) => self.lends(mutability, call.receiver.0, of_receiver),
                };
                let mut arguments = vec![(receiver, of_receiver)];
                let passed = call.arguments.values();
                arguments.extend(passed.map(|(argument, by)| (*argument, *by.first().expect("an argument is passed by what recorded it"))));
                let result = self.uses_one_of(&call.candidates, &arguments, at);
                self.classes.relate(Relation::Same, call.result, None, result, call.by);
            }
            // A use decided as a candidate is recorded as a use of it alone
            // (O14): each class of the candidate is one with the class the
            // common part has in its place, and each argument's boundary is
            // given the candidate's parameter, or enters it where it is a hole.
            for chosen in decided.chosen {
                let Some(at) = chosen.by.first().copied() else {
                    continue;
                };
                let mut made = BTreeMap::new();
                for (place, parameter) in chosen.candidate.parameters.iter().enumerate() {
                    let class = self.anew(parameter, &mut made, at);
                    if let Some(common) = chosen.commons.get(&PartKey::Param(place)) {
                        self.classes.relate(Relation::Same, *common, None, class, chosen.by.clone());
                    }
                    let Some((boundary, of_argument)) = chosen.passes.get(&place) else {
                        continue;
                    };
                    match (parameter, of_argument.first()) {
                        (Ty::Node(_), _) => self.gives(*boundary, class, Reached::Boundary, parameter, of_argument),
                        (Ty::Hole(_), Some(of_argument)) => self.enters(*boundary, class, *of_argument),
                        (Ty::Hole(_), None) => {}
                    }
                }
                let result = self.anew(&chosen.candidate.result, &mut made, at);
                if let Some(common) = chosen.commons.get(&PartKey::Result) {
                    self.classes.relate(Relation::Same, *common, None, result, chosen.by);
                }
            }
            // The classes of the common part of a use not decided have no head.
            for (class, by) in decided.unresolved {
                self.classes.join(
                    class,
                    Record {
                        unresolved: by,
                        ..Record::default()
                    },
                );
            }
            // The class of `e as _`, once decided, has each of its parts a lower
            // bound of the part of `e` of that key, in the same way.
            for (taken, operand, keys, by) in decided.split {
                for key in keys {
                    let (of_taken, of_operand) = (self.classes.add(), self.classes.add());
                    self.classes.relate(Relation::Part, taken, Some(key.clone()), of_taken, by.clone());
                    self.classes.relate(Relation::Part, operand, Some(key), of_operand, by.clone());
                    self.classes.relate(Relation::As, of_taken, None, of_operand, by.clone());
                }
            }
            // A lend is recorded as the text it is, as a projection is: of an
            // owned operand it writes the reference to it, and of a borrowed one
            // it is the reborrow of the operand, shared where the lend is.
            for lent in decided.lent {
                match lent.borrowed {
                    false => self.writes(lent.reference, &Shape::Ref(lent.mutability, Some(lent.operand)), lent.at),
                    true => {
                        self.enters(lent.operand, lent.reference, lent.at);
                        if lent.mutability == Mutability::Shared {
                            self.writes(lent.reference, &Shape::Ref(Mutability::Shared, None), lent.at);
                        }
                    }
                }
            }
        }
    }

    /// Everything recorded and decided, to be looked at.
    pub fn snapshot(&self) -> Snapshot<Record> {
        self.classes.snapshot()
    }

    /// The type `class` is decided as, at every depth, or none where a class of
    /// it has not one head, or is a part of itself.
    pub fn ty(&self, class: Class) -> Option<Ty> {
        written(&self.classes.snapshot(), class.index(), DEPTH)
    }

    /// The adjustments each projection takes (O24).
    pub fn adjustments(&self) -> Adjustments {
        let snapshot = self.classes.snapshot();
        let decisions = snapshot.nodes.values().filter_map(|seen| seen.decision.as_ref());
        decisions.flat_map(|decision| decision.adjusted.clone()).collect()
    }

    /// The coercions taken, each with what registered what takes it (O24), and
    /// the conversions called at each boundary, in their order (O12).
    pub fn changes(&self) -> (BTreeMap<Subtyping, Items>, BTreeMap<ItemId, Vec<Name>>) {
        let snapshot = self.classes.snapshot();
        let (mut coerced, mut called) = (BTreeMap::new(), BTreeMap::new());
        for decision in snapshot.nodes.values().filter_map(|seen| seen.decision.as_ref()) {
            for (subtyping, by) in &decision.coerced {
                coerced.entry(*subtyping).or_insert_with(Items::new).extend(by.iter().copied());
            }
            // One type given records what is called where it is reached, so no
            // two decisions hold one item.
            for (at, names) in &decision.called {
                let held = called.insert(*at, names.clone());
                assert!(held.is_none_or(|held| held == *names), "{at:?} is recorded as calling two chains of conversions");
            }
        }
        (coerced, called)
    }

    /// Every refusal of the program (O22), each with the refusals it follows.
    pub fn refusals(&self) -> Vec<Refusal> {
        report::refusals(&self.classes.snapshot())
    }
}

/// Whether `ty` is a context type: it has no hole, and holds neither a
/// reference nor a function, at any depth (*Transparency*).
fn is_context_type(ty: &Ty) -> bool {
    let Ty::Node(shape) = ty else {
        return false;
    };
    let held = !matches!(**shape, Shape::Ref(..) | Shape::Fn(..) | Shape::FnValue(_));
    held && shape.parts().into_iter().all(|(_, part)| is_context_type(part))
}

fn written(snapshot: &Snapshot<Record>, class: usize, depth: usize) -> Option<Ty> {
    let depth = depth.checked_sub(1)?;
    let seen = snapshot.node(class);
    let head = seen.decision.as_ref()?.head()?;
    let root = *seen.ids.first()?;
    let part = |key: PartKey| {
        let key = Some(key);
        let edge = snapshot.edges.iter().find(|edge| edge.relation == Relation::Part && edge.source == root && edge.key == key)?;
        written(snapshot, edge.target, depth)
    };
    let parts: Option<Vec<Ty>> = head.parts().into_iter().map(|(key, ())| part(key)).collect();
    let mut parts = parts?.into_iter();
    Some(Ty::Node(Box::new(head.map(|()| parts.next().expect("`map` visits the parts `parts` names, in its order")))))
}

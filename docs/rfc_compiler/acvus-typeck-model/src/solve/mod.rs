//! Solving: the classes of a program recorded as a graph, and decided group by
//! group.
//!
//! Recording gives the classes what the text gives, on no condition of what is
//! decided (O18), and reads nothing back. Solving then takes what is due,
//! decides it by what was taken alone, and puts it back, until nothing is due.
//! What a decision gives the classes, it gives once it is put back: nothing is
//! decided of classes that are not closed.

mod graph;
mod group;
mod report;
#[cfg(test)]
mod tests;

use crate::primitive::ItemId;
use crate::primitive::adjustment::Adjustments;
use crate::primitive::class::{Head, Items, Record};
use crate::primitive::domain::Domain;
use crate::primitive::id::Id;
use crate::primitive::ty::{PartKey, Shape, Ty};
use crate::store::classes::{Classes, Node, Snapshot};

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

    /// A literal with no suffix registers `domain` in `class` (*Domains*).
    pub fn registers(&mut self, class: Class, domain: Domain, at: ItemId) {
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
        let target = self.classes.add();
        self.part(reference, PartKey::Target, target, at);
        target
    }

    /// `operand.f`, `operand.0`, `operand[i]`, or the payload a pattern names:
    /// a projection that is no Deref names the class `τ` of the part of `key`,
    /// and records its structural constraint on its operand's target where the
    /// operand is a reference, and on its operand otherwise (*Adjustments*).
    /// Which it is, is told by the operand's head, so the constraint is
    /// recorded once that is decided. It is then recorded as the text that
    /// writes it out is: `(*operand).f` as a Deref and a projection of its
    /// target.
    pub fn projects(&mut self, operand: Class, key: PartKey, at: ItemId) -> Class {
        assert!(key != PartKey::Target, "a Deref is recorded as it is written, and takes no adjustment");
        let (projection, part) = (self.classes.add(), self.classes.add());
        self.classes.join(
            projection,
            Record {
                projections: [(key, Items::from([at]))].into(),
                ..Record::default()
            },
        );
        self.classes.relate(Relation::Reads, projection, None, operand, Items::from([at]));
        self.classes.relate(Relation::Gives, projection, None, part, Items::from([at]));
        part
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
            let decided = group::decide(&taken);
            self.classes.put(taken, |_, member| decided.decisions[&member.node].clone());
            // A class that took its head from its upper bounds has the parts of
            // that head from here on. They are the parts of the classes it
            // enters, as any part of a lower bound is.
            for (class, keys, by) in decided.given {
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

    /// Every refusal of the program (O22), each with the refusals it follows.
    pub fn refusals(&self) -> Vec<Refusal> {
        report::refusals(&self.classes.snapshot())
    }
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

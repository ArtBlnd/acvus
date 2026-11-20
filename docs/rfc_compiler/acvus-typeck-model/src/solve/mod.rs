//! Solving: the classes of a program recorded as a graph, and decided group by
//! group.
//!
//! Recording gives the classes what the text gives, on no condition of what is
//! decided (O18), and reads nothing back. Solving then takes what is due,
//! decides it by what was taken alone, and puts it back, until nothing is due.

mod graph;
mod group;
#[cfg(test)]
mod tests;

use crate::primitive::ItemId;
use crate::primitive::class::{Head, Items, Record};
use crate::primitive::domain::Domain;
use crate::primitive::id::Id;
use crate::primitive::ty::{PartKey, Shape, Ty};
use crate::store::classes::{Classes, Node, Snapshot};

pub use graph::Relation;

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
    /// bounds*): the constructor and members of `shape`, and each part `shape`
    /// gives a class as the part of `class` of that key.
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
            if let Some(part) = part {
                self.classes.relate(Relation::Part, class, Some(key), *part, Items::from([at]));
            }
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

    /// A projection records a structural constraint on `class`, and names the
    /// class of the part of `key` (*Structural constraints*, O7).
    pub fn names(&mut self, class: Class, key: PartKey, at: ItemId) -> Class {
        let part = self.classes.add();
        self.classes.relate(Relation::Part, class, Some(key), part, Items::from([at]));
        part
    }

    /// Decides every class.
    pub fn solve(&mut self) {
        while let Some(taken) = self.classes.take() {
            let decided = group::decide(&taken);
            for shared in decided.shared {
                let part = self.classes.add();
                for class in shared.of {
                    self.classes.relate(Relation::Part, class, Some(shared.key.clone()), part, shared.by.clone());
                }
            }
            self.classes.put(taken, |_, member| decided.decisions[&member.node].clone());
        }
    }

    /// Everything recorded and decided, to be looked at.
    pub fn snapshot(&self) -> Snapshot<Record> {
        self.classes.snapshot()
    }

    /// The type `class` is decided as, at every depth, or none where a class of
    /// it has not one head.
    pub fn ty(&self, class: Class) -> Option<Ty> {
        written(&self.classes.snapshot(), class.index(), DEPTH)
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

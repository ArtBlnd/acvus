//! Changes: how a class that is decided goes to a type given it at a boundary
//! (*Changes*, O9 to O12).
//!
//! A change is made of a class that is decided, and decides nothing: it goes
//! from the class node the class has to the class node of the type. A class
//! that takes its head from a type given it takes that type as it is, and no
//! change is made (`ANSWERS.md`, coercion과 conversion).

use crate::primitive::Name;
use crate::primitive::adjustment::Subtyping;
use crate::primitive::class::Head;
use crate::primitive::ty::{Mutability, Shape, Ty};

/// A conversion: a declared function from one type to another. Its parameter
/// writes its class node, with distinct holes as the parts below it (O12).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Conversion {
    pub name: Name,
    pub parameter: Ty,
    pub result: Ty,
}

/// What a change goes by: for a reference its mutability and its target's
/// constructor and members, and for any other type its constructor and
/// members (*Equivalence classes*).
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) enum Node {
    Plain(Head),
    Reference(Mutability, Head),
}

impl Node {
    /// The class node `ty` writes, or none of a hole, which writes none. A
    /// reference whose target is a hole writes its mutability alone.
    pub(super) fn of(ty: &Ty) -> Option<Self> {
        let Ty::Node(shape) = ty else {
            return None;
        };
        Some(match &**shape {
            Shape::Ref(mutability, Ty::Node(target)) => Node::Reference(*mutability, target.map(|_| ())),
            other => Node::Plain(other.map(|_| ())),
        })
    }
}

/// The shape of `ty` whose parts lie below its class node: its target's, where
/// it is a reference to a type written out, and its own otherwise.
pub(super) fn below(ty: &Ty) -> Option<&Shape<Ty>> {
    let Ty::Node(shape) = ty else {
        return None;
    };
    Some(match &**shape {
        Shape::Ref(_, Ty::Node(target)) => target,
        other => other,
    })
}

/// A change: one stage of coercion, then one chain of conversions (O11), each
/// conversion by its place among those declared.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) struct Change {
    pub coerced: Vec<Subtyping>,
    pub converted: Vec<usize>,
}

/// How a candidate is reached, in the order it is looked for (`ANSWERS.md`,
/// 후보에 닿는 순서): exact, coercion, casting.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum Tier {
    Exact,
    Coercion,
    Conversion,
}

impl Change {
    pub(super) fn tier(&self) -> Tier {
        match (self.coerced.is_empty(), self.converted.is_empty()) {
            (true, true) => Tier::Exact,
            (false, true) => Tier::Coercion,
            (_, false) => Tier::Conversion,
        }
    }
}

/// The coercion that changes the constructor or the members of `from` to those
/// of `to`, where one does (*Changes*). An array goes to a slice behind a
/// reference alone.
fn of_place(from: &Head, to: &Head, behind_reference: bool) -> Option<Subtyping> {
    match (from, to) {
        (Shape::Object(from), Shape::Object(to)) if to.len() < from.len() && to.keys().all(|field| from.contains_key(field)) => {
            Some(Subtyping::DropFields)
        }
        (Shape::Enum(name, from), Shape::Enum(of_to, to))
            if name == of_to && from.len() < to.len() && from.keys().all(|variant| to.contains_key(variant)) =>
        {
            Some(Subtyping::AddVariants)
        }
        (Shape::Error(from), Shape::Error(to)) if from.len() < to.len() && from.keys().all(|variant| to.contains_key(variant)) => {
            Some(Subtyping::AddVariants)
        }
        (Shape::Array(..), Shape::Slice(())) if behind_reference => Some(Subtyping::Unsize),
        _ => None,
    }
}

/// The one stage of coercion by which `from` is `to`: the empty stage where
/// the two are one class node, and none where no stage goes. A stage changes
/// the mutability, the constructor or members, or both.
fn coerced(from: &Node, to: &Node) -> Option<Vec<Subtyping>> {
    if from == to {
        return Some(Vec::new());
    }
    let reborrowed = |from: Mutability, to: Mutability| match (from, to) {
        (Mutability::Exclusive, Mutability::Shared) => Some(vec![Subtyping::Reborrow]),
        (from, to) if from == to => Some(Vec::new()),
        _ => None,
    };
    match (from, to) {
        // `!` goes to any type.
        (Node::Plain(Shape::Never), _) => Some(vec![Subtyping::Never]),
        (Node::Reference(from_mutability, from), Node::Reference(to_mutability, to)) => {
            let mut stage = reborrowed(*from_mutability, *to_mutability)?;
            if from != to {
                stage.push(of_place(from, to, true)?);
            }
            Some(stage)
        }
        // A reference to a hole's class: its mutability is all its class node.
        (Node::Plain(Shape::Ref(from, ())), Node::Plain(Shape::Ref(to, ()))) => reborrowed(*from, *to),
        (Node::Plain(from), Node::Plain(to)) => Some(vec![of_place(from, to, false)?]),
        _ => None,
    }
}

/// Every chain of conversions from `at` to `to`, each conversion used once.
/// No coercion follows a conversion (O11), so each goes from the class node the
/// one before it gave.
fn chains(at: &Node, to: &Node, conversions: &[Conversion], used: &mut Vec<usize>, found: &mut Vec<Vec<usize>>) {
    for (index, conversion) in conversions.iter().enumerate() {
        if used.contains(&index) || Node::of(&conversion.parameter).as_ref() != Some(at) {
            continue;
        }
        let Some(result) = Node::of(&conversion.result) else {
            continue;
        };
        used.push(index);
        if result == *to {
            found.push(used.clone());
        } else {
            chains(&result, to, conversions, used, found);
        }
        used.pop();
    }
}

/// The change from `from` to `to`, or none where none goes or more than one
/// does (O11). It is looked for in the order exact, coercion, conversion
/// (`ANSWERS.md`, 후보에 닿는 순서): the empty change where the two are one,
/// else the one stage of coercion, else the one way through conversions.
pub(super) fn change(from: &Node, to: &Node, conversions: &[Conversion]) -> Option<Change> {
    if let Some(coerced) = coerced(from, to) {
        return Some(Change {
            coerced,
            converted: Vec::new(),
        });
    }
    let mut starts: Vec<Node> = Vec::new();
    for conversion in conversions {
        if let Some(parameter) = Node::of(&conversion.parameter)
            && !starts.contains(&parameter)
        {
            starts.push(parameter);
        }
    }
    let mut ways = Vec::new();
    for start in starts {
        let Some(coerced) = coerced(from, &start) else {
            continue;
        };
        let mut found = Vec::new();
        chains(&start, to, conversions, &mut Vec::new(), &mut found);
        ways.extend(found.into_iter().map(|converted| Change {
            coerced: coerced.clone(),
            converted,
        }));
    }
    match ways.as_slice() {
        [_] => ways.pop(),
        _ => None,
    }
}

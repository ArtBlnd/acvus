//! The classes the nodes of a class name.

use crate::solver::{ClassId, NodeId, View};
use crate::value::Domain;

/// The classes below the class `me` stands for, which the nodes of `set`
/// name: each once, by the id that stands for it, in the order of the ids.
/// The class itself is not among them: a class that is named as its own
/// bound is bounded by nothing.
pub(super) fn below(view: &mut View<'_, Domain>, set: &[NodeId], me: ClassId) -> Vec<ClassId> {
    let mut below = Vec::new();
    for node in set {
        for class in &view.node(*node).lower_bound {
            let class = view.find(*class);
            if class != me {
                below.push(class);
            }
        }
    }
    below.sort();
    below.dedup();
    below
}

//! The classes the nodes of a class name.

use std::collections::HashSet;

use crate::solver::{ClassId, NodeId, View};
use crate::value::Domain;

/// The classes below the class `me` stands for, which the nodes of `set`
/// name: each once, by the id that stands for it. The class itself is not
/// among them: a class that is named as its own bound is bounded by nothing.
pub(super) fn below(view: &mut View<'_, Domain>, set: &[NodeId], me: ClassId) -> Vec<ClassId> {
    let mut seen = HashSet::new();
    let mut below = Vec::new();
    for node in set {
        for class in &view.node(*node).lower_bound {
            let class = view.find(*class);
            if class != me && seen.insert(class) {
                below.push(class);
            }
        }
    }
    below
}

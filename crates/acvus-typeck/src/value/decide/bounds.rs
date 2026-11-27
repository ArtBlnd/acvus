//! The classes the nodes of a class name.

use crate::solver::{ClassId, NodeId, View};
use crate::value::Domain;

/// The classes below a class and the classes above it, each once, by the id
/// that stands for it, in the order of the ids. The class itself is in
/// neither: a class that is named as its own bound is bounded by nothing.
pub(super) struct Bounds {
    pub(super) lower: Vec<ClassId>,
    pub(super) upper: Vec<ClassId>,
}

impl Bounds {
    /// The bounds that the nodes of `set` name, for the class `me` stands
    /// for.
    pub(super) fn read(view: &mut View<'_, Domain>, set: &[NodeId], me: ClassId) -> Bounds {
        let mut bounds = Bounds {
            lower: Vec::new(),
            upper: Vec::new(),
        };
        for node in set {
            let node = view.node(*node);
            for (named, side) in [
                (&node.lower_bound, &mut bounds.lower),
                (&node.upper_bound, &mut bounds.upper),
            ] {
                for class in named {
                    let class = view.find(*class);
                    if class != me {
                        side.push(class);
                    }
                }
            }
        }
        for side in [&mut bounds.lower, &mut bounds.upper] {
            side.sort();
            side.dedup();
        }
        bounds
    }
}

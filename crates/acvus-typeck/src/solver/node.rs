//! A node: one bound on the class that holds it.

use super::ClassId;

acvus_utils::declare_unordered_local_id!(pub NodeId);

/// One bound on the class that holds it: classes that are below it. A node
/// is held by a class that is still a set, and by nothing else: nothing
/// refers to a node from outside its class.
///
/// There is no node for what is above a class. The class that holds a node
/// is what is above the classes the node names.
pub struct Node {
    /// The classes below: the class's type is at least each of theirs.
    pub lower_bound: Vec<ClassId>,
}

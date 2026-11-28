//! A node: one bound on the class that holds it.

use super::ClassId;

acvus_utils::declare_local_id!(pub NodeId);

/// One bound on the class that holds it. A node is held by a class that is
/// still a set, or by one that was given the bound after it was decided,
/// and by nothing else: nothing refers to a node from outside its class.
pub struct Node {
    /// The classes below: the class's type is at least each of theirs.
    pub lower_bound: Vec<ClassId>,
    /// The classes above: the class's type has to fit each of theirs, as it
    /// is or through a conversion. Which, is the type system's to say.
    pub upper_bound: Vec<ClassId>,
}

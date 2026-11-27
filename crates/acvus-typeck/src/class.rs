//! A class: one type, quotiented or still a set of bounds.

use crate::NodeId;

acvus_utils::declare_local_id!(pub ClassId);

/// A type that is known: one value, and the classes of its parts. With parts
/// it is a head, such as a reference to another type; without parts it is a
/// bare constructor, such as an integer type.
pub struct Known<D> {
    pub value: D,
    pub parts: Vec<ClassId>,
}

/// One type. Whatever refers to a type refers to its class, and learns which
/// of the two states the class is in only by looking.
pub enum Class<D> {
    /// The type is known. A type that is written out is in this state from
    /// the start.
    Quotient(Known<D>),
    /// The type is still to be decided. Deciding the class takes the
    /// quotient of what is here, which leaves one known type in its place.
    ///
    /// Neither list has an order that means anything: merging two classes
    /// appends one's lists to the other's, in an order that depends on which
    /// was merged into which.
    Set {
        /// The nodes that bound the class.
        set: Vec<NodeId>,
        /// The known types the class has been merged with. Merging compares
        /// nothing, so these may disagree; whether they do is for
        /// [`Domain::decide`](crate::Domain::decide) to say.
        known: Vec<Known<D>>,
    },
}

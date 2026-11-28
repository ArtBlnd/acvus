//! A class: one type, quotiented or still a set of bounds.

use super::{NodeId, Value};

acvus_utils::declare_local_id!(pub ClassId);
acvus_utils::declare_local_id!(pub KnownId);

/// A type that is known: one value, and the classes of its parts. With parts
/// it is a head, such as a reference to another type; without parts it is a
/// bare constructor, such as an integer type.
///
/// A known type is made once and never changed. The graph keeps every one
/// by id, and whatever holds a known type holds the id: a class that is
/// decided to a type some class already has holds the same one, and nothing
/// is copied.
pub struct Known<D> {
    pub value: D,
    pub parts: Vec<ClassId>,
}

/// One type. Whatever refers to a type refers to its class, and learns which
/// of the three states the class is in only by looking.
pub enum Class<V>
where
    V: Value,
{
    /// The type is known, and is this one. A type that is written out is in
    /// this state from the start.
    Quotient(KnownId),
    /// The type is known, and solving has put classes below the class since
    /// it was: a [`Class::Quotient`] with the bounds it has been given.
    ///
    /// The type was decided without these bounds, so they stay, where a set
    /// lets go of the bounds it is decided from. By them the class says
    /// what is below it already, and the type system is asked whether the
    /// type is above them.
    Decided {
        /// The type.
        known: KnownId,
        /// The nodes that bound the class, of which there is at least one.
        set: Vec<NodeId>,
    },
    /// The type is still to be decided. Deciding the class takes the
    /// quotient of what is here, which leaves one known type in its place.
    ///
    /// None of the lists has an order that means anything: merging two
    /// classes appends one's lists to the other's, in an order that depends
    /// on which was merged into which.
    Set {
        /// The nodes that bound the class.
        set: Vec<NodeId>,
        /// The known types the class has been merged with. Merging compares
        /// nothing, so these may disagree; whether they do is for
        /// [`Value::decide`](crate::solver::Value::decide) to say.
        known: Vec<KnownId>,
        /// What the class was given when it was made, and what each class
        /// that has been merged into it was given. These may disagree too,
        /// and that is for `decide` to say as well. A class that solving
        /// added was given nothing.
        values: Vec<V>,
    },
}

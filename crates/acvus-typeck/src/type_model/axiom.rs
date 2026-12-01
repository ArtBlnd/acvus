//! What is said of a class: the steps that make it the type it is.

use super::Refusal;
use crate::ClassId;

/// One step of what makes a class the type it is where its ids are not that
/// type as they are. What holds of a class is a stack of them: the empty
/// stack is the identity.
///
/// A step that is done to an id names both ends: the id it is done to, and
/// the id that is what came of it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Axiom {
    /// `from` is dereferenced once, and what it refers to is `to`.
    Deref { from: ClassId, to: ClassId },
    /// A reference is put on `from` once, and that reference is `to`.
    Autoref { from: ClassId, to: ClassId },
    /// The references `met` meet, at a reference to `refers_to`.
    Join {
        met: Vec<ClassId>,
        refers_to: ClassId,
    },
    /// The values `met` meet as they are: objects at the object of the
    /// fields of all, enums of one name at the enum of the variants of all,
    /// and what has parts by their place part by part.
    Meet { met: Vec<ClassId> },
    /// `from` was adjusted to `to`: by the steps before this that lead from
    /// the one to the other, or as it is where there is none.
    Adjustment { from: ClassId, to: ClassId },
    /// The class is the type this class is. The two are not made one class:
    /// what is said is read from the other, which stays as it is.
    Eq(ClassId),
    /// A literal that is of the class takes its default: a use waits for
    /// what the class is, and nothing is left to infer that could say it.
    Default,
    /// This does not hold of the class, as an instance found.
    Refuse(Refusal),
}

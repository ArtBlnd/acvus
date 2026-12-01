//! What is said of a class: the steps that make it the type it is.

use super::{Constructor, Refusal, Where};
use crate::ClassId;

/// One step of what makes a class the type it is where its ids are not that
/// type as they are. What holds of a class is a stack of them: the empty
/// stack is the identity.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Axiom {
    /// This end is dereferenced once.
    Deref(ClassId),
    /// A reference is put on this end once.
    Autoref(ClassId),
    /// The references of the class meet, at a reference to this.
    Join(ClassId),
    /// The values of the class meet as they are: objects at the object of
    /// the fields of all, enums of one name at the enum of the variants of
    /// all, and what has parts by their place part by part.
    Meet,
    /// The class is what an end was adjusted to. It says nothing more than
    /// the steps before it do, and is not kept.
    Adjustment,
    /// The class is this type, of these parts, because what is above it says
    /// so: a candidate that was applied.
    DecideByUpper {
        constructor: Constructor,
        parts: Vec<ClassId>,
    },
    /// The class is this function: `Fn` of `parameters` giving `result`,
    /// with what it requires.
    Function {
        parameters: Vec<ClassId>,
        result: ClassId,
        requires: Where,
    },
    /// A literal that is of the class takes its default: a use waits for
    /// what the class is, and nothing is left to infer that could say it.
    Default,
    /// This does not hold of the class, as an instance found.
    Refuse(Refusal),
    /// The class is what an application gave: `at` is the id of what it
    /// gave, `candidate` the class whose signature was applied, and `copies`
    /// each variable of that candidate with the class this application has
    /// in its place. What the candidate is here is read from those classes;
    /// a call it brought that was left open where it was written is in turn
    /// the application at the copy of what that call gives.
    Applied {
        at: ClassId,
        candidate: ClassId,
        copies: Vec<(ClassId, ClassId)>,
    },
}

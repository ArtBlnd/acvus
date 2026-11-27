//! The type system, as the solver sees it.

use crate::{ClassId, Known, Store};

/// A type system, as the solver sees it: the value a quotiented class holds,
/// and one function that decides a class.
///
/// The implementing type is the value: a type's constructor, or the failure
/// of a class's bounds to agree on one. The failure is an element of the
/// type and is not the bottom type; [`Domain::decide`] says why.
pub trait Domain
where
    Self: Sized,
{
    /// What is known of `class`, which is still to be decided.
    ///
    /// `store[class]` is what bounds the class: its nodes, and the known
    /// types it has been merged with. Every class those name is read through
    /// `store` too. The answer depends on what the bounds are and on nothing
    /// else: not on the order of a list, and not on which class id stands
    /// for a merged class.
    ///
    /// # The two stages
    ///
    /// A *solution* is a choice of one type for every class still to be
    /// decided, under which every bound of every class holds.
    ///
    /// In [`Stage::Infer`] an answer says only what holds in every solution.
    /// [`Outcome::Decided`] says the class has that value in all of them,
    /// and [`Outcome::Transfer`] says each pair of classes is one type in
    /// all of them. Such an answer discards no solution, so the answers of
    /// different classes can be applied in any order with the same result.
    /// Bounds that have no solution are answered with `Decided` of a
    /// failure. Anything that some solutions have and others do not is
    /// answered [`Outcome::Unknown`].
    ///
    /// In [`Stage::Choose`] an answer may pick among the solutions that are
    /// left: a class with no lower bound takes the type above it, a literal
    /// takes its default. The solver asks in this stage only when no class
    /// has anything to answer in `Infer`, and applies what all classes chose
    /// together, so a choice is made knowing that nothing more can be
    /// inferred, and no choice is made ahead of another. A class that
    /// answers `Unknown` here stays undecided: it is a parameter of the
    /// solved graph.
    ///
    /// # Why a failure is a value and not an `Err`
    ///
    /// Bounds can fail to agree: two constructors meet in one class, a lower
    /// bound fits an upper bound neither as it is nor through a conversion.
    /// `decide` answers each of these with `Outcome::Decided` of a value.
    /// Each reason below is a way the solver breaks if it answers with `Err`
    /// instead.
    ///
    /// 1. A failed class is a quotiented class. A failure is as final as a
    ///    type: no later input turns it into anything else. `Err` would be a
    ///    third state beside [`Class::Set`] and [`Class::Quotient`], which
    ///    the solver would have to store and to tell apart wherever a class
    ///    is referred to.
    ///
    /// 2. What the classes above a failed class become is the type system's
    ///    to say. One disagreement is one failure: a class that takes a
    ///    failed class in fails without being a second one. Which classes do
    ///    so, and what they hold, is a rule about types. If the solver saw
    ///    `Err` it would have to carry that rule, and it knows no type
    ///    system.
    ///
    /// 3. A class that is never quotiented is a parameter of the solved
    ///    graph, and its upper bounds are what the graph requires of that
    ///    parameter. If a failure left its class a set, the failed class
    ///    would be read as a parameter, and a body that fails would come out
    ///    as a signature that asks something of its caller. With the failure
    ///    quotiented, nothing is left to misread.
    ///
    /// 4. The failure is not the bottom type. The bottom type is below every
    ///    type, so a failed class quotiented to bottom agrees with whatever
    ///    is above it, and the failure is gone. Falling back to bottom is
    ///    right for a class with no bound at all, where there is nothing to
    ///    disagree; bounds that are present and disagree need an element of
    ///    their own.
    ///
    /// Where a failure is and what caused it are read off the values once
    /// solving is done. `decide` is given every bound of the class at once,
    /// so a failure can hold all of its causes.
    ///
    /// [`Class::Set`]: crate::Class::Set
    /// [`Class::Quotient`]: crate::Class::Quotient
    fn decide(class: ClassId, store: &Store<Self>, stage: Stage) -> Outcome<Self>;
}

/// What [`Domain::decide`] is allowed to answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Only what holds in every solution.
    Infer,
    /// One of the solutions that are left.
    Choose,
}

/// What [`Domain::decide`] knows of a class.
pub enum Outcome<D> {
    /// The class's type: its value, and the classes of its parts. The parts
    /// are classes the graph already has.
    Decided(Known<D>),
    /// The class has no value yet, and each pair of classes is one type.
    ///
    /// A conversion that takes a lower bound to an upper bound relates the
    /// parts of the one to the parts of the other: where the conversion
    /// leaves a part as it is, the class of that part below and the class of
    /// that part above are the same type. The pairs are those classes. The
    /// two types the conversion goes between stay two classes.
    Transfer(Vec<(ClassId, ClassId)>),
    /// Nothing can be said of the class from what is known now.
    Unknown,
}

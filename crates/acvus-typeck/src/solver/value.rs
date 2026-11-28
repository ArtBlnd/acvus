//! The type system, as the solver sees it.

use super::{ClassId, KnownId, View};

/// A type system, as the solver sees it: what a decided class holds, the
/// tables it names entries of, and one function that decides a class.
///
/// The implementing type is what a class that is still to be decided is
/// given when it is made, and holds until it is decided. The solver keeps it
/// and never looks at it: what it and the bounds of the class amount to is
/// for [`Value::decide`] to say each time it is asked. A class that solving
/// adds, as a part [`Parts::Covariant`] names, is given nothing.
pub trait Value
where
    Self: Sized,
{
    /// What a class holds once it is decided, apart from its parts: a type's
    /// constructor, or the failure of the class's bounds to agree on one. A
    /// class that is written out as a type holds one from the start.
    ///
    /// The failure is an element of this type and is not the bottom type;
    /// [`Value::decide`] says why.
    type Decided;

    /// What values name entries of: the declaration a named type stands
    /// for, a set of fields, the causes of a failure. A value holds the name
    /// of an entry and not the entry, so a value is small however much it
    /// stands for, and is copied without copying that.
    ///
    /// [`Value::decide`] is given the context to write to, because a value
    /// it makes may need an entry that is not there yet: the join of two
    /// sets of fields is a third set. The solver hands the context through
    /// and never looks at it, so it cannot tell when a change to the context
    /// puts an answer out of date. Two things are therefore required of
    /// whoever writes to it, `decide` and the builder of the graph alike:
    ///
    /// - An entry is added and never changed. What a name stood for when an
    ///   answer was given, it stands for ever after.
    /// - An answer does not depend on which entries other answers added. It
    ///   is the same answer whether an entry it needs was there already or
    ///   is added now, up to the name the entry gets.
    type Context;

    /// What is known of `class`, which is still to be decided, or has its
    /// type and has been given bounds since.
    ///
    /// `view.class(class)` is what bounds the class: its nodes, the known
    /// types it has been merged with, and the values it and the classes
    /// merged into it were given. A class that has its type holds that type
    /// and its nodes. Every class those name is read through `view` too,
    /// and `view` is all of the graph there is to read.
    /// The answer depends on what was read, on what the names in it stand
    /// for in `context`, and on nothing else: not on the order of a list,
    /// and not on which class id stands for a merged class.
    ///
    /// # The two stages
    ///
    /// A *solution* is a choice of one type for every class still to be
    /// decided, under which every bound of every class holds.
    ///
    /// In [`Stage::Infer`] an answer says only what holds in every solution.
    /// [`Outcome::Decided`] and [`Outcome::DecidedAs`] say the class has
    /// that value in all of them,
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
    /// # A class that has its type
    ///
    /// Such a class is asked whether its type is above what has been put
    /// below it. An answer that names the type it has leaves it as it is,
    /// and says through pairs and parts what the bounds make of other
    /// classes. An answer of any other value is a failure, which the class
    /// is decided to.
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
    /// [`Class::Set`]: crate::solver::Class::Set
    /// [`Class::Quotient`]: crate::solver::Class::Quotient
    fn decide(
        class: ClassId,
        view: &mut View<'_, Self>,
        stage: Stage,
        context: &mut Self::Context,
    ) -> Outcome<Self>;
}

/// What [`Value::decide`] is allowed to answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Only what holds in every solution.
    Infer,
    /// One of the solutions that are left.
    Choose,
}

/// What [`Value::decide`] knows of a class.
pub enum Outcome<V>
where
    V: Value,
{
    /// The class's type, as a known type the graph does not have yet: its
    /// value, and its parts in the order the type has them.
    Decided { value: V::Decided, parts: Parts },
    /// The class's type is this known type, which the graph has: one that
    /// was read while deciding, out of a class that holds it. The class
    /// then holds the same known type, and none is made.
    DecidedAs(KnownId),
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

/// The parts of the type a class is decided to, by how they stand to the
/// classes they are said with. Every part of one type stands the same way.
pub enum Parts {
    /// Each part is this class.
    Invariant(Vec<ClassId>),
    /// Each part is above the classes named for it.
    ///
    /// A class that holds a known type has its parts already and is decided
    /// to that type: the classes named for a part are put below it. A part
    /// that has its type keeps it, holds them, and is asked whether it is
    /// above them. This is said of such a class only once the known types it
    /// has been merged with are one type, part for part. The rest is about a
    /// class that holds none, whose parts are bounded by nothing else.
    ///
    /// A type that is above several types has, where its part only has to
    /// be above theirs, a part that none of them has: their parts stay what
    /// they are. That part is a class of its own, and the graph cannot have
    /// it before the types below are known. The solver adds it when the
    /// answer is applied: a class still to be decided, with the classes
    /// named for it below it, that was given nothing. Nothing else can be
    /// said of it here, and no class the graph has is changed by it.
    ///
    /// There is one such class for each set of classes. A class named here
    /// that is itself such a class stands for the classes it is above: being
    /// above a class that is exactly above `a` and `b` is being above `a`
    /// and `b`, so the class above `{above {a, b}, c}` is the class above
    /// `{a, b, c}`. Every class that is added is therefore the class above a
    /// set of classes that were not added, and no two are above the same
    /// set. Solving adds no more classes than there are such sets, whether
    /// or not a type is among its own parts: a type that is, comes out as a
    /// class among its own parts, as it does where every part is a class the
    /// graph has.
    ///
    /// A class added this way is exactly above its classes only while it is
    /// by itself. One that has been merged with another class, or been put
    /// above one more, stands for itself from then on, and the count of
    /// classes added no longer covers what is added above it.
    Covariant {
        /// For each part, the classes it is above. None of the lists is
        /// empty, unless the class holds a known type.
        below: Vec<Vec<ClassId>>,
        /// A known type of the same value as the answer. If the parts come
        /// out as its parts, the class holds it and no known type is made.
        /// Which classes the parts are is known only once the answer is
        /// applied, so whether they are the same is not for the type system
        /// to see; that the value is the same, is. Not looked at for a class
        /// that holds a known type.
        like: Option<KnownId>,
    },
}

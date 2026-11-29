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

    /// What is known of `class`, which is still to be decided.
    ///
    /// `view.class(class)` is what bounds the class: the classes below it,
    /// the known types it holds, and the values it and the classes merged
    /// into it were given. Every class those name is read through
    /// `view` too, and `view` is all of the graph there is to read. The
    /// answer depends on what was read, on what the names in it stand for in
    /// `context`, and on nothing else: not on the order of a list, and not
    /// on which class id stands for a merged class.
    ///
    /// # The two stages
    ///
    /// A *solution* is a choice of one type for every class still to be
    /// decided, under which every bound of every class holds.
    ///
    /// In [`Stage::Infer`] an answer says only what holds in every solution.
    /// [`Outcome::Decided`] and [`Outcome::DecidedAs`] say the class has
    /// that value in all of them, and [`Outcome::Transfer`] says each pair
    /// of classes is one type in all of them. Such an answer discards no
    /// solution, so the answers of different classes can be applied in any
    /// order with the same result.
    /// Bounds that have no solution are answered with `Decided` of a
    /// failure. Anything that some solutions have and others do not is
    /// answered [`Outcome::Unknown`].
    ///
    /// [`Stage::Fixpoint`] says that the graph is a fixpoint of inferring: no
    /// class has anything to answer in `Infer`. What a class answers then is
    /// a rule of the type system, and need not hold in every solution: a
    /// class with no lower bound takes the type above it, a literal takes
    /// its default. Every class is asked about that one graph, so an answer
    /// is given knowing that nothing more can be inferred, and none is
    /// given ahead of another. The pairs are applied first, and a value is
    /// applied only in a round whose pairs change nothing, while its answer
    /// is still valid. A class that answers `Unknown` here is left as it is.
    ///
    /// # When a class is asked about
    ///
    /// A class that is a part of a type is asked about once the classes
    /// that hold that type, or are above a class that has it, are decided:
    /// their answers may make it one class with others. So `decide` is
    /// given every bound the class will have. A class that is written out
    /// as a type with a part that is still to be decided is asked about
    /// like any other, and holds that type until it is. One whose parts all
    /// have their types has its type from the start, and is never asked
    /// about.
    ///
    /// # Why a failure is a value and not an `Err`
    ///
    /// Bounds can fail to agree: two constructors meet in one class, a type
    /// below a class is not below the type the class holds.
    /// `decide` answers each of these with `Outcome::Decided` of a value.
    /// Each reason below is a way the solver breaks if it answers with `Err`
    /// instead.
    ///
    /// 1. A failed class is a quotiented class. A failure is as final as a
    ///    type: no later input turns it into anything else. `Err` would be
    ///    one more state for a class, which the solver would have to store
    ///    and to tell apart wherever a class is referred to.
    ///
    /// 2. What the classes above a failed class become is the type system's
    ///    to say. One disagreement is one failure: a class that takes a
    ///    failed class in fails without being a second one. Which classes do
    ///    so, and what they hold, is a rule about types. If the solver saw
    ///    `Err` it would have to carry that rule, and it knows no type
    ///    system.
    ///
    /// 3. A class that is never quotiented is a parameter of the solved
    ///    graph, and the classes it is below are what the graph requires of
    ///    that parameter. If a failure left its class a set, the failed class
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
    fn decide(
        class: ClassId,
        view: &mut View<'_, Self>,
        stage: Stage,
        context: &mut Self::Context,
    ) -> Outcome<Self>;
}

/// What the solver knows of the graph [`Value::decide`] is asked about.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Nothing: inferring may still change the graph. An answer says only
    /// what holds in every solution.
    Infer,
    /// The graph is a fixpoint of inferring: a round of [`Stage::Infer`]
    /// changes nothing, and no two classes are below one another.
    Fixpoint,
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
    /// The class has no value yet, and each pair of classes is one type:
    /// the parts of a type and of a type below it that are the same type,
    /// or the parts that a conversion from a type below the class to the
    /// type the class holds leaves as they are. The two types a conversion
    /// goes between stay two classes.
    ///
    /// Being one type is an equivalence: classes that the pairs join by way
    /// of other classes are one type too, and which two of them a pair
    /// names says nothing. Of the classes so joined, those still to be
    /// decided are made one class. A class that has its type is not
    /// changed: the class they are made comes to hold its type. Classes
    /// that all have their types are not to be joined. Whether they are one
    /// type is for the type system to look into, and the solver panics on
    /// them.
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
    /// A class that holds a known type has its parts already: the classes
    /// named for a part are put below it, and the part is asked about only
    /// after that. A part that has its type is given no bound: what the
    /// class has there is then a class of its own, which holds that type and
    /// is above the classes named. This is said of such a class only once
    /// the known types it holds are one type, part for part. The rest is
    /// about a class that holds none, whose parts are bounded by nothing
    /// else.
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
    /// set. Solving adds no more classes than there are such sets.
    ///
    /// A class added this way is exactly above its classes only while it is
    /// by itself. One that has been merged with another class stands for
    /// itself from then on, and the count of classes added no longer covers
    /// what is added above it.
    Covariant {
        /// For each part, the classes it is above. None of the lists is
        /// empty, unless the class holds a known type.
        below: Vec<Vec<ClassId>>,
        /// Known types of the same value as the answer. If the parts come
        /// out as the parts of one of them, the class holds it and no known
        /// type is made. Which classes the parts are is known only once the
        /// answer is applied, so whether they are the same is not for the
        /// type system to see; that the value is the same, is. Not looked
        /// at for a class that holds a known type.
        like: Vec<KnownId>,
    },
}

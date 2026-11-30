//! The type system, as the solver sees it.

use crate::graph::ClassId;

/// A type system, as the solver sees it: what the ids of a graph are made
/// as, and three functions that say what a class is.
///
/// The solver keeps what the associated types are and never looks at it.
/// What it knows is which ids are one class, which class is below which, and
/// which ids are the parts of an id.
///
/// # What a class goes through
///
/// - It is **decided**: [`TypeModel::decide`] is given the ids of one class
///   and what holds of it, and takes its quotient. The parts of the
///   quotient are decided next.
/// - It is **instantiated**: [`TypeModel::instantiate`] is given the
///   signature of every class below it, and says which classes are thereby
///   one class and what holds of each, as a [`TypeModel::WhereClause`].
/// - It is **generalized**: [`TypeModel::generalize`] makes its signature,
///   once, for the classes above it to be instantiated from.
///
/// An id that classes may be put below is made with its instance, and only
/// such an id has classes below it. A class that nothing is above is not
/// generalized.
///
/// # The order
///
/// The bounds give it. A class is asked for nothing while a class below it
/// has no signature. Once each has, it is instantiated; and it is asked for
/// its signature after its instances have answered: when they are made, or,
/// where one is not ready, in [`Stage::Fixpoint`], after those that rest
/// were asked there and none had anything to say. What `generalize` then
/// says is ready is the signature, for good.
///
/// What is not ready goes through the three stages in turn: it is asked
/// while inferring whenever what it read has changed, once at each fixpoint
/// of that, and once more at a fixpoint that is the last. See [`Stage`].
///
/// So a signature is made of its class, of what is below the class, and of
/// what the instances of the class said. Whoever builds the graph puts
/// below a class whatever its signature depends on: what the body of a
/// function uses, and what it captures, are below the class of the
/// function.
///
/// # What the three may depend on
///
/// An answer depends on what the function was given and read, on what the
/// names in it stand for in the context, and on nothing else: not on the
/// order anything is gone through in, and not on which id names a class.
/// What an answer says is never taken back by a later one.
///
/// # What being below is
///
/// A class that is put below another is one the other is instantiated from,
/// and the solver takes that for an order: classes that are below one
/// another are one type. Where none of them has a signature, each waits
/// for that of the next, and the solver makes them one class, each time
/// nothing is left to infer and before it asks anything in
/// [`Stage::Fixpoint`], without asking. A class that has its signature it
/// leaves as it is: nothing waits for it, and what flows into it and out of
/// it is said by [`TypeModel::instantiate`], as of any other bound. So a
/// type system in which two types that are not one type each flow into the
/// other is not one this solver solves.
///
/// # What ends solving
///
/// The solver asks again only after something has changed, and every change
/// but two happens a number of times that the graph bounds. The two are the
/// type system's: an instance asks for ids, and says where clauses. So
/// solving ends where each instance, over all the times it is asked, asks
/// for finitely many ids and says finitely many where clauses. Nothing
/// checks that.
pub trait TypeModel
where
    Self: Sized,
{
    /// What an id that has no value is made with: what is known of it. Where
    /// nothing is known, it is a hole.
    type Domain;

    /// The one type a class is: a constructor, or the failure of the class
    /// to be one type. The solver cannot tell a failure from any other
    /// quotient.
    type Quotient;

    /// What the classes above a class are instantiated from. It is made
    /// once: [`TypeModel::generalize`] is given it as far as it has been
    /// made, beginning with its default, and hands it back until it is
    /// ready. From then on it is never changed and never made one with
    /// anything: it is only given to [`TypeModel::instantiate`].
    type Signature: Default;

    /// What an id that classes are put below is, of them: its rule, and how
    /// far that has come. Whoever makes the id gives it, and it is the id's
    /// for good: [`TypeModel::instantiate`] is given it and hands it back
    /// each time, ready or not, whatever becomes of the class. There is no
    /// instance but one that was given.
    type Instance;

    /// What holds of one class: which value it is to be, and of what parts.
    /// The solver hands it to [`TypeModel::decide`] with the class, and
    /// keeps none of it: what it says is in the quotient from then on.
    type WhereClause;

    /// What the values here name entries of. The functions are given it to
    /// write to; an entry is added and never changed, and no answer depends
    /// on which entries other answers added.
    type Context;

    /// The quotient of one class, if what is in it is one type yet.
    ///
    /// `nodes` are the quotient the class has, if it has one, and what the
    /// ids that have come into it since were made as: each id of a class is
    /// given once, and after that the quotient stands for it.
    /// `where_clause` is what [`TypeModel::instantiate`] said holds of the
    /// class, when that is why it is asked.
    ///
    /// It is asked when a where clause is said of the class, when two
    /// classes are made one and one of them has a value, and, in
    /// [`Stage::Fixpoint`] and again in [`Stage::AtLastFixpoint`], of a
    /// class that still has none.
    fn decide<'g, N>(
        nodes: N,
        where_clause: Option<Self::WhereClause>,
        stage: Stage,
        context: &mut Self::Context,
    ) -> Option<Decided<Self::Quotient>>
    where
        N: Iterator<Item = Held<'g, Self>>,
        Self: 'g;

    /// Brings the instance a class is of what is below it further.
    ///
    /// `signatures` are those of the classes below the class, each with the
    /// class it is the signature of: it is not asked until every one of
    /// them has its signature. `holes` are the ids that were added for it,
    /// in the order it asked for them.
    ///
    /// It is asked again whenever its class, or a class it read when it
    /// was last asked, has changed, once more in [`Stage::Fixpoint`], and
    /// once more in [`Stage::AtLastFixpoint`], until it is ready. One that
    /// is ready has said all there is of what is below its class now: it is
    /// asked again, as it was handed back, when a class is put below its
    /// class or a class below has a signature the class was not given.
    /// Its class being made one with another is not such a change.
    fn instantiate<'g, S, R>(
        so_far: Self::Instance,
        signatures: S,
        holes: &[ClassId],
        read: &mut R,
        stage: Stage,
        context: &mut Self::Context,
    ) -> Instantiated<Self>
    where
        S: Iterator<Item = (ClassId, &'g Self::Signature)>,
        R: Read<'g, Self>,
        Self: 'g;

    /// Brings the signature of a class further.
    ///
    /// `instances` are those of the class, each as it was last handed back:
    /// a signature is made of what they have come to.
    ///
    /// It is asked once every class below the class has its signature and
    /// the instances of the class have answered: see [`TypeModel`]. Until it
    /// is ready it is asked again whenever the class, or a class it read
    /// when it was last asked, has changed, in [`Stage::Fixpoint`], and in
    /// [`Stage::AtLastFixpoint`].
    /// What it says is ready is made at once, and it is not asked again.
    fn generalize<'g, I, R>(
        so_far: Self::Signature,
        instances: I,
        read: &mut R,
        stage: Stage,
        context: &mut Self::Context,
    ) -> Step<Self::Signature>
    where
        I: Iterator<Item = &'g Self::Instance>,
        R: Read<'g, Self>,
        Self: 'g;
}

/// What the solver knows of the graph when it asks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Nothing: asking may still change the graph.
    Infer,
    /// The graph is a fixpoint of inferring: nothing that is asked in
    /// [`Stage::Infer`] has anything more to answer, and no two classes that
    /// have no signature are below one another. What is answered now is a
    /// rule of the type system that adds to the graph: a literal takes its
    /// default, a signature is made of a class whose instance is not ready.
    ///
    /// It is not the last word. Instances are asked first; signatures only
    /// once those answer nothing; and classes without a value only once
    /// those do too. Each of the three is asked about one graph, before any
    /// answer of it is applied; but an instance is asked while signatures
    /// and classes are still to be, and what one answers may be what
    /// another was waiting for. So nothing is to be given up here for want
    /// of what is not known yet.
    Fixpoint,
    /// The graph is a fixpoint, and it is the last: everything that is asked
    /// in [`Stage::Fixpoint`] was asked about it and had nothing to answer.
    ///
    /// Whatever is still not made, and every class that still has no value,
    /// is asked once more, all about this one graph, before any answer is
    /// applied. What is not answered now is not asked again unless the graph
    /// changes: so this is where what cannot be told is settled, or refused.
    /// A type system is told this by the solver because it cannot tell it
    /// itself: whether anything is left that may still change the graph is
    /// known to the solver alone.
    AtLastFixpoint,
}

/// What an id of a graph is made as. Its parts are the id's.
pub enum Node<M>
where
    M: TypeModel,
{
    /// Something that has no value, and what is known of it.
    Domain(M::Domain),
    /// A constructor.
    Value(M::Quotient),
}

/// One of what [`TypeModel::decide`] is given, or what a class is read as:
/// what an id was made as, and its parts in the order of their places.
pub struct Held<'g, M>
where
    M: TypeModel,
{
    pub node: &'g Node<M>,
    pub parts: &'g [ClassId],
}

/// Classes that are one class: at least one.
pub struct Same {
    pub first: ClassId,
    pub rest: Vec<ClassId>,
}

impl Same {
    /// `classes` as one class, when there is any.
    pub fn of<I>(classes: I) -> Option<Self>
    where
        I: IntoIterator<Item = ClassId>,
    {
        let mut classes = classes.into_iter();
        let first = classes.next()?;
        Some(Self {
            first,
            rest: classes.collect(),
        })
    }
}

impl From<ClassId> for Same {
    fn from(first: ClassId) -> Self {
        Self {
            first,
            rest: Vec::new(),
        }
    }
}

/// The quotient of a class: its value, and for each place of the value the
/// classes that are its part there, which are thereby one class and are
/// decided next.
pub struct Decided<Q> {
    pub quotient: Q,
    pub parts: Vec<Same>,
}

/// What making a signature has come to: as [`std::task::Poll`] is, except
/// that what is being made is handed over and back.
pub enum Step<T> {
    /// It is made, and the function is not asked again.
    Ready(T),
    /// It is not made yet. The function is asked again with what it hands
    /// back.
    Pending(T),
}

/// What instantiating a class has come to.
///
/// Either way it says what it has found so far, as where clauses: each is
/// said of classes that are thereby one class. They are made one, and
/// [`TypeModel::decide`] is given the class with the clause.
pub enum Instantiated<M>
where
    M: TypeModel,
{
    /// It has said all there is of what is below its class now. It is kept
    /// as `so_far`, and the function is asked again with it when what is
    /// below changes.
    Ready {
        so_far: M::Instance,
        where_clauses: Vec<(Same, M::WhereClause)>,
    },
    /// It is not made yet. The function is asked again with `so_far`.
    Pending {
        so_far: M::Instance,
        /// Ids to be added for the instance, each made with this domain.
        /// They are handed over the next time it is asked, which is at
        /// once.
        holes: Vec<M::Domain>,
        where_clauses: Vec<(Same, M::WhereClause)>,
    },
}

/// A graph, to be read for one answer.
///
/// Whatever is read is recorded, and what was read is what the answer
/// depends on, with the class that is asked about: the function is asked
/// again when one of those classes has changed. What it read for an answer
/// before that one is forgotten. Nothing here changes the graph, and there
/// is no other way to it, so that holds for whatever implements this.
pub trait Read<'g, M>
where
    M: TypeModel + 'g,
{
    /// The class that is asked about.
    fn class(&self) -> ClassId;

    /// The name of the class `id` is in. Two ids are of one class exactly
    /// when this is the same for both.
    fn find(&mut self, id: ClassId) -> ClassId;

    /// The quotient of the class of `id`, if it has one: its value and its
    /// parts.
    fn quotient(&mut self, id: ClassId) -> Option<(&'g M::Quotient, &'g [ClassId])>;

    /// What [`TypeModel::decide`] would be given of the class of `id`: its
    /// quotient, if it has one, and what has come into it since.
    fn nodes(&mut self, id: ClassId) -> impl Iterator<Item = Held<'g, M>> + use<'g, Self, M>;

    /// The instances that are not ready and come up again when the class
    /// of `id` changes, as far as each has been made: those that read it
    /// when they were last asked, as those of the class itself did, and
    /// those of the class that wait for a signature below it. They are what
    /// is still asked of the class.
    fn waiting(&mut self, id: ClassId) -> impl Iterator<Item = &'g M::Instance> + use<'g, Self, M>;
}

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
///   and what holds of it, reads what is below it, and takes its quotient.
///   The parts of the quotient are decided next.
/// - It is **instantiated**: [`TypeModel::instantiate`] is given the
///   instance the class was given and the signature of every class below
///   it, and says which classes are thereby one class and what holds of
///   each, as a [`TypeModel::WhereClause`].
/// - It is **generalized**: [`TypeModel::generalize`] is given the signature
///   the class was given (or last handed back) and the ready instances of the
///   class, and advances it toward [`Generalized::Ready`] for the classes
///   above it to be instantiated from.
///
/// A class that was given no instance is not instantiated, and one that was
/// given no signature is not generalized.
///
/// # The order
///
/// The bounds give it. A class is asked for nothing while a class below it
/// has no signature. Once each has, it is instantiated; and it is asked for
/// its signature once its instances are made, and not before: a class of
/// which an instance is not ready has no signature. Once `generalize` returns
/// [`Generalized::Ready`], that signature is permanent for good.
///
/// An instance or signature that is not ready goes through the three stages in
/// turn: it is asked while inferring whenever what it read has changed, once
/// at each fixpoint of that, and once more at a fixpoint that is the last. See
/// [`Stage`].
///
/// So a signature is made of its class, of what is below the class, and of
/// what the instances of the class came to. Whoever builds the graph puts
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
/// but one happens a number of times that the graph bounds. The one is the
/// type system's: an instance says where clauses. So solving ends where each
/// instance, over all the times it is asked, says finitely many where
/// clauses. Nothing checks that.
///
/// Nothing that is asked adds to the graph: the ids and the bounds are those
/// the graph was built with. What is asked reads the graph, and says which
/// classes are one and what holds of each.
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

    /// What the classes above a class are instantiated from. Whoever builds
    /// the graph gives an initial value to the class via
    /// [`Solver::signature`](crate::Solver::signature): the solver makes none.
    /// [`TypeModel::generalize`] is given it and hands it back as
    /// [`Generalized::Pending`] until it returns [`Generalized::Ready`]. Once
    /// ready, that signature is never changed; merging two classes keeps the
    /// signatures of both.
    type Signature;

    /// What a class is of the signatures below it. Whoever builds the graph
    /// gives it to the class: the solver makes none.
    /// [`TypeModel::instantiate`] is given it and hands it back, and each
    /// time after that is given what it last handed back, whatever has
    /// become of the class.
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
    /// The lower bounds of the class are not handed to it: `read` answers
    /// which classes are below which ([`ReadBelow::below`]), of the class
    /// and of every class that is read, and what each of those is.
    /// `where_clause` is what [`TypeModel::instantiate`] said holds of the
    /// class, when that is why it is asked.
    ///
    /// It is asked when a where clause is said of the class, when two
    /// classes are made one and one of them has a value, and, in
    /// [`Stage::Fixpoint`] and again in [`Stage::AtLastFixpoint`], of a
    /// class that still has none.
    fn decide<'g, N, R>(
        nodes: N,
        where_clause: Option<Self::WhereClause>,
        read: &mut R,
        stage: Stage,
        context: &mut Self::Context,
    ) -> Option<Decided<Self::Quotient>>
    where
        N: Iterator<Item = Held<'g, Self>>,
        R: ReadBelow<'g, Self>,
        Self: 'g;

    /// Brings the instance a class is of what is below it further.
    ///
    /// `so_far` is the instance as the class was given it, or as this last
    /// handed it back. `signatures` are those of the classes below the
    /// class, each with the class it is the signature of: it is not asked
    /// until every one of them has its signature.
    ///
    /// Until it is ready it is asked again whenever its class, or a class it
    /// read when it was last asked, has changed, once more in
    /// [`Stage::Fixpoint`], and once more in [`Stage::AtLastFixpoint`]. Once
    /// it is ready it is asked again when a class is put below its class, or
    /// a class below has a signature it had not.
    fn instantiate<'g, S, R>(
        so_far: Self::Instance,
        signatures: S,
        read: &mut R,
        stage: Stage,
        context: &mut Self::Context,
    ) -> Instantiated<Self>
    where
        S: Iterator<Item = (ClassId, &'g Self::Signature)>,
        R: ReadBelow<'g, Self>,
        Self: 'g;

    /// Advances the signature of a class.
    ///
    /// It is the twin of [`TypeModel::instantiate`], and differs from it in
    /// one thing: `instantiate` is of what is below its class, and this of
    /// what is above. `instantiate` is given the signature of every class
    /// below and is asked again each time one of them has its signature;
    /// this reads the classes above ([`ReadAbove::above`]), of its class and
    /// of every class that is read, and is asked again each time one above
    /// its class gets its quotient. The instances of a class are read with
    /// it ([`ReadAbove::instances`]): those of its own class, and those of a
    /// class above. It is given
    /// no way to what is below, as [`TypeModel::decide`] and `instantiate`
    /// are given none to what is above.
    ///
    /// `so_far` is the signature as the class was given it via
    /// [`Solver::signature`](crate::Solver::signature), or as this last handed
    /// it back in [`Generalized::Pending`]. It is asked only when every class
    /// below the class has a ready signature and every instance of the class
    /// is ready: those are read as any others are
    /// ([`ReadAbove::instances`]), each as it was handed back.
    ///
    /// Until it returns [`Generalized::Ready`], it is asked again whenever a
    /// class above its class gets its quotient, whenever its class or a class
    /// it read when it was last asked changes, once more in
    /// [`Stage::Fixpoint`], and once more in [`Stage::AtLastFixpoint`].
    ///
    /// Once it returns [`Generalized::Ready`], that signature is permanent
    /// for good and it is never asked again, whatever becomes of what is
    /// above. So how far it is to wait for what is above is not something it
    /// can find out later: it is written in the signature the class is given
    /// when the graph is built, and that is what keeps what the classes above
    /// are instantiated from from ever changing under them.
    fn generalize<'g, R>(
        so_far: Self::Signature,
        read: &mut R,
        stage: Stage,
        context: &mut Self::Context,
    ) -> Generalized<Self::Signature>
    where
        R: ReadAbove<'g, Self>,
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
    /// default.
    ///
    /// It is not the last word. Instances are asked first, and classes
    /// without a value only once those answer nothing. Each of the two is
    /// asked about one graph, before any answer of it is applied; but an
    /// instance is asked while classes are still to be, and what one answers
    /// may be what another was waiting for. So nothing is to be given up
    /// here for want of what is not known yet.
    Fixpoint,
    /// The graph is a fixpoint, and it is the last: everything that is asked
    /// in [`Stage::Fixpoint`] was asked about it and had nothing to answer.
    ///
    /// Three phases run in strict priority order, each re-entering inference
    /// if it changes the graph:
    /// 1. Every valueless class still awaiting a decision (`decide`);
    /// 2. Once `decide` has nothing left, every resting generalization (`generalize`);
    /// 3. Once neither `decide` nor `generalize` has work left, every resting
    ///    instance (`instantiate`).
    ///
    /// Within each phase, all eligible items are asked against the same
    /// snapshot graph before any answer is applied. What does not answer now
    /// is not asked again unless the graph changes: so this is where what
    /// cannot be told is settled, or refused.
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

/// What instantiating a class has come to.
///
/// Either way it hands the instance back as `so_far`, which is what the
/// function is given the next time it is asked, and says what it has found
/// so far, as where clauses: each is said of classes that are thereby one
/// class. They are made one, and [`TypeModel::decide`] is given the class
/// with the clause.
pub enum Instantiated<M>
where
    M: TypeModel,
{
    /// The instance is made. The function is not asked again until what is
    /// below the class is not what it was.
    Ready {
        so_far: M::Instance,
        where_clauses: Vec<(Same, M::WhereClause)>,
    },
    /// It is not made yet: the function is asked again.
    Pending {
        so_far: M::Instance,
        where_clauses: Vec<(Same, M::WhereClause)>,
    },
}

/// What generalizing a class has come to.
pub enum Generalized<S> {
    /// The signature is ready and permanent for good.
    Ready(S),
    /// It is not ready yet: `generalize` will be asked again with this state
    /// when a watched class changes or at the next fixpoint stage.
    Pending(S),
}

/// A graph, to be read for one answer.
///
/// This is what every answer reads. What is below a class and what is above
/// it are read through [`ReadBelow`] and [`ReadAbove`], and an answer is
/// given one of the two: which, is what it is of.
///
/// Whatever is read is recorded, and what was read is what the answer
/// depends on, with the class that is asked about: an instance that is not
/// ready is asked again when one of those classes has changed. What it read
/// for an answer before that one is forgotten. Nothing here changes the
/// graph, and there is no other way to it, so that holds for whatever
/// implements this.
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
}

/// A graph as [`TypeModel::decide`] and [`TypeModel::instantiate`] read it:
/// they are of what is below a class, and read downward.
pub trait ReadBelow<'g, M>: Read<'g, M>
where
    M: TypeModel + 'g,
{
    /// The lower bounds of the class of `id`: every class that was put
    /// below it, each once and as the class it now is, in no order, but for
    /// those a signature is of. A class a signature is of is made of what is
    /// above it: what it is below reads it through [`TypeModel::instantiate`],
    /// which is given its signature, and not as a lower bound.
    fn below(&mut self, id: ClassId) -> impl Iterator<Item = ClassId> + use<'g, Self, M>;
}

/// A graph as [`TypeModel::generalize`] reads it: it is of what is above a
/// class, and reads upward.
pub trait ReadAbove<'g, M>: Read<'g, M>
where
    M: TypeModel + 'g,
{
    /// The classes above the class of `id`: every class it was put below,
    /// each once and as the class it now is, in no order.
    fn above(&mut self, id: ClassId) -> impl Iterator<Item = ClassId> + use<'g, Self, M>;

    /// The instances of the class of `id`, in no order, each as far as it
    /// has come: as the class was given it, or as
    /// [`TypeModel::instantiate`] last handed it back, whether it is ready
    /// or not. They are what the class is still to be made of, and what it
    /// was made of.
    fn instances(
        &mut self,
        id: ClassId,
    ) -> impl Iterator<Item = &'g M::Instance> + use<'g, Self, M>;
}

//! What a domain tells the solver about its values.
//!
//! # Terms
//!
//! - The *solver* is the code that uses the traits of this module. A
//!   *domain* is a type that implements them. The solver keeps what is of the
//!   types a domain names and passes it back to the domain; it does not
//!   look inside.
//! - A *vertex* is a place for one value. With every
//!   vertex the solver keeps a *content*, of the type `Content`,
//!   that the domain gave when the vertex was made.
//! - A *value*, of the type `Value`, is what a vertex takes, apart from
//!   its parts. A vertex *takes* a value at most once, and that value
//!   never changes.
//! - A value has *parts*, each at a *position*, of the type `Position`. A
//!   part is a vertex.
//! - The *constructor* of a value, of the type `Constructor`, is what the domain
//!   gives for it.
//! - A *relation* is recorded between two vertices, its *ends*. It is either
//!   *labelled*: it goes from one end, its *source*, to the other, its
//!   *target*, and carries a *label*, of the type `Label`; or it says that
//!   the two are the *same*: they are places for one and the same value.
//!   For being the same, either vertex may be taken as the source.
//! - A *kind* is a number in `0..16`, and a *kind set* is a set of kinds. A
//!   relation *brings* a kind set to each of its ends. What it brings to an
//!   end has been brought there once the vertex at its other end has taken a
//!   value. The domain chooses what each kind stands for. The solver keeps,
//!   for every vertex, the set of kinds of what may still be brought to it;
//!   a kind in that set is *pending* at the vertex.
//! - A kind has a *nature*: a *level*, a number, at which what is of that
//!   kind is *read*, or none; whether what is of that kind *shares a
//!   constructor*, which is to say that the two ends of a relation that brings it
//!   must be values of one constructor; and whether it *contracts*, which is to
//!   say that two vertices, the value of each of which comes from the other
//!   only through what is of that kind, are one vertex.
//! - A *table* gives a kind set for every kind.
//! - To *hand down* a relation between two values is to replace it by relations
//!   between parts of the one and parts of the other, and by new vertices
//!   that have each taken a value from the start.
//! - To *decide* a vertex at a level is to say, from the contents kept
//!   with it and from the values at the other ends of the relations it reads at
//!   that level or a lower one, what value it takes. The contents are
//!   those of all the vertices that were found to be one vertex with it.
//! - The *shared constructor* of a vertex is the constructor of a value it
//!   was told to have one constructor with, once one of them has one; or
//!   that there is none; it is unknown until it is one of the two.
//! - A *rule*, of the type `Rule`, is what the domain hands to the solver
//!   to keep, with a list of vertices, its *operands*. A rule
//!   *fires* at most once.
//! - A *question* of a rule names one of its operands, a list of positions,
//!   and a *fact*. Taking, from the operand, the part at each position in
//!   turn of the value the vertex reached so far has taken, the question
//!   *ends* at a vertex; the fact is the shared constructor of that
//!   vertex, or the value it has taken.
//! - A *record* is one thing a rule that fires has the solver record: a new
//!   vertex, a new vertex that has taken a value from the start, a
//!   relation, or a further rule. A record names a vertex by an operand of the
//!   rule, or by a vertex an earlier record of the same list made, and a
//!   list of positions to take from it.
//!
//! # What the solver asks, and when
//!
//! - `brings` is asked about a relation and one of its ends, and `nature` about
//!   a kind. Their answers depend on nothing else.
//! - `constructor` is asked once for a value, when a vertex takes it.
//! - `position` is asked about a value and a position: when a vertex is
//!   named as the part there, when the part there is wanted and none was
//!   named, and when a relation is handed down to the part there. Where the
//!   value has a part there, the answer gives the table for that part and
//!   the content of a vertex the solver makes to be that part.
//! - `hand_down` is asked once for a relation, when both its ends have taken
//!   values.
//! - `decide_vertex` is asked about a vertex at a level when no kind read at
//!   that level or a lower one is pending at it. Every relation it reads at
//!   that level or a lower one then has a value at its other end. It is
//!   asked at the levels in increasing order, each at most once, until it
//!   answers a value. After the highest level at which a kind is read,
//!   `decide_vertex_at_last` is asked in its place; it answers a value.
//! - `poll` is asked about a rule that has not fired, with every question
//!   the rule asked so far and the answer it was given. It answers with a
//!   further question, or with the records the rule fires with. It is asked
//!   again, with one more answer, when the answer to the question it asked
//!   is known.
//! - `poll` is also asked with an answer *withheld*: the answer is not
//!   known, and will not be before the rule, or a rule that is stuck with
//!   it, fires. That is done only where the rule cannot go on otherwise. It
//!   may then also answer that it is stuck: without the answers that were
//!   withheld it cannot fire.
//!
//! # What the solver does not know
//!
//! The solver knows no value that is an error, and none of its records says
//! of a vertex, a class, a relation or a rule that it failed. Whatever a
//! domain does not accept it answers as it answers anything else: with a
//! value, or with records. Whether a value says that something is wrong,
//! where, and for what, is the domain's to put into its values, its
//! contents and its labels, and to read back from them.
//!
//! The solver stops, with nothing more decided, in one case that it finds
//! by itself: where what is recorded has no answer, because a value would
//! hold itself as a part, or because nothing of some vertices, classes and
//! rules can be decided, known or fired before another of them is.
//!
//! # What the solver relies on
//!
//! 1. Every answer depends only on the arguments and on what the domain was
//!    made with. The same question has the same answer whenever it is asked.
//! 2. A kind that contracts shares a constructor. Being the same brings at
//!    least one kind to each end, and every kind it brings contracts. A relation
//!    that brings a kind that shares a constructor to one of its ends brings
//!    such a kind to the other.
//! 3. Let a relation between two values be handed down to a relation between the
//!    part of the one at position `p` and the part of the other at position
//!    `q`. Then what the relation below brings to the part at `p` is contained
//!    in the image, under the table the domain gives for the one value at
//!    `p`, of what the relation above brought to that value; and likewise for
//!    the part at `q`. A value handed down as a new vertex has no part.
//! 4. What `decide_vertex` and `decide_vertex_at_last` answer does not depend on the
//!    order in which the contents, or the inputs, are given.
//! 5. The records a rule fires with name only operands of the rule,
//!    vertices made by earlier records of the list, and parts of vertices
//!    that have taken values. To a vertex that was there before the rule
//!    fired they bring only kinds that were pending at it, and they leave no
//!    kind pending at such a vertex that was not pending at it before.
//! 6. A rule asks no question twice.
//! 7. What `poll` answers with an answer withheld is not undone by that
//!    answer: asked again with any answer in its place, it fires with the
//!    same records. And it answers that it is stuck only when an answer was
//!    withheld.
//! 8. Two vertices that were told to have one constructor may come to be
//!    told so of two different ones. The shared constructor of each is then
//!    one of the two, and which is not said. Nothing the domain answers may
//!    come to differ by which it is.
//!
//! The solver checks the first two sentences of statement 2 once, before
//! anything is recorded, the third each time a relation is recorded, statement
//! 3 each time it hands a relation down, and statements 5 and 6 as a rule asks
//! and fires; it panics where one fails. It does not check statements 1,
//! 4 and 8, nor the first sentence of statement 7. What `decide_vertex` answers
//! can depend on nothing that is read at a higher level, because it is
//! given nothing of it.

use crate::structure::pending::{Kinds, Table};

/// One of the two vertices of a relation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum End {
    Source,
    Target,
}

/// A relation between two vertices: labelled, going from the first to the
/// second and carrying a label, or saying that the two are the same.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Relation<L> {
    Labelled(L),
    Same,
}

/// The nature of a kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Nature {
    /// The level at which what is of the kind is read, or none.
    pub level: Option<usize>,
    /// Whether the two ends of a relation that brings the kind must be values
    /// of one constructor.
    pub shares: bool,
    /// Whether two vertices whose values come from each other only through
    /// what is of the kind are one vertex.
    pub contracts: bool,
}

/// One thing that replaces a relation between two values.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Handed<P, L, V> {
    /// A relation between the part of the one value at `source` and the
    /// part of the other at `target`. Where it is labelled, the first part
    /// is its source.
    Between {
        source: P,
        target: P,
        relation: Relation<L>,
    },
    /// A new vertex that has taken this value from the start, with no part.
    Made(V),
}

/// What handing a relation down gives: what replaces it.
pub type HandedDown<D> =
    Vec<Handed<<D as Values>::Position, <D as Declared>::Label, <D as Values>::Value>>;

/// What a value has at a position where it has a part.
pub struct Place<C> {
    /// For every kind of what may be brought to the value, the kinds of
    /// what that may bring to its part at the position.
    pub below: Table,
    /// The content of a new vertex made to be the part at the position.
    pub content: C,
}

/// The kinds, and what a relation brings.
pub trait Declared {
    type Label: Copy;

    /// The kinds of what `relation` brings to the vertex at `end`.
    fn brings(relation: Relation<Self::Label>, end: End) -> Kinds;

    /// The nature of `kind`.
    fn nature(kind: usize) -> Nature;
}

/// Values, their parts, and how a relation between two values is handed down.
pub trait Values: Declared {
    type Value;
    type Position: Clone + Ord;
    type Constructor: Clone + Eq;
    type Content;

    fn constructor(&self, value: &Self::Value) -> Self::Constructor;

    /// What `value` has at `position`, or nothing when it has no part
    /// there.
    fn position(
        &self,
        value: &Self::Value,
        position: &Self::Position,
    ) -> Option<Place<Self::Content>>;

    /// What replaces `relation` from `source` to `target`.
    fn hand_down(
        &self,
        relation: Relation<Self::Label>,
        source: &Self::Value,
        target: &Self::Value,
    ) -> HandedDown<Self>;
}

/// One relation a vertex reads, as it is given to `decide_vertex`: the relation, the
/// end of it the vertex is at, and the value at its other end.
pub struct Input<'a, D>
where
    D: Values + ?Sized,
{
    pub relation: Relation<D::Label>,
    pub end: End,
    pub value: &'a D::Value,
}

/// What deciding a vertex answers before the last question.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Verdict<V> {
    /// The vertex takes this value.
    Value(V),
    /// What is read at this level does not say; the next level is to be
    /// asked.
    Next,
}

/// Deciding a vertex from what was brought to it.
pub trait Decides: Values {
    /// Decides a vertex at `level` from `contents`, the contents
    /// kept with it, and `inputs`, the relations it reads at that level or a
    /// lower one.
    fn decide_vertex(
        &self,
        level: usize,
        contents: &[Self::Content],
        inputs: &[Input<'_, Self>],
    ) -> Verdict<Self::Value>;

    /// Decides a vertex from `contents` and from `inputs`, every
    /// relation it reads, when no level said.
    fn decide_vertex_at_last(
        &self,
        contents: &[Self::Content],
        inputs: &[Input<'_, Self>],
    ) -> Self::Value;
}

/// What a question asks about the vertex it ends at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fact {
    SharedConstructor,
    Decision,
}

/// A question of a rule.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Ask<P> {
    /// The index of the operand among the operands of the rule.
    pub operand: usize,
    pub path: Vec<P>,
    pub fact: Fact,
}

/// The answer to a question.
pub enum Answer<'a, D>
where
    D: Values + ?Sized,
{
    /// A value on the way has no part at the position the question takes.
    NoPart,
    /// The shared constructor of the vertex the question ends at.
    Constructor(&'a D::Constructor),
    /// The vertex the question ends at has no shared constructor.
    NoConstructor,
    /// The value the vertex the question ends at has taken.
    Value(&'a D::Value),
    /// The answer is not known, and will not be before the rule, or a rule
    /// that is stuck with it, fires.
    Withheld,
}

/// A question a rule asked, with the answer it was given.
pub type Known<'a, D> = (&'a Ask<<D as Values>::Position>, Answer<'a, D>);

/// What a record starts from to name a vertex.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Start {
    /// The operand of the rule with this index.
    Operand(usize),
    /// The vertex made by the record that is this many, counting from
    /// zero, among the records of the list that make a vertex.
    Made(usize),
}

/// A vertex as a record names it: where to start, and the positions to
/// take from there, each the part at that position of the value the
/// vertex reached so far has taken.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Named<P> {
    pub start: Start,
    pub path: Vec<P>,
}

/// One thing a rule that fires has the solver record.
pub enum Record<D>
where
    D: Rules + ?Sized,
{
    /// A new vertex with this content. It makes a vertex.
    AddVertex(D::Content),
    /// A new vertex that has taken `value`, with each named vertex as
    /// its part at the listed position. It makes a vertex.
    AddValuedVertex {
        value: D::Value,
        parts: Vec<(D::Position, Named<D::Position>)>,
    },
    /// A labelled relation with `label` from `source` to `target`.
    Relate {
        source: Named<D::Position>,
        label: D::Label,
        target: Named<D::Position>,
    },
    /// `left` and `right` being the same.
    Same {
        left: Named<D::Position>,
        right: Named<D::Position>,
    },
    /// A further rule, with each named vertex as an operand and the
    /// listed kind set as its role there.
    Defer {
        rule: D::Rule,
        operands: Vec<(Named<D::Position>, Kinds)>,
    },
}

/// What a rule does next.
pub enum Step<D>
where
    D: Rules + ?Sized,
{
    /// It needs the answer to this question.
    Ask(Ask<D::Position>),
    /// It fires, with these records, in this order.
    Fire(Vec<Record<D>>),
    /// Without the answers that were withheld it cannot fire.
    Stuck,
}

/// What the domain has the solver keep until it is to act.
pub trait Rules: Values {
    type Rule;

    /// What `rule` does next, given every question it asked so far with
    /// its answer.
    fn poll(&self, rule: &Self::Rule, known: &[Known<'_, Self>]) -> Step<Self>;
}

/// Everything a domain tells the solver.
pub trait Domain: Values + Decides + Rules {}

impl<D> Domain for D where D: Values + Decides + Rules {}

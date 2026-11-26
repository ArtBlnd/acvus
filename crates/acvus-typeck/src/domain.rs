//! What a domain tells the solver about its types.
//!
//! # Terms
//!
//! - The *solver* is the code that uses the traits of this module. A
//!   *domain* is a type that implements them. The solver holds values of the
//!   types a domain names and passes them back to the domain; it does not
//!   look inside them.
//! - A *variable* stands for one type that is not yet known. With every
//!   variable the solver keeps a *content*, a value of the type `Content`
//!   that the domain gave when the variable was made.
//! - A *whole* is one type as far as it is known without its parts: a value
//!   of the type `Whole`. A variable *becomes* a whole at most once, and that
//!   whole never changes.
//! - A whole has *parts*, each at a *position*, a value of the type
//!   `Position`. A part is a variable.
//! - The *category* of a whole is a value of the type `Category` that the
//!   domain gives for it.
//! - A *relation* goes from one variable, its *source*, to another, its
//!   *target*, and carries a *label*, a value of the type `Label`.
//! - Two variables can be said to be the *same*: they stand for one type.
//! - A *bond* between two variables, its *ends*, is either a relation
//!   between them or their being the same. For being the same, either
//!   variable may be taken as the source.
//! - A *kind* is a number in `0..16`, and a *kind set* is a set of kinds. A
//!   bond *brings* a kind set to each of its ends. The domain chooses what
//!   each kind stands for. The solver keeps, for every variable, the set of
//!   kinds of what may still be brought to it.
//! - A kind has a *nature*: a *level*, a number, at which what is of that
//!   kind is *read*, or none; whether what is of that kind *shares a
//!   category*, which is to say that the two ends of a bond that brings it
//!   must be wholes of one category; and whether it *contracts*, which is to
//!   say that two variables, the type of each of which comes from the other
//!   only through what is of that kind, are one variable.
//! - A *table* gives a kind set for every kind.
//! - To *hand down* a bond between two wholes is to replace it by bonds
//!   between parts of the one and parts of the other.
//! - To *contract* a variable at a level is to say, from the contents kept
//!   with it and from the wholes at the other ends of the bonds it reads at
//!   that level or a lower one, what whole it becomes. The contents are
//!   those of all the variables that were found to be one variable with it.
//! - The *shared category* of a variable is the category of the wholes it
//!   must have one category with, once one of them has one; or that there
//!   is none; it is unknown until it is one of the two.
//! - A *rule* is a value of the type `Rule` that the domain hands to the
//!   solver to keep, with a list of variables, its *operands*. A rule
//!   *fires* at most once.
//! - A *question* of a rule names one of its operands, a list of positions,
//!   and a *fact*. Taking, from the operand, the part at each position in
//!   turn of the whole the variable reached so far has become, the question
//!   *ends* at a variable; the fact is the shared category of that
//!   variable, or the whole it has become.
//! - A *record* is one thing a rule that fires has the solver record: a new
//!   variable, a new variable that has become a whole from the start, a
//!   bond, or a further rule. A record names a variable by an operand of the
//!   rule, or by a variable an earlier record of the same list made, and a
//!   list of positions to take from it.
//! - An *origin* is a value of the type `Origin` that the solver is given
//!   with everything it is told to record, and gives back with a refusal.
//! - A *refusal* is a value of the type `Refusal`: the domain's account of
//!   why something it was asked about is not accepted.
//!
//! # What the solver asks, and when
//!
//! - `brings` is asked about a bond and one of its ends, and `nature` about
//!   a kind. Their answers depend on nothing else.
//! - `category` is asked once for a whole, when a variable becomes it.
//! - `position` is asked about a whole and a position: when a variable is
//!   named as the part there, when the part there is wanted and none was
//!   named, and when a bond is handed down to the part there. Where the
//!   whole has a part there, the answer gives the table for that part and
//!   the content of a variable the solver makes to be that part.
//! - `hand_down` is asked once for a bond, when both its ends have become
//!   wholes.
//! - `contract` is asked about a variable at a level when nothing of a kind
//!   read at that level or a lower one may still be brought to it, and every
//!   bond it reads at that level or a lower one has a whole at its other
//!   end. It is asked at the levels in increasing order, each at most once,
//!   until it answers a whole or a refusal. After the highest level at which
//!   a kind is read, `contract_last` is asked in its place; it must answer
//!   one of the two.
//! - `poll` is asked about a rule that has not fired, with every question
//!   the rule asked so far and the answer it was given. It answers with a
//!   further question, with the records the rule fires with, or with the
//!   refusal of the rule. It is asked again, with one more answer, when the
//!   answer to the question it asked is known.
//! - `poll` is also asked with an answer *withheld*: the answer is not
//!   known, and will not be before the rule, or a rule that is stuck with
//!   it, fires or fails. That is done only where the rule cannot go on
//!   otherwise. It may then also answer that it is stuck: without the
//!   answers that were withheld it can neither fire nor be refused.
//!
//! What the solver finds by itself not to be acceptable it does not ask the
//! domain about: it reports that in its own words, beside the refusals the
//! domain gave.
//!
//! # What the solver relies on
//!
//! 1. Every answer depends only on the arguments and on what the domain was
//!    made with. The same question has the same answer whenever it is asked.
//! 2. A kind that contracts shares a category. Being the same brings at
//!    least one kind to each end, and every kind it brings contracts. A bond
//!    that brings a kind that shares a category to one of its ends brings
//!    such a kind to the other.
//! 3. Let a bond between two wholes be handed down to a bond between the
//!    part of the one at position `p` and the part of the other at position
//!    `q`. Then what the bond below brings to the part at `p` is contained
//!    in the image, under the table the domain gives for the one whole at
//!    `p`, of what the bond above brought to that whole; and likewise for
//!    the part at `q`.
//! 4. What `contract` and `contract_last` answer does not depend on the
//!    order in which the contents, or the inputs, are given.
//! 5. The records a rule fires with name only operands of the rule,
//!    variables made by earlier records of the list, and parts of variables
//!    that have become wholes. To a variable that was there before the rule
//!    fired they bring only kinds that were pending at it, and they leave no
//!    kind pending at such a variable that was not pending at it before.
//! 6. A rule asks no question twice.
//! 7. What `poll` answers with an answer withheld is not undone by that
//!    answer: asked again with any answer in its place, it fires with the
//!    same records, or it is refused. And it answers that it is stuck only
//!    when an answer was withheld.
//!
//! The solver checks the first two sentences of statement 2 once, before
//! anything is recorded, the third each time a bond is recorded, statement
//! 3 each time it hands a bond down, and statements 5 and 6 as a rule asks
//! and fires; it panics where one fails. It does not check statements 1
//! and 4, nor the first sentence of statement 7. What `contract` answers
//! can depend on nothing that is read at a higher level, because it is
//! given nothing of it.

use crate::structure::pending::{Kinds, Table};

/// One of the two variables of a bond.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum End {
    Source,
    Target,
}

/// A bond between two variables: a relation from the first to the second
/// that carries a label, or the two being the same.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bond<L> {
    Relation(L),
    Same,
}

/// The nature of a kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Nature {
    /// The level at which what is of the kind is read, or none.
    pub level: Option<usize>,
    /// Whether the two ends of a bond that brings the kind must be wholes
    /// of one category.
    pub shares: bool,
    /// Whether two variables whose types come from each other only through
    /// what is of the kind are one variable.
    pub contracts: bool,
}

/// A bond between the part of one whole at `source` and the part of another
/// whole at `target`. For a relation, the first part is its source.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Handed<P, L> {
    pub source: P,
    pub target: P,
    pub bond: Bond<L>,
}

/// What handing a bond down gives: the bonds between parts that replace it,
/// or the refusal of it.
pub type HandedDown<D> =
    Result<Vec<Handed<<D as Wholes>::Position, <D as Declared>::Label>>, <D as Wholes>::Refusal>;

/// What a whole has at a position where it has a part.
pub struct Place<C> {
    /// For every kind of what may be brought to the whole, the kinds of
    /// what that may bring to its part at the position.
    pub below: Table,
    /// The content of a new variable made to be the part at the position.
    pub content: C,
}

/// The kinds, and what a bond brings.
pub trait Declared {
    type Label: Copy;

    /// The kinds of what `bond` brings to the variable at `end`.
    fn brings(bond: Bond<Self::Label>, end: End) -> Kinds;

    /// The nature of `kind`.
    fn nature(kind: usize) -> Nature;
}

/// Wholes, their parts, and how a bond between two wholes is handed down.
pub trait Wholes: Declared {
    type Whole;
    type Position: Clone + Ord;
    type Category: Clone + Eq;
    type Content;
    type Origin: Copy;
    type Refusal;

    fn category(&self, whole: &Self::Whole) -> Self::Category;

    /// What `whole` has at `position`, or nothing when it has no part
    /// there.
    fn position(
        &self,
        whole: &Self::Whole,
        position: &Self::Position,
    ) -> Option<Place<Self::Content>>;

    /// The bonds between parts that replace `bond` from `source` to
    /// `target`, or the refusal of it.
    fn hand_down(
        &self,
        bond: Bond<Self::Label>,
        source: &Self::Whole,
        target: &Self::Whole,
    ) -> HandedDown<Self>;
}

/// One bond a variable reads, as it is given to `contract`: the bond, the
/// end of it the variable is at, and the whole at its other end.
pub struct Input<'a, D>
where
    D: Wholes + ?Sized,
{
    pub bond: Bond<D::Label>,
    pub end: End,
    pub whole: &'a D::Whole,
}

/// What contracting a variable answers before the last question.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Verdict<W, R> {
    /// The variable becomes this whole.
    Whole(W),
    /// The variable is refused, for this.
    Refused(R),
    /// What is read at this level does not say; the next level is to be
    /// asked.
    Next,
}

/// What contracting a variable answers to the last question.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Last<W, R> {
    Whole(W),
    Refused(R),
}

/// What a variable becomes from what was brought to it.
pub trait Contracts: Wholes {
    /// What a variable becomes at `level` from `contents`, the contents
    /// kept with it, and `inputs`, the bonds it reads at that level or a
    /// lower one.
    fn contract(
        &self,
        level: usize,
        contents: &[Self::Content],
        inputs: &[Input<'_, Self>],
    ) -> Verdict<Self::Whole, Self::Refusal>;

    /// What a variable becomes from `contents` and from `inputs`, every
    /// bond it reads, when no level said.
    fn contract_last(
        &self,
        contents: &[Self::Content],
        inputs: &[Input<'_, Self>],
    ) -> Last<Self::Whole, Self::Refusal>;
}

/// What a question asks about the variable it ends at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Fact {
    SharedCategory,
    Outcome,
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
    D: Wholes + ?Sized,
{
    /// A whole on the way has no part at the position the question takes.
    NoPart,
    /// The shared category of the variable the question ends at.
    Category(&'a D::Category),
    /// The variable the question ends at has no shared category.
    NoCategory,
    /// The whole the variable the question ends at has become.
    Whole(&'a D::Whole),
    /// The answer is not known, and will not be before the rule, or a rule
    /// that is stuck with it, fires or fails.
    Withheld,
}

/// A question a rule asked, with the answer it was given.
pub type Known<'a, D> = (&'a Ask<<D as Wholes>::Position>, Answer<'a, D>);

/// What a record starts from to name a variable.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Start {
    /// The operand of the rule with this index.
    Operand(usize),
    /// The variable made by the record that is this many, counting from
    /// zero, among the records of the list that make a variable.
    Made(usize),
}

/// A variable as a record names it: where to start, and the positions to
/// take from there, each the part at that position of the whole the
/// variable reached so far has become.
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
    /// A new variable with this content. It makes a variable.
    Open(D::Content),
    /// A new variable that has become `whole`, with each named variable as
    /// its part at the listed position. It makes a variable.
    Born {
        whole: D::Whole,
        parts: Vec<(D::Position, Named<D::Position>)>,
    },
    /// A relation with `label` from `source` to `target`.
    Relate {
        source: Named<D::Position>,
        label: D::Label,
        target: Named<D::Position>,
        origin: D::Origin,
    },
    /// `left` and `right` being the same.
    Same {
        left: Named<D::Position>,
        right: Named<D::Position>,
        origin: D::Origin,
    },
    /// A further rule, with each named variable as an operand and the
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
    /// It cannot fire: nothing it could record is accepted.
    Refuse {
        origins: Vec<D::Origin>,
        refusal: D::Refusal,
    },
    /// Without the answers that were withheld it can neither fire nor be
    /// refused. The origins are those of the rule.
    Stuck { origins: Vec<D::Origin> },
}

/// What the domain has the solver keep until it is to act.
pub trait Rules: Wholes {
    type Rule;

    /// What `rule` does next, given every question it asked so far with
    /// its answer.
    fn poll(&self, rule: &Self::Rule, known: &[Known<'_, Self>]) -> Step<Self>;
}

/// Everything a domain tells the solver.
pub trait Domain: Wholes + Contracts + Rules {}

impl<D> Domain for D where D: Wholes + Contracts + Rules {}

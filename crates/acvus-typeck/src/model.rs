//! The contract between the solver and a [`TypeModel`].
//!
//! The solver is written for every `M: TypeModel` and treats quotients and
//! domains as opaque. A model supplies:
//!
//! - [`TypeModel::Quotient`], a join-semilattice element gathered on the lower
//!   side of a variable and held by a decided variable;
//! - [`TypeModel::Domain`], a meet-semilattice element gathered on the upper
//!   side of a variable;
//! - [`TypeModel::gather`], which draws what is made of several decided
//!   variables at once, across a `gather` edge;
//! - [`TypeModel::settle`], which says, once a variable is decided as far in
//!   as a `settle` edge asks, the `gather` it is settled at;
//! - the deciding of a `bound`-connected component ([`TypeModel::decide`]),
//!   which the solver walks in order and the model cuts into partitions;
//! - [`TypeModel::parts`], which yields the part variables contained in a
//!   quotient.
//!
//! What `decide` draws is drawn once its step is decided, and onto no
//! variable of the component: where the types below a variable have several
//! variables at one place, the model draws one variable for the place, above
//! them, and it is solved after the component, with them.

use crate::graph::ClassId;
use crate::solver::{Decided, Observed, Prefix, SemiLatticeJoin, SemiLatticeMeet};

/// A type model as seen by the solver.
///
/// # Laws
///
/// 1. [`SemiLatticeJoin::join`] and [`SemiLatticeMeet::meet`] are commutative,
///    associative, and idempotent.
/// 2. [`gather`](Self::gather), [`settle`](Self::settle),
///    [`decide`](Self::decide), and [`parts`](Self::parts) are pure
///    functions of their arguments.
/// 3. [`decide`](Self::decide) decides where [`Prefix::is_last`] holds.
/// 4. [`decide`](Self::decide) is a function of what the prefix gives: of
///    what is observed, and of nothing after it.
/// 5. Cloning a [`Quotient`](Self::Quotient) yields an equal quotient.
/// 6. Any chain of variables and edges drawn by the model is finite.
pub trait TypeModel
where
    Self: Sized,
{
    /// What accumulates on the lower side of a variable, and what a decided
    /// variable holds.
    type Quotient: SemiLatticeJoin<Self> + Clone;

    /// What accumulates on the upper side of a variable.
    type Domain: SemiLatticeMeet<Self> + Clone;

    /// Label carried by a `gather` edge.
    type Mapping;

    /// Label carried by a `settle` edge.
    type Demand;

    /// Read-only context passed throughout solving.
    type Context;

    /// What `mapping` makes of the variables of a `gather` edge, all of
    /// them decided: `from` is each of them, by the id that names it, with
    /// what it is, in the order they were given, and what is made is drawn,
    /// onto the variables `onto` and onto fresh ones. It is asked once.
    fn gather<D>(
        mapping: &Self::Mapping,
        from: &[(ClassId, &Self::Quotient)],
        onto: &[ClassId],
        draw: &mut D,
        context: &Self::Context,
    ) where
        D: Draw<Self>;

    /// What a `settle` edge with `demand` is settled at, reading what is
    /// decided: a `gather` to draw onto the variable the edge is onto, of a
    /// mapping and of variables it reads; or that more is to be decided first.
    /// What it reads is `from`, the variables the edge is from, and the parts
    /// of each.
    ///
    /// What a settle finds is what the gather it is settled at reads; what it
    /// draws is that gather's alone. So what is ready is a function of what
    /// it read, as it is decided, and it is pending while what is ready could
    /// still turn on what is not decided.
    ///
    /// It is asked once each of `from` is decided, as a gather is, and again
    /// each time one of what it may read that was not decided is.
    ///
    /// # Panics
    /// The solver panics where it is pending and all it may read is decided:
    /// what is all decided is to be settled. It panics where the gather is
    /// from a variable it may not read, or one not decided.
    fn settle(
        demand: &Self::Demand,
        from: &[ClassId],
        decided: &Decided<'_, Self>,
        context: &Self::Context,
    ) -> Settled<Self>;

    /// One step of deciding a `bound`-connected component: what is observed
    /// of it, in order, is given; the model decides every variable of it that
    /// is not decided yet. A component is given once all of it is observed,
    /// at its last layer ([`Prefix::is_last`]). What it draws is drawn once
    /// the step is decided: a variable it makes may be put in what it
    /// decides.
    ///
    /// # Panics
    /// The solver panics where it skips at the last layer, draws in a step
    /// it skips, draws onto a variable of the component, or decides other
    /// than every variable observed and not decided.
    ///
    /// Where the step is of some classes of a component only
    /// ([`Prefix::is_cut`]), what is observed is given layer by layer, and no
    /// layer is the last: the model decides what is observed where that is
    /// said whatever is above it, and skips otherwise, to see one layer more.
    fn decide<'c, D>(
        prefix: &Prefix<'c, Self>,
        draw: &mut D,
        context: &Self::Context,
    ) -> Step<'c, Self>
    where
        D: Draw<Self>;

    /// Yields the variables that are parts of `quotient`.
    fn parts(quotient: &Self::Quotient) -> impl Iterator<Item = ClassId>;
}

/// What has accumulated below and above a variable (or ascending group).
pub struct Joined<M>
where
    M: TypeModel,
{
    /// Join of all quotients placed on the lower side.
    pub below: Option<M::Quotient>,
    /// Meet of all domains placed on the upper side.
    pub above: Option<M::Domain>,
}

impl<M> Default for Joined<M>
where
    M: TypeModel,
{
    fn default() -> Self {
        Self {
            below: None,
            above: None,
        }
    }
}

/// Answer of [`TypeModel::settle`].
pub enum Settled<M>
where
    M: TypeModel,
{
    /// More is to be decided: asked again once more of what it may read is.
    Pending,
    /// It is settled: a `gather` of `mapping`, from these variables, which
    /// it may read and are decided, is drawn onto the variable the edge is
    /// onto, and is asked at once. What a settle draws is that gather's.
    Ready {
        mapping: M::Mapping,
        from: Vec<ClassId>,
    },
}

/// Answer of [`TypeModel::decide`] for what is observed of a component.
pub enum Step<'c, M>
where
    M: TypeModel,
{
    /// Observe one layer more and decide with it: of a step of some classes
    /// of a component only ([`Prefix::is_cut`]).
    Skip,
    /// Each variable observed and not decided yet, with its quotient.
    Decide(Vec<(Observed<'c>, M::Quotient)>),
    /// As [`Decide`](Self::Decide), and the partition is committed: the
    /// parts of what its variables are decided as are scheduled, once
    /// nothing else can be decided. They wait no more, as parts, for the
    /// rest of the component, nor for a variable above that has what one of
    /// these is: what is decided here is taken to be all that is said of its
    /// parts from above, and a variable above it is to put nothing below a
    /// part of it.
    ///
    /// A model commits where the step is of some classes of a component
    /// only ([`Prefix::is_cut`]): the rest of the component waits, for what
    /// may be one of these parts.
    Commit(Vec<(Observed<'c>, M::Quotient)>),
}

/// The drawing handle used by both graph builders (e.g., AST lowering) and the
/// [`TypeModel`] callbacks to add variables, constraints, and edges.
pub trait Draw<M>
where
    M: TypeModel,
{
    /// Allocates a fresh undecided variable.
    fn variable(&mut self) -> ClassId;

    /// Places `quotient` on the lower side of `variable`.
    fn below(&mut self, variable: ClassId, quotient: M::Quotient);

    /// Places `domain` on the upper side of `variable`.
    fn above(&mut self, variable: ClassId, domain: M::Domain);

    /// Draws `bound(lower, upper)`.
    fn bound(&mut self, lower: ClassId, upper: ClassId);

    /// Draws `gather(mapping, from, onto)`: once every variable of `from` is
    /// decided, the model is given what each is, at once, and draws what
    /// `mapping` makes of them ([`TypeModel::gather`]). No variable of `onto`
    /// is decided before that.
    fn gather<F, O>(&mut self, mapping: M::Mapping, from: F, onto: O)
    where
        F: IntoIterator<Item = ClassId>,
        O: IntoIterator<Item = ClassId>;

    /// Draws `settle(demand, from, onto)`: `onto` is not decided until what
    /// `demand` reads of `from` is decided as far as it asks
    /// ([`TypeModel::settle`]); then the `gather` it is settled at is drawn
    /// onto `onto`.
    fn settle<F>(&mut self, demand: M::Demand, from: F, onto: ClassId)
    where
        F: IntoIterator<Item = ClassId>;

    /// Draws `bound(a, b)` and `bound(b, a)`: the two are one type.
    fn unify(&mut self, a: ClassId, b: ClassId) {
        self.bound(a, b);
        self.bound(b, a);
    }

    /// Returns a variable that every one of `lowers` is `bound` below and
    /// every one of `uppers` is `bound` above.
    ///
    /// Where `lowers` and `uppers` together are one id, however often it is
    /// given, that id is returned and nothing is drawn: it is below and above
    /// itself. Otherwise a fresh variable is allocated, and `bound(lower,
    /// variable)` and `bound(variable, upper)` are drawn for each.
    ///
    /// So two variables that are there already are never bound to each other
    /// directly: what relates them is the fresh variable between them, onto
    /// which nothing has been placed. A variable on both sides is the
    /// variable itself, which is how an invariant place is drawn.
    ///
    /// Ids are compared as they are given: two ids of one class are two. It
    /// is shorthand for [`variable`](Self::variable) and
    /// [`bound`](Self::bound), and draws nothing they would not.
    fn bound_between<L, U>(&mut self, lowers: L, uppers: U) -> ClassId
    where
        L: IntoIterator<Item = ClassId>,
        U: IntoIterator<Item = ClassId>,
    {
        let lowers = distinct(lowers);
        let uppers = distinct(uppers);
        let mut ends = lowers.iter().chain(&uppers);
        if let Some(&only) = ends.next()
            && ends.all(|end| *end == only)
        {
            return only;
        }
        let between = self.variable();
        for lower in lowers {
            self.bound(lower, between);
        }
        for upper in uppers {
            self.bound(between, upper);
        }
        between
    }

    /// Returns a variable that every one of `lowers` is `bound` below:
    /// [`bound_between`](Self::bound_between) with nothing above.
    ///
    /// # Panics
    /// `lowers` is empty.
    #[cfg(test)]
    fn join_of<I>(&mut self, lowers: I) -> ClassId
    where
        I: IntoIterator<Item = ClassId>,
    {
        let lowers = distinct(lowers);
        assert!(
            !lowers.is_empty(),
            "a variable is the join of at least one variable"
        );
        self.bound_between(lowers, [])
    }
}

/// `ids` in the order given, each once.
fn distinct<I>(ids: I) -> Vec<ClassId>
where
    I: IntoIterator<Item = ClassId>,
{
    let mut seen = Vec::new();
    for id in ids {
        if !seen.contains(&id) {
            seen.push(id);
        }
    }
    seen
}

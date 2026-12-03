//! The contract between the solver and a [`TypeModel`].
//!
//! The solver is written for every `M: TypeModel` and treats quotients and
//! domains as opaque. A model supplies:
//!
//! - [`TypeModel::Quotient`], a join-semilattice element gathered on the lower
//!   side of a variable and held by a decided variable;
//! - [`TypeModel::Domain`], a meet-semilattice element gathered on the upper
//!   side of a variable;
//! - edge evaluations ([`TypeModel::apply`], [`TypeModel::expect`],
//!   [`TypeModel::within`]) that produce a quotient or domain on a target from
//!   a decided source's quotient;
//! - the deciding of a `bound`-connected component ([`TypeModel::decide`]),
//!   which the solver walks in order and the model cuts into partitions;
//! - [`TypeModel::connect`], which draws what relates the parts of a decided
//!   variable;
//! - [`TypeModel::parts`], which yields the part variables contained in a
//!   quotient.
//!
//! Nothing is drawn while a component is decided but by `connect`, and that
//! onto no variable of the component: a component's topology is the same
//! from the first of its steps to the last.

use crate::graph::ClassId;
use crate::solver::{Observed, Prefix, SemiLatticeJoin, SemiLatticeMeet};

/// A type model as seen by the solver.
///
/// # Laws
///
/// 1. [`SemiLatticeJoin::join`] and [`SemiLatticeMeet::meet`] are commutative,
///    associative, and idempotent.
/// 2. [`apply`](Self::apply), [`expect`](Self::expect),
///    [`within`](Self::within), [`decide`](Self::decide),
///    [`connect`](Self::connect), and [`parts`](Self::parts) are pure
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

    /// Label carried by an `apply` edge.
    type Mapping;

    /// Label carried by an `expect` edge.
    type Demand;

    /// Read-only context passed throughout solving.
    type Context;

    /// Produces a quotient for the upper variable's lower side from `lower`'s
    /// decided quotient across an `apply` edge.
    fn apply<D>(
        mapping: &Self::Mapping,
        lower: &Self::Quotient,
        draw: &mut D,
        context: &Self::Context,
    ) -> Self::Quotient
    where
        D: Draw<Self>;

    /// Produces a domain for the lower variable's upper side from `upper`'s
    /// decided quotient across an `expect` edge.
    fn expect<D>(
        demand: &Self::Demand,
        upper: &Self::Quotient,
        draw: &mut D,
        context: &Self::Context,
    ) -> Self::Domain
    where
        D: Draw<Self>;

    /// Downward direction of a `bound` edge from a decided upper variable: the
    /// domain pointing to `upper`'s quotient alone.
    fn within(upper: &Self::Quotient, context: &Self::Context) -> Self::Domain;

    /// One step of deciding a `bound`-connected component: what is observed
    /// of it so far, in order, is given; the model decides every variable of
    /// it that is not decided yet, or skips, to see one layer more and decide
    /// them with it. Nothing is drawn.
    ///
    /// # Panics
    /// The solver panics where it skips at the last layer, or decides other
    /// than every variable observed and not decided.
    fn decide<'c>(prefix: &Prefix<'c, Self>, context: &Self::Context) -> Step<'c, Self>;

    /// Draws what relates the parts of a variable as it is decided as
    /// `quotient`, with what was gathered on it, `joined`, and returns the
    /// quotient it is decided as. It draws onto no variable of the component
    /// being decided: onto parts, which wait for the component, and fresh
    /// variables.
    fn connect<D>(
        quotient: Self::Quotient,
        joined: &Joined<Self>,
        draw: &mut D,
        context: &Self::Context,
    ) -> Self::Quotient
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

/// Answer of [`TypeModel::decide`] for what is observed of a component.
pub enum Step<'c, M>
where
    M: TypeModel,
{
    /// Observe one layer more and decide with it.
    Skip,
    /// Each variable observed and not decided yet, with its quotient.
    Decide(Vec<(Observed<'c>, M::Quotient)>),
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

    /// Draws `apply(mapping, lower, upper)`.
    fn apply(&mut self, mapping: M::Mapping, lower: ClassId, upper: ClassId);

    /// Draws `expect(demand, lower, upper)`.
    fn expect(&mut self, demand: M::Demand, lower: ClassId, upper: ClassId);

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

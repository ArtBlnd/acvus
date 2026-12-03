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
//! - group resolution ([`TypeModel::decide`], [`TypeModel::fallback`]) that
//!   decides a quotient from what has accumulated below and above a group;
//! - [`TypeModel::parts`], which yields the part variables contained in a
//!   quotient.

use crate::graph::ClassId;
use crate::solver::{SemiLatticeJoin, SemiLatticeMeet};

/// A type model as seen by the solver.
///
/// # Laws
///
/// 1. [`SemiLatticeJoin::join`] and [`SemiLatticeMeet::meet`] are commutative,
///    associative, and idempotent up to the names of freshly drawn variables.
/// 2. [`apply`](Self::apply), [`expect`](Self::expect),
///    [`within`](Self::within), [`decide`](Self::decide),
///    [`fallback`](Self::fallback), and [`parts`](Self::parts) are pure
///    functions of their arguments.
/// 3. [`fallback`](Self::fallback) returns a quotient for every [`Joined`].
/// 4. Cloning a [`Quotient`](Self::Quotient) yields an equal quotient.
/// 5. Any chain of variables and edges drawn by the model is finite.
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

    /// Asks whether an ascending `bound` group is decided here.
    fn decide<D>(
        joined: &Joined<Self>,
        draw: &mut D,
        context: &Self::Context,
    ) -> Step<Self::Quotient>
    where
        D: Draw<Self>;

    /// Decides a group that reached the top of its `bound` chain with
    /// [`Step::Next`].
    fn fallback<D>(joined: &Joined<Self>, draw: &mut D, context: &Self::Context) -> Self::Quotient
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

/// Answer of [`TypeModel::decide`] for an ascending `bound` group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step<Q> {
    /// Not decided here; expand the group to all undecided upper `bound`
    /// neighbors and ask again (or call [`TypeModel::fallback`] if none exist).
    Next,
    /// Collapse the group into a single variable with this quotient.
    Decide(Q),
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

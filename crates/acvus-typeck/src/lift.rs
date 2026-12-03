//! The homomorphism from a [`TypeSystem`] to a [`TypeModel`]: [`Lift`].
//!
//! A type system says the order within each constructor. `Lift` makes of it
//! what the solver asks:
//!
//! - **Quotient** ([`Quotient`]): `!`, one layer of a constructor ([`Layer`]),
//!   or the error. Joined, a layer is the join of the indices and the union
//!   of the places; two constructors have the error above them.
//! - **Domain** ([`Domain`]): the heads a variable may be. No bound, a range
//!   of the type system, the types below a layer, `!` alone, or none. Met, a
//!   layer is the meet of the indices and the places that both have, and a
//!   range keeps a layer of a constructor it has. `!` is in no layer's or
//!   range's domain: a
//!   variable that is to be below two constructors may be no type, and is
//!   the error, as the group is that it is decided with.
//! - **Deciding**: a group is decided from what is below it and what is
//!   above it, one layer. The parts of the layer are not decided here: at
//!   each place a variable is drawn between the parts below and the parts
//!   above ([`Draw::bound_between`]), as the variance of the place says, and
//!   it is decided later, as a part.
//! - **Reverse**: what a decided variable is, said downward, is the same
//!   layer as a bound ([`TypeModel::within`]). A layer is built from below by
//!   join and from above by meet; the two meet at a variable, where the
//!   lower join is to be below the upper meet.
//!
//! The order of the separated sum (`INITIAL_DESIGN.md` T2) is here and in no
//! type system: within a constructor what the constructor says, between two
//! constructors nothing but `!` below and the error above.

#[cfg(test)]
mod scripts;
#[cfg(test)]
mod tests;

use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;

use crate::graph::ClassId;
use crate::model::{Draw, Joined, Step, TypeModel};
use crate::solver::{SemiLatticeJoin, SemiLatticeMeet};
use crate::system::{Constructor, Range, Rule, Rules, Shape, Stepped, TypeSystem, Variance};

type ConstructorOf<S> = <S as TypeSystem>::Constructor;
type RangeOf<S> = <S as TypeSystem>::Range;
type RuleOf<S> = <S as TypeSystem>::Rule;
type IndexOf<S> = <ConstructorOf<S> as Constructor>::Index;
type PlaceOf<S> = <ConstructorOf<S> as Constructor>::Place;

/// The [`TypeModel`] made of a [`TypeSystem`] `S`.
pub struct Lift<S>
where
    S: TypeSystem,
{
    _system: PhantomData<fn() -> S>,
}

/// Variables, each once. Two are equal where they have the same variables,
/// in whatever order.
#[derive(Clone, Default)]
pub struct Vars(Vec<ClassId>);

impl Vars {
    pub fn one(id: ClassId) -> Self {
        Self(vec![id])
    }

    pub fn iter(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.0.iter().copied()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn extend(&mut self, other: &Self) {
        for id in other.iter() {
            if !self.0.contains(&id) {
                self.0.push(id);
            }
        }
    }
}

impl FromIterator<ClassId> for Vars {
    fn from_iter<I>(ids: I) -> Self
    where
        I: IntoIterator<Item = ClassId>,
    {
        let mut vars = Self::default();
        for id in ids {
            vars.extend(&Self::one(id));
        }
        vars
    }
}

impl PartialEq for Vars {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|id| other.0.contains(&id))
    }
}

impl Eq for Vars {}

impl fmt::Debug for Vars {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}

/// One layer of a type: a constructor, an index of it, and at each place the
/// variables there.
///
/// A decided variable's layer has one variable at each place. Where layers
/// are joined or met, a place has the variables of each.
pub struct Layer<S>
where
    S: TypeSystem,
{
    pub constructor: ConstructorOf<S>,
    pub index: IndexOf<S>,
    pub places: BTreeMap<PlaceOf<S>, Vars>,
}

impl<S> Layer<S>
where
    S: TypeSystem,
{
    /// A layer with one variable at each of `places`.
    pub fn new<I>(constructor: ConstructorOf<S>, index: IndexOf<S>, places: I) -> Self
    where
        I: IntoIterator<Item = (PlaceOf<S>, ClassId)>,
    {
        let places = places
            .into_iter()
            .map(|(place, id)| (place, Vars::one(id)))
            .collect();
        Self {
            constructor,
            index,
            places,
        }
    }

    /// The variable at `place`, where there is one.
    pub fn at(&self, place: &PlaceOf<S>) -> Option<ClassId> {
        let vars = self.places.get(place)?;
        let mut ids = vars.iter();
        let id = ids.next()?;
        ids.next().is_none().then_some(id)
    }

    /// Whether this layer's index is below `upper`'s, of the same
    /// constructor.
    fn is_below(&self, upper: &Self) -> bool {
        self.constructor == upper.constructor
            && self.constructor.join(&self.index, &upper.index) == upper.index
    }
}

impl<S> Clone for Layer<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            constructor: self.constructor.clone(),
            index: self.index.clone(),
            places: self.places.clone(),
        }
    }
}

impl<S> PartialEq for Layer<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.constructor == other.constructor
            && self.index == other.index
            && self.places == other.places
    }
}

impl<S> fmt::Debug for Layer<S>
where
    S: TypeSystem,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Layer")
            .field("constructor", &self.constructor)
            .field("index", &self.index)
            .field("places", &self.places)
            .finish()
    }
}

/// What is joined below a variable, and what a decided variable is.
pub enum Quotient<S>
where
    S: TypeSystem,
{
    /// `!`: below every type.
    Never,
    /// One layer of a constructor.
    Is(Layer<S>),
    /// Above every type: what two constructors are together.
    Error,
}

impl<S> Clone for Quotient<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Never => Self::Never,
            Self::Is(layer) => Self::Is(layer.clone()),
            Self::Error => Self::Error,
        }
    }
}

impl<S> PartialEq for Quotient<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Never, Self::Never) | (Self::Error, Self::Error) => true,
            (Self::Is(a), Self::Is(b)) => a == b,
            _ => false,
        }
    }
}

impl<S> fmt::Debug for Quotient<S>
where
    S: TypeSystem,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Never => f.write_str("Never"),
            Self::Is(layer) => f.debug_tuple("Is").field(layer).finish(),
            Self::Error => f.write_str("Error"),
        }
    }
}

/// What is met above a variable: the heads it may be (`INITIAL_DESIGN.md`
/// T5).
///
/// `!` is the head of a variable with nothing that says what it is, and is
/// in no domain but `Any` and `Bottom`. So the domains of two constructors
/// have no head in common: they meet at `Empty`, and the variable is the
/// error, as it is where they are decided at once.
pub enum Domain<S>
where
    S: TypeSystem,
{
    /// Any head.
    Any,
    /// The heads of the constructors in this range.
    Range(RangeOf<S>),
    /// The heads of this layer's constructor at an index below its.
    Within(Layer<S>),
    /// `!` alone: what a variable below a variable decided as `!` may be.
    Bottom,
    /// No head.
    Empty,
}

impl<S> Clone for Domain<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Any => Self::Any,
            Self::Range(range) => Self::Range(range.clone()),
            Self::Within(layer) => Self::Within(layer.clone()),
            Self::Bottom => Self::Bottom,
            Self::Empty => Self::Empty,
        }
    }
}

impl<S> PartialEq for Domain<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Any, Self::Any) | (Self::Bottom, Self::Bottom) | (Self::Empty, Self::Empty) => {
                true
            }
            (Self::Range(a), Self::Range(b)) => a == b,
            (Self::Within(a), Self::Within(b)) => a == b,
            _ => false,
        }
    }
}

impl<S> fmt::Debug for Domain<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Any => f.write_str("Any"),
            Self::Range(range) => f.debug_tuple("Range").field(range).finish(),
            Self::Within(layer) => f.debug_tuple("Within").field(layer).finish(),
            Self::Bottom => f.write_str("Bottom"),
            Self::Empty => f.write_str("Empty"),
        }
    }
}

/// The one demand: what crosses is what is there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Identity;

/// What an `apply` edge makes of the layer below it.
pub enum Mapping<S>
where
    S: TypeSystem,
{
    /// What is below crosses as it is.
    Identity,
    /// A rule of the type system reads the layer.
    Rule(RuleOf<S>),
}

impl<S> Clone for Mapping<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Identity => Self::Identity,
            Self::Rule(rule) => Self::Rule(rule.clone()),
        }
    }
}

impl<S> fmt::Debug for Mapping<S>
where
    S: TypeSystem,
    RuleOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Identity => f.write_str("Identity"),
            Self::Rule(rule) => f.debug_tuple("Rule").field(rule).finish(),
        }
    }
}

/// [`Rules`] as the solver's [`Draw`]: a rule that is put is an `apply` edge.
struct DrawRules<'d, S, D>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    draw: &'d mut D,
    _system: PhantomData<fn() -> S>,
}

impl<S, D> Rules<RuleOf<S>> for DrawRules<'_, S, D>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    fn bound_between<L, U>(&mut self, lowers: L, uppers: U) -> ClassId
    where
        L: IntoIterator<Item = ClassId>,
        U: IntoIterator<Item = ClassId>,
    {
        self.draw.bound_between(lowers, uppers)
    }

    fn rule(&mut self, rule: RuleOf<S>, of: ClassId, to: ClassId) {
        self.draw.apply(Mapping::Rule(rule), of, to);
    }

    fn apply(&mut self, lower: ClassId, upper: ClassId) {
        self.draw.apply(Mapping::Identity, lower, upper);
    }

    fn expect(&mut self, lower: ClassId, upper: ClassId) {
        self.draw.expect(Identity, lower, upper);
    }
}

impl<S> SemiLatticeJoin<Lift<S>> for Quotient<S>
where
    S: TypeSystem,
{
    fn join<D>(self, other: &Self, _draw: &mut D, (): &()) -> Self
    where
        D: Draw<Lift<S>>,
    {
        match (self, other) {
            (Self::Error, _) | (_, Self::Error) => Self::Error,
            (Self::Never, other) => other.clone(),
            (this, Self::Never) => this,
            (Self::Is(a), Self::Is(b)) if a.constructor == b.constructor => {
                let index = a.constructor.join(&a.index, &b.index);
                let mut places = a.places;
                for (place, vars) in &b.places {
                    places.entry(place.clone()).or_default().extend(vars);
                }
                Self::Is(Layer {
                    constructor: a.constructor,
                    index,
                    places,
                })
            }
            (Self::Is(_), Self::Is(_)) => Self::Error,
        }
    }
}

impl<S> SemiLatticeMeet<Lift<S>> for Domain<S>
where
    S: TypeSystem,
{
    fn meet<D>(self, other: &Self, _draw: &mut D, (): &()) -> Self
    where
        D: Draw<Lift<S>>,
    {
        match (self, other) {
            (Self::Any, other) => other.clone(),
            (this, Self::Any) => this,
            (Self::Empty, _) | (_, Self::Empty) => Self::Empty,
            (Self::Bottom, Self::Bottom) => Self::Bottom,
            (Self::Bottom, Self::Within(_) | Self::Range(_))
            | (Self::Within(_) | Self::Range(_), Self::Bottom) => Self::Empty,
            (Self::Range(a), Self::Range(b)) => a.meet(b).map_or(Self::Empty, Self::Range),
            (Self::Range(range), Self::Within(layer)) => range_within(&range, layer),
            (Self::Within(layer), Self::Range(range)) => range_within(range, &layer),
            (Self::Within(a), Self::Within(b)) if a.constructor == b.constructor => {
                let index = a.constructor.meet(&a.index, &b.index);
                let mut places = a.places;
                places.retain(|place, _| b.places.contains_key(place));
                for (place, vars) in &mut places {
                    vars.extend(&b.places[place]);
                }
                Self::Within(Layer {
                    constructor: a.constructor,
                    index,
                    places,
                })
            }
            (Self::Within(_), Self::Within(_)) => Self::Empty,
        }
    }
}

/// What is in `range` and below `layer`: the layer, where the range has its
/// constructor, since a range has every index of a constructor or none.
fn range_within<S>(range: &RangeOf<S>, layer: &Layer<S>) -> Domain<S>
where
    S: TypeSystem,
{
    if range.contains(&layer.constructor) {
        Domain::Within(layer.clone())
    } else {
        Domain::Empty
    }
}

impl<S> TypeModel for Lift<S>
where
    S: TypeSystem,
{
    type Quotient = Quotient<S>;
    type Domain = Domain<S>;
    type Mapping = Mapping<S>;
    type Demand = Identity;
    type Context = ();

    fn apply<D>(mapping: &Mapping<S>, lower: &Quotient<S>, draw: &mut D, (): &()) -> Quotient<S>
    where
        D: Draw<Self>,
    {
        let rule = match mapping {
            Mapping::Identity => {
                return match lower {
                    Quotient::Is(layer) => Quotient::Is(across(layer, draw, |draw, part, copy| {
                        draw.apply(Mapping::Identity, part, copy);
                    })),
                    Quotient::Never | Quotient::Error => lower.clone(),
                };
            }
            Mapping::Rule(rule) => rule,
        };
        let layer = match lower {
            // What is never there is read as nothing: the step never happens.
            Quotient::Never => return Quotient::Never,
            Quotient::Error => return Quotient::Error,
            Quotient::Is(layer) => layer,
        };
        let places: BTreeMap<PlaceOf<S>, ClassId> = layer
            .places
            .iter()
            .map(|(place, vars)| {
                let id = layer.at(place).unwrap_or_else(|| {
                    panic!("a decided layer has one variable at each place, and has {vars:?}")
                });
                (place.clone(), id)
            })
            .collect();
        let shape = Shape {
            constructor: &layer.constructor,
            index: &layer.index,
            places: &places,
        };
        let mut rules = DrawRules {
            draw,
            _system: PhantomData,
        };
        match rule.step(shape, &mut rules) {
            Stepped::Is {
                constructor,
                index,
                places,
            } => Quotient::Is(Layer::new(constructor, index, places)),
            Stepped::Error => Quotient::Error,
        }
    }

    fn expect<D>(Identity: &Identity, upper: &Quotient<S>, draw: &mut D, (): &()) -> Domain<S>
    where
        D: Draw<Self>,
    {
        match upper {
            Quotient::Is(layer) => Domain::Within(across(layer, draw, |draw, part, copy| {
                draw.expect(Identity, copy, part);
            })),
            Quotient::Never | Quotient::Error => Self::within(upper, &()),
        }
    }

    fn within(upper: &Quotient<S>, (): &()) -> Domain<S> {
        match upper {
            Quotient::Never => Domain::Bottom,
            Quotient::Is(layer) => Domain::Within(layer.clone()),
            // Every type is below the error: it bounds nothing.
            Quotient::Error => Domain::Any,
        }
    }

    fn decide<D>(joined: &Joined<Self>, draw: &mut D, (): &()) -> Step<Quotient<S>>
    where
        D: Draw<Self>,
    {
        match settle(joined, draw) {
            Some(quotient) => Step::Decide(quotient),
            None => Step::Next,
        }
    }

    /// What [`decide`](Self::decide) would be. Where it would have nothing to
    /// say, nothing is below the group: it is the default of its range, or
    /// the error where the range has none, and `!` where nothing bounds it.
    fn fallback<D>(joined: &Joined<Self>, draw: &mut D, (): &()) -> Quotient<S>
    where
        D: Draw<Self>,
    {
        if let Some(quotient) = settle(joined, draw) {
            return quotient;
        }
        let Some(Domain::Range(range)) = &joined.above else {
            return Quotient::Never;
        };
        match range.default() {
            Some((constructor, index)) => Quotient::Is(Layer::new(constructor, index, [])),
            None => Quotient::Error,
        }
    }

    fn parts(quotient: &Quotient<S>) -> impl Iterator<Item = ClassId> {
        let parts: Vec<ClassId> = match quotient {
            Quotient::Is(layer) => layer.places.values().flat_map(Vars::iter).collect(),
            Quotient::Never | Quotient::Error => Vec::new(),
        };
        parts.into_iter()
    }
}

/// `layer` taken across a phase: the same constructor and index, and at each
/// place a fresh variable, which `relate` relates to the part it stands for
/// by an edge, so that it is what the part is once the part is decided.
///
/// A part of a decided layer is of the layer's phase. Were the layer taken
/// with its parts as they are, they would be parts of what it is taken to as
/// well, and wait for that, a later phase; and a bound drawn to them from
/// there would make them wait for it. So the parts are not taken: what they
/// are is, one layer at a time. A variable at two places of the layer stands
/// for one fresh variable.
fn across<S, D, F>(layer: &Layer<S>, draw: &mut D, mut relate: F) -> Layer<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
    F: FnMut(&mut D, ClassId, ClassId),
{
    let mut copies: Vec<(ClassId, ClassId)> = Vec::new();
    let mut places = BTreeMap::new();
    for (place, parts) in &layer.places {
        let mut copied = Vars::default();
        for part in parts.iter() {
            let copy = match copies.iter().find(|(of, _)| *of == part) {
                Some((_, copy)) => *copy,
                None => {
                    let copy = draw.variable();
                    relate(draw, part, copy);
                    copies.push((part, copy));
                    copy
                }
            };
            copied.extend(&Vars::one(copy));
        }
        places.insert(place.clone(), copied);
    }
    Layer {
        constructor: layer.constructor.clone(),
        index: layer.index.clone(),
        places,
    }
}

/// What a group is, by what is below it and what is above it, or nothing
/// where neither says.
fn settle<S, D>(joined: &Joined<Lift<S>>, draw: &mut D) -> Option<Quotient<S>>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    match (&joined.below, &joined.above) {
        (Some(Quotient::Error), _) | (_, Some(Domain::Empty)) => Some(Quotient::Error),
        (Some(Quotient::Is(lower)), above) => Some(match above {
            None | Some(Domain::Any) => Quotient::Is(wire(lower, None, draw)),
            Some(Domain::Range(range)) if range.contains(&lower.constructor) => {
                Quotient::Is(wire(lower, None, draw))
            }
            Some(Domain::Within(upper)) if lower.is_below(upper) => {
                Quotient::Is(wire(lower, Some(upper), draw))
            }
            // A layer is below no other constructor's layer, and not below
            // `!`.
            Some(Domain::Range(_) | Domain::Within(_) | Domain::Bottom | Domain::Empty) => {
                Quotient::Error
            }
        }),
        // Nothing below: the layer is taken from above, with nothing below
        // any of its parts.
        (None | Some(Quotient::Never), Some(Domain::Within(upper))) => {
            let taken = Layer {
                constructor: upper.constructor.clone(),
                index: upper.index.clone(),
                places: upper
                    .places
                    .keys()
                    .map(|place| (place.clone(), Vars::default()))
                    .collect(),
            };
            Some(Quotient::Is(wire(&taken, Some(upper), draw)))
        }
        (None | Some(Quotient::Never), Some(Domain::Bottom)) => Some(Quotient::Never),
        // Nothing below and nothing that says which type: what is above the
        // group, or its default once nothing is.
        (None | Some(Quotient::Never), None | Some(Domain::Any | Domain::Range(_))) => None,
    }
}

/// The layer of a decided variable: the constructor and index of `lower`,
/// and at each place of it the variable between the parts below and the
/// parts above.
///
/// Where the variable's own place is invariant, the parts below are above
/// it too; where the upper layer's place is invariant, the parts above are
/// below it too.
fn wire<S, D>(lower: &Layer<S>, upper: Option<&Layer<S>>, draw: &mut D) -> Layer<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mut places = BTreeMap::new();
    for (place, below) in &lower.places {
        let own = lower.constructor.variance(&lower.index, place);
        let (above, outer) = match upper.and_then(|upper| {
            let above = upper.places.get(place)?;
            Some((above, upper.constructor.variance(&upper.index, place)))
        }) {
            Some((above, outer)) => (above.clone(), outer),
            None => (Vars::default(), Variance::Covariant),
        };
        let mut lowers = below.clone();
        let mut uppers = above.clone();
        if outer == Variance::Invariant {
            lowers.extend(&above);
        }
        if own == Variance::Invariant {
            uppers.extend(below);
        }
        let between = draw.bound_between(lowers.iter(), uppers.iter());
        places.insert(place.clone(), Vars::one(between));
    }
    Layer {
        constructor: lower.constructor.clone(),
        index: lower.index.clone(),
        places,
    }
}

//! What is recorded after the text, and by what (§4, §7).
//!
//! After the text, relations are recorded by a node that chooses an
//! alternative, by the decision of a node, and by an instance. All three
//! write a [`Recording`]: relations over *places* the writer was given, and
//! over nodes it makes. A place carries, in its type, what may be recorded
//! there:
//!
//! | place | what may be recorded on it |
//! |---|---|
//! | [`Read`] | nothing |
//! | [`Any`] | an upper bound (a parameter), a domain |
//! | [`Giving`] | also what can give its component a constructor (§1.3): a lower bound relation, "the same node", an `as` |
//! | [`Owner`] | nothing on the node; anything on its parts, at any depth |
//! | [`Whole`] | everything, a head and its parts included: a node the writer made, or a part of an [`Owner`] |
//!
//! A [`Choice`] is a node that chooses an alternative (§1.2), committed
//! choice among guarded alternatives: a condition is its guard, and what is
//! chosen is not taken back. A [`Scheme`] is a recording kept as a value: a
//! template or a declaration (a constrained type scheme, §7).

use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::rc::Rc;

use crate::order::{Constructor, Head, Type, Vocabulary};

/// Invariant in `'c`: the places of one recording are not those of another.
type Brand<'c> = PhantomData<fn(&'c ()) -> &'c ()>;

/// A place before it is a node. Only a [`Recording`] makes one.
#[doc(hidden)]
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Place<V>
where
    V: Vocabulary,
{
    Bounded(usize),
    Given(usize),
    Owner(usize),
    Fresh(usize),
    Part(Box<Place<V>>, V::Key),
    Export { instantiation: usize, export: usize },
}

/// A place an upper bound or a domain may be recorded on.
#[derive(Clone)]
pub struct Any<'c, V>(Place<V>, Brand<'c>)
where
    V: Vocabulary;

/// A place nothing is recorded on: the operand of an `as`, or the parameter
/// that is an upper bound of another place.
#[derive(Clone)]
pub struct Read<'c, V>(Place<V>, Brand<'c>)
where
    V: Vocabulary;

impl<'c, V> Read<'c, V>
where
    V: Vocabulary,
{
    /// The part at `key`, as a place nothing is recorded on: what a
    /// condition names of an argument below its head (§6.3).
    pub fn part(&self, key: V::Key) -> Read<'c, V> {
        Read(Place::Part(Box::new(self.0.clone()), key), PhantomData)
    }
}

impl<'c, V, P> From<P> for Read<'c, V>
where
    V: Vocabulary,
    P: Into<Any<'c, V>>,
{
    fn from(place: P) -> Self {
        Read(place.into().0, PhantomData)
    }
}

/// A place whose component may be given a constructor (§4).
#[derive(Clone)]
pub struct Giving<'c, V>(Place<V>, Brand<'c>)
where
    V: Vocabulary;

/// A place whose parts may be recorded on, at any depth.
#[derive(Clone)]
pub struct Owner<'c, V>(Place<V>, Brand<'c>)
where
    V: Vocabulary;

/// A place the recording made, or a part of one it owns.
#[derive(Clone)]
pub struct Whole<'c, V>(Place<V>, Brand<'c>)
where
    V: Vocabulary;

impl<'c, V> Owner<'c, V>
where
    V: Vocabulary,
{
    /// The part at `key`, made if there is none.
    pub fn part(&self, key: V::Key) -> Whole<'c, V> {
        Whole(Place::Part(Box::new(self.0.clone()), key), PhantomData)
    }
}

impl<'c, V> Whole<'c, V>
where
    V: Vocabulary,
{
    /// The part at `key`, made if there is none.
    pub fn part(&self, key: V::Key) -> Whole<'c, V> {
        Whole(Place::Part(Box::new(self.0.clone()), key), PhantomData)
    }
}

impl<'c, V> From<Whole<'c, V>> for Giving<'c, V>
where
    V: Vocabulary,
{
    fn from(whole: Whole<'c, V>) -> Self {
        Giving(whole.0, PhantomData)
    }
}

impl<'c, V> From<Whole<'c, V>> for Owner<'c, V>
where
    V: Vocabulary,
{
    fn from(whole: Whole<'c, V>) -> Self {
        Owner(whole.0, PhantomData)
    }
}

impl<'c, V> From<Whole<'c, V>> for Any<'c, V>
where
    V: Vocabulary,
{
    fn from(whole: Whole<'c, V>) -> Self {
        Any(whole.0, PhantomData)
    }
}

impl<'c, V> From<Giving<'c, V>> for Any<'c, V>
where
    V: Vocabulary,
{
    fn from(giving: Giving<'c, V>) -> Self {
        Any(giving.0, PhantomData)
    }
}

impl<'c, V> From<Owner<'c, V>> for Any<'c, V>
where
    V: Vocabulary,
{
    fn from(owner: Owner<'c, V>) -> Self {
        Any(owner.0, PhantomData)
    }
}

/// The places a recording is given: those a choice declared, or the captures
/// of a scheme.
pub struct Targets<'c, V, const A: usize, const G: usize, const O: usize>
where
    V: Vocabulary,
{
    pub bounded: [Any<'c, V>; A],
    pub given: [Giving<'c, V>; G],
    pub owners: [Owner<'c, V>; O],
}

impl<'c, V, const A: usize, const G: usize, const O: usize> Targets<'c, V, A, G, O>
where
    V: Vocabulary,
{
    fn declared() -> Self {
        Targets {
            bounded: std::array::from_fn(|index| Any(Place::Bounded(index), PhantomData)),
            given: std::array::from_fn(|index| Giving(Place::Given(index), PhantomData)),
            owners: std::array::from_fn(|index| Owner(Place::Owner(index), PhantomData)),
        }
    }
}

pub(crate) enum Entry<V>
where
    V: Vocabulary,
{
    Lower {
        lower: Place<V>,
        upper: Place<V>,
    },
    Parameter {
        argument: Place<V>,
        parameter: Place<V>,
    },
    As {
        operand: Place<V>,
        result: Place<V>,
    },
    Same(Place<V>, Place<V>),
    Parts {
        owner: Place<V>,
        parts: BTreeMap<V::Key, Place<V>>,
    },
    Written {
        node: Place<V>,
        head: Head<V>,
    },
    Domain {
        node: Place<V>,
        domain: V::Domain,
    },
    Choice(Chooser<Place<V>, V>),
    Instantiate {
        body: Rc<Body<V>>,
        exports: Vec<Place<V>>,
        bounded: Vec<Place<V>>,
        given: Vec<Place<V>>,
        owners: Vec<Place<V>>,
    },
}

/// What a recording holds once it is written.
pub(crate) struct Body<V>
where
    V: Vocabulary,
{
    pub(crate) fresh: usize,
    pub(crate) entries: Vec<Entry<V>>,
}

/// Relations being written over the places of `'c`.
pub struct Recording<'c, V>
where
    V: Vocabulary,
{
    fresh: usize,
    instantiations: usize,
    entries: Vec<Entry<V>>,
    brand: Brand<'c>,
}

impl<'c, V> Recording<'c, V>
where
    V: Vocabulary,
{
    pub(crate) fn new() -> Self {
        Recording {
            fresh: 0,
            instantiations: 0,
            entries: Vec::new(),
            brand: PhantomData,
        }
    }

    pub(crate) fn into_body(self) -> Body<V> {
        Body {
            fresh: self.fresh,
            entries: self.entries,
        }
    }

    /// A new node. In a scheme it is a generalized node: each instance has
    /// its own (§1.4).
    pub fn fresh(&mut self) -> Whole<'c, V> {
        self.fresh += 1;
        Whole(Place::Fresh(self.fresh - 1), PhantomData)
    }

    /// A new node with `head` written at it, whose parts are the given
    /// places, as the node of `&x` has `x` for its part. It owns none of
    /// them: what may be recorded on a part stays what the part's own place
    /// allows.
    pub fn term<P>(&mut self, head: Head<V>, parts: BTreeMap<V::Key, P>) -> Giving<'c, V>
    where
        P: Into<Any<'c, V>>,
    {
        let owner = self.fresh();
        self.written(owner.clone(), head);
        let parts = parts
            .into_iter()
            .map(|(key, part)| (key, part.into().0))
            .collect();
        self.entries.push(Entry::Parts {
            owner: owner.0.clone(),
            parts,
        });
        owner.into()
    }

    /// `lower` is a lower bound of `upper` (§4): the two have one
    /// constructor together, and the rest of `lower` is below that of
    /// `upper`.
    pub fn lower<L, U>(&mut self, lower: L, upper: U)
    where
        L: Into<Giving<'c, V>>,
        U: Into<Giving<'c, V>>,
    {
        self.entries.push(Entry::Lower {
            lower: lower.into().0,
            upper: upper.into().0,
        });
    }

    /// `parameter` is the upper bound of `argument` that a call gives it
    /// (§1.2). This is not the lower bound relation (§4). Nothing is
    /// recorded on the parameter.
    pub fn parameter<N, P>(&mut self, argument: N, parameter: P)
    where
        N: Into<Any<'c, V>>,
        P: Into<Read<'c, V>>,
    {
        self.entries.push(Entry::Parameter {
            argument: argument.into().0,
            parameter: parameter.into().0,
        });
    }

    /// `result` is `operand as _` (§10). Nothing is recorded on the
    /// operand: the bounds of the result do not reach it.
    pub fn as_<I, O>(&mut self, operand: I, result: O)
    where
        I: Into<Read<'c, V>>,
        O: Into<Giving<'c, V>>,
    {
        self.entries.push(Entry::As {
            operand: operand.into().0,
            result: result.into().0,
        });
    }

    /// The two are the same node, and so are their parts at each key.
    pub fn same<N, M>(&mut self, one: N, other: M)
    where
        N: Into<Giving<'c, V>>,
        M: Into<Giving<'c, V>>,
    {
        self.entries.push(Entry::Same(one.into().0, other.into().0));
    }

    /// Writes `head` at a node this recording made. After the text a head
    /// is written only at a new node: an existing node is given a
    /// constructor by a relation to one (§1.3).
    pub fn written(&mut self, node: Whole<'c, V>, head: Head<V>) {
        self.entries.push(Entry::Written { node: node.0, head });
    }

    pub fn domain<N>(&mut self, node: N, domain: V::Domain)
    where
        N: Into<Any<'c, V>>,
    {
        self.entries.push(Entry::Domain {
            node: node.into().0,
            domain,
        });
    }

    /// A node that chooses an alternative. Recorded by an alternative, it is
    /// of the same call as the choice that recorded it (§6.1); in a scheme,
    /// each instance has it as a call of its own.
    pub fn choice<const A: usize, const G: usize, const O: usize>(
        &mut self,
        choice: Choice<In<'c>, V, A, G, O>,
    ) {
        self.entries.push(Entry::Choice(choice.erase()));
    }

    /// An instance of `scheme` on the given places. The result is the nodes
    /// the scheme exports, of this instance.
    pub fn instantiate<const A: usize, const G: usize, const O: usize, const E: usize>(
        &mut self,
        scheme: &Scheme<V, A, G, O, E>,
        bounded: [Any<'c, V>; A],
        given: [Giving<'c, V>; G],
        owners: [Owner<'c, V>; O],
    ) -> [Whole<'c, V>; E] {
        let instantiation = self.instantiations;
        self.instantiations += 1;
        self.entries.push(Entry::Instantiate {
            body: Rc::clone(&scheme.body),
            exports: scheme.exports.to_vec(),
            bounded: bounded.into_iter().map(|place| place.0).collect(),
            given: given.into_iter().map(|place| place.0).collect(),
            owners: owners.into_iter().map(|place| place.0).collect(),
        });
        std::array::from_fn(|export| {
            Whole(
                Place::Export {
                    instantiation,
                    export,
                },
                PhantomData,
            )
        })
    }
}

/// A graph as a value (§7): relations over the places it captures, bounded
/// `A`, given `G` and owned `O` of them, and over generalized nodes, `E` of
/// which it exports. It holds no node of any store and no decision.
pub struct Scheme<V, const A: usize, const G: usize, const O: usize, const E: usize>
where
    V: Vocabulary,
{
    pub(crate) body: Rc<Body<V>>,
    pub(crate) exports: [Place<V>; E],
}

impl<V, const A: usize, const G: usize, const O: usize, const E: usize> Clone
    for Scheme<V, A, G, O, E>
where
    V: Vocabulary,
{
    fn clone(&self) -> Self {
        Scheme {
            body: Rc::clone(&self.body),
            exports: self.exports.clone(),
        }
    }
}

impl<V, const A: usize, const G: usize, const O: usize, const E: usize> Scheme<V, A, G, O, E>
where
    V: Vocabulary,
{
    pub fn new<F>(write: F) -> Self
    where
        F: for<'c> FnOnce(Targets<'c, V, A, G, O>, &mut Recording<'c, V>) -> [Whole<'c, V>; E],
    {
        let mut recording = Recording::new();
        let exports = write(Targets::declared(), &mut recording).map(|whole| whole.0);
        Scheme {
            body: Rc::new(recording.into_body()),
            exports,
        }
    }
}

/// What a condition names (§1.2, §5.3): what must be decided for the
/// condition to have a value.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Named<T> {
    /// The constructor the node has together with the nodes of its
    /// component, or that it has none. One that is there has its value at
    /// once. "None" has a value only when nothing is left that could give
    /// the component one; the choice that names it is not counted (§1.3).
    Constructor(T),
    /// The head of the node.
    Decided(T),
    /// The whole type of the node.
    Complete(T),
}

impl<T> Named<T> {
    pub(crate) fn map<U, F>(self, place: F) -> Named<U>
    where
        F: FnOnce(T) -> U,
    {
        match self {
            Named::Constructor(at) => Named::Constructor(place(at)),
            Named::Decided(at) => Named::Decided(place(at)),
            Named::Complete(at) => Named::Complete(place(at)),
        }
    }
}

/// The value of what a condition names. It holds no node.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Witness<V>
where
    V: Vocabulary,
{
    Constructor(Option<Constructor<V>>),
    Decided(Head<V>),
    Complete(Type<V>),
}

/// The kinds of place a choice is written over: nodes of a store in the
/// text, places of a recording when an alternative or a scheme records it.
pub trait Places<V>
where
    V: Vocabulary,
{
    type Read: Clone;
    type Any: Clone;
    type Giving: Clone;
    type Owner: Clone;
    #[doc(hidden)]
    type Raw: Clone;
    #[doc(hidden)]
    fn read(place: Self::Read) -> Self::Raw;
    #[doc(hidden)]
    fn any(place: Self::Any) -> Self::Raw;
    #[doc(hidden)]
    fn giving(place: Self::Giving) -> Self::Raw;
    #[doc(hidden)]
    fn owner(place: Self::Owner) -> Self::Raw;
}

/// The places of the recording `'c`.
pub struct In<'c>(Brand<'c>);

impl<'c, V> Places<V> for In<'c>
where
    V: Vocabulary,
{
    type Read = Read<'c, V>;
    type Any = Any<'c, V>;
    type Giving = Giving<'c, V>;
    type Owner = Owner<'c, V>;
    type Raw = Place<V>;

    fn read(place: Read<'c, V>) -> Place<V> {
        place.0
    }

    fn any(place: Any<'c, V>) -> Place<V> {
        place.0
    }

    fn giving(place: Giving<'c, V>) -> Place<V> {
        place.0
    }

    fn owner(place: Owner<'c, V>) -> Place<V> {
        place.0
    }
}

type Value<V> = dyn Fn(&[Witness<V>]) -> bool;

/// What an alternative records, written out for the values of what it names.
type Written<V> = dyn Fn(&[Witness<V>]) -> Body<V>;

/// The condition of an alternative: a predicate on what it names. It has a
/// value only when all it names is decided (§1.2), and it is given the
/// values of what it names and nothing else. It is `'static`: it holds
/// neither a store nor a node.
pub struct Condition<F, V>
where
    F: Places<V>,
    V: Vocabulary,
{
    names: Vec<Named<F::Read>>,
    value: Rc<Value<V>>,
}

impl<F, V> Condition<F, V>
where
    F: Places<V>,
    V: Vocabulary,
{
    pub fn new<const N: usize, P>(names: [Named<F::Read>; N], value: P) -> Self
    where
        P: Fn([Witness<V>; N]) -> bool + 'static,
    {
        Condition {
            names: names.into(),
            // The store gives one witness for each name, in order.
            value: Rc::new(move |witnesses| value(std::array::from_fn(|at| witnesses[at].clone()))),
        }
    }

    /// The condition that names nothing and holds.
    pub fn always() -> Self {
        Condition::new([], |[]| true)
    }
}

impl<F, V> Clone for Condition<F, V>
where
    F: Places<V>,
    V: Vocabulary,
{
    fn clone(&self) -> Self {
        Condition {
            names: self.names.clone(),
            value: Rc::clone(&self.value),
        }
    }
}

type Record<V, const A: usize, const G: usize, const O: usize> =
    dyn for<'e> Fn(&[Witness<V>], Targets<'e, V, A, G, O>, &mut Recording<'e, V>);

/// The relations an alternative records when it is chosen: a function of
/// what it names, writing over the targets of its choice and over nodes it
/// makes.
pub struct Records<F, V, const A: usize, const G: usize, const O: usize>
where
    F: Places<V>,
    V: Vocabulary,
{
    names: Vec<Named<F::Read>>,
    record: Rc<Record<V, A, G, O>>,
}

impl<F, V, const A: usize, const G: usize, const O: usize> Records<F, V, A, G, O>
where
    F: Places<V>,
    V: Vocabulary,
{
    pub fn new<const N: usize, R>(names: [Named<F::Read>; N], record: R) -> Self
    where
        R: for<'e> Fn([Witness<V>; N], Targets<'e, V, A, G, O>, &mut Recording<'e, V>) + 'static,
    {
        Records {
            names: names.into(),
            record: Rc::new(move |witnesses, targets, recording| {
                record(
                    std::array::from_fn(|at| witnesses[at].clone()),
                    targets,
                    recording,
                )
            }),
        }
    }

    /// Records nothing.
    pub fn nothing() -> Self {
        Records::new([], |[], _, _| {})
    }
}

impl<F, V, const A: usize, const G: usize, const O: usize> Clone for Records<F, V, A, G, O>
where
    F: Places<V>,
    V: Vocabulary,
{
    fn clone(&self) -> Self {
        Records {
            names: self.names.clone(),
            record: Rc::clone(&self.record),
        }
    }
}

pub struct Alternative<F, V, const A: usize, const G: usize, const O: usize>
where
    F: Places<V>,
    V: Vocabulary,
{
    pub origin: V::Origin,
    pub condition: Condition<F, V>,
    pub records: Records<F, V, A, G, O>,
}

impl<F, V, const A: usize, const G: usize, const O: usize> Clone for Alternative<F, V, A, G, O>
where
    F: Places<V>,
    V: Vocabulary,
{
    fn clone(&self) -> Self {
        Alternative {
            origin: self.origin.clone(),
            condition: self.condition.clone(),
            records: self.records.clone(),
        }
    }
}

/// Whether the alternatives have an order (§5.8).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    /// The first alternative whose condition holds is chosen.
    Ordered,
    /// The alternative whose condition holds must be one.
    Unordered,
}

/// A node that chooses an alternative (§1.2). Where it may record is
/// declared, by kind: a node waits for every choice that names it here
/// (§5.3, third row).
pub struct Choice<F, V, const A: usize, const G: usize, const O: usize>
where
    F: Places<V>,
    V: Vocabulary,
{
    pub origin: V::Origin,
    pub mode: Mode,
    /// Nodes it may record an upper bound or a domain on.
    pub bounded: [F::Any; A],
    /// Nodes whose component it may give a constructor.
    pub given: [F::Giving; G],
    /// Nodes on whose parts it may record.
    pub owners: [F::Owner; O],
    pub alternatives: Vec<Alternative<F, V, A, G, O>>,
}

/// A choice without the types of its places: what a store keeps.
pub(crate) struct Chooser<R, V>
where
    V: Vocabulary,
{
    pub(crate) origin: V::Origin,
    pub(crate) mode: Mode,
    pub(crate) bounded: Vec<R>,
    pub(crate) given: Vec<R>,
    pub(crate) owners: Vec<R>,
    pub(crate) alternatives: Vec<Guarded<R, V>>,
}

pub(crate) struct Guarded<R, V>
where
    V: Vocabulary,
{
    pub(crate) origin: V::Origin,
    pub(crate) condition_names: Vec<Named<R>>,
    pub(crate) condition: Rc<Value<V>>,
    pub(crate) records_names: Vec<Named<R>>,
    pub(crate) records: Rc<Written<V>>,
}

impl<F, V, const A: usize, const G: usize, const O: usize> Choice<F, V, A, G, O>
where
    F: Places<V>,
    V: Vocabulary,
{
    pub(crate) fn erase(self) -> Chooser<F::Raw, V> {
        let raw = |names: Vec<Named<F::Read>>| -> Vec<Named<F::Raw>> {
            names.into_iter().map(|name| name.map(F::read)).collect()
        };
        let alternatives = self
            .alternatives
            .into_iter()
            .map(|alternative| {
                let record = alternative.records.record;
                Guarded {
                    origin: alternative.origin,
                    condition_names: raw(alternative.condition.names),
                    condition: alternative.condition.value,
                    records_names: raw(alternative.records.names),
                    records: Rc::new(move |witnesses: &[Witness<V>]| {
                        let mut recording = Recording::new();
                        record(witnesses, Targets::declared(), &mut recording);
                        recording.into_body()
                    }),
                }
            })
            .collect();
        Chooser {
            origin: self.origin,
            mode: self.mode,
            bounded: self.bounded.into_iter().map(F::any).collect(),
            given: self.given.into_iter().map(F::giving).collect(),
            owners: self.owners.into_iter().map(F::owner).collect(),
            alternatives,
        }
    }
}

impl<R, V> Chooser<R, V>
where
    V: Vocabulary,
{
    /// The alternatives hold no place: only the names and targets move.
    pub(crate) fn map<U, F>(self, mut place: F) -> Chooser<U, V>
    where
        F: FnMut(R) -> U,
    {
        let mut alternatives = Vec::with_capacity(self.alternatives.len());
        for alternative in self.alternatives {
            let mut names = |names: Vec<Named<R>>| -> Vec<Named<U>> {
                let mut placed = Vec::with_capacity(names.len());
                for name in names {
                    placed.push(name.map(&mut place));
                }
                placed
            };
            alternatives.push(Guarded {
                origin: alternative.origin,
                condition_names: names(alternative.condition_names),
                condition: alternative.condition,
                records_names: names(alternative.records_names),
                records: alternative.records,
            });
        }
        let mut places = |places: Vec<R>| -> Vec<U> {
            let mut placed = Vec::with_capacity(places.len());
            for at in places {
                placed.push(place(at));
            }
            placed
        };
        Chooser {
            origin: self.origin,
            mode: self.mode,
            bounded: places(self.bounded),
            given: places(self.given),
            owners: places(self.owners),
            alternatives,
        }
    }
}

impl<R, V> Clone for Chooser<R, V>
where
    R: Clone,
    V: Vocabulary,
{
    fn clone(&self) -> Self {
        Chooser {
            origin: self.origin.clone(),
            mode: self.mode,
            bounded: self.bounded.clone(),
            given: self.given.clone(),
            owners: self.owners.clone(),
            alternatives: self
                .alternatives
                .iter()
                .map(|alternative| Guarded {
                    origin: alternative.origin.clone(),
                    condition_names: alternative.condition_names.clone(),
                    condition: Rc::clone(&alternative.condition),
                    records_names: alternative.records_names.clone(),
                    records: Rc::clone(&alternative.records),
                })
                .collect(),
        }
    }
}

/// A node the decision of another reads the parts of and records nothing
/// on: the operand of an `as` (§10).
#[derive(Clone)]
pub struct Operand<'c, V>(Place<V>, Brand<'c>)
where
    V: Vocabulary;

impl<'c, V> Operand<'c, V>
where
    V: Vocabulary,
{
    /// The part at `key`, as a place nothing is recorded on.
    pub fn part(&self, key: V::Key) -> Read<'c, V> {
        Read(Place::Part(Box::new(self.0.clone()), key), PhantomData)
    }
}

/// The places the decision of a node records on (§5.2): the parts of the
/// node and of its lower bounds. The parts of the operands of `as` it reads
/// (§10). Each list is in the order of the node's bounds.
///
/// The parts of a parameter are not here. A parameter's head is written, so
/// what holds between its parts and the argument's is known before the
/// argument is decided, and the choice that gave the parameter records it.
pub struct Related<'e, V>
where
    V: Vocabulary,
{
    pub own: Owner<'e, V>,
    pub lowers: Vec<Owner<'e, V>>,
    pub operands: Vec<Operand<'e, V>>,
}

impl<'e, V> Related<'e, V>
where
    V: Vocabulary,
{
    pub(crate) fn declared(lowers: usize, operands: usize) -> Self {
        let owner = |index: usize| Owner(Place::Owner(index), PhantomData);
        let operand = |index: usize| Operand(Place::Owner(index), PhantomData);
        Related {
            own: owner(0),
            lowers: (1..1 + lowers).map(owner).collect(),
            operands: (1 + lowers..1 + lowers + operands).map(operand).collect(),
        }
    }
}

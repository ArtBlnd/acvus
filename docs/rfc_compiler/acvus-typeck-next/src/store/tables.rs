//! Heads kept by constructor (§3, §4).
//!
//! A [`Tables`] keeps, for each constructor, the rests of the heads put in
//! it, in that constructor's semilattice. Which constructor a set of heads
//! has is which table is not empty; it is stored nowhere else. Two rests in
//! one table are in one semilattice by where they are, not by a comparison,
//! and a join is taken inside one table.

use std::collections::{BTreeMap, BTreeSet};

use crate::order::{Borrow, Constructor, Head, Members, Semilattice, Vocabulary};

/// The rests at the sites `S` of one constructor, each with where it came
/// from.
pub(super) struct Rests<L, S, O> {
    by_site: BTreeMap<S, BTreeMap<L, BTreeSet<O>>>,
}

impl<L, S, O> Default for Rests<L, S, O> {
    fn default() -> Self {
        Rests {
            by_site: BTreeMap::new(),
        }
    }
}

impl<L, S, O> Rests<L, S, O>
where
    L: Ord + Clone,
    S: Ord + Copy,
    O: Ord + Clone,
{
    fn is_empty(&self) -> bool {
        self.by_site.is_empty()
    }

    fn put(&mut self, site: S, rest: L, origin: O) {
        self.by_site
            .entry(site)
            .or_default()
            .entry(rest)
            .or_default()
            .insert(origin);
    }

    fn absorb(&mut self, site: S, rests: BTreeMap<L, BTreeSet<O>>) {
        let mine = self.by_site.entry(site).or_default();
        for (rest, origins) in rests {
            mine.entry(rest).or_default().extend(origins);
        }
    }

    fn union(&mut self, other: Self) {
        for (site, rests) in other.by_site {
            self.absorb(site, rests);
        }
    }

    fn rekey(&mut self, from: S, to: S) {
        let Some(rests) = self.by_site.remove(&from) else {
            return;
        };
        self.absorb(to, rests);
    }

    fn put_all(&self) -> impl Iterator<Item = (S, &L, &O)> {
        self.by_site.iter().flat_map(|(site, rests)| {
            rests.iter().flat_map(move |(rest, origins)| {
                origins.iter().map(move |origin| (*site, rest, origin))
            })
        })
    }
}

impl<L, S, O> Rests<L, S, O>
where
    L: Ord + Clone + Semilattice,
    S: Ord + Copy,
    O: Ord + Clone,
{
    /// The join of every rest in the table.
    fn join(&self) -> Option<L> {
        self.by_site
            .values()
            .flat_map(|rests| rests.keys().cloned())
            .reduce(Semilattice::join)
    }
}

/// The join of the heads in a [`Tables`] (§3).
pub(super) enum Join<V>
where
    V: Vocabulary,
{
    /// No head but `!`: the join is `!`.
    Never,
    Head(Head<V>),
    /// Heads of more than one constructor: they have no join.
    None,
}

/// The variants at the sites `S` of one enum.
type Variants<V, S> = Rests<Members<<V as Vocabulary>::Variant>, S, <V as Vocabulary>::Origin>;

pub(super) struct Tables<V, S>
where
    V: Vocabulary,
{
    reference: Rests<Borrow, S, V::Origin>,
    object: Rests<Members<V::Field>, S, V::Origin>,
    function_value: Rests<Members<V::Closure>, S, V::Origin>,
    error: Rests<Members<V::Variant>, S, V::Origin>,
    enums: BTreeMap<V::Enum, Variants<V, S>>,
    points: BTreeMap<V::Point, Rests<(), S, V::Origin>>,
    /// `!` is in no table: it has no constructor.
    never: BTreeMap<S, BTreeSet<V::Origin>>,
}

impl<V, S> Default for Tables<V, S>
where
    V: Vocabulary,
{
    fn default() -> Self {
        Tables {
            reference: Rests::default(),
            object: Rests::default(),
            function_value: Rests::default(),
            error: Rests::default(),
            enums: BTreeMap::new(),
            points: BTreeMap::new(),
            never: BTreeMap::new(),
        }
    }
}

impl<V, S> Tables<V, S>
where
    V: Vocabulary,
    S: Ord + Copy,
{
    /// The one place a head is taken apart: its constructor is the table the
    /// rest goes in.
    pub(super) fn put(&mut self, site: S, head: Head<V>, origin: V::Origin) {
        match head {
            Head::Never => {
                self.never.entry(site).or_default().insert(origin);
            }
            Head::Reference(rest) => self.reference.put(site, rest, origin),
            Head::Object(rest) => self.object.put(site, rest, origin),
            Head::FunctionValue(rest) => self.function_value.put(site, rest, origin),
            Head::Enum(name, rest) => self.enums.entry(name).or_default().put(site, rest, origin),
            Head::Error(rest) => self.error.put(site, rest, origin),
            Head::Point(point) => self.points.entry(point).or_default().put(site, (), origin),
        }
    }

    /// Table by table, so the result does not depend on which absorbs
    /// which, nor on the order.
    pub(super) fn union(&mut self, other: Self) {
        self.reference.union(other.reference);
        self.object.union(other.object);
        self.function_value.union(other.function_value);
        self.error.union(other.error);
        for (name, rests) in other.enums {
            self.enums.entry(name).or_default().union(rests);
        }
        for (point, rests) in other.points {
            self.points.entry(point).or_default().union(rests);
        }
        for (site, origins) in other.never {
            self.never.entry(site).or_default().extend(origins);
        }
    }

    pub(super) fn rekey(&mut self, from: S, to: S) {
        self.reference.rekey(from, to);
        self.object.rekey(from, to);
        self.function_value.rekey(from, to);
        self.error.rekey(from, to);
        for rests in self.enums.values_mut() {
            rests.rekey(from, to);
        }
        for rests in self.points.values_mut() {
            rests.rekey(from, to);
        }
        if let Some(origins) = self.never.remove(&from) {
            self.never.entry(to).or_default().extend(origins);
        }
    }

    /// One constructor when the heads have one, none when there is no head
    /// but `!`, more when they have no constructor together.
    pub(super) fn constructors(&self) -> Vec<Constructor<V>> {
        [
            (!self.reference.is_empty()).then_some(Constructor::Reference),
            (!self.object.is_empty()).then_some(Constructor::Object),
            (!self.function_value.is_empty()).then_some(Constructor::FunctionValue),
            (!self.error.is_empty()).then_some(Constructor::Error),
        ]
        .into_iter()
        .flatten()
        .chain(
            self.enums
                .iter()
                .filter(|(_, rests)| !rests.is_empty())
                .map(|(name, _)| Constructor::Enum(name.clone())),
        )
        .chain(
            self.points
                .iter()
                .filter(|(_, rests)| !rests.is_empty())
                .map(|(point, _)| Constructor::Point(point.clone())),
        )
        .collect()
    }

    /// The join of the heads, taken inside the one table that has any.
    pub(super) fn join(&self) -> Join<V> {
        let mut joins = [
            self.reference.join().map(Head::Reference),
            self.object.join().map(Head::Object),
            self.function_value.join().map(Head::FunctionValue),
            self.error.join().map(Head::Error),
        ]
        .into_iter()
        .flatten()
        .chain(self.enums.iter().filter_map(|(name, rests)| {
            let variants = rests.join()?;
            Some(Head::Enum(name.clone(), variants))
        }))
        .chain(
            self.points
                .iter()
                .filter(|(_, rests)| !rests.is_empty())
                .map(|(point, _)| Head::Point(point.clone())),
        );
        match (joins.next(), joins.next()) {
            (None, _) => Join::Never,
            (Some(head), None) => Join::Head(head),
            (Some(_), Some(_)) => Join::None,
        }
    }

    /// Every head put, with its site.
    pub(super) fn put_all(&self) -> Vec<(S, Head<V>, V::Origin)> {
        let reference = self
            .reference
            .put_all()
            .map(|(site, rest, origin)| (site, Head::Reference(*rest), origin.clone()));
        let object = self
            .object
            .put_all()
            .map(|(site, rest, origin)| (site, Head::Object(rest.clone()), origin.clone()));
        let function_value = self
            .function_value
            .put_all()
            .map(|(site, rest, origin)| (site, Head::FunctionValue(rest.clone()), origin.clone()));
        let error = self
            .error
            .put_all()
            .map(|(site, rest, origin)| (site, Head::Error(rest.clone()), origin.clone()));
        let enums = self.enums.iter().flat_map(|(name, rests)| {
            rests.put_all().map(move |(site, rest, origin)| {
                (site, Head::Enum(name.clone(), rest.clone()), origin.clone())
            })
        });
        let points = self.points.iter().flat_map(|(point, rests)| {
            rests
                .put_all()
                .map(move |(site, (), origin)| (site, Head::Point(point.clone()), origin.clone()))
        });
        let never = self.never.iter().flat_map(|(site, origins)| {
            origins
                .iter()
                .map(move |origin| (*site, Head::Never, origin.clone()))
        });
        reference
            .chain(object)
            .chain(function_value)
            .chain(error)
            .chain(enums)
            .chain(points)
            .chain(never)
            .collect()
    }
}

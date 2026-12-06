//! One layer of a type.

use std::collections::BTreeMap;
use std::fmt;

use super::*;

/// One layer of a type: a constructor, an index of it, and at each place the
/// variables there.
///
/// A decided variable's layer has one variable at each place. Where layers
/// are joined, a place has the variables of each, each with the index of the
/// layer it is the place of ([`Holes`]).
pub struct Layer<S>
where
    S: TypeSystem,
{
    pub constructor: ConstructorOf<S>,
    pub index: IndexOf<S>,
    pub places: BTreeMap<PlaceOf<S>, Holes<S>>,
}

/// The variables at one place of a layer, each with the index of the layer
/// it was at that place of.
///
/// A layer joined of several is above each of them, and what each has at a
/// place is related to what the join has there as the constructor says of
/// the two indices, the one it came with below and the join's above
/// (`Constructor::is_invariant`). So the index it came with is kept with it.
/// A variable that came with two indices is there with each.
pub struct Holes<S>
where
    S: TypeSystem,
{
    each: Vec<(ClassId, IndexOf<S>)>,
}

impl<S> Holes<S>
where
    S: TypeSystem,
{
    /// `id`, at a place of a layer at `index`.
    pub fn one(id: ClassId, index: IndexOf<S>) -> Self {
        Self {
            each: vec![(id, index)],
        }
    }

    /// Each variable with the index it came with, each pair once.
    #[cfg(test)]
    pub fn of<I>(each: I) -> Self
    where
        I: IntoIterator<Item = (ClassId, IndexOf<S>)>,
    {
        let mut holes = Self { each: Vec::new() };
        for (id, index) in each {
            holes.insert(id, index);
        }
        holes
    }

    /// The variables, each once, whatever index each came with.
    pub fn iter(&self) -> impl Iterator<Item = ClassId> + '_ {
        let mut seen: Vec<ClassId> = Vec::new();
        self.each.iter().filter_map(move |(id, _)| {
            if seen.contains(id) {
                return None;
            }
            seen.push(*id);
            Some(*id)
        })
    }

    /// Each variable with an index it came with.
    pub fn each(&self) -> &[(ClassId, IndexOf<S>)] {
        &self.each
    }

    /// This with the variables of `other`, each with the index it came with.
    pub(super) fn extend(&mut self, other: &Self) {
        for (id, index) in &other.each {
            self.insert(*id, index.clone());
        }
    }

    fn insert(&mut self, id: ClassId, index: IndexOf<S>) {
        if !self.each.iter().any(|(at, of)| *at == id && *of == index) {
            self.each.push((id, index));
        }
    }
}

impl<S> Default for Holes<S>
where
    S: TypeSystem,
{
    fn default() -> Self {
        Self { each: Vec::new() }
    }
}

impl<S> Clone for Holes<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            each: self.each.clone(),
        }
    }
}

impl<S> PartialEq for Holes<S>
where
    S: TypeSystem,
{
    /// The same pairs, in whatever order.
    fn eq(&self, other: &Self) -> bool {
        self.each.len() == other.each.len()
            && self.each.iter().all(|pair| other.each.contains(pair))
    }
}

impl<S> fmt::Debug for Holes<S>
where
    S: TypeSystem,
    IndexOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.each.iter()).finish()
    }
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
            .map(|(place, id)| (place, Holes::one(id, index.clone())))
            .collect();
        Self {
            constructor,
            index,
            places,
        }
    }

    /// The variable at `place`, where there is one.
    pub fn at(&self, place: &PlaceOf<S>) -> Option<ClassId> {
        let holes = self.places.get(place)?;
        let mut ids = holes.iter();
        let id = ids.next()?;
        ids.next().is_none().then_some(id)
    }

    /// This with each variable as though it came with this layer's index.
    pub fn settled(&self) -> Self {
        let places = self.places.iter().map(|(place, holes)| {
            let settled = holes.iter().fold(Holes::default(), |mut settled, id| {
                settled.extend(&Holes::one(id, self.index.clone()));
                settled
            });
            (place.clone(), settled)
        });
        Self {
            constructor: self.constructor.clone(),
            index: self.index.clone(),
            places: places.collect(),
        }
    }

    /// The variables at each place, each place's once.
    pub fn parts(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.places.values().flat_map(Holes::iter)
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

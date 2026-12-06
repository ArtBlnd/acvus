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

/// The variables at one place of a layer, each with the layer it came with
/// ([`Hole`]).
///
/// A layer that is a join of several is above each of them, and one that is
/// their meet is below each: what each has at a place is related to what
/// the layer has there as the constructor says of the two indices
/// (`Constructor::is_invariant`), in the direction of the bound between the
/// two layers. So the index and the side it came with are kept with it. A
/// variable that came with two is there with each.
pub struct Holes<S>
where
    S: TypeSystem,
{
    each: Vec<Hole<S>>,
}

/// A variable at a place of a layer, as it came: with the index of the
/// layer it was at that place of, and whether that layer is above this one
/// (this one is a meet of it) or below it (a join of it).
pub struct Hole<S>
where
    S: TypeSystem,
{
    pub part: ClassId,
    pub index: IndexOf<S>,
    pub is_above: bool,
}

impl<S> Holes<S>
where
    S: TypeSystem,
{
    /// `id`, at a place of a layer at `index`, which is this one or below it.
    pub fn one(id: ClassId, index: IndexOf<S>) -> Self {
        Self::of_one(id, index, false)
    }

    /// `id`, at a place of a layer at `index` above this one.
    pub fn above(id: ClassId, index: IndexOf<S>) -> Self {
        Self::of_one(id, index, true)
    }

    fn of_one(part: ClassId, index: IndexOf<S>, is_above: bool) -> Self {
        Self {
            each: vec![Hole {
                part,
                index,
                is_above,
            }],
        }
    }

    /// Each variable with the index it came with, from below, each pair once.
    #[cfg(test)]
    pub fn of<I>(each: I) -> Self
    where
        I: IntoIterator<Item = (ClassId, IndexOf<S>)>,
    {
        let mut holes = Self::default();
        for (id, index) in each {
            holes.extend(&Self::one(id, index));
        }
        holes
    }

    /// The variables, each once, whatever each came with.
    pub fn iter(&self) -> impl Iterator<Item = ClassId> + '_ {
        let mut seen: Vec<ClassId> = Vec::new();
        self.each.iter().filter_map(move |hole| {
            if seen.contains(&hole.part) {
                return None;
            }
            seen.push(hole.part);
            Some(hole.part)
        })
    }

    /// Each variable as it came.
    pub fn each(&self) -> &[Hole<S>] {
        &self.each
    }

    /// This with the variables of `other`, each as it came.
    pub(super) fn extend(&mut self, other: &Self) {
        for hole in &other.each {
            if !self.each.contains(hole) {
                self.each.push(hole.clone());
            }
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
    /// The same variables as they came, in whatever order.
    fn eq(&self, other: &Self) -> bool {
        self.each.len() == other.each.len()
            && self.each.iter().all(|hole| other.each.contains(hole))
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

impl<S> Clone for Hole<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            part: self.part,
            index: self.index.clone(),
            is_above: self.is_above,
        }
    }
}

impl<S> PartialEq for Hole<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.part == other.part && self.index == other.index && self.is_above == other.is_above
    }
}

impl<S> fmt::Debug for Hole<S>
where
    S: TypeSystem,
    IndexOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let side = if self.is_above { "above" } else { "below" };
        write!(f, "({:?}, {:?}, {side})", self.part, self.index)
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

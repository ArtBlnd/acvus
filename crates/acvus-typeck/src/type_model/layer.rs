//! One layer of a type.

use std::collections::BTreeMap;
use std::fmt;

use super::*;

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
    pub(super) fn is_below(&self, upper: &Self) -> bool {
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

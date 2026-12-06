//! Finite sets of values that have equality and no order.

use std::fmt;

/// A finite set kept as a list: each element once, and two sets are equal
/// where they have the same elements, in whatever order.
pub struct Set<T>(Vec<T>);

impl<T> Set<T>
where
    T: PartialEq,
{
    pub(in crate::type_model) fn new() -> Self {
        Self(Vec::new())
    }

    pub(in crate::type_model) fn one(element: T) -> Self {
        Self(vec![element])
    }

    pub(in crate::type_model) fn insert(&mut self, element: T) {
        if !self.0.contains(&element) {
            self.0.push(element);
        }
    }

    pub(in crate::type_model) fn iter(&self) -> impl Iterator<Item = &T> {
        self.0.iter()
    }

    pub(in crate::type_model) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// The elements, in the order they were put in.
    pub(in crate::type_model) fn as_slice(&self) -> &[T] {
        &self.0
    }
}

impl<T> Set<T>
where
    T: PartialEq + Clone,
{
    /// Every element of either.
    pub(in crate::type_model) fn union(mut self, other: &Self) -> Self {
        for element in other.iter() {
            self.insert(element.clone());
        }
        self
    }
}

impl<T> FromIterator<T> for Set<T>
where
    T: PartialEq,
{
    fn from_iter<I>(elements: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let mut set = Self::new();
        for element in elements {
            set.insert(element);
        }
        set
    }
}

impl<T> Clone for Set<T>
where
    T: Clone,
{
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> PartialEq for Set<T>
where
    T: PartialEq,
{
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len() && self.0.iter().all(|element| other.0.contains(element))
    }
}

impl<T> fmt::Debug for Set<T>
where
    T: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.0.iter()).finish()
    }
}

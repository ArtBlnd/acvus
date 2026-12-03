//! Sets of variables, as the places of a layer hold them.

use std::fmt;

use super::*;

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

    pub(super) fn extend(&mut self, other: &Self) {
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

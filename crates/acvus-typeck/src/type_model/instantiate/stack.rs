//! A type as far as it is references.

use std::collections::HashSet;

use crate::type_model::{Constructor, Mutability, Types};
use crate::{ClassId, Read};

/// A type as far as it is references: each reference with its mutability,
/// the outermost first, and then what the innermost refers to.
pub(super) struct Stack {
    references: Vec<(ClassId, Mutability)>,
    pub(super) end: ClassId,
}

impl Stack {
    /// The stack that begins at `start`, as the graph has it now.
    pub(super) fn of<'g, R>(read: &mut R, start: ClassId) -> Self
    where
        R: Read<'g, Types>,
    {
        let mut references = Vec::new();
        let mut seen = HashSet::new();
        let mut end = start;
        // A reference to itself is followed once.
        while seen.insert(read.find(end)) {
            let Some((value, parts)) = read.quotient(end) else {
                break;
            };
            let Some(mutability) = value.constructor().and_then(Constructor::as_reference) else {
                break;
            };
            references.push((end, mutability));
            end = parts[0];
        }
        Self { references, end }
    }

    pub(super) fn depth(&self) -> usize {
        self.references.len()
    }

    /// The id at `place`: a reference, or after the last of them the end.
    pub(super) fn at(&self, place: usize) -> Option<ClassId> {
        match place.cmp(&self.depth()) {
            std::cmp::Ordering::Less => Some(self.references[place].0),
            std::cmp::Ordering::Equal => Some(self.end),
            std::cmp::Ordering::Greater => None,
        }
    }

    pub(super) fn mutability(&self, place: usize) -> Option<Mutability> {
        self.references
            .get(place)
            .map(|(_, mutability)| *mutability)
    }

    /// Whether nothing is known of what the references refer to.
    pub(super) fn is_open<'g, R>(&self, read: &mut R) -> bool
    where
        R: Read<'g, Types>,
    {
        read.quotient(self.end).is_none()
    }

    /// Whether nothing is known of the type at all: it has no value, or it
    /// is never, which is whatever it meets.
    pub(super) fn is_unknown<'g, R>(&self, read: &mut R) -> bool
    where
        R: Read<'g, Types>,
    {
        self.depth() == 0
            && read
                .quotient(self.end)
                .is_none_or(|(value, _)| value.constructor() == Some(Constructor::Never))
    }
}

//! What the known types a class is decided from have at each place of the
//! type it is decided to.

use std::collections::BTreeMap;

use acvus_utils::Astr;

use crate::solver::{ClassId, Known};
use crate::value::{Context, Decided, Exact, Indexed, Mutability};

/// Whether a part of a type of `value` is only above the part that a type
/// below has at its place. Otherwise it is the same type as that part: what
/// a `&mut` refers to is written through it, and a function type, a
/// `struct` and an extern type say nothing of how their parts are used.
///
/// Of the bottom type and of a failure, which have no part, the answer says
/// nothing.
pub(super) fn is_covariant(value: Decided) -> bool {
    match value {
        Decided::Exact(Exact::Fn(_) | Exact::Struct(_) | Exact::Extern(_))
        | Decided::Indexed(Indexed::Ref(Mutability::Mut)) => false,
        Decided::Never
        | Decided::Failed(_)
        | Decided::Exact(
            Exact::Scalar(_)
            | Exact::Tuple(_)
            | Exact::Array(_)
            | Exact::Slice
            | Exact::Option
            | Exact::Result
            | Exact::Error,
        )
        | Decided::Indexed(
            Indexed::Ref(Mutability::Shared)
            | Indexed::Object(_)
            | Indexed::Enum(..)
            | Indexed::ErrorVariants(_),
        ) => true,
    }
}

/// Where a part is in its type: by its number, or, in a type that is
/// indexed by a set of names, by the name it is the part of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Place {
    Number(usize),
    Name(Astr),
}

/// The parts of `known`, each with its place.
///
/// # Panics
/// `known` is indexed by a set of names and does not have one part for each
/// name.
fn places(known: &Known<Decided>, context: &Context) -> Vec<(Place, ClassId)> {
    let names = match known.value {
        Decided::Indexed(
            Indexed::Object(names) | Indexed::Enum(_, names) | Indexed::ErrorVariants(names),
        ) => Some(context.names(names)),
        Decided::Never
        | Decided::Exact(_)
        | Decided::Indexed(Indexed::Ref(_))
        | Decided::Failed(_) => None,
    };
    match names {
        Some(names) => {
            assert_eq!(
                names.len(),
                known.parts.len(),
                "a type indexed by a set of names has one part for each name",
            );
            names
                .iter()
                .map(|name| Place::Name(*name))
                .zip(known.parts.iter().copied())
                .collect()
        }
        None => known
            .parts
            .iter()
            .copied()
            .enumerate()
            .map(|(number, part)| (Place::Number(number), part))
            .collect(),
    }
}

/// The classes that several known types have at each place, in the order of
/// the places: a part meets another only at the place both are at. The
/// types have a type above them all, and a place that any of them has is a
/// place of that type.
pub(super) struct Places(Vec<Vec<ClassId>>);

impl Places {
    pub(super) fn gather<'a, I>(sources: I, context: &Context) -> Places
    where
        I: IntoIterator<Item = &'a Known<Decided>>,
    {
        let mut at: BTreeMap<Place, Vec<ClassId>> = BTreeMap::new();
        for source in sources {
            for (place, part) in places(source, context) {
                at.entry(place).or_default().push(part);
            }
        }
        Places(at.into_values().collect())
    }

    /// The pairs that make the classes at each place one class: the first
    /// of them with each of the others.
    pub(super) fn pairs(&self) -> Vec<(ClassId, ClassId)> {
        self.0
            .iter()
            .flat_map(|classes| classes[1..].iter().map(|other| (classes[0], *other)))
            .collect()
    }

    /// The first class at each place.
    pub(super) fn first(&self) -> Vec<ClassId> {
        self.0.iter().map(|classes| classes[0]).collect()
    }

    /// The classes at each place.
    pub(super) fn into_classes(self) -> Vec<Vec<ClassId>> {
        self.0
    }
}

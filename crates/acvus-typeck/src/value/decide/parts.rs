//! Which parts of several known types are the same type, and the parts of
//! the type above them all.

use std::collections::BTreeMap;

use acvus_utils::Astr;

use crate::solver::{ClassId, Known};
use crate::value::{Context, Decided, Indexed};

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

/// The parts of the type above every one of `sources`, and the pairs of
/// classes that are one type because they are at one place in two of them.
///
/// `sources` are types that have a type above them all. A place that any of
/// them has is a place of that type; its part there is the part the first
/// of them to have the place has there, and the part every other one has
/// there is the same type as it.
pub(super) fn unite<'a, I>(sources: I, context: &Context) -> (Vec<ClassId>, Vec<(ClassId, ClassId)>)
where
    I: IntoIterator<Item = &'a Known<Decided>>,
{
    let mut parts: BTreeMap<Place, ClassId> = BTreeMap::new();
    let mut pairs = Vec::new();
    for source in sources {
        for (place, part) in places(source, context) {
            match parts.get(&place) {
                Some(first) => pairs.push((*first, part)),
                None => {
                    parts.insert(place, part);
                }
            }
        }
    }
    (parts.into_values().collect(), pairs)
}

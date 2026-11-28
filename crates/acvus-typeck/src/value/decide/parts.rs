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

/// The classes that the known types a class holds and the known types below
/// it have at each place, in the order of the places: a part meets another
/// only at the place both are at. The types have a type above them all, and
/// a place that any of them has is a place of that type.
pub(super) struct Places(Vec<AtPlace>);

/// The classes at one place.
#[derive(Default)]
struct AtPlace {
    /// What the known types the class holds have there.
    held: Vec<ClassId>,
    /// What the known types below the class have there.
    below: Vec<ClassId>,
}

impl AtPlace {
    /// Every class at the place, the held ones first.
    fn all(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.held.iter().chain(&self.below).copied()
    }
}

impl Places {
    pub(super) fn gather<'a, H, B>(held: H, below: B, context: &Context) -> Places
    where
        H: IntoIterator<Item = &'a Known<Decided>>,
        B: IntoIterator<Item = &'a Known<Decided>>,
    {
        let mut at: BTreeMap<Place, AtPlace> = BTreeMap::new();
        for source in held {
            for (place, part) in places(source, context) {
                at.entry(place).or_default().held.push(part);
            }
        }
        for source in below {
            for (place, part) in places(source, context) {
                at.entry(place).or_default().below.push(part);
            }
        }
        Places(at.into_values().collect())
    }

    /// The pairs that make what the held types have at each place one
    /// class.
    pub(super) fn pairs_of_held(&self) -> Vec<(ClassId, ClassId)> {
        self.0
            .iter()
            .flat_map(|at| pairs_of(at.held.iter().copied()))
            .collect()
    }

    /// The pairs that make the classes at each place one class.
    pub(super) fn pairs(&self) -> Vec<(ClassId, ClassId)> {
        self.0.iter().flat_map(|at| pairs_of(at.all())).collect()
    }

    /// The first class at each place.
    pub(super) fn first(&self) -> Vec<ClassId> {
        self.0
            .iter()
            .map(|at| at.all().next().expect("a place is of a type that has it"))
            .collect()
    }

    /// What the types below have at each place.
    pub(super) fn into_below(self) -> Vec<Vec<ClassId>> {
        self.0.into_iter().map(|at| at.below).collect()
    }
}

/// The pairs that make `classes` one class: the first of them with each of
/// the others.
fn pairs_of<I>(classes: I) -> impl Iterator<Item = (ClassId, ClassId)>
where
    I: IntoIterator<Item = ClassId>,
{
    let mut classes = classes.into_iter();
    let first = classes.next();
    classes.filter_map(move |other| first.map(|first| (first, other)))
}

//! What the parts of the type a class is decided to are.

use acvus_utils::Astr;

use crate::solver::{Known, Part};
use crate::value::{Context, Decided, Exact, Indexed, Mutability};

/// For each place of a type of `value`, what the part there is: the classes
/// it is one type with, and the classes it is above.
///
/// `held` are the known types a class of that value holds, and `below` the
/// known types below it. What a type the class holds has at a place is one
/// type with the part: the class is that type. What a type below has there
/// is one type with the part where a part of such a type is the same type
/// as what is below it, and is only below the part otherwise: see
/// [`is_covariant`].
///
/// The places are in the order a type of `value` has its parts in. A part of
/// a type that is indexed by a set of names is at the place of its name,
/// which a type with fewer names has at another number.
///
/// It goes once through the parts of `held` and of `below`, and what it
/// makes is the answer and nothing beside it.
pub(super) fn parts_of<'a, H, B>(value: Decided, held: H, below: B, context: &Context) -> Vec<Part>
where
    H: IntoIterator<Item = &'a Known<Decided>>,
    B: IntoIterator<Item = &'a Known<Decided>>,
{
    let names = names_of(value, context);
    let is_only_above = is_covariant(value);
    let mut parts = Vec::new();
    parts.resize_with(names.map_or(0, <[Astr]>::len), Part::default);
    let held = held.into_iter().map(|known| (known, false));
    let below = below.into_iter().map(|known| (known, is_only_above));
    for (known, is_only_below) in held.chain(below) {
        let its_names = names_of(known.value, context);
        assert!(
            its_names.is_none_or(|names| names.len() == known.parts.len()),
            "a type indexed by a set of names has one part for each name",
        );
        for (number, class) in known.parts.iter().enumerate() {
            let place = match (names, its_names) {
                (Some(names), Some(its_names)) => names
                    .binary_search(&its_names[number])
                    .expect("a type has the names of the types it holds and is above"),
                _ => number,
            };
            if parts.len() <= place {
                parts.resize_with(place + 1, Part::default);
            }
            let part: &mut Part = &mut parts[place];
            if is_only_below {
                part.above.push(*class);
            } else {
                part.one_type.push(*class);
            }
        }
    }
    parts
}

/// The names a type of `value` has its parts by, in the order it has them
/// in, when it is indexed by a set of names.
fn names_of(value: Decided, context: &Context) -> Option<&[Astr]> {
    match value {
        Decided::Indexed(
            Indexed::Object(names) | Indexed::Enum(_, names) | Indexed::ErrorVariants(names),
        ) => Some(context.names(names)),
        Decided::Never
        | Decided::Exact(_)
        | Decided::Indexed(Indexed::Ref(_))
        | Decided::Failed(_) => None,
    }
}

/// Whether a part of a type of `value` is only above the part that a type
/// below has at its place. Otherwise it is the same type as that part: what
/// a `&mut` refers to is written through it, and a function type, a
/// `struct` and an extern type say nothing of how their parts are used.
///
/// Of the bottom type and of a failure, which have no part, the answer says
/// nothing.
fn is_covariant(value: Decided) -> bool {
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

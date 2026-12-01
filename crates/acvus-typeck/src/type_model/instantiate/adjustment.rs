//! An adjustment: a value brought to the type of where it goes.

use super::stack::Stack;
use super::{Mapped, Said};
use crate::type_model::{Axiom, Types};
use crate::{ClassId, Read, Same};

/// Brings `below` to the type of each upper end, if the references of
/// `below` are all there, or if `is_last` and so they are not waited for.
///
/// The references of the two are counted. Where `below` has more, they are
/// taken off it; where it has fewer, they are put on it; and what is then as
/// deep as the upper end is one class with it, as it is. Whether the
/// references that are left are the same ones is thereby for
/// [`TypeModel::decide`] to say, as of any two that are made one class.
///
/// An end of which nothing is known is adjusted by nothing: the two are one
/// class.
pub(super) fn adjustment<'g, R>(
    below: ClassId,
    above: &[ClassId],
    read: &mut R,
    is_last: bool,
) -> Option<(Mapped, Said)>
where
    R: Read<'g, Types>,
{
    let lower = Stack::of(read, below);
    let is_lower_open = lower.is_open(read);
    if is_lower_open && !is_last {
        return None;
    }
    let mut axiom = Vec::new();
    let mut said: Said = Vec::with_capacity(above.len() * 2);
    for target in above {
        let upper = Stack::of(read, *target);
        let is_unknown = lower.is_unknown(read) || upper.is_unknown(read);
        let (taken_off, put_on) = if is_unknown {
            (0, 0)
        } else {
            (
                lower.depth().saturating_sub(upper.depth()),
                upper.depth().saturating_sub(lower.depth()),
            )
        };
        let steps: Vec<Axiom> = std::iter::repeat_n(Axiom::Deref(below), taken_off)
            .chain(std::iter::repeat_n(Axiom::Autoref(below), put_on))
            .chain([Axiom::Adjustment])
            .collect();
        let same = Same {
            first: lower
                .at(taken_off)
                .expect("within the depth of the lower end"),
            rest: vec![upper.at(put_on).expect("within the depth of the upper end")],
        };
        // The two are one class as they are, and then the upper end is what
        // the steps made of the lower.
        said.push((same, Vec::new()));
        said.push((Same::from(*target), steps.clone()));
        axiom.extend(steps);
    }
    let mapped = Mapped {
        below,
        above: above.to_vec(),
        axiom,
    };
    Some((mapped, said))
}

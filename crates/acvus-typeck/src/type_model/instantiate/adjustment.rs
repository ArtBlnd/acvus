//! An adjustment: a value brought to the type of where it goes.

use super::stack::Stack;
use super::{Mapped, Said};
use crate::type_model::{Axiom, Types};
use crate::{ClassId, Read, Same};

/// Brings `below` to the type of each upper end, as far as its references are
/// there: whoever asks has waited for them.
///
/// The references of the two are counted. Where `below` has more, they are
/// taken off it; where it has fewer, they are put on it; and what is then as
/// deep as the upper end is one class with it, as it is. Whether the
/// references that are left are the same ones is thereby for
/// [`TypeModel::decide`] to say, as of any two that are made one class.
///
/// An end of which nothing is known is adjusted by nothing: the two are one
/// class.
pub(super) fn adjustment<'g, R>(below: ClassId, above: &[ClassId], read: &mut R) -> (Mapped, Said)
where
    R: Read<'g, Types>,
{
    let lower = Stack::of(read, below);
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
        let lower_at = |place| lower.at(place).expect("within the depth of the lower end");
        let upper_at = |place| upper.at(place).expect("within the depth of the upper end");
        // Each step leads from one id to the next: down the references of
        // the lower end, or up those of the upper end from where the lower
        // end is one class with it.
        let mut steps: Vec<Axiom> = Vec::with_capacity(taken_off + put_on + 1);
        for place in 0..taken_off {
            steps.push(Axiom::Deref {
                from: lower_at(place),
                to: lower_at(place + 1),
            });
        }
        let mut from = below;
        for place in (0..put_on).rev() {
            let to = upper_at(place);
            steps.push(Axiom::Autoref { from, to });
            from = to;
        }
        steps.push(Axiom::Adjustment {
            from: below,
            to: *target,
        });
        let same = Same {
            first: lower_at(taken_off),
            rest: vec![upper_at(put_on)],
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
    (mapped, said)
}

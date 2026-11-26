//! Handing down: replacing a bond between two wholes by bonds between their
//! parts.
//!
//! # Terms
//!
//! - A *whole* is one type as far as it is known without its parts; a
//!   variable can have *become* one. A whole has *parts*, each a variable,
//!   each at a *position*.
//! - A *bond* between two variables, its *ends*, is a relation from one to
//!   the other that carries a label, or the two being the same. A bond
//!   *brings* a kind set to each of its ends, as the domain says.
//! - A *table* gives a kind set for every kind. The domain gives, for a
//!   whole and a position at which it has a part, the table *below* that
//!   whole at that position.
//! - To *hand down* a bond whose two ends have become wholes is to ask the
//!   domain what replaces it, and to record each bond it answers between the
//!   part of the one whole and the part of the other at the positions it
//!   names. The domain may refuse the bond instead.
//!
//! # Operation
//!
//! `hand_down_all` hands down every bond that is waiting to be handed down,
//! and those that come to wait while it does, until none waits.
//!
//! # What holds
//!
//! 1. Every bond that was put among those to hand down is handed down
//!    exactly once.
//! 2. When the domain refuses a bond, its refusal is put once, with the
//!    origin of that bond, among the refusals that are kept until they are
//!    taken, and nothing is recorded for it.
//! 3. Otherwise, for every bond between parts that the domain answers, one
//!    bond is recorded between those two parts, with the origin of the bond
//!    handed down. A part that the whole does not have yet is made.
//! 4. The hold placed for a bond is released after what replaces it was
//!    recorded.
//!
//! # What is checked of the domain
//!
//! For each bond the domain answers and each of its two ends: the kinds that
//! bond brings to the part are among the image, under the table below the
//! whole at that position, of the kinds the bond handed down brought to the
//! whole.
//!
//! # Panics
//!
//! That check fails; or the domain answers a bond at a position at which it
//! says the whole has no part.

use crate::domain::{Domain, End, Handed};
use crate::graph::store::{BondId, Cause, Outcome, Store};

impl<D> Store<D>
where
    D: Domain,
{
    /// Hands down every bond that waits to be, until none waits.
    pub(super) fn hand_down_all(&mut self, domain: &D) {
        while let Some((bond, held)) = self.to_hand_down.pop() {
            self.hand_down(domain, bond);
            self.unhold(held);
        }
    }

    fn hand_down(&mut self, domain: &D, bond: BondId) {
        let relation = self.bonds.get(bond);
        let (above, origin) = (relation.payload.bond, relation.payload.origin);
        let (source, target) = (relation.source, relation.target);
        let (Some(Outcome::Whole(source_entry)), Some(Outcome::Whole(target_entry))) =
            (self.outcome(source), self.outcome(target))
        else {
            unreachable!("a bond is handed down when both its ends have become wholes");
        };
        let answered = domain.hand_down(above, self.whole(source_entry), self.whole(target_entry));
        let handed = match answered {
            Ok(handed) => handed,
            Err(refusal) => {
                self.refused(vec![origin], Cause::Domain(refusal));
                return;
            }
        };
        let no_part = "a bond is handed down to parts the wholes have";
        for Handed {
            source: source_position,
            target: target_position,
            bond: below,
        } in handed
        {
            for (end, entry, position) in [
                (End::Source, source_entry, &source_position),
                (End::Target, target_entry, &target_position),
            ] {
                let place = domain.position(self.whole(entry), position).expect(no_part);
                let allowed = place.below.image(D::brings(above, end));
                assert!(
                    D::brings(below, end).without(allowed).is_empty(),
                    "what a bond handed down brings to a part is within the table below the whole"
                );
            }
            let source_part = self.part(domain, source, source_position).expect(no_part);
            let target_part = self.part(domain, target, target_position).expect(no_part);
            self.record(source_part, target_part, below, origin);
        }
    }
}

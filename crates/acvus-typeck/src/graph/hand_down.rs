//! Handing down: replacing a relation between two values by relations between their
//! parts.
//!
//! # Terms
//!
//! - A *value* is what a vertex *takes*, apart from its parts. A value
//!   has *parts*, each a vertex, each at a *position*.
//! - A *relation* between two vertices, its *ends*, is *labelled*, going from
//!   one to the other and carrying a label, or says that the two are the
//!   same. A relation
//!   *brings* a kind set to each of its ends, as the domain says.
//! - A *table* gives a kind set for every kind. The domain gives, for a
//!   value and a position at which it has a part, the table *below* that
//!   value at that position.
//! - To *hand down* a relation whose two ends have taken values is to ask the
//!   domain what replaces it, and to record each relation it answers between the
//!   part of the one value and the part of the other at the positions it
//!   names. The domain may refuse the relation instead.
//!
//! # Operation
//!
//! `hand_down_all` hands down every relation that is waiting to be handed down,
//! and those that come to wait while it does, until none waits.
//!
//! # What holds
//!
//! 1. Every relation that was put among those to hand down is handed down
//!    exactly once.
//! 2. When the domain refuses a relation, its refusal is put once, with the
//!    origin of that relation, among the refusals that are kept until they are
//!    taken, and nothing is recorded for it.
//! 3. Otherwise, for every relation between parts that the domain answers, one
//!    relation is recorded between those two parts, with the origin of the relation
//!    handed down. A part that the value does not have yet is made.
//! 4. The hold placed for a relation is released after what replaces it was
//!    recorded.
//!
//! # What is checked of the domain
//!
//! For each relation the domain answers and each of its two ends: the kinds that
//! relation brings to the part are among the image, under the table below the
//! value at that position, of the kinds the relation handed down brought to the
//! value.
//!
//! # Panics
//!
//! That check fails; or the domain answers a relation at a position at which it
//! says the value has no part.

use crate::domain::{Domain, End, Handed};
use crate::graph::store::{Cause, Decision, RelationId, Store};

impl<D> Store<D>
where
    D: Domain,
{
    /// Hands down every relation that waits to be, until none waits.
    pub(super) fn hand_down_all(&mut self, domain: &D) {
        while let Some((relation, held)) = self.to_hand_down.pop() {
            self.hand_down(domain, relation);
            self.release_hold(held);
        }
    }

    fn hand_down(&mut self, domain: &D, relation: RelationId) {
        let kept = self.relations.get(relation);
        let (above, origin) = (kept.payload.relation, kept.payload.origin);
        let (source, target) = (kept.source, kept.target);
        let (Some(Decision::Value(source_entry)), Some(Decision::Value(target_entry))) =
            (self.decision(source), self.decision(target))
        else {
            unreachable!("a relation is handed down when both its ends have taken values");
        };
        let answered = domain.hand_down(above, self.value(source_entry), self.value(target_entry));
        let handed = match answered {
            Ok(handed) => handed,
            Err(refusal) => {
                self.meet_refusal(vec![origin], Cause::Domain(refusal));
                return;
            }
        };
        let no_part = "a relation is handed down to parts the values have";
        for Handed {
            source: source_position,
            target: target_position,
            relation: below,
        } in handed
        {
            for (end, entry, position) in [
                (End::Source, source_entry, &source_position),
                (End::Target, target_entry, &target_position),
            ] {
                let place = domain.position(self.value(entry), position).expect(no_part);
                let allowed = place.below.image(D::brings(above, end));
                assert!(
                    D::brings(below, end).without(allowed).is_empty(),
                    "what a relation handed down brings to a part is within the table below the value"
                );
            }
            let source_part = self.part(domain, source, source_position).expect(no_part);
            let target_part = self.part(domain, target, target_position).expect(no_part);
            self.record_relation(source_part, target_part, below, origin);
        }
    }
}

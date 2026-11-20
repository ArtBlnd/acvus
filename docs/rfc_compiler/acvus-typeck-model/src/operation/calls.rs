//! Calls, as programs.

use std::collections::BTreeSet;

use super::language::Language;
use super::testing::{U8, World, reorder};
use crate::primitive::refusal::Cause;
use crate::primitive::{ClassId, ItemId};

fn behind(world: &mut World, mut value: ClassId, lets: usize) -> ClassId {
    for _ in 0..lets {
        value = world.meets(value);
    }
    value
}

/// The one outcome `build` comes to, the function value it is given a count of
/// `let`s for being read behind each count from none to three, and its classes
/// asked in each order. Every order names the same in each refusal.
fn comes_to<F>(expected: &str, build: F)
where
    F: Fn(&mut World, usize) -> ClassId,
{
    for lets in 0..4 {
        let mut first = None;
        for order in 0..24 {
            let mut world = World::new();
            let law = Language::default();
            let observed = build(&mut world, lets);
            reorder(&mut world.open, order);
            world.solve(&law);
            assert_eq!(world.outcome_of(observed), expected, "behind {lets} lets, in order {order}");
            let mut refusals: Vec<(Cause, BTreeSet<ItemId>, BTreeSet<ItemId>)> = world
                .outcome
                .refusals
                .iter()
                .map(|refusal| (refusal.cause, refusal.items.clone(), refusal.connections.clone()))
                .collect();
            refusals.sort();
            let first = first.get_or_insert_with(|| refusals.clone());
            assert_eq!(&refusals, first, "what the refusals name behind {lets} lets, in order {order}");
        }
    }
}

#[test]
fn what_is_no_function_is_not_called() {
    comes_to("refused: NoChange", |w, lets| {
        let f = w.text(U8);
        let f = behind(w, f, lets);
        let argument = w.text(U8);
        w.call(f, &[argument])
    });
}

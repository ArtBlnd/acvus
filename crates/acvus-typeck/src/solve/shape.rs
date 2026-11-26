//! Rings: variables whose values come from one another, and what becomes of
//! them.
//!
//! # Terms
//!
//! - A *variable* is a place for one value. It is *open*,
//!   or it has *taken a value*, or it was *refused*. A value has *parts*,
//!   each a variable.
//! - An open variable is *at* a level, and *reads* at it some of the bonds
//!   it is an end of. A bond is *dropped* when it will never be handed down.
//! - The value of an open variable *comes from* another variable when the
//!   open variable reads, at the level it is at or a lower one, a bond that
//!   is not dropped whose other end is that other variable. A bond an end of
//!   which was refused is dropped. The bond *contracts* when every kind that it
//!   brings to the open variable, and that is read at that level or a lower
//!   one, is declared by the domain to contract.
//! - There is an *arrow* from one variable to another when the value of the
//!   second comes from the first, and when the first is a part of the value
//!   the second has taken. The second kind is a *part arrow*.
//! - A *ring* is a set of variables each of which is reached from each other
//!   along arrows, to which no variable can be added with that still true,
//!   and inside which there is at least one arrow.
//! - A refusal is *met* when it is put, with the origins that led to it,
//!   among the refusals that are kept until they are taken.
//!
//! # Operation
//!
//! `shape` looks at every ring there is and does to each what its arrows
//! say.
//!
//! # What holds when `shape` returns
//!
//! For each ring there was when it was called:
//!
//! 1. If a part arrow was inside it, every open variable of it is refused,
//!    and a refusal that says that a variable would be a part of itself is
//!    met once, with the origins of the bonds whose arrows were inside it.
//! 2. Otherwise, if every arrow inside it was of a bond that contracts, its
//!    variables, which are all open, are one variable, and that variable is
//!    at level 0.
//! 3. Otherwise nothing is done to it.
//!
//! Nothing else is changed, and the domain is asked nothing. `shape`
//! answers whether it changed anything.
//!
//! # Why a ring of the first kind is refused at once
//!
//! Give every variable a depth so that a variable is no deeper than a
//! variable its value comes from, and a part is strictly less deep than the
//! variable it is a part of. Going once around a ring returns to the same variable, so the
//! depths met are equal all the way round; a part arrow inside the ring
//! contradicts that. No such depths exist, so taking parts of parts would never end. Arrows are
//! never removed while their ends stay unsettled, so waiting changes
//! nothing; and settling one of the variables first would make parts for it
//! that are in a ring of the same kind, without end.

use crate::declared;
use crate::domain::Domain;
use crate::graph::store::{BondId, Cause, Life, Outcome, Store, Var};
use crate::solve::ready::{Levels, reads};
use crate::structure::components::{Arrow, Marks, components};
use acvus_utils::LocalIdOps;

/// The arrow is a part arrow.
const PART: u8 = 0;
/// The arrow is of a bond that contracts.
const CONTRACTS: u8 = 1;
/// The arrow is of a bond that does not contract.
const HOLDS: u8 = 2;

/// Looks at every ring and does to each what its arrows say. Answers whether
/// it changed anything.
pub fn shape<D>(store: &mut Store<D>, levels: &mut Levels) -> bool
where
    D: Domain,
{
    let count = store.variable_count();
    let mut arrows: Vec<Arrow> = Vec::new();
    // For each arrow, the bond it is of; a part arrow is of none.
    let mut of_bond: Vec<Option<BondId>> = Vec::new();
    for index in 0..count {
        let variable = Var::from_raw(index);
        if store.named(variable) != variable {
            continue;
        }
        match store.outcome(variable) {
            Some(Outcome::Refused) => {}
            Some(Outcome::Value(entry)) => {
                for &(_, part) in store.parts_of(entry) {
                    arrows.push(Arrow {
                        from: store.named(part).to_raw(),
                        to: index,
                        marks: Marks::only(PART),
                    });
                    of_bond.push(None);
                }
            }
            None => {
                let level = levels.at(variable);
                for read in reads(store, variable, level) {
                    // A bond an end of which was refused is dropped.
                    if store.life(read.bond) == Life::Dropped {
                        continue;
                    }
                    let bond = store.bond(read.bond).bond;
                    let contracts = declared::contracts::<D>(bond, read.end, level);
                    arrows.push(Arrow {
                        from: read.other.to_raw(),
                        to: index,
                        marks: Marks::only(if contracts { CONTRACTS } else { HOLDS }),
                    });
                    of_bond.push(Some(read.bond));
                }
            }
        }
    }

    let found = components(count, &arrows);
    let mut ring_of = vec![usize::MAX; count];
    for (ring, component) in found.iter().enumerate() {
        for &member in &component.members {
            ring_of[member] = ring;
        }
    }
    let mut changed = false;
    for (ring, component) in found.iter().enumerate() {
        let Some(inside) = component.inside else {
            continue;
        };
        let members = component
            .members
            .iter()
            .map(|&member| Var::from_raw(member));
        if inside.has(PART) {
            let within = |arrow: &Arrow| ring_of[arrow.from] == ring && ring_of[arrow.to] == ring;
            let origins = arrows
                .iter()
                .zip(&of_bond)
                .filter(|(arrow, _)| within(arrow))
                .filter_map(|(_, bond)| bond.map(|bond| store.bond(bond).origin))
                .collect();
            store.refused(origins, Cause::Endless);
            for member in members {
                if store.outcome(member).is_none() {
                    store.refuse(member);
                }
            }
            changed = true;
        } else if !inside.has(HOLDS) {
            let mut one: Option<Var> = None;
            for member in members {
                one = Some(match one {
                    None => member,
                    Some(so_far) => store.join(so_far, member).unwrap_or(so_far),
                });
            }
            let one = one.expect("a ring has a variable");
            levels.set(store.named(one), 0);
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::shape;
    use crate::graph::store::{Cause, Outcome, Store};
    use crate::graph::toy::{Cast, Flow, Toy, Value};
    use crate::solve::contract::attempt;
    use crate::solve::ready::Levels;
    use crate::structure::states::State;

    #[test]
    fn two_variables_that_go_into_each_other_are_one_variable() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (left, right) = (store.open(1), store.open(2));
        store.relate(&toy, left, Flow, right, 0);
        store.relate(&toy, right, Flow, left, 1);
        assert!(shape(&mut store, &mut levels));
        assert_eq!(store.named(left), store.named(right));
        let State::Open(contents) = store.state(left) else {
            panic!("two open variables are one open variable");
        };
        let mut contents = contents.to_vec();
        contents.sort_unstable();
        assert_eq!(contents, [1, 2]);
        // Nothing is a ring any more.
        assert!(!shape(&mut store, &mut levels));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_variable_with_nothing_going_in_is_one_with_where_it_goes_once_it_reads_that() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (lower, upper) = (store.open(0), store.open(0));
        let number = store.born(&toy, Value::Number, Vec::new());
        store.relate(&toy, lower, Flow, upper, 0);
        store.relate(&toy, number, Flow, upper, 1);
        // The upper variable reads the lower one, the lower reads nothing yet.
        assert!(!shape(&mut store, &mut levels));
        // With nothing going in, the lower variable goes on to read where it goes.
        assert!(!attempt(&mut store, &toy, &mut levels, lower));
        assert_eq!(levels.at(lower), 1);
        assert!(shape(&mut store, &mut levels));
        assert_eq!(store.named(lower), store.named(upper));
        assert_eq!(levels.at(store.named(lower)), 0);
        assert!(attempt(&mut store, &toy, &mut levels, lower));
        let Some(Outcome::Value(entry)) = store.outcome(lower) else {
            panic!("the one variable has taken a value");
        };
        assert_eq!(*store.value(entry), Value::Number);
    }

    #[test]
    fn a_variable_that_goes_into_a_part_of_what_goes_into_it_is_refused_with_its_ring() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (variable, part) = (store.open(0), store.open(0));
        let boxed = store.born(&toy, Value::Boxed, vec![(0, part)]);
        store.relate(&toy, variable, Flow, part, 1);
        store.relate(&toy, boxed, Flow, variable, 2);
        // A variable that goes into the ring and is not of it.
        let outside = store.open(0);
        store.relate(&toy, outside, Flow, variable, 9);
        assert!(shape(&mut store, &mut levels));
        assert_eq!(store.outcome(outside), None);
        assert_eq!(store.outcome(variable), Some(Outcome::Refused));
        assert_eq!(store.outcome(part), Some(Outcome::Refused));
        let met = store.take_refusals();
        let [refused] = met.as_slice() else {
            panic!("one refusal is met for the ring");
        };
        let mut origins = refused.origins.clone();
        origins.sort_unstable();
        assert_eq!(origins, [1, 2]);
        assert_eq!(refused.cause, Cause::Endless);
        assert!(!shape(&mut store, &mut levels));
    }

    #[test]
    fn a_ring_with_a_bond_that_does_not_contract_is_left_alone() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (variable, cast) = (store.open(0), store.open(0));
        store.relate(&toy, variable, Cast, cast, 0);
        store.relate(&toy, cast, Flow, variable, 1);
        assert!(!shape(&mut store, &mut levels));
        assert_ne!(store.named(variable), store.named(cast));
        assert_eq!(store.outcome(variable), None);
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn variables_that_are_in_no_ring_are_left_alone() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (lower, upper) = (store.open(0), store.open(0));
        let pair = store.born(&toy, Value::Pair, vec![(0, lower)]);
        store.relate(&toy, lower, Flow, upper, 0);
        store.relate(&toy, pair, Flow, upper, 1);
        assert!(!shape(&mut store, &mut levels));
        assert_ne!(store.named(lower), store.named(upper));
    }

    #[test]
    fn a_refused_variable_and_a_dropped_bond_make_no_ring() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        // Two variables that go into each other, one of them refused.
        let (left, right) = (store.open(0), store.open(0));
        store.relate(&toy, left, Flow, right, 0);
        store.relate(&toy, right, Flow, left, 1);
        store.refuse(right);
        // Two variables of two categories; the relations between them clash
        // and are dropped as they are recorded.
        let (number, pair) = (store.open(0), store.open(0));
        let a_number = store.born(&toy, Value::Number, Vec::new());
        let a_pair = store.born(&toy, Value::Pair, Vec::new());
        store.relate(&toy, a_number, Flow, number, 2);
        store.relate(&toy, a_pair, Flow, pair, 3);
        store.relate(&toy, number, Flow, pair, 4);
        store.relate(&toy, pair, Flow, number, 5);
        assert_eq!(store.take_refusals().len(), 2);
        assert!(!shape(&mut store, &mut levels));
        assert_eq!(store.outcome(left), None);
        assert_ne!(store.named(number), store.named(pair));
    }

    #[test]
    fn a_variable_that_reads_a_bond_from_itself_is_left_alone() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let variable = store.open(0);
        store.relate(&toy, variable, Cast, variable, 0);
        assert!(!shape(&mut store, &mut levels));
        assert_eq!(store.outcome(variable), None);
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn two_variables_told_to_be_the_same_are_one_variable() {
        let toy = Toy;
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (left, right) = (store.open(1), store.open(2));
        store.same(&toy, left, right, 0);
        assert!(shape(&mut store, &mut levels));
        assert_eq!(store.named(left), store.named(right));
        assert!(!shape(&mut store, &mut levels));
    }
}

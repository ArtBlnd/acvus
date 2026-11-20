//! What solving refuses of a program (O22), read from the classes once they are
//! decided. Nothing here is decided, and nothing is read back into solving.

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::class::{Items, Record};
use crate::primitive::refusal::Cause;
use crate::store::classes::Snapshot;

use super::graph::Relation;

/// One class refused by one cause.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Refusal {
    /// The class, by the number [`Snapshot`] names it by.
    pub class: usize,
    pub cause: Cause,
    /// What registered the constraints it fails on.
    pub by: Items,
    /// The refused classes this refusal follows: the lower bounds that gave the
    /// class no head because they are refused themselves. A refusal that
    /// follows none is refused of itself.
    pub follows: BTreeSet<usize>,
}

/// The classes each class leads to along the edges of `relation`.
fn along(snapshot: &Snapshot<Record>, relation: Relation) -> BTreeMap<usize, Vec<(usize, &Items)>> {
    let mut leads: BTreeMap<usize, Vec<(usize, &Items)>> = BTreeMap::new();
    for edge in snapshot.edges.iter().filter(|edge| edge.relation == relation) {
        leads.entry(edge.source).or_default().push((edge.target, &edge.label));
    }
    leads
}

/// The classes that are parts of themselves, at any depth (O5), each with what
/// recorded the parts that lead back to it.
fn occurring(snapshot: &Snapshot<Record>) -> BTreeMap<usize, Items> {
    let parts = along(snapshot, Relation::Part);
    let below = |class: usize| {
        let mut found = BTreeSet::new();
        let mut stack = vec![class];
        while let Some(at) = stack.pop() {
            for (part, _) in parts.get(&at).into_iter().flatten() {
                if found.insert(*part) {
                    stack.push(*part);
                }
            }
        }
        found
    };
    let mut occurring = BTreeMap::new();
    for class in snapshot.nodes.keys() {
        let of_class = parts.get(class).into_iter().flatten();
        let leading_back: Vec<&Items> =
            of_class.filter(|(part, _)| part == class || below(*part).contains(class)).map(|(_, by)| *by).collect();
        if !leading_back.is_empty() {
            occurring.insert(*class, leading_back.into_iter().flatten().copied().collect());
        }
    }
    occurring
}

pub(super) fn refusals(snapshot: &Snapshot<Record>) -> Vec<Refusal> {
    let mut refused: BTreeMap<usize, BTreeMap<Cause, Items>> = BTreeMap::new();
    for (class, seen) in &snapshot.nodes {
        let Some(decision) = &seen.decision else {
            continue;
        };
        for (cause, by) in &decision.refused {
            refused.entry(*class).or_default().insert(*cause, by.clone());
        }
        // Classes decided apart and then made one have every head they were
        // decided as, and what tells whether they are borrowed every answer: a
        // class of several is refused by them.
        let several: Items = match (decision.heads(), decision.held()) {
            (Some(heads), _) if heads.len() > 1 => heads.values().flatten().copied().collect(),
            (_, Some(held)) if held.len() > 1 => held.values().flatten().copied().collect(),
            _ => continue,
        };
        refused.entry(*class).or_default().entry(Cause::Mismatch).or_default().extend(several);
    }
    for (class, by) in occurring(snapshot) {
        refused.entry(class).or_default().insert(Cause::Occurs, by);
    }

    let mut lowers: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for edge in snapshot.edges.iter().filter(|edge| edge.relation == Relation::Enter) {
        lowers.entry(edge.target).or_default().insert(edge.source);
    }
    let mut refusals = Vec::new();
    for (class, causes) in &refused {
        for (cause, by) in causes {
            // A class is left with no head by a lower bound that gave it none
            // (O18): where that lower bound is refused, this refusal follows it.
            let follows = match cause {
                Cause::UndecidedClass => {
                    let lowers = lowers.get(class).into_iter().flatten();
                    lowers.filter(|lower| *lower != class && refused.contains_key(lower)).copied().collect()
                }
                _ => BTreeSet::new(),
            };
            refusals.push(Refusal {
                class: *class,
                cause: *cause,
                by: by.clone(),
                follows,
            });
        }
    }
    refusals
}

//! A join: values that meet in one position.

use std::collections::BTreeMap;

use acvus_utils::Astr;

use super::stack::Stack;
use super::{Mapped, Said};
use crate::type_model::{Axiom, Constructor, Context, Indexed, Mutability, Types};
use crate::{ClassId, Read, Same};

/// Makes `below` what the upper ends meet at.
///
/// The signatures below have followed each upper end to where its structure
/// ends, so how many references each begins with is there to read. Those that
/// begin with more than the shallowest are dereferenced down to it. The
/// outermost references of every end, with every reference that was taken
/// off, are then one class, which is a reference; and what those refer to
/// meets in turn, as it is.
///
/// Nothing is waited for of `below`, or of an upper end of which nothing is
/// known: as far as either goes now, it is of the classes the others are.
pub(super) fn join<'g, R>(
    below: ClassId,
    above: &[ClassId],
    read: &mut R,
    context: &Context,
) -> (Mapped, Said)
where
    R: Read<'g, Types>,
{
    // What sets the depth is an end that says what it is. The lower end and
    // an upper end of which nothing is known only take part.
    let mut ends: Vec<Stack> = Vec::with_capacity(above.len());
    let mut open: Vec<ClassId> = Vec::new();
    for start in above {
        let stack = Stack::of(read, *start);
        if stack.is_unknown(read) {
            open.push(stack.end);
        } else {
            ends.push(stack);
        }
    }
    let lower = Stack::of(read, below);
    let depth = ends.iter().map(Stack::depth).min().unwrap_or(0);

    // Each end deeper than the shallowest is dereferenced down to it, from
    // each of its references to the next.
    let mut derefs: Vec<Axiom> = Vec::new();
    for stack in &ends {
        for place in 0..stack.depth() - depth {
            derefs.push(Axiom::Deref {
                from: stack.at(place).expect("within the depth of the end"),
                to: stack.at(place + 1).expect("within the depth of the end"),
            });
        }
    }

    let mut said = Said::new();
    let mut ids = vec![below];
    if depth == 0 {
        // No reference is left on the shallowest: what the ends are under
        // their references meets as it is.
        ids.extend(ends.iter().filter_map(|stack| stack.at(stack.depth())));
        ids.extend(open);
        let class = meet(read, context, ids, false, &mut said);
        if !derefs.is_empty() {
            said.push((Same::from(class), derefs.clone()));
        }
    } else {
        let mut met = lower.mutability(0);
        let mut referents: Vec<ClassId> = lower.at(1).into_iter().collect();
        for stack in &ends {
            let taken_off = stack.depth() - depth;
            for own in 0..=taken_off {
                ids.extend(stack.at(own));
                met = match (met, stack.mutability(own)) {
                    (Some(a), Some(b)) => Some(a.join(b)),
                    (a, b) => a.or(b),
                };
            }
            referents.extend(stack.at(taken_off + 1));
        }
        ids.extend(open);
        let is_fixed = met == Some(Mutability::Mut);
        let inner = meet(read, context, referents, is_fixed, &mut said);
        let mut holds = derefs.clone();
        holds.push(Axiom::Join {
            met: ids.clone(),
            refers_to: inner,
        });
        let same = Same::of(ids).expect("the lower end is among them");
        said.push((same, holds));
    }
    // Said from the innermost out: a class is one before it is named as a
    // part. The axiom is read from the outermost in.
    let axiom = said
        .iter()
        .rev()
        .flat_map(|(_, holds)| holds.iter().cloned())
        .collect();
    let mapped = Mapped {
        below,
        above: above.to_vec(),
        axiom,
    };
    (mapped, said)
}

/// Makes `ids` one class as what they meet at, as they are: no reference is
/// taken off. The class is named by the first of them.
///
/// - References meet at a reference, and what they refer to meets in turn.
///   Under a reference that came to be `&mut`, what it refers to is held
///   fixed: there the ids are one type or none.
/// - Objects meet at the object of the fields of all, and enums of one name
///   at the enum of the variants of all: what is under one name meets in
///   turn.
/// - What has parts by their place, and varies with them, meets part by
///   part.
/// - Anything else is one type or none.
///
/// Never is what the others are, and what has no value is of the class
/// whatever it comes to be.
fn meet<'g, R>(
    read: &mut R,
    context: &Context,
    ids: Vec<ClassId>,
    is_fixed: bool,
    said: &mut Said,
) -> ClassId
where
    R: Read<'g, Types>,
{
    let first = *ids.first().expect("something meets");
    if ids.len() == 1 {
        return first;
    }
    let mut valued: Vec<(Constructor, &'g [ClassId])> = Vec::with_capacity(ids.len());
    for id in &ids {
        let Some((value, parts)) = read.quotient(*id) else {
            continue;
        };
        match value.constructor() {
            None | Some(Constructor::Never) => {}
            Some(constructor) => valued.push((constructor, parts)),
        }
    }
    let same = Same::of(ids.iter().copied()).expect("something meets");
    if is_fixed || valued.len() < 2 {
        said.push((same, Vec::new()));
        return first;
    }

    let mutabilities: Option<Vec<Mutability>> = valued
        .iter()
        .map(|(constructor, _)| constructor.as_reference())
        .collect();
    if let Some(met) = mutabilities.and_then(|all| all.into_iter().reduce(Mutability::join)) {
        let referents = valued.iter().map(|(_, parts)| parts[0]).collect();
        let inner = meet(read, context, referents, met == Mutability::Mut, said);
        let holds = Axiom::Join {
            met: ids,
            refers_to: inner,
        };
        said.push((same, vec![holds]));
        return first;
    }

    let Some(groups) = by_name(context, &valued).or_else(|| by_place(&valued)) else {
        said.push((same, Vec::new()));
        return first;
    };
    for group in groups {
        if group.len() > 1 {
            meet(read, context, group, false, said);
        }
    }
    said.push((same, vec![Axiom::Meet { met: ids }]));
    first
}

/// The parts of `valued` that are under one name, for each name any of them
/// has: if they are all objects, all enums of one name, or all errors that
/// name their variants.
fn by_name(context: &Context, valued: &[(Constructor, &[ClassId])]) -> Option<Vec<Vec<ClassId>>> {
    let mut kind: Option<Indexed> = None;
    let mut groups: BTreeMap<Astr, Vec<ClassId>> = BTreeMap::new();
    for (constructor, parts) in valued {
        let Constructor::Indexed(indexed) = *constructor else {
            return None;
        };
        let is_of_the_kind = match (kind, indexed) {
            (None, _) => true,
            (Some(Indexed::Object(_)), Indexed::Object(_))
            | (Some(Indexed::ErrorVariants(_)), Indexed::ErrorVariants(_)) => true,
            (Some(Indexed::Enum(name, _)), Indexed::Enum(other, _)) => name == other,
            _ => false,
        };
        let names = context.names(indexed.name_set()?);
        if !is_of_the_kind || names.len() != parts.len() {
            return None;
        }
        kind = Some(indexed);
        for (name, part) in names.iter().zip(*parts) {
            groups.entry(*name).or_default().push(*part);
        }
    }
    Some(groups.into_values().collect())
}

/// The parts of `valued` that are at one place, for each place: if they are
/// all one constructor that varies with its parts.
fn by_place(valued: &[(Constructor, &[ClassId])]) -> Option<Vec<Vec<ClassId>>> {
    let (first, first_parts) = *valued.first()?;
    let is_one = valued
        .iter()
        .all(|(constructor, parts)| *constructor == first && parts.len() == first_parts.len());
    if !is_one || !first.is_structural() {
        return None;
    }
    Some(
        (0..first_parts.len())
            .map(|place| valued.iter().map(|(_, parts)| parts[place]).collect())
            .collect(),
    )
}

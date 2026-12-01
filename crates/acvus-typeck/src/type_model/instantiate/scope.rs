//! A place held to the scope it is written in.

use std::collections::HashSet;

use super::{Made, Mapped, Said};
use crate::type_model::{Axiom, BrandId, Constructor, Context, Exact, Refusal, ScopeId, Types};
use crate::{ClassId, Read, Same};

/// Holds the place to its scope: each brand in the type it has come to,
/// however deep, is to be made in a scope the place is within. What a scope
/// is within is not known here: `context` is asked.
///
/// A brand only ever comes into a type, so one that is found is refused at
/// once, and the place is done with once all of its type is there.
pub(super) fn within<'g, R>(
    place: ClassId,
    scope: ScopeId,
    read: &mut R,
    context: &Context,
    said: &mut Said,
) -> Made
where
    R: Read<'g, Types>,
{
    let mut brands: Vec<BrandId> = Vec::new();
    let mut is_all_there = true;
    let mut seen = HashSet::new();
    let mut next = vec![place];
    while let Some(id) = next.pop() {
        if !seen.insert(read.find(id)) {
            continue;
        }
        let Some((value, parts)) = read.quotient(id) else {
            is_all_there = false;
            continue;
        };
        // A brand is in the class though the class be refused: what one
        // place refused of it does not hide it from the next.
        brands.extend(
            value
                .met()
                .iter()
                .filter_map(|constructor| match constructor {
                    Constructor::Exact(Exact::Brand(brand)) => Some(*brand),
                    _ => None,
                }),
        );
        next.extend(parts);
    }
    let mut axiom = Vec::new();
    for brand in brands {
        if context.scope_contains(context.brand_scope(brand), scope) {
            continue;
        }
        axiom.push(Axiom::Refuse(Refusal::Escapes { brand, scope }));
    }
    if !axiom.is_empty() {
        said.push((Same::from(place), axiom.clone()));
    }
    if !is_all_there {
        return Made::Waiting;
    }
    Made::Done(Mapped {
        below: place,
        above: Vec::new(),
        axiom,
    })
}

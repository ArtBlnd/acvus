//! The quotient of one class.

use std::collections::HashSet;

use acvus_utils::Astr;

use super::{Bound, Constructor, Context, Quotient, Refusal, TypeDomain, Types};
use crate::{ClassId, Decided, Held, Node, ReadBelow, Same, Stage};

/// The quotient of the class that is asked about.
///
/// `nodes` are what is in the class, and `read` the graph: what is below
/// which class, and what each class is.
pub(super) fn decide<'g, N, R>(
    nodes: N,
    read: &mut R,
    stage: Stage,
    context: &mut Context,
) -> Option<Decided<Quotient>>
where
    N: Iterator<Item = Held<'g, Types>>,
    R: ReadBelow<'g, Types>,
{
    let nodes: Vec<Held<'g, Types>> = nodes.collect();
    match stage {
        Stage::Infer => at_infer(&nodes, read, context),
        Stage::Fixpoint => at_fixpoint(&nodes, read, context),
        Stage::AtLastFixpoint => at_last_fixpoint(&nodes, read, context),
    }
}

// -- The three stages -------------------------------------------------------------

/// The quotient of the class while something may still be inferred: what it
/// is by what is known of it and the types it has, where that says anything.
fn at_infer<'g, R>(
    nodes: &[Held<'g, Types>],
    read: &mut R,
    context: &mut Context,
) -> Option<Decided<Quotient>>
where
    R: ReadBelow<'g, Types>,
{
    by_what_is_known(nodes, read, context)
}

/// The quotient of the class at a fixpoint of inferring: what it is by what
/// is known of it and the types it has, where that says anything.
fn at_fixpoint<'g, R>(
    nodes: &[Held<'g, Types>],
    read: &mut R,
    context: &mut Context,
) -> Option<Decided<Quotient>>
where
    R: ReadBelow<'g, Types>,
{
    by_what_is_known(nodes, read, context)
}

/// The quotient of the class at the last fixpoint: as at any fixpoint, and
/// where the class has no type and nothing more is to come, what is known
/// of it by default, if that has a default. What is known of it is then
/// every domain that is in it and in all that is below it, however far down.
/// A hole is then a generic, bound by whatever is below it.
fn at_last_fixpoint<'g, R>(
    nodes: &[Held<'g, Types>],
    read: &mut R,
    context: &mut Context,
) -> Option<Decided<Quotient>>
where
    R: ReadBelow<'g, Types>,
{
    if let Some(decided) = by_what_is_known(nodes, read, context) {
        return Some(decided);
    }
    if is_hole(nodes) {
        // Nothing more is to come of what is below it. Never is the empty
        // type, and binds nothing.
        let class = read.class();
        let below: Vec<ClassId> = read.below(class).collect();
        let Some(domain) = try_decide_domain_of(nodes, &[], read) else {
            return Some(Decided {
                quotient: Quotient::refused(vec![Refusal::Literals], Vec::new()),
                parts: Vec::new(),
            });
        };
        return Some(generic(domain, without_never(below, read)));
    }
    let types = types_of(nodes, read)?;
    if !types.is_empty() {
        return None;
    }
    let below = all_below(read);
    let Some(known) = try_decide_domain_of(nodes, &below, read) else {
        return Some(Decided {
            quotient: Quotient::refused(vec![Refusal::Literals], Vec::new()),
            parts: Vec::new(),
        });
    };
    let fallback = known.fallback()?;
    Some(Decided {
        quotient: Quotient::Type {
            constructor: fallback,
        },
        parts: Vec::new(),
    })
}

/// What the class is by what is known of it and the types it has, held
/// against one another:
///
/// - where what is known is nothing together, the class is refused;
/// - where a type it has is none that what is known lets it be, the class
///   is refused;
/// - where it has types, it is the one type they are together;
/// - where it has none, nothing is said.
///
/// A class that is a hole is none of that, and no type that is below it: it
/// is left as it is until the last fixpoint.
fn by_what_is_known<'g, R>(
    nodes: &[Held<'g, Types>],
    read: &mut R,
    context: &mut Context,
) -> Option<Decided<Quotient>>
where
    R: ReadBelow<'g, Types>,
{
    let class = read.class();
    let below: Vec<ClassId> = read.below(class).collect();
    let Some(known) = try_decide_domain_of(nodes, &below, read) else {
        return Some(Decided {
            quotient: Quotient::refused(vec![Refusal::Literals], Vec::new()),
            parts: Vec::new(),
        });
    };
    if is_hole(nodes) {
        return None;
    }
    let types = types_of(nodes, read)?;
    if types.is_empty() {
        return None;
    }

    let mut refusals = Vec::new();
    for (constructor, _) in &types {
        if !known.contains(*constructor) {
            refusals.push(Refusal::Literal {
                literal: known,
                constructor: *constructor,
            });
        }
    }
    let the_type = match one_type(&types, context) {
        Ok(the_type) => Some(the_type),
        Err(refusal) => {
            refusals.push(refusal);
            None
        }
    };
    match the_type {
        Some((constructor, parts)) if refusals.is_empty() => Some(Decided {
            quotient: Quotient::Type { constructor },
            parts,
        }),
        _ => Some(Decided {
            quotient: Quotient::refused(refusals, constructors_of(&types)),
            parts: Vec::new(),
        }),
    }
}

// -- A hole -------------------------------------------------------------------------

/// Whether the class is a hole: a hole is in it, and no value. A literal that
/// is in it takes no default: it is of the generic, and is left as it is.
fn is_hole(nodes: &[Held<'_, Types>]) -> bool {
    let mut has_hole = false;
    for held in nodes {
        match held.node {
            Node::Domain(TypeDomain::Hole) => has_hole = true,
            Node::Domain(_) => {}
            Node::Value(_) => return false,
        }
    }
    has_hole
}

/// The generic a hole is of which `domain` is known, with `below` below it:
/// it is bound by each of those, and all of them hold. They are a set, so
/// they are put in an order of their own.
fn generic(domain: TypeDomain, mut below: Vec<ClassId>) -> Decided<Quotient> {
    below.sort_by_key(|lower| lower.index());
    let bounds = below.into_iter().map(Bound::Class).collect();
    Decided {
        quotient: Quotient::Generic {
            domain,
            bound: Bound::And(bounds),
        },
        parts: Vec::new(),
    }
}

/// `ids` without those that are never.
fn without_never<'g, R>(ids: Vec<ClassId>, read: &mut R) -> Vec<ClassId>
where
    R: ReadBelow<'g, Types>,
{
    let mut kept = Vec::with_capacity(ids.len());
    for id in ids {
        let is_never = read
            .quotient(id)
            .is_some_and(|(quotient, _)| quotient.is_never());
        if !is_never {
            kept.push(id);
        }
    }
    kept
}

// -- What the class has -------------------------------------------------------------

/// The types the class that is asked about has: the quotients that are in
/// it and those of its lower bounds, each as its constructor and its parts.
/// None where one of them is refused.
fn types_of<'g, R>(
    nodes: &[Held<'g, Types>],
    read: &mut R,
) -> Option<Vec<(Constructor, &'g [ClassId])>>
where
    R: ReadBelow<'g, Types>,
{
    let mut quotients: Vec<(&Quotient, &[ClassId])> = Vec::new();
    for held in nodes {
        if let Node::Value(quotient) = held.node {
            quotients.push((quotient, held.parts));
        }
    }
    let class = read.class();
    let below: Vec<ClassId> = read.below(class).collect();
    for lower in below {
        if let Some(quotient) = read.quotient(lower) {
            quotients.push(quotient);
        }
    }

    let mut types = Vec::with_capacity(quotients.len());
    for (quotient, parts) in quotients {
        let constructor = quotient.constructor()?;
        types.push((constructor, parts));
    }
    Some(types)
}

/// What is known of the class that is asked about: every domain that is in
/// it and in `below`, as one. None where they are nothing together.
fn try_decide_domain_of<'g, R>(
    nodes: &[Held<'g, Types>],
    below: &[ClassId],
    read: &mut R,
) -> Option<TypeDomain>
where
    R: ReadBelow<'g, Types>,
{
    let mut domains: Vec<TypeDomain> = Vec::new();
    for held in nodes {
        if let Node::Domain(domain) = held.node {
            domains.push(*domain);
        }
    }
    for lower in below {
        for held in read.nodes(*lower) {
            if let Node::Domain(domain) = held.node {
                domains.push(*domain);
            }
        }
    }

    let mut known = TypeDomain::Any;
    for domain in domains {
        known = known.join(domain)?;
    }
    Some(known)
}

/// Every class below the class that is asked about: its lower bounds, their
/// lower bounds, and so on down, each once.
fn all_below<'g, R>(read: &mut R) -> Vec<ClassId>
where
    R: ReadBelow<'g, Types>,
{
    let mut all = Vec::new();
    let mut seen = HashSet::new();
    let mut to_go_below = vec![read.class()];
    while let Some(class) = to_go_below.pop() {
        let below: Vec<ClassId> = read.below(class).collect();
        for lower in below {
            if seen.insert(read.find(lower)) {
                all.push(lower);
                to_go_below.push(lower);
            }
        }
    }
    all
}

// -- Types as one type ------------------------------------------------------------------

/// What `types`, at least one, are together, and its parts.
///
/// Where they are of one kind, they are that constructor, at the join of
/// their indices. Its part at each place is the parts they have at that
/// place, which are thereby one class: whether those are one type is for the
/// decision of that class to find. Where they are of more than one kind,
/// they are not one type.
fn one_type(
    types: &[(Constructor, &[ClassId])],
    context: &mut Context,
) -> Result<(Constructor, Vec<Same>), Refusal> {
    let ((first, _), rest) = types.split_first().expect("at least one type");
    let mut joined = Some(*first);
    for (constructor, _) in rest {
        joined = joined.and_then(|so_far| join(so_far, *constructor, context));
    }
    let Some(joined) = joined else {
        return Err(Refusal::Mismatch(constructors_of(types)));
    };
    Ok((joined, parts_at_each_place(joined, types, context)))
}

/// The one constructor two constructors are together, where they are of one
/// kind: the same one, at the join of the two indices.
fn join(a: Constructor, b: Constructor, context: &mut Context) -> Option<Constructor> {
    match (a, b) {
        (Constructor::Indexed(a), Constructor::Indexed(b)) => {
            let joined = a.join(b, context).ok()?;
            Some(Constructor::Indexed(joined))
        }
        _ if a == b => Some(a),
        _ => None,
    }
}

/// The constructors of `types`.
fn constructors_of(types: &[(Constructor, &[ClassId])]) -> Vec<Constructor> {
    types.iter().map(|(constructor, _)| *constructor).collect()
}

// -- The parts of the one type --------------------------------------------------------

/// For each place of `joined`, the parts that `types` have at that place, as
/// one class.
///
/// A constructor that is indexed by names has its places by those names: two
/// of them have a place in common where they have a name in common. Any
/// other constructor has its places in their order.
fn parts_at_each_place(
    joined: Constructor,
    types: &[(Constructor, &[ClassId])],
    context: &Context,
) -> Vec<Same> {
    match names_of(joined, context) {
        Some(names) => parts_by_name(names, types, context),
        None => parts_in_order(types),
    }
}

/// The names `constructor` has its places by, where it is indexed by names.
fn names_of(constructor: Constructor, context: &Context) -> Option<&[Astr]> {
    let Constructor::Indexed(indexed) = constructor else {
        return None;
    };
    let set = indexed.name_set()?;
    Some(context.names(set))
}

/// For each of `names`, the parts that `types` have under that name.
fn parts_by_name(
    names: &[Astr],
    types: &[(Constructor, &[ClassId])],
    context: &Context,
) -> Vec<Same> {
    let mut parts = Vec::with_capacity(names.len());
    for name in names {
        let mut under_the_name = Vec::new();
        for (constructor, own_parts) in types {
            let Some(own_names) = names_of(*constructor, context) else {
                continue;
            };
            let Ok(place) = own_names.binary_search(name) else {
                continue;
            };
            under_the_name.push(own_parts[place]);
        }
        if let Some(same) = Same::of(under_the_name) {
            parts.push(same);
        }
    }
    parts
}

/// For each place, in their order, the parts that `types` have there.
fn parts_in_order(types: &[(Constructor, &[ClassId])]) -> Vec<Same> {
    let mut places = 0;
    for (_, own_parts) in types {
        places = places.max(own_parts.len());
    }

    let mut parts = Vec::with_capacity(places);
    for place in 0..places {
        let mut at_the_place = Vec::new();
        for (_, own_parts) in types {
            if let Some(part) = own_parts.get(place) {
                at_the_place.push(*part);
            }
        }
        if let Some(same) = Same::of(at_the_place) {
            parts.push(same);
        }
    }
    parts
}

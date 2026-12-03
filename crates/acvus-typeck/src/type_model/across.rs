//! What is taken across a phase: a layer with parts of its own, and what
//! is below a use of a function of generics.

use std::collections::{BTreeMap, BTreeSet};

use super::*;

/// What is below a use of a function of generics, where it is `lower` in
/// the function: each generic is what is given for it, which is bound below
/// the variable of the use; what is joined with them is taken across.
pub(super) fn instantiate_below<S, D>(
    instance: &Instance,
    lower: &Quotient<S>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    match lower {
        Quotient::Generic(generic) => {
            let mut others = BTreeSet::new();
            for name in &generic.names {
                match instance.of(*name) {
                    Some(given) => {
                        draw.bound_between([given], [instance.to]);
                    }
                    // A generic this use does not bind: one of a function
                    // the function is within.
                    None => {
                        others.insert(*name);
                    }
                }
            }
            let concrete = instantiate_below(instance, &generic.concrete, draw);
            // What the where clauses say of the group is said of the use.
            evaluate_wheres(instance, generic, This::Drawn(instance.to), draw);
            if others.is_empty() {
                concrete
            } else {
                self::generic(
                    others,
                    concrete,
                    generic.bound.clone(),
                    generic.wheres.clone(),
                )
            }
        }
        Quotient::Is(layer) => Quotient::Is(across(layer, draw, |draw, part, copy| {
            draw.apply(Mapping::Instance(instance.to(copy)), part, copy);
        })),
        Quotient::Never | Quotient::Error | Quotient::Forall(_) => lower.clone(),
    }
}

/// What `Subject::This` is at a use, for the where clauses of a group.
pub(super) enum This {
    /// The variable of the use that the group is taken to: what the clauses
    /// say of the group is drawn on it.
    Drawn(ClassId),
    /// What is given for the group: it is read, and the clauses checked.
    Read(ClassId),
}

/// Draws the choosing of each where clause of `generic` at the use
/// `instance`. The variables of the function that a clause speaks of are
/// read as they are needed, as what is given for them where they are of a
/// generic of this use.
pub(super) fn evaluate_wheres<S, D>(
    instance: &Instance,
    generic: &Generic<S>,
    this: This,
    draw: &mut D,
) where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    for constraint in &generic.wheres {
        let mut draw_on = Vec::new();
        let constraint = constraint.map_subjects(&mut |subject| match (subject, &this) {
            (Subject::This, This::Drawn(to)) => {
                if !draw_on.contains(to) {
                    draw_on.push(*to);
                }
                Subject::Var(*to)
            }
            (Subject::This, This::Read(given)) => Subject::Var(*given),
            (var @ Subject::Var(_), _) => var,
        });
        let evaluation = Evaluation::new(
            constraint.alternatives(),
            draw_on,
            Some(instance.clone()),
            instance.to,
        );
        start(evaluation, draw);
    }
}

/// `layer` taken across a phase: the same constructor and index, and at each
/// place a fresh variable, which `relate` relates to the part it stands for
/// by an edge, so that it is what the part is once the part is decided.
///
/// A part of a decided layer is of the layer's phase. Were the layer taken
/// with its parts as they are, they would be parts of what it is taken to as
/// well, and wait for that, a later phase; and a bound drawn to them from
/// there would make them wait for it. So the parts are not taken: what they
/// are is, one layer at a time. A variable at two places of the layer stands
/// for one fresh variable.
pub(super) fn across<S, D, F>(layer: &Layer<S>, draw: &mut D, mut relate: F) -> Layer<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
    F: FnMut(&mut D, ClassId, ClassId),
{
    let mut copies: Vec<(ClassId, ClassId)> = Vec::new();
    let mut places = BTreeMap::new();
    for (place, parts) in &layer.places {
        let mut copied = Vars::default();
        for part in parts.iter() {
            let copy = match copies.iter().find(|(of, _)| *of == part) {
                Some((_, copy)) => *copy,
                None => {
                    let copy = draw.variable();
                    relate(draw, part, copy);
                    copies.push((part, copy));
                    copy
                }
            };
            copied.extend(&Vars::one(copy));
        }
        places.insert(place.clone(), copied);
    }
    Layer {
        constructor: layer.constructor.clone(),
        index: layer.index.clone(),
        places,
    }
}

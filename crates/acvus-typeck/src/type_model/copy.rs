//! A use of a function of generics copies the function's boundary: the
//! groups its generics reached, and the groups its where clauses made
//! depend on them.
//!
//! Each parameter's group is decided once everything its generic reaches is
//! gathered in it, where clauses with the rest. So a use does not draw the
//! copy when it reads the function: it draws an edge from each parameter's
//! group to a variable of its own, `k` ([`Mapping::Copy`]). Each edge, once
//! its group is decided, says what the group is ([`Boundary`]), and draws
//! the same edge from each variable its where clauses speak of, so that the
//! groups those are of are said too. `k` gathers what is said, one group
//! once however often it is said, and is decided once every group is: then
//! the copy is drawn, once, and `k` is the map from each variable of the
//! function that is of a generic to the variable that is it at this use
//! ([`Quotient::Copied`]). Lowering reads a variable of the body at a use
//! there.
//!
//! What is copied is a group whose quotient is a generic: a group a generic
//! reached, or one that depends on a where clause. Any other variable is the
//! same at every use, or is a layer whose parts are copied, and is not.

use std::collections::BTreeSet;
use std::fmt;

use super::*;

/// An edge from a variable of a function of generics to the `k` of a use.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyOf {
    /// What is given for each generic at the use.
    pub sigma: Vec<(Name, ClassId)>,
    /// The variable the edge is from.
    pub source: ClassId,
    /// The variables already asked for on the way here: not asked again.
    pub seen: Vec<ClassId>,
    /// The `k` of the use.
    pub to: ClassId,
}

/// What a use gathers at its `k` before it copies.
pub struct Boundary<S>
where
    S: TypeSystem,
{
    pub sigma: Vec<(Name, ClassId)>,
    pub described: Vec<Described<S>>,
}

/// A group of the function: the variables of it that were asked for, and
/// what it is.
pub struct Described<S>
where
    S: TypeSystem,
{
    pub ids: Vec<ClassId>,
    pub quotient: Quotient<S>,
}

impl<S> Boundary<S>
where
    S: TypeSystem,
{
    /// Gathers `described`: where a group said already is said again, by the
    /// same quotient, the variables are one group's.
    pub(super) fn add(&mut self, described: &Described<S>) {
        match self
            .described
            .iter_mut()
            .find(|said| said.quotient == described.quotient)
        {
            Some(said) => {
                for id in &described.ids {
                    if !said.ids.contains(id) {
                        said.ids.push(*id);
                    }
                }
            }
            None => self.described.push(described.clone()),
        }
    }
}

/// What a `Copy` edge says of the group it is from; and the same edge drawn
/// from each variable the group's where clauses speak of.
pub(super) fn describe<S, D>(copy: &CopyOf, lower: &Quotient<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mut ids = vec![copy.source];
    if let Quotient::Generic(generic) = lower {
        for member in &generic.members {
            if !ids.contains(member) {
                ids.push(*member);
            }
        }
        let mut seen = copy.seen.clone();
        for id in &ids {
            if !seen.contains(id) {
                seen.push(*id);
            }
        }
        let mut asked = Vec::new();
        for clause in &generic.wheres {
            for var in clause.constraint.subjects() {
                if !seen.contains(&var) && !asked.contains(&var) {
                    asked.push(var);
                }
            }
        }
        seen.extend(asked.iter().copied());
        for var in asked {
            let next = CopyOf {
                sigma: copy.sigma.clone(),
                source: var,
                seen: seen.clone(),
                to: copy.to,
            };
            draw.apply(Mapping::Copy(next), var, copy.to);
        }
    }
    Quotient::Boundary(Boundary {
        sigma: copy.sigma.clone(),
        described: vec![Described {
            ids,
            quotient: lower.clone(),
        }],
    })
}

/// The copy of a use: a variable for each group of a generic, what it is
/// at this use drawn on it, and each where clause chosen on the copies,
/// once. The map from each variable of the function to its copy.
pub(super) fn copy<S, D>(boundary: &Boundary<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    let mut map: Vec<(ClassId, ClassId)> = Vec::new();
    let mut copies: Vec<(ClassId, &Generic<S>, ClassId)> = Vec::new();
    for described in &boundary.described {
        let Quotient::Generic(generic) = &described.quotient else {
            continue;
        };
        let copied = draw.variable();
        for id in &described.ids {
            map.push((*id, copied));
        }
        copies.push((copied, generic, described.ids[0]));
    }
    let at_use = |var: ClassId| {
        map.iter()
            .find(|(of, _)| *of == var)
            .map_or(var, |(_, copied)| *copied)
    };
    let copied_vars: Vec<ClassId> = map.iter().map(|(_, copied)| *copied).collect();
    // What each copy is at this use.
    for (copied, generic, _) in &copies {
        let instance = Instance {
            sigma: boundary.sigma.clone(),
            to: *copied,
        };
        let mut others = BTreeSet::new();
        for name in &generic.names {
            match instance.of(*name) {
                Some(given) => {
                    draw.bound_between([given], [*copied]);
                }
                // A generic this use does not give: one of a function this
                // function is within.
                None => {
                    others.insert(*name);
                }
            }
        }
        if !others.is_empty() {
            let outer = self::generic(others, Quotient::Never, Domain::Any, Vec::new(), Vec::new());
            draw.below(*copied, outer);
        }
        if *generic.concrete != Quotient::Never {
            let concrete = instantiate_below(&instance, &generic.concrete, draw);
            draw.below(*copied, concrete);
        }
        if generic.bound != Domain::Any {
            draw.above(*copied, generic.bound.clone());
        }
    }
    // Each where clause, once, on the copies.
    let mut chosen: Vec<(Constraint<S>, Vec<ClassId>)> = Vec::new();
    for (_, generic, this) in &copies {
        for clause in &generic.wheres {
            let constraint = clause
                .constraint
                .map_subjects(&mut |subject| match subject {
                    Subject::This => Subject::Var(at_use(*this)),
                    Subject::Var(var) => Subject::Var(at_use(var)),
                });
            // What the clause draws on is what it held where it was drawn,
            // at this use; a variable that is not copied is not drawn on.
            let held: Vec<ClassId> = clause
                .held
                .iter()
                .map(|var| at_use(*var))
                .filter(|var| copied_vars.contains(var))
                .collect();
            let key = (constraint, held);
            if chosen.contains(&key) {
                continue;
            }
            chosen.push(key);
        }
    }
    for (constraint, held) in chosen {
        // What the clause draws on is decided after it is chosen: after
        // `check`, which the choosing is to.
        let check = draw.variable();
        for var in &held {
            draw.apply(Mapping::After, check, *var);
        }
        start(
            Evaluation::new(constraint.alternatives(), held, None, check),
            draw,
        );
    }
    Quotient::Copied(map)
}

/// What a use gives, where what the function gives is of its boundary: the
/// copy of it, below what the use gives. Nothing where it is not: it is
/// taken across as it is.
pub(super) fn result_of<S, D>(
    of: ClassId,
    to: ClassId,
    copied: &Quotient<S>,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    match copied {
        Quotient::Copied(map) => {
            if let Some((_, copy)) = map.iter().find(|(from, _)| *from == of) {
                draw.bound_between([*copy], [to]);
            }
            Quotient::Never
        }
        Quotient::Error => Quotient::Error,
        _ => Quotient::Never,
    }
}

impl<S> Clone for Boundary<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            sigma: self.sigma.clone(),
            described: self.described.clone(),
        }
    }
}

impl<S> PartialEq for Boundary<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.sigma == other.sigma && self.described == other.described
    }
}

impl<S> Clone for Described<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            ids: self.ids.clone(),
            quotient: self.quotient.clone(),
        }
    }
}

impl<S> PartialEq for Described<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.ids == other.ids && self.quotient == other.quotient
    }
}

impl<S> fmt::Debug for Boundary<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let described: Vec<(&Vec<ClassId>, &Quotient<S>)> = self
            .described
            .iter()
            .map(|described| (&described.ids, &described.quotient))
            .collect();
        f.debug_struct("Boundary")
            .field("sigma", &self.sigma)
            .field("described", &described)
            .finish()
    }
}

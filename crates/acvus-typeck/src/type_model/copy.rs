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
//! groups those are of are said too. `k` gathers what is said, and is
//! decided once every group is: then the copy is drawn, once.
//!
//! What is copied is a group whose quotient is a generic: a group a generic
//! reached, or one that depends on a where clause. What a copy is, is a
//! function of the group's quotient and of what the use gives for the
//! generics; not of which group it is. Two groups said with one quotient are
//! copied as one; this is wrong where an edge relates the two, which it then
//! takes from a group to itself (`SOLVER_GAPS.md`, G3). Nothing of
//! the copy is kept but what the use gives and where it breaks: which
//! variable of the body is which at a use is not the type checker's to say.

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
    /// Where the edge is from what the function gives: what the use gives.
    pub gives: Option<ClassId>,
    /// Where what the copy breaks is the error: what the use gives.
    pub at: ClassId,
}

/// What a use gathers at its `k` before it copies.
pub struct Boundary<S>
where
    S: TypeSystem,
{
    pub sigma: Vec<(Name, ClassId)>,
    pub described: Vec<Described<S>>,
    pub at: ClassId,
}

/// A group of the function: the variables of it that were asked for, what
/// it is, and what at the use is to be at least its copy.
pub struct Described<S>
where
    S: TypeSystem,
{
    pub ids: Vec<ClassId>,
    pub quotient: Quotient<S>,
    pub gives: Vec<ClassId>,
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
                for to in &described.gives {
                    if !said.gives.contains(to) {
                        said.gives.push(*to);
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
    let ids = vec![copy.source];
    // What the group speaks of: the variables of its where clauses, and the
    // parts of its layer, or of what is joined with its generics.
    let spoken: Vec<ClassId> = match lower {
        Quotient::Generic(generic) => {
            let mut spoken: Vec<ClassId> = generic
                .wheres
                .iter()
                .flat_map(|clause| clause.constraint.subjects())
                .collect();
            if let Quotient::Is(layer) = &*generic.concrete {
                spoken.extend(layer.places.values().flat_map(Vars::iter));
            }
            spoken
        }
        Quotient::Is(layer) => layer.places.values().flat_map(Vars::iter).collect(),
        Quotient::Never | Quotient::Error | Quotient::Forall(_) | Quotient::Boundary(_) => {
            Vec::new()
        }
    };
    {
        let mut seen = copy.seen.clone();
        if !seen.contains(&copy.source) {
            seen.push(copy.source);
        }
        let mut asked = Vec::new();
        for var in spoken {
            if !seen.contains(&var) && !asked.contains(&var) {
                asked.push(var);
            }
        }
        seen.extend(asked.iter().copied());
        for var in asked {
            let next = CopyOf {
                sigma: copy.sigma.clone(),
                source: var,
                seen: seen.clone(),
                to: copy.to,
                gives: None,
                at: copy.at,
            };
            draw.apply(Mapping::Copy(next), var, copy.to);
        }
    }
    Quotient::Boundary(Boundary {
        sigma: copy.sigma.clone(),
        described: vec![Described {
            ids,
            quotient: lower.clone(),
            gives: copy.gives.into_iter().collect(),
        }],
        at: copy.at,
    })
}

/// The copy of a use: a variable for each group of a generic, what it is
/// at this use drawn on it, below what the use gives where it is what the
/// function gives, and each where clause chosen on the copies, once, the
/// error at the use where none of its alternatives holds.
pub(super) fn copy<S, D>(boundary: &Boundary<S>, draw: &mut D) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    // A variable for each group that is copied: one of a generic, or a
    // layer, whose parts may be of one.
    let mut map: Vec<(ClassId, ClassId)> = Vec::new();
    let mut copied_groups: Vec<(ClassId, &Described<S>)> = Vec::new();
    for described in &boundary.described {
        if !matches!(described.quotient, Quotient::Generic(_) | Quotient::Is(_)) {
            continue;
        }
        let copied = draw.variable();
        for id in &described.ids {
            map.push((*id, copied));
        }
        copied_groups.push((copied, described));
    }
    let mapped = |var: ClassId| {
        map.iter()
            .find(|(of, _)| *of == var)
            .map(|(_, copied)| *copied)
    };
    let at_use = |var: ClassId| mapped(var).unwrap_or(var);
    let copied_vars: Vec<ClassId> = map.iter().map(|(_, copied)| *copied).collect();
    // A layer of the function at this use: each part that is copied, its
    // copy; any other taken across as it is.
    let in_use = |layer: &Layer<S>, draw: &mut D| {
        let places = layer
            .places
            .iter()
            .map(|(place, vars)| {
                let vars = vars
                    .iter()
                    .map(|var| {
                        mapped(var).unwrap_or_else(|| {
                            let taken = draw.variable();
                            draw.apply(Mapping::Identity, var, taken);
                            taken
                        })
                    })
                    .collect();
                (place.clone(), vars)
            })
            .collect();
        Layer {
            constructor: layer.constructor.clone(),
            index: layer.index.clone(),
            places,
        }
    };
    // What each copy is at this use, and what the use gives.
    let mut copies: Vec<(&Generic<S>, ClassId)> = Vec::new();
    for (copied, described) in &copied_groups {
        for to in &described.gives {
            draw.bound_between([*copied], [*to]);
        }
        let generic = match &described.quotient {
            Quotient::Is(layer) => {
                let layer = in_use(layer, draw);
                draw.below(*copied, Quotient::Is(layer));
                continue;
            }
            Quotient::Generic(generic) => generic,
            _ => unreachable!("only a generic or a layer is copied"),
        };
        copies.push((generic, described.ids[0]));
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
            let outer = self::generic(others, Quotient::Never, Domain::Any, Vec::new());
            draw.below(*copied, outer);
        }
        match &*generic.concrete {
            Quotient::Never => {}
            Quotient::Is(layer) => {
                let layer = in_use(layer, draw);
                draw.below(*copied, Quotient::Is(layer));
            }
            concrete => draw.below(*copied, concrete.clone()),
        }
        draw.above(*copied, generic.bound.clone());
    }
    // What the function gives where it is not copied (a function, `!`, the
    // error) is what the use gives, as it is.
    for described in &boundary.described {
        if mapped(described.ids[0]).is_none() {
            for to in &described.gives {
                draw.apply(Mapping::Identity, described.ids[0], *to);
            }
        }
    }
    // Each where clause, once, on the copies.
    let mut chosen: Vec<(Constraint<S>, Vec<ClassId>)> = Vec::new();
    for (generic, this) in &copies {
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
        draw.apply(Mapping::ErrorOnly, check, boundary.at);
        start(
            Evaluation::new(constraint.alternatives(), held, check, Some(boundary.at)),
            draw,
        );
    }
    Quotient::Never
}

impl<S> Clone for Boundary<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            sigma: self.sigma.clone(),
            described: self.described.clone(),
            at: self.at,
        }
    }
}

impl<S> PartialEq for Boundary<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.sigma == other.sigma && self.described == other.described && self.at == other.at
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
            gives: self.gives.clone(),
        }
    }
}

impl<S> PartialEq for Described<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.ids == other.ids && self.quotient == other.quotient && self.gives == other.gives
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

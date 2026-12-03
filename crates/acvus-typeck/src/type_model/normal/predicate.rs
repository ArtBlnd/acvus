//! The predicates of a normal form, kept by what each is of: so that two
//! of one key are one, met or gathered.

use std::fmt;

use super::*;

/// What is taken at a position of a call where a clause is said of it: a
/// type, or the type of the variable the predicate is put below, which is
/// that variable's own and is given once it is decided.
pub(in crate::type_model) enum Argument<S>
where
    S: TypeSystem,
{
    Type(Normal<S>),
    Own,
}

/// What a call by name takes at each position it reads, each position once.
type Positions<S> = Vec<(usize, Set<Argument<S>>)>;

/// The predicates of a type, each key once: a bound of an atom (`T ≤ D`),
/// and what each call by name takes at each position it reads.
pub(in crate::type_model) struct Predicates<S>
where
    S: TypeSystem,
{
    bounds: Vec<(Atom<S>, Domain<S>)>,
    clauses: Vec<(Site, Positions<S>)>,
}

impl<S> Predicates<S>
where
    S: TypeSystem,
{
    pub(super) fn none() -> Self {
        Self {
            bounds: Vec::new(),
            clauses: Vec::new(),
        }
    }

    pub(super) fn bound(atom: Atom<S>, domain: Domain<S>) -> Self {
        Self {
            bounds: vec![(atom, domain)],
            clauses: Vec::new(),
        }
    }

    pub(super) fn clause(site: Site, position: usize, argument: Argument<S>) -> Self {
        Self {
            bounds: Vec::new(),
            clauses: vec![(site, vec![(position, Set::one(argument))])],
        }
    }

    /// Both, each key once: bounds of one atom met, arguments of one
    /// position of one call gathered.
    pub(super) fn join(mut self, other: &Self) -> Self {
        for (atom, domain) in &other.bounds {
            match self.bounds.iter_mut().find(|(of, _)| of == atom) {
                Some((_, met)) => {
                    let taken = std::mem::replace(met, Domain::Any);
                    *met = meet_of(taken, domain);
                }
                None => self.bounds.push((atom.clone(), domain.clone())),
            }
        }
        for (site, positions) in &other.clauses {
            let Some((_, mine)) = self.clauses.iter_mut().find(|(of, _)| of == site) else {
                self.clauses.push((*site, positions.clone()));
                continue;
            };
            for (position, arguments) in positions {
                match mine.iter_mut().find(|(at, _)| at == position) {
                    Some((_, gathered)) => {
                        let taken = std::mem::replace(gathered, Set::new());
                        *gathered = taken.union(arguments);
                    }
                    None => mine.push((*position, arguments.clone())),
                }
            }
        }
        self
    }

    /// Whether a bound is met by no type: the type is the error.
    pub(super) fn is_empty_bound(&self) -> bool {
        self.bounds
            .iter()
            .any(|(_, domain)| *domain == Domain::Empty)
    }

    /// With `own` for every argument that is the variable's own type.
    pub(super) fn resolve(self, own: &Normal<S>) -> Self {
        let clauses = self
            .clauses
            .into_iter()
            .map(|(site, positions)| {
                let positions = positions
                    .into_iter()
                    .map(|(position, arguments)| {
                        let resolved = arguments
                            .iter()
                            .map(|argument| match argument {
                                Argument::Own => Argument::Type(own.clone()),
                                Argument::Type(given) => Argument::Type(given.clone()),
                            })
                            .collect();
                        (position, resolved)
                    })
                    .collect();
                (site, positions)
            })
            .collect();
        Self {
            bounds: self.bounds,
            clauses,
        }
    }
}

impl<S> Clone for Argument<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Type(given) => Self::Type(given.clone()),
            Self::Own => Self::Own,
        }
    }
}

impl<S> PartialEq for Argument<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Type(a), Self::Type(b)) => a == b,
            (Self::Own, Self::Own) => true,
            _ => false,
        }
    }
}

impl<S> Clone for Predicates<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            bounds: self.bounds.clone(),
            clauses: self.clauses.clone(),
        }
    }
}

impl<S> PartialEq for Predicates<S>
where
    S: TypeSystem,
{
    /// Equal where each key of either is in the other with an equal value.
    fn eq(&self, other: &Self) -> bool {
        let same_bounds = self.bounds.len() == other.bounds.len()
            && self.bounds.iter().all(|(atom, domain)| {
                other
                    .bounds
                    .iter()
                    .any(|(of, met)| of == atom && met == domain)
            });
        let same_clauses = self.clauses.len() == other.clauses.len()
            && self.clauses.iter().all(|(site, positions)| {
                other.clauses.iter().any(|(of, theirs)| {
                    of == site
                        && positions.len() == theirs.len()
                        && positions.iter().all(|(position, arguments)| {
                            theirs
                                .iter()
                                .any(|(at, gathered)| at == position && gathered == arguments)
                        })
                })
            });
        same_bounds && same_clauses
    }
}

impl<S> fmt::Debug for Argument<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Type(given) => given.fmt(f),
            Self::Own => f.write_str("Own"),
        }
    }
}

impl<S> fmt::Debug for Predicates<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Predicates")
            .field("bounds", &self.bounds)
            .field("clauses", &self.clauses)
            .finish()
    }
}

//! Choosing a where clause: which of its alternatives holds, by what has
//! been read of its variables.
//!
//! Nothing here reads the graph or draws on it. A [`Choice`] is given what a
//! variable is when it asks for it, and answers one of four ([`Outcome`]):
//! a variable to read next, the alternative chosen, that none holds, or that
//! what has been read does not yet say.
//!
//! It is not a search. The alternatives are a list in an order, and they are
//! looked at one at a time: the first of which every atom holds is the one.
//! An atom is checked one layer at a time: where the layer is of the head the
//! atom requires, what it requires of each place is checked next, by reading
//! the part there and what it is to be below. A generic of a candidate stands
//! for the first variable taken where it is, and what is taken where it is
//! again is to be one type with that one: a generic is invariant, as the
//! parameters of a function are (`INITIAL_DESIGN.md` T4), so which is taken
//! first does not matter. Nothing is undone but the alternative being looked
//! at, which is dropped whole where one of its atoms breaks.

use super::*;

/// A where clause being chosen.
pub struct Choice<S>
where
    S: TypeSystem,
{
    alternatives: Vec<Vec<Atom<S>>>,
    /// What an alternative says of these is not checked: they are what it
    /// says, not what says which.
    unread: Vec<ClassId>,
    /// What each variable read so far is.
    known: Vec<(ClassId, Quotient<S>)>,
    /// The alternative being looked at.
    current: usize,
    /// What is left to check of it, the next first; `None` before it is
    /// begun.
    pending: Option<Vec<Obligation<S>>>,
    /// What each generic of the candidate being looked at stands for: the
    /// variable first taken where it is.
    bindings: Vec<(Name, ClassId)>,
    /// What each adjustment of the alternative being looked at comes to.
    adjustments: Vec<Adjustment>,
}

/// What an adjustment came to: of the value, how many references are taken
/// off its stack, and how many are put on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Adjustment {
    pub value: ClassId,
    pub taken_off: usize,
    pub put_on: usize,
}

/// What a [`Choice`] comes to, so far.
pub enum Outcome<S>
where
    S: TypeSystem,
{
    /// This variable is to be read.
    Read(ClassId),
    /// This alternative holds, and no earlier one does.
    Chosen(Chosen<S>),
    /// No alternative holds.
    None,
    /// What has been read does not say whether an alternative holds that is
    /// before every other that may: none is chosen.
    Open,
}

/// The alternative chosen: its index and its atoms, and for each variable
/// of a candidate that is of a generic of the candidate, the variable it
/// stands for here.
pub struct Chosen<S>
where
    S: TypeSystem,
{
    pub index: usize,
    pub atoms: Vec<Atom<S>>,
    pub instead: Vec<(ClassId, ClassId)>,
    pub adjustments: Vec<Adjustment>,
    /// Variables read as generics: of a candidate one is instantiated at
    /// each use, and one that no argument stands for is a fresh variable,
    /// which bounds nothing.
    pub generics: Vec<ClassId>,
}

/// What is left to check of an alternative.
enum Obligation<S>
where
    S: TypeSystem,
{
    Atom(Atom<S>),
    /// One variable is below another.
    Below {
        lower: ClassId,
        upper: ClassId,
    },
    /// What a variable is is to be known, and nothing is checked of it: a
    /// variable of a candidate that what is drawn on a held variable speaks
    /// of, which is drawn otherwise where it is a generic.
    Read(ClassId),
    /// An adjustment, its two stacks read so far: of each side the variable
    /// read next, how deep its stack is so far, and whether it has stopped.
    Adjust {
        value: ClassId,
        place: ClassId,
        subject: ClassId,
        value_depth: usize,
        place_depth: usize,
        value_stopped: bool,
        place_stopped: bool,
    },
}

impl<S> Choice<S>
where
    S: TypeSystem,
{
    /// Choosing among `alternatives`, of which what is said of `unread` is
    /// not checked.
    pub fn new(alternatives: Vec<Vec<Atom<S>>>, unread: Vec<ClassId>) -> Self {
        Self {
            alternatives,
            unread,
            known: Vec::new(),
            current: 0,
            pending: None,
            bindings: Vec::new(),
            adjustments: Vec::new(),
        }
    }

    /// Takes what `var` was read as, and goes on.
    pub fn took(&mut self, var: ClassId, read: Quotient<S>) -> Outcome<S> {
        self.known.push((var, read));
        self.advance()
    }

    /// Goes on until a variable is to be read, or it is said.
    pub fn advance(&mut self) -> Outcome<S> {
        loop {
            let Some(alternative) = self.alternatives.get(self.current) else {
                return Outcome::None;
            };
            let pending = self.pending.get_or_insert_with(|| {
                let held = |atom: &&Atom<S>| match atom.subject() {
                    Subject::Var(var) => self.unread.contains(&var),
                    Subject::This => true,
                };
                let declared = alternative
                    .iter()
                    .filter(held)
                    .filter_map(|atom| match atom {
                        Atom::Below(_, declared) | Atom::Above(_, declared) => {
                            Some(Obligation::Read(*declared))
                        }
                        _ => None,
                    });
                alternative
                    .iter()
                    .filter(|atom| !held(atom))
                    .map(|atom| match (atom, atom.subject()) {
                        (Atom::Below(_, upper), Subject::Var(lower)) => Obligation::Below {
                            lower,
                            upper: *upper,
                        },
                        (Atom::Above(_, lower), Subject::Var(upper)) => Obligation::Below {
                            lower: *lower,
                            upper,
                        },
                        (Atom::Adjusted(_, place), Subject::Var(value)) => Obligation::Adjust {
                            value,
                            place: *place,
                            subject: value,
                            value_depth: 0,
                            place_depth: 0,
                            value_stopped: false,
                            place_stopped: false,
                        },
                        (atom, _) => Obligation::Atom(atom.clone()),
                    })
                    .chain(declared)
                    .collect()
            });
            let Some(obligation) = pending.first() else {
                return Outcome::Chosen(self.chosen());
            };
            let known = &self.known;
            if let Some(var) = obligation
                .vars()
                .into_iter()
                .find(|var| !known.iter().any(|(read, _)| read == var))
            {
                return Outcome::Read(var);
            }
            let obligation = pending.remove(0);
            match self.check(&obligation) {
                Some(Ok(further)) => {
                    let pending = self.pending.as_mut().expect("it is begun");
                    for (at, more) in further.into_iter().enumerate() {
                        pending.insert(at, more);
                    }
                }
                Some(Err(())) => {
                    self.current += 1;
                    self.pending = None;
                    self.bindings.clear();
                    self.adjustments.clear();
                }
                None => return Outcome::Open,
            }
        }
    }

    fn chosen(&self) -> Chosen<S> {
        let instead = self
            .known
            .iter()
            .filter_map(|(var, known)| match known {
                Quotient::Generic(generic) => generic
                    .names
                    .iter()
                    .find_map(|name| self.bound(*name).map(|binding| (*var, binding))),
                _ => None,
            })
            .collect();
        let generics = self
            .known
            .iter()
            .filter(|(_, known)| matches!(known, Quotient::Generic(generic) if !generic.names.is_empty()))
            .map(|(var, _)| *var)
            .collect();
        Chosen {
            index: self.current,
            atoms: self.alternatives[self.current].clone(),
            instead,
            adjustments: self.adjustments.clone(),
            generics,
        }
    }

    fn known(&self, var: ClassId) -> &Quotient<S> {
        &self
            .known
            .iter()
            .find(|(known, _)| *known == var)
            .expect("it is checked once read")
            .1
    }

    /// Whether `var` was read as what a where clause makes it: what it is
    /// depends on which alternative is chosen, and does not choose.
    fn is_dependent(&self, var: ClassId) -> bool {
        matches!(self.known(var), Quotient::Generic(generic) if generic.names.is_empty())
    }

    /// One side of an adjustment read one layer further: where `var` is a
    /// layer of a stack whose place below is covariant, the part there, one
    /// deeper; otherwise it is what is below the stack, and the side stops.
    /// Not yet said where `var` is of a generic.
    ///
    /// What is read is final: a variable is read once it is decided, and a
    /// layer is decided by the heads below and above it alone, never by its
    /// parts, so nothing that comes after changes it.
    fn down_stack(
        &self,
        var: ClassId,
        depth: usize,
        stopped: bool,
    ) -> Option<(ClassId, usize, bool)> {
        if stopped {
            return Some((var, depth, true));
        }
        match self.known(var) {
            Quotient::Is(layer) => {
                let below = layer
                    .constructor
                    .stacked(&layer.index)
                    .filter(|place| {
                        layer.constructor.variance(&layer.index, place) == Variance::Covariant
                    })
                    .and_then(|place| layer.at(&place));
                match below {
                    Some(part) => Some((part, depth + 1, false)),
                    None => Some((var, depth, true)),
                }
            }
            Quotient::Generic(_) | Quotient::Forall(_) => None,
            Quotient::Never | Quotient::Error | Quotient::Boundary(_) => Some((var, depth, true)),
        }
    }

    fn bound(&self, name: Name) -> Option<ClassId> {
        self.bindings
            .iter()
            .find(|(bound, _)| *bound == name)
            .map(|(_, var)| *var)
    }

    /// Whether an obligation whose variables are read holds, and what is to
    /// be checked next where it holds of a layer with places: yes with what
    /// follows, no, or not yet said.
    fn check(&mut self, obligation: &Obligation<S>) -> Option<Result<Vec<Obligation<S>>, ()>> {
        // A variable that depends on which alternative a where clause comes
        // to says nothing yet: the clause is chosen where it is copied, at a
        // use, and not here.
        if obligation
            .vars()
            .into_iter()
            .any(|var| self.is_dependent(var))
        {
            return None;
        }
        match obligation {
            Obligation::Read(_) => Some(Ok(Vec::new())),
            Obligation::Adjust {
                value,
                place,
                subject,
                value_depth,
                place_depth,
                value_stopped,
                place_stopped,
            } => {
                // A side whose stack goes on is read one layer further.
                let (value, value_depth, value_stopped) =
                    self.down_stack(*value, *value_depth, *value_stopped)?;
                let (place, place_depth, place_stopped) =
                    self.down_stack(*place, *place_depth, *place_stopped)?;
                if !(value_stopped && place_stopped) {
                    return Some(Ok(vec![Obligation::Adjust {
                        value,
                        place,
                        subject: *subject,
                        value_depth,
                        place_depth,
                        value_stopped,
                        place_stopped,
                    }]));
                }
                self.adjustments.push(Adjustment {
                    value: *subject,
                    taken_off: value_depth.saturating_sub(place_depth),
                    put_on: place_depth.saturating_sub(value_depth),
                });
                // What is below the stacks: the value's below the other's.
                Some(Ok(vec![Obligation::Below {
                    lower: value,
                    upper: place,
                }]))
            }
            Obligation::Atom(atom) => {
                let Subject::Var(var) = atom.subject() else {
                    return Some(Ok(Vec::new()));
                };
                let known = self.known(var);
                if let (Atom::Within(_, domain), Quotient::Is(layer)) = (atom, known)
                    && let Domain::Within(upper) = domain.split().0
                {
                    return Some(below_layer(layer, upper));
                }
                holds(atom, known).map(|holds| if holds { Ok(Vec::new()) } else { Err(()) })
            }
            // Below a generic of the candidate: the first variable taken where
            // it is stands for it, and what is taken where it is again is one
            // type with that: below it and above it.
            Obligation::Below { lower, upper }
                if let Quotient::Generic(generic) = self.known(*upper)
                    && !generic.names.is_empty() =>
            {
                let names: Vec<Name> = generic.names.iter().copied().collect();
                let mut further = Vec::new();
                for name in names {
                    match self.bound(name) {
                        Some(binding) if binding != *lower => {
                            further.push(Obligation::Below {
                                lower: *lower,
                                upper: binding,
                            });
                            further.push(Obligation::Below {
                                lower: binding,
                                upper: *lower,
                            });
                        }
                        Some(_) => {}
                        None => self.bindings.push((name, *lower)),
                    }
                }
                Some(Ok(further))
            }
            Obligation::Below { lower, upper } => match (self.known(*lower), self.known(*upper)) {
                (Quotient::Never, _) | (_, Quotient::Error) => Some(Ok(Vec::new())),
                (Quotient::Error, _) | (_, Quotient::Never) => Some(Err(())),
                (Quotient::Is(lower), Quotient::Is(upper)) => Some(below_layer(lower, upper)),
                (generic @ Quotient::Generic(_), Quotient::Is(upper)) => {
                    let atom = Atom::Within(Subject::Var(*lower), Domain::Within(upper.clone()));
                    holds(&atom, generic).map(|holds| if holds { Ok(Vec::new()) } else { Err(()) })
                }
                // Below a generic that is not the candidate's, or a function
                // of generics: not said here yet.
                _ => None,
            },
        }
    }
}

/// Whether `atom` holds of a variable that is `known`: yes, no, or not yet
/// said (a generic whose bound neither holds it nor breaks it).
pub(super) fn holds<S>(atom: &Atom<S>, known: &Quotient<S>) -> Option<bool>
where
    S: TypeSystem,
{
    match (atom, known) {
        (Atom::Within(_, domain), Quotient::Generic(generic)) => {
            let met = meet_of(generic.bound.clone(), domain);
            if met == Domain::Empty {
                Some(false)
            } else if met == generic.bound {
                Some(true)
            } else {
                None
            }
        }
        (Atom::AtLeast(..), Quotient::Generic(_)) => None,
        (Atom::Within(_, domain), known) => Some(is_within(known, domain)),
        (Atom::AtLeast(_, Quotient::Never), Quotient::Never | Quotient::Is(_)) => Some(true),
        (Atom::AtLeast(_, Quotient::Is(least)), Quotient::Is(known)) => Some(least.is_below(known)),
        (Atom::AtLeast(..), _) => Some(false),
        // What a variable is is read to say these: not said of what is known
        // of one alone.
        (Atom::Below(..) | Atom::Above(..) | Atom::Adjusted(..), _) => None,
        // What can be called: a function, of generics or not. Whether the
        // call holds is said where it is drawn. A generic says nothing yet.
        (Atom::Applies(..), Quotient::Generic(_)) => None,
        (Atom::Applies(..), _) => Some(true),
    }
}

/// Whether a layer is below another: of its constructor at an index below
/// its, and then at each place of both, what each place says: the part
/// below the part, or the two parts one.
fn below_layer<S>(lower: &Layer<S>, upper: &Layer<S>) -> Result<Vec<Obligation<S>>, ()>
where
    S: TypeSystem,
{
    if !lower.is_below(upper) {
        return Err(());
    }
    let mut further = Vec::new();
    for place in upper.places.keys() {
        let (Some(part), Some(bound)) = (lower.at(place), upper.at(place)) else {
            continue;
        };
        further.push(Obligation::Below {
            lower: part,
            upper: bound,
        });
        if upper.constructor.variance(&upper.index, place) == Variance::Invariant {
            further.push(Obligation::Below {
                lower: bound,
                upper: part,
            });
        }
    }
    Ok(further)
}

impl<S> Obligation<S>
where
    S: TypeSystem,
{
    /// The variables that are to be read to check it.
    fn vars(&self) -> Vec<ClassId> {
        match self {
            Self::Atom(atom) => match atom.subject() {
                Subject::Var(var) => vec![var],
                Subject::This => Vec::new(),
            },
            Self::Below { lower, upper } => vec![*lower, *upper],
            Self::Read(var) => vec![*var],
            Self::Adjust {
                value,
                place,
                value_stopped,
                place_stopped,
                ..
            } => [(*value, *value_stopped), (*place, *place_stopped)]
                .into_iter()
                .filter(|(_, stopped)| !stopped)
                .map(|(var, _)| var)
                .collect(),
        }
    }
}

impl<S> Clone for Obligation<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Atom(atom) => Self::Atom(atom.clone()),
            Self::Below { lower, upper } => Self::Below {
                lower: *lower,
                upper: *upper,
            },
            Self::Read(var) => Self::Read(*var),
            Self::Adjust {
                value,
                place,
                subject,
                value_depth,
                place_depth,
                value_stopped,
                place_stopped,
            } => Self::Adjust {
                value: *value,
                place: *place,
                subject: *subject,
                value_depth: *value_depth,
                place_depth: *place_depth,
                value_stopped: *value_stopped,
                place_stopped: *place_stopped,
            },
        }
    }
}

impl<S> Clone for Choice<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            alternatives: self.alternatives.clone(),
            unread: self.unread.clone(),
            known: self.known.clone(),
            current: self.current,
            pending: self.pending.clone(),
            bindings: self.bindings.clone(),
            adjustments: self.adjustments.clone(),
        }
    }
}

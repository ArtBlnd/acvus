//! What a tie is, by its two sides: what is below it, joined, and what is
//! above it, met.
//!
//! A variable nothing is below is not `!`: `!` is a type, and nothing is
//! known of the variable ([`Below`]). A variable `!` alone is below is `!`.
//! Beside a variable nothing is known of, `!` says nothing: `c ≥ !` and
//! `c ≥ 1` leave `c` to be what `1` is.

use super::*;

/// What is below a tie, as far as it is known. Nothing is known of a tie
/// that nothing is below: it is not `!`, which is a type, and beside `!` it
/// is still not known.
pub(super) enum Below<S>
where
    S: TypeSystem,
{
    Unknown,
    Is(Quotient<S>),
}

impl<S> Clone for Below<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Unknown => Self::Unknown,
            Self::Is(known) => Self::Is(known.clone()),
        }
    }
}

impl<S> PartialEq for Below<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Unknown, Self::Unknown) => true,
            (Self::Is(a), Self::Is(b)) => a == b,
            _ => false,
        }
    }
}

/// Both: what is not known is so beside `!`, and is what a type that is
/// not `!` says.
fn joined<S>(a: Below<S>, b: &Below<S>) -> Below<S>
where
    S: TypeSystem,
{
    match (a, b) {
        (Below::Unknown, Below::Unknown) => Below::Unknown,
        (Below::Unknown, Below::Is(known)) if known.is_never() => Below::Unknown,
        (Below::Unknown, Below::Is(known)) => Below::Is(known.clone()),
        (Below::Is(known), Below::Unknown) if known.is_never() => Below::Unknown,
        (Below::Is(known), Below::Unknown) => Below::Is(known),
        (Below::Is(a), Below::Is(b)) => Below::Is(a.join(b)),
    }
}

impl<S> Partition<'_, S>
where
    S: TypeSystem,
{
    /// What is below the tie of `members`: what is placed below each of
    /// them and what the variables below each of them are, by `is`, joined.
    /// Not known where there is none of these.
    fn below(&self, members: &[usize], is: &[Below<S>]) -> Below<S> {
        members
            .iter()
            .flat_map(|member| {
                let placed = self.own[*member].cloned().map(Below::Is);
                let lowers = self.lowers[*member].iter().map(|lower| is[*lower].clone());
                placed.into_iter().chain(lowers)
            })
            .reduce(|so_far, one| joined(so_far, &one))
            .unwrap_or(Below::Unknown)
    }

    /// What is above the tie of `members`: what is met above each of them,
    /// met. Nothing where nothing is above any.
    pub(super) fn above(&self, members: &[usize]) -> Option<Domain<S>> {
        members
            .iter()
            .filter_map(|member| self.over[*member])
            .fold(None, |met, domain| match met {
                Some(met) => Some(meet_of(met, domain)),
                None => Some(domain.clone()),
            })
    }

    /// What each variable is, as the tie it is of by `ties`: what is below
    /// the tie, checked against what is above it ([`within`]). What a tie
    /// is goes into what the ties above it are: until nothing is added to
    /// a tie that one read before it reads. Draws nothing.
    pub(super) fn values(&self, ties: &Ties) -> Vec<Below<S>> {
        let each = ties.each();
        let above: Vec<Option<Domain<S>>> =
            each.iter().map(|members| self.above(members)).collect();
        // Whether a tie before each reads it: a variable of the one is
        // above a variable of the other.
        let mut is_read_before = vec![false; each.len()];
        for (tie, members) in each.iter().enumerate() {
            for lower in members.iter().flat_map(|member| &self.lowers[*member]) {
                if ties.at(*lower) > tie {
                    is_read_before[ties.at(*lower)] = true;
                }
            }
        }
        let mut is: Vec<Below<S>> = vec![Below::Unknown; self.len()];
        loop {
            let mut is_added = false;
            for (tie, members) in each.iter().enumerate() {
                let value = within(&self.below(members, &is), above[tie].as_ref());
                if value != is[members[0]] {
                    is_added |= is_read_before[tie];
                    for &member in members {
                        is[member] = value.clone();
                    }
                }
            }
            if !is_added {
                return is;
            }
        }
    }

    /// What each variable is decided as, no layer being left: `is`, and a
    /// tie nothing is said of is of what is above it ([`fallen`]).
    pub(super) fn fallen(&self, ties: &Ties, is: Vec<Below<S>>) -> Vec<Quotient<S>> {
        let mut values: Vec<Option<Quotient<S>>> = is
            .into_iter()
            .map(|is| match is {
                Below::Is(known) => Some(known),
                Below::Unknown => None,
            })
            .collect();
        for members in ties.each() {
            if values[members[0]].is_some() {
                continue;
            }
            let named_by = self.pending[members[0]].id();
            let value = fallen(self.above(members).as_ref(), named_by);
            for &member in members {
                values[member] = Some(value.clone());
            }
        }
        values
            .into_iter()
            .map(|value| value.expect("each variable is of one tie"))
            .collect()
    }
}

/// What is below, checked against what is above: itself where it is within
/// that, with each generic of it within that too, and the error otherwise.
/// Not known where what is below is not, whatever is above. Draws nothing.
pub(super) fn within<S>(below: &Below<S>, above: Option<&Domain<S>>) -> Below<S>
where
    S: TypeSystem,
{
    let inner = above.map_or(&Domain::Any, Domain::inner);
    let level = above.and_then(Domain::level);
    if let Below::Is(error @ Quotient::Error(_)) = below {
        return Below::Is(error.clone());
    }
    let Below::Is(below) = below else {
        return Below::Unknown;
    };
    if *inner == Domain::Empty {
        return Below::Is(Quotient::error(Reason::EmptyDomain {
            by: Vars::default(),
        }));
    }
    // A generic of a lambda deeper than the variable has left its lambda.
    let escaped = below
        .names()
        .filter(|name| level.is_some_and(|level| name.level > level))
        .map(|name| {
            Quotient::error(Reason::GenericEscapesLevel {
                name,
                by: Vars::default(),
            })
        })
        .reduce(|joined, one| joined.join(&one));
    if let Some(escaped) = escaped {
        return Below::Is(escaped);
    }
    // What is joined with the generics is within what is above, and so is
    // each generic: a type of no generic is the case of none.
    if !is_within(&below.concrete(), inner) {
        return Below::Is(Quotient::error(Reason::OutOfDomain {
            by: Vars::default(),
        }));
    }
    let names: Vec<Name> = below.names().collect();
    Below::Is(names.into_iter().fold(below.clone(), |value, name| {
        value.join(&Quotient::of_bound(name, inner.clone()))
    }))
}

/// What a tie that nothing is below is, by what is above it, once no layer
/// is left; `named_by` is a variable of it.
///
/// Where a variable of it is drawn in a lambda, it is a generic of the
/// lambda: of the shallowest that one of them is of, within what is above.
/// It is what each use of the lambda says. Where one of them is in no
/// lambda, no lambda has that generic, and it is the error.
///
/// Where none of them is drawn in a lambda, it is the default of what is
/// above: of its range, the error where the range has none or nothing is
/// within what is above, and `!` where nothing bounds it.
pub(super) fn fallen<S>(above: Option<&Domain<S>>, named_by: ClassId) -> Quotient<S>
where
    S: TypeSystem,
{
    let inner = above.map_or(&Domain::Any, Domain::inner);
    let Some(depth) = above
        .and_then(Domain::depth)
        .filter(|depth| depth.drawn > 0)
    else {
        return match inner {
            Domain::Range(range) => match range.default() {
                Some((constructor, index)) => {
                    Quotient::of_layer(Layer::new(constructor, index, []))
                }
                None => Quotient::error(Reason::NoDefault {
                    by: Vars::default(),
                }),
            },
            Domain::Empty => Quotient::error(Reason::EmptyDomain {
                by: Vars::default(),
            }),
            _ => Quotient::never(),
        };
    };
    let id = u32::try_from(named_by.index()).expect("an id names a generic");
    if depth.limit == 0 {
        let name = Name {
            id,
            level: depth.drawn,
        };
        return Quotient::error(Reason::GenericEscapesLevel {
            name,
            by: Vars::default(),
        });
    }
    let name = Name {
        id,
        level: depth.limit,
    };
    Quotient::of_name(name).join(&Quotient::of_bound(name, inner.clone()))
}

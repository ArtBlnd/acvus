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
                let placed = self.own[*member].clone().map(Below::Is);
                let lowers = self.lowers[*member].iter().map(|lower| is[*lower].clone());
                placed.into_iter().chain(lowers)
            })
            .reduce(|so_far, one| joined(so_far, &one))
            .unwrap_or(Below::Unknown)
    }

    /// What is above the tie of `members`: what is met above each of them,
    /// met. Nothing where nothing is above any.
    pub(super) fn above(&self, members: &[usize]) -> Option<Domain> {
        members
            .iter()
            .filter_map(|member| self.over[*member])
            .fold(None, |met, domain| match met {
                Some(met) => Some(meet_of(met, domain)),
                None => Some(*domain),
            })
    }

    /// What each variable is, as the tie it is of by `ties`: what is below
    /// the tie, checked against what is above it ([`within`]). What a tie
    /// is goes into what the ties above it are: until nothing is added to
    /// a tie that one read before it reads. Draws nothing.
    pub(super) fn values(&self, ties: &Ties) -> Vec<Below<S>> {
        let each = ties.each();
        let above: Vec<Option<Domain>> = each.iter().map(|members| self.above(members)).collect();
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

    /// What each variable is decided as, no layer being left: `is`, where
    /// that is one type; and a tie nothing is said of, or that is said to
    /// be one of several, is of what is above it ([`fallen`]), which makes a
    /// variable where the tie is a generic.
    pub(super) fn fallen<D>(&self, ties: &Ties, is: Vec<Below<S>>, draw: &mut D) -> Vec<Quotient<S>>
    where
        D: Draw<Lift<S>>,
    {
        let mut values: Vec<Option<Quotient<S>>> = vec![None; is.len()];
        for members in ties.each() {
            let named_by = self.pending[members[0]].id();
            let above = self.above(members);
            let value = match &is[members[0]] {
                Below::Is(known) if !known.is_several() => known.clone(),
                Below::Is(several) => fallen(above.as_ref(), Some(several), named_by, draw),
                Below::Unknown => fallen(above.as_ref(), None, named_by, draw),
            };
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

/// What is below, checked against what is above: itself, where no generic
/// of it is of a lambda deeper than the variable, and the error otherwise.
/// Not known where what is below is not. Draws nothing.
///
/// What is above says how deep a variable is, and no more: what a variable
/// may be is said below it, a type that is one of several.
pub(super) fn within<S>(below: &Below<S>, above: Option<&Domain>) -> Below<S>
where
    S: TypeSystem,
{
    let level = above.map(Domain::level);
    let Below::Is(below) = below else {
        return Below::Unknown;
    };
    if below.is_error() {
        return Below::Is(below.clone());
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
    Below::Is(escaped.unwrap_or_else(|| below.clone()))
}

/// What a tie that is no one type is, by what is above it, once no layer is
/// left: nothing is below it, or what is below it is `either`, one of
/// several. `named_by` is a variable of it.
///
/// Where a variable of it is the part of a generic, it is that generic with
/// no part, one of `either`: nothing more is said of the generic than that.
/// That is where the generic is in the type of a function of its lambda.
/// One that is not is said by no use of any function, and is no generic: it
/// is what it is outside every lambda, the case of `either` that is the
/// default, the error where no one case is, and `!` where nothing is below
/// it.
///
/// Where each variable of it is of a lambda, and one is drawn in one, it is
/// a generic of the lambda, of the shallowest that one of them is of. A
/// generic is a type of one part: a variable is made for it, and the generic
/// is named by it; `either` is below that part, as what a generic meets is.
/// It is what each use of the lambda says.
///
/// Where a variable of it is of no lambda, no lambda has it as a generic:
/// it is what it is outside every lambda, though a lambda reaches it. So it
/// is the case of `either` that is the default, and the error where no one
/// case is; and where nothing is below it, `!` where no variable of it is
/// drawn in a lambda, and otherwise the error: a variable of a lambda that
/// nothing says anything of is a generic of the lambda, which a variable of
/// no lambda cannot be.
pub(super) fn fallen<S, D>(
    above: Option<&Domain>,
    either: Option<&Quotient<S>>,
    named_by: ClassId,
    draw: &mut D,
) -> Quotient<S>
where
    S: TypeSystem,
    D: Draw<Lift<S>>,
{
    // What is one of several, where nothing says which and no use will:
    // the case that is the default.
    let by_default = |either: &Quotient<S>| {
        either.default_case().unwrap_or_else(|| {
            Quotient::error(Reason::NoDefault {
                by: Vars::default(),
            })
        })
    };
    let drawn = above.map(Domain::depth).filter(|depth| depth.drawn > 0);
    if let Some((name, depth)) = drawn.and_then(|depth| Some((depth.part_of?, depth))) {
        if depth.in_type.is_some_and(|of| of <= name.level) {
            let either = either.cloned().unwrap_or_else(Quotient::never);
            return Quotient::of_generic(name, either);
        }
        return either.map_or_else(Quotient::never, by_default);
    }
    if let Some(depth) = drawn.filter(|depth| depth.limit > 0) {
        let name = Name {
            part: draw.variable(),
            level: depth.limit,
        };
        if let Some(either) = either {
            draw.below(name.part, either.clone());
        }
        return Quotient::of_name(name);
    }
    match (either, drawn) {
        (Some(either), _) => by_default(either),
        (None, Some(depth)) => Quotient::error(Reason::GenericEscapesLevel {
            name: Name {
                part: named_by,
                level: depth.drawn,
            },
            by: Vars::default(),
        }),
        (None, None) => Quotient::never(),
    }
}

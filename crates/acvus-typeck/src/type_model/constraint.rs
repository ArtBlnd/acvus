//! Where clauses: what a use of a function requires of the variables it
//! uses, as `and` and `or` in an order.
//!
//! A call of a function whose candidates are known by name (an operator, an
//! overloaded function) requires, of all its arguments and its result at
//! once, that one candidate holds: `First` of the candidates in their order,
//! each the `All` of what it requires of each argument and of the result.
//! The arguments are not looked at apart, so that no two candidates are
//! mixed.
//!
//! The clause is drawn above each variable it is of ([`Domain::Where`]), so
//! that where an argument is of a generic, the clause is among what the
//! generic's group gathers, before the group is decided.
//!
//! Which alternative holds is chosen by reading (`choose.rs`), and what it
//! says is drawn by the edge that reads (`evaluate.rs`).

use std::fmt;

use super::*;

/// What an atom is said of: a variable, or, in a generic's quotient, the
/// group the quotient is of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Subject {
    /// The group whose quotient holds the clause.
    This,
    Var(ClassId),
}

/// One thing a clause says of one variable.
pub enum Atom<S>
where
    S: TypeSystem,
{
    /// The variable is within the domain.
    Within(Subject, Domain<S>),
    /// The variable is at least the quotient.
    AtLeast(Subject, Quotient<S>),
    /// The variable is below what this variable is: a parameter of a
    /// candidate, as it is declared.
    Below(Subject, ClassId),
    /// The variable is above what this variable is: the result of a
    /// candidate, as it is declared.
    Above(Subject, ClassId),
    /// The variable, adjusted, is below what this variable is: references
    /// are taken off it or put on it until its stack is the other's, and
    /// what is below its stack is below what is below the other's.
    Adjusted(Subject, ClassId),
    /// The variable is a function that the rule is put on, given these
    /// operands: a call of a value. It holds of what can be called; the call
    /// is drawn where it is chosen, and what it says of its operands is said
    /// there.
    Applies(Subject, RuleOf<S>, Vec<(OperandOf<S>, Subject)>),
}

/// A where clause.
pub enum Constraint<S>
where
    S: TypeSystem,
{
    Atom(Atom<S>),
    /// Every one holds; they are looked at in their order.
    All(Vec<Constraint<S>>),
    /// The first that holds, in their order, is the one.
    First(Vec<Constraint<S>>),
}

/// A clause drawn above a variable: the clause, the variable that it is
/// drawn above, which the clause speaks of as `Subject::Var(focus)`, and the
/// variables it is chosen without reading and draws on, held until it is
/// chosen.
pub struct Clause<S>
where
    S: TypeSystem,
{
    pub constraint: Constraint<S>,
    pub focus: ClassId,
    pub held: Vec<ClassId>,
}

impl<S> Atom<S>
where
    S: TypeSystem,
{
    pub fn subject(&self) -> Subject {
        match self {
            Self::Within(subject, _)
            | Self::AtLeast(subject, _)
            | Self::Below(subject, _)
            | Self::Adjusted(subject, _)
            | Self::Above(subject, _)
            | Self::Applies(subject, _, _) => *subject,
        }
    }

    /// The atom with each subject, its operands' too, as `map` says.
    fn map_subjects<F>(&self, map: &mut F) -> Self
    where
        F: FnMut(Subject) -> Subject,
    {
        match self {
            Self::Within(subject, domain) => Self::Within(map(*subject), domain.clone()),
            Self::AtLeast(subject, quotient) => Self::AtLeast(map(*subject), quotient.clone()),
            Self::Below(subject, var) => Self::Below(map(*subject), *var),
            Self::Above(subject, var) => Self::Above(map(*subject), *var),
            Self::Adjusted(subject, var) => Self::Adjusted(map(*subject), *var),
            Self::Applies(subject, rule, operands) => Self::Applies(
                map(*subject),
                rule.clone(),
                operands
                    .iter()
                    .map(|(operand, given)| (operand.clone(), map(*given)))
                    .collect(),
            ),
        }
    }
}

impl<S> Constraint<S>
where
    S: TypeSystem,
{
    /// The alternatives, in their order, each the atoms all of which hold:
    /// `All` of `First`s is every way of taking one of each, the earlier
    /// first.
    pub fn alternatives(&self) -> Vec<Vec<Atom<S>>> {
        match self {
            Self::Atom(atom) => vec![vec![atom.clone()]],
            Self::All(each) => {
                let mut ways: Vec<Vec<Atom<S>>> = vec![Vec::new()];
                for constraint in each {
                    let mut longer = Vec::new();
                    for way in &ways {
                        for alternative in constraint.alternatives() {
                            let mut next = way.clone();
                            next.extend(alternative);
                            longer.push(next);
                        }
                    }
                    ways = longer;
                }
                ways
            }
            Self::First(each) => each.iter().flat_map(Self::alternatives).collect(),
        }
    }

    /// The alternatives as a clause again.
    pub fn of_alternatives(alternatives: Vec<Vec<Atom<S>>>) -> Self {
        Self::First(
            alternatives
                .into_iter()
                .map(|atoms| Self::All(atoms.into_iter().map(Self::Atom).collect()))
                .collect(),
        )
    }

    /// The variables the clause speaks of, each once.
    pub fn subjects(&self) -> Vec<ClassId> {
        let mut vars = Vec::new();
        self.map_subjects(&mut |subject| {
            if let Subject::Var(var) = subject
                && !vars.contains(&var)
            {
                vars.push(var);
            }
            subject
        });
        vars
    }

    /// The clause with each subject as `subject` says.
    pub fn map_subjects<F>(&self, subject: &mut F) -> Self
    where
        F: FnMut(Subject) -> Subject,
    {
        match self {
            Self::Atom(atom) => Self::Atom(atom.map_subjects(subject)),
            Self::All(each) => Self::All(each.iter().map(|c| c.map_subjects(subject)).collect()),
            Self::First(each) => {
                Self::First(each.iter().map(|c| c.map_subjects(subject)).collect())
            }
        }
    }
}

impl<S> Clone for Atom<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Within(subject, domain) => Self::Within(*subject, domain.clone()),
            Self::AtLeast(subject, quotient) => Self::AtLeast(*subject, quotient.clone()),
            Self::Below(subject, var) => Self::Below(*subject, *var),
            Self::Above(subject, var) => Self::Above(*subject, *var),
            Self::Adjusted(subject, var) => Self::Adjusted(*subject, *var),
            Self::Applies(subject, rule, operands) => {
                Self::Applies(*subject, rule.clone(), operands.clone())
            }
        }
    }
}

impl<S> PartialEq for Atom<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Within(a, x), Self::Within(b, y)) => a == b && x == y,
            (Self::AtLeast(a, x), Self::AtLeast(b, y)) => a == b && x == y,
            (Self::Below(a, x), Self::Below(b, y))
            | (Self::Above(a, x), Self::Above(b, y))
            | (Self::Adjusted(a, x), Self::Adjusted(b, y)) => a == b && x == y,
            (Self::Applies(a, x, p), Self::Applies(b, y, q)) => a == b && x == y && p == q,
            _ => false,
        }
    }
}

impl<S> Clone for Constraint<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        match self {
            Self::Atom(atom) => Self::Atom(atom.clone()),
            Self::All(each) => Self::All(each.clone()),
            Self::First(each) => Self::First(each.clone()),
        }
    }
}

impl<S> PartialEq for Constraint<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Atom(a), Self::Atom(b)) => a == b,
            (Self::All(a), Self::All(b)) | (Self::First(a), Self::First(b)) => a == b,
            _ => false,
        }
    }
}

impl<S> Clone for Clause<S>
where
    S: TypeSystem,
{
    fn clone(&self) -> Self {
        Self {
            constraint: self.constraint.clone(),
            focus: self.focus,
            held: self.held.clone(),
        }
    }
}

impl<S> PartialEq for Clause<S>
where
    S: TypeSystem,
{
    fn eq(&self, other: &Self) -> bool {
        self.constraint == other.constraint && self.focus == other.focus && self.held == other.held
    }
}

impl<S> fmt::Debug for Atom<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Within(subject, domain) => write!(f, "{subject:?} in {domain:?}"),
            Self::AtLeast(subject, quotient) => write!(f, "{subject:?} >= {quotient:?}"),
            Self::Below(subject, var) => write!(f, "{subject:?} <= {var:?}"),
            Self::Above(subject, var) => write!(f, "{subject:?} >= {var:?}"),
            Self::Adjusted(subject, var) => write!(f, "{subject:?} adjusted <= {var:?}"),
            Self::Applies(subject, _, operands) => {
                let given: Vec<Subject> = operands.iter().map(|(_, given)| *given).collect();
                write!(f, "{subject:?} applied to {given:?}")
            }
        }
    }
}

impl<S> fmt::Debug for Constraint<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Atom(atom) => atom.fmt(f),
            Self::All(each) => f.debug_tuple("All").field(each).finish(),
            Self::First(each) => f.debug_tuple("First").field(each).finish(),
        }
    }
}

impl<S> fmt::Debug for Clause<S>
where
    S: TypeSystem,
    RangeOf<S>: fmt::Debug,
    ConstructorOf<S>: fmt::Debug,
    IndexOf<S>: fmt::Debug,
    PlaceOf<S>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Clause")
            .field("constraint", &self.constraint)
            .field("focus", &self.focus)
            .field("held", &self.held)
            .finish()
    }
}

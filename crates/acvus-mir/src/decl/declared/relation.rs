//! Relation (extern-fn §3): `=`, `≤` or `<` between two affine integer
//! terms over one call's atoms (D83). This is the syntax only; its meaning
//! is read by the affine value domain.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Relation {
    pub left: Term,
    pub comparison: Comparison,
    pub right: Term,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Comparison {
    /// `=`
    Eq,
    /// `≤`
    Le,
    /// `<`
    Lt,
}

/// An affine term: sums and differences of atoms and of their constant
/// multiples, and constants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Term {
    Const(i128),
    Atom(Atom),
    Add(Box<Term>, Box<Term>),
    Sub(Box<Term>, Box<Term>),
    Scale(i128, Box<Term>),
}

/// An integer one call determines. A parameter is numbered as a call's
/// arguments are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Atom {
    /// An argument of an integer type, or the integer a reference argument
    /// lends when the call ends.
    Arg(usize),
    /// The result, of an integer type, or the integer a returned reference
    /// lends.
    Result,
    /// The element count of an argument or of the result.
    Len(Subject),
    /// What a `&mut` argument lent when the call began.
    Old(Before),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Subject {
    Arg(usize),
    Result,
}

/// What a `&mut` parameter lent when the call began.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Before {
    /// The integer it lent.
    Lent(usize),
    /// The element count of what it lent.
    Len(usize),
}

impl Term {
    /// Every atom the term reads, each where it is written.
    pub fn atoms(&self) -> Vec<Atom> {
        let mut atoms = Vec::new();
        let mut pending = vec![self];
        while let Some(term) = pending.pop() {
            match term {
                Term::Const(_) => {}
                Term::Atom(atom) => atoms.push(*atom),
                Term::Add(left, right) | Term::Sub(left, right) => {
                    pending.push(right);
                    pending.push(left);
                }
                Term::Scale(_, inner) => pending.push(inner),
            }
        }
        atoms
    }
}

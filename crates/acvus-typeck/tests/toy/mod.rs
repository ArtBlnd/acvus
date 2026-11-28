//! A small type system to drive the solver with: two references, a vector,
//! a slice, an option, two integer types and integer literals.
//!
//! It is no more than the programs that are solved with it need. Parts are
//! invariant: the parts of a type and of a type below it are the same types.
//!
//! The module is compiled into the tests under `tests/` and into the unit
//! tests of the crate, and neither uses all of it.
#![allow(dead_code)]

use acvus_typeck::solver::{
    Class, ClassId, Known, Node, NodeId, Outcome, Parts, Stage, Store, Value, View,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    /// Below every type.
    Never,
    /// What an integer literal is before it is one of the integer types.
    Literal,
    U8,
    I32,
    /// `&T`. `&mut T` is below it.
    Ref,
    RefMut,
    Vec,
    Slice,
    Option,
    /// Bounds that do not agree.
    Fail,
}

impl Ty {
    fn join(self, other: Ty) -> Ty {
        match (self, other) {
            (Ty::Fail, _) | (_, Ty::Fail) => Ty::Fail,
            (Ty::Never, ty) | (ty, Ty::Never) => ty,
            (a, b) if a == b => a,
            (Ty::Ref, Ty::RefMut) | (Ty::RefMut, Ty::Ref) => Ty::Ref,
            (Ty::Literal, ty @ (Ty::U8 | Ty::I32)) | (ty @ (Ty::U8 | Ty::I32), Ty::Literal) => ty,
            _ => Ty::Fail,
        }
    }

    fn below(self, other: Ty) -> bool {
        other != Ty::Fail && self.join(other) == other
    }
}

pub fn quotient<'a>(view: &mut View<'a, Open>, class: ClassId) -> Option<&'a Known<Ty>> {
    match view.class(class) {
        Class::Quotient(known) => Some(view.known(*known)),
        Class::Set { .. } => None,
    }
}

/// The classes the nodes of `set` name as below the class `me` stands for,
/// without the class itself.
pub fn lowers(view: &mut View<'_, Open>, set: &[NodeId], me: ClassId) -> Vec<ClassId> {
    let mut classes = Vec::new();
    for node in set {
        for class in &view.node(*node).lower_bound {
            let class = view.find(*class);
            if class != me {
                classes.push(class);
            }
        }
    }
    classes.sort();
    classes.dedup();
    classes
}

pub fn decided(value: Ty, parts: Vec<ClassId>) -> Outcome<Open> {
    Outcome::Decided {
        value,
        parts: Parts::Invariant(parts),
    }
}

/// A transfer of the pairs that are still two classes, or `otherwise` when
/// there are none.
pub fn transfer_or(
    view: &mut View<'_, Open>,
    mut pairs: Vec<(ClassId, ClassId)>,
    otherwise: Outcome<Open>,
) -> Outcome<Open> {
    pairs.retain(|(a, b)| view.find(*a) != view.find(*b));
    if pairs.is_empty() {
        otherwise
    } else {
        Outcome::Transfer(pairs)
    }
}

/// The pairs of `pairs`, which are to be one type each, that the solver is
/// still to make so; `None` when two classes that have their types are not
/// one type. Two classes that have their types are one type when their
/// values are the same and their parts are, pair by pair. A class that is
/// still to be decided and already holds the type of the other is left out.
fn still_two(
    view: &mut View<'_, Open>,
    mut pairs: Vec<(ClassId, ClassId)>,
) -> Option<Vec<(ClassId, ClassId)>> {
    let mut still_two = Vec::new();
    let mut seen = Vec::new();
    while let Some((a, b)) = pairs.pop() {
        let (a, b) = (view.find(a), view.find(b));
        if a == b || seen.contains(&(a.min(b), a.max(b))) {
            continue;
        }
        seen.push((a.min(b), a.max(b)));
        match (view.class(a), view.class(b)) {
            (Class::Quotient(a), Class::Quotient(b)) => {
                if a == b {
                    continue;
                }
                let (a, b) = (view.known(*a), view.known(*b));
                if a.value != b.value || a.parts.len() != b.parts.len() {
                    return None;
                }
                pairs.extend(a.parts.iter().copied().zip(b.parts.iter().copied()));
            }
            (Class::Set { known, .. }, Class::Quotient(held))
            | (Class::Quotient(held), Class::Set { known, .. })
                if known.contains(held) => {}
            (Class::Set { .. }, _) | (_, Class::Set { .. }) => still_two.push((a, b)),
        }
    }
    still_two.sort();
    Some(still_two)
}

/// Whether `class` is still to be decided and nothing gives it a type: it
/// holds no known type, and nothing is below it but what a literal is before
/// it is an integer type.
fn is_decided_by_nothing(view: &mut View<'_, Open>, class: ClassId) -> bool {
    let Class::Set { set, known, .. } = view.class(class) else {
        return false;
    };
    let me = view.find(class);
    known.is_empty()
        && lowers(view, set, me)
            .iter()
            .all(|lower| quotient(view, *lower).is_some_and(|known| known.value == Ty::Literal))
}

/// What a class that is still to be decided is given: here, nothing.
/// Everything this type system knows of such a class is in its bounds.
pub struct Open;

impl Value for Open {
    type Decided = Ty;

    /// Every value here is all there is to it, and names nothing.
    type Context = ();

    fn decide(
        class: ClassId,
        view: &mut View<'_, Open>,
        stage: Stage,
        _context: &mut (),
    ) -> Outcome<Open> {
        let Class::Set {
            set, known: merged, ..
        } = view.class(class)
        else {
            unreachable!("the solver asks about classes that are sets");
        };
        let merged: Vec<&Known<Ty>> = merged.iter().map(|known| view.known(*known)).collect();
        let me = view.find(class);
        let lowers = lowers(view, set, me);
        let below: Vec<&Known<Ty>> = lowers
            .iter()
            .filter_map(|class| quotient(view, *class))
            .collect();
        let waiting = below.len() < lowers.len();

        // The known types the class holds have to be one type; the known
        // types below have to have a join, at or below that type.
        let fixed = merged
            .iter()
            .map(|known| known.value)
            .reduce(|a, b| if a == b { a } else { Ty::Fail });
        let joined = below.iter().map(|known| known.value).reduce(Ty::join);
        let value = match (fixed, joined) {
            (Some(fixed), Some(joined)) if !joined.below(fixed) => Some(Ty::Fail),
            (fixed, joined) => fixed.or(joined),
        };
        if value == Some(Ty::Fail) {
            return decided(Ty::Fail, Vec::new());
        }

        // Whatever the class holds or is above has its shape, so their parts
        // are the same types.
        let mut sources = merged
            .iter()
            .copied()
            .chain(below.iter().copied())
            .filter(|known| !known.parts.is_empty());
        let parts = sources
            .next()
            .map(|known| known.parts.clone())
            .unwrap_or_default();
        let pairs: Vec<(ClassId, ClassId)> = sources
            .flat_map(|known| parts.iter().copied().zip(known.parts.iter().copied()))
            .collect();
        let Some(mut pairs) = still_two(view, pairs) else {
            return decided(Ty::Fail, Vec::new());
        };

        if waiting {
            // Once nothing more can be inferred, a class below that nothing
            // decides is the type of this class.
            if stage == Stage::Choose {
                for lower in &lowers {
                    if is_decided_by_nothing(view, *lower) {
                        pairs.push((*lower, me));
                    }
                }
            }
            return transfer_or(view, pairs, Outcome::Unknown);
        }

        match value {
            // Nothing below and nothing held: the class is a parameter,
            // unless a class above takes it for its own type.
            None => transfer_or(view, pairs, Outcome::Unknown),
            // A literal is an `i32` once nothing more can be inferred, unless
            // a class above takes it for its own type, which is applied
            // first. `Literal` written out is a type like any other: it is
            // what is below a literal.
            Some(Ty::Literal) if fixed.is_none() => {
                let default = match stage {
                    Stage::Choose => decided(Ty::I32, Vec::new()),
                    Stage::Infer => Outcome::Unknown,
                };
                transfer_or(view, pairs, default)
            }
            Some(value) => transfer_or(view, pairs, decided(value, parts)),
        }
    }
}

// Building a graph.

pub fn ty(store: &mut Store<Open>, value: Ty, parts: &[ClassId]) -> ClassId {
    store.written(value, parts.to_vec())
}

pub fn is_set(store: &Store<Open>, class: ClassId) -> bool {
    matches!(store[class], Class::Set { .. })
}

/// A value of type `from` flows into `to`, which is still to be decided:
/// `to` is at least `from`.
pub fn flow(store: &mut Store<Open>, from: ClassId, to: ClassId) {
    let node = Node {
        lower_bound: vec![from],
    };
    store.node(to, node);
}

pub fn literal(store: &mut Store<Open>) -> ClassId {
    let bound = ty(store, Ty::Literal, &[]);
    let class = store.set(Open);
    flow(store, bound, class);
    class
}

// Reading a solved graph.

fn known(store: &Store<Open>, class: ClassId) -> Option<&Known<Ty>> {
    match &store[class] {
        Class::Quotient(known) => Some(&store[*known]),
        Class::Set { .. } => None,
    }
}

pub fn value(store: &Store<Open>, class: ClassId) -> Option<Ty> {
    known(store, class).map(|known| known.value)
}

pub fn part(store: &Store<Open>, class: ClassId) -> ClassId {
    known(store, class).expect("the class is decided").parts[0]
}

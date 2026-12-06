//! The lifetime of each loan position of a function type, read off the
//! function's own signature (ownership §5, extern-fn §4).
//!
//! The IR counts a function type's loan positions at its concrete types
//! (`acvus_mir::ty::positions`): its parameters', in order, its result's,
//! then the one of what it captured. The signature says which of them are
//! of one lifetime: two references of one lifetime generic, and the
//! positions at one place of two parts of one type generic `T`, which is
//! one type wherever it stands. Every other position is of a lifetime of
//! its own.
//!
//! A reference to a reference is one reference in the IR (types §4), whose
//! position holds the loans of both: where the two are of two lifetimes,
//! the two are taken as one.

use std::collections::HashMap;

use acvus_mir::ty::{Lifetimes, LifetimesOf, Ty, TyKind, positions};
use acvus_typeck::type_system::{Closed, Index, Kind, Layer, Place, Tuple, reference};
use acvus_typeck::{Generic, Type, Variable};
use acvus_utils::QualifiedRef;

use super::at::{At, Table};

/// What a loan position of the signature is of, before positions of one
/// lifetime are taken together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    /// The `at`th position of what the type generic `of` is.
    Generic { of: Generic, at: usize },
    /// A lifetime of a position of its own.
    Own(usize),
}

/// The positions of the signature, each with its key, and the keys the
/// signature takes as one.
struct Signature<'t, T> {
    at: &'t At<'t>,
    table: &'t T,
    keys: Vec<Key>,
    /// Each key that is taken as another, by what it is taken as.
    same: HashMap<Key, Key>,
}

/// No extern-defined type is lowered yet: none declares lifetimes here.
struct NoExternTypes;

impl LifetimesOf for NoExternTypes {
    fn lifetimes_of(&self, id: QualifiedRef) -> usize {
        panic!("{id:?}, an extern-defined type, is not lowered yet")
    }
}

impl At<'_> {
    /// The lifetimes of the function `function`, whose MIR type takes
    /// `params` and gives `ret`: what its own signature says of them, where
    /// it is a function of its own; every position of one lifetime where it
    /// is what a value is at this instance, which no signature says.
    pub fn lifetimes<T>(&self, function: Variable, params: &[Ty], ret: Ty, table: &T) -> Lifetimes
    where
        T: Table,
    {
        let Type::Function { layer, .. } = self.types.of(function) else {
            return Lifetimes::Every;
        };
        let mut signature = Signature {
            at: self,
            table,
            keys: Vec::new(),
            same: HashMap::new(),
        };
        let places: Vec<Variable> = layer.places.values().copied().collect();
        for (place, ty) in places.iter().zip(params.iter().chain([&ret])) {
            signature.part(*place, *ty);
        }
        // What the function captured is a position of its own.
        let captures = signature.keys.len();
        signature.keys.push(Key::Own(captures));
        signature.labelled()
    }
}

impl<T> Signature<'_, T>
where
    T: Table,
{
    /// The positions of `ty`, the MIR type of the part `variable` of the
    /// signature.
    fn part(&mut self, variable: Variable, ty: Ty) {
        match self.at.types.of(variable) {
            Type::Generic { generic, .. } => self.generic(generic, ty),
            Type::Layer(layer) | Type::Instance { layer, .. } | Type::Function { layer, .. } => {
                self.layer(&layer, ty);
            }
            Type::Never | Type::Error(_) => self.own(ty),
        }
    }

    /// The positions of `ty`, what the type generic `of` is: each at its
    /// place in it.
    fn generic(&mut self, of: Generic, ty: Ty) {
        let count = positions(self.table.types(), &NoExternTypes, ty);
        self.keys
            .extend((0..count).map(|at| Key::Generic { of, at }));
    }

    /// The positions of `ty`, each of a lifetime of its own.
    fn own(&mut self, ty: Ty) {
        for _ in 0..positions(self.table.types(), &NoExternTypes, ty) {
            let at = self.keys.len();
            self.keys.push(Key::Own(at));
        }
    }

    fn layer(&mut self, layer: &Layer, ty: Ty) {
        let parts: Vec<Variable> = layer.places.values().copied().collect();
        match (
            &layer.constructor,
            &layer.index,
            self.table.kind(ty).clone(),
        ) {
            (Kind::Reference(_), Index::Reference(_), TyKind::Ref(_, target)) => {
                // The one position of the stack of references this is the
                // first of, of the lifetimes of all of them.
                let key = self.stack(layer);
                self.keys.push(key);
                let mut referent = referent_of(layer);
                while let Type::Layer(inner) = self.at.types.of(referent) {
                    if !matches!(inner.constructor, Kind::Reference(_)) {
                        break;
                    }
                    referent = referent_of(&inner);
                }
                self.part(referent, target);
            }
            (Kind::Tuple(Tuple(_)), _, TyKind::Tuple(items)) => {
                for (part, item) in parts.iter().zip(items.iter()) {
                    self.part(*part, *item);
                }
            }
            (Kind::Closed(Closed::Option), _, TyKind::Option(item))
            | (Kind::Sequence(_), _, TyKind::Array(item, _) | TyKind::Slice(item)) => {
                self.part(parts[0], item);
            }
            (Kind::Closed(Closed::Result), _, TyKind::Result(ok, err)) => {
                self.part(parts[0], ok);
                self.part(parts[1], err);
            }
            // A function value's one position, what it captured, and what
            // has no position.
            _ => self.own(ty),
        }
    }

    /// The key of the position of the stack of references `layer` is the
    /// first of: the lifetime of the first, and each of the others taken as
    /// it.
    fn stack(&mut self, layer: &Layer) -> Key {
        let first = self.lifetime_of(layer);
        let mut referent = referent_of(layer);
        while let Type::Layer(inner) = self.at.types.of(referent) {
            if !matches!(inner.constructor, Kind::Reference(_)) {
                break;
            }
            let key = self.lifetime_of(&inner);
            self.take_as_one(first, key);
            referent = referent_of(&inner);
        }
        first
    }

    /// The key of the lifetime of the reference `layer`: its generic, or
    /// one of its own where it is the loans of the program it names.
    fn lifetime_of(&self, layer: &Layer) -> Key {
        let lifetime = layer.places[&Place::Reference(reference::Part::Lifetime)];
        match self.at.types.of(lifetime) {
            Type::Generic { generic, .. } => Key::Generic { of: generic, at: 0 },
            _ => Key::Own(self.keys.len()),
        }
    }

    fn take_as_one(&mut self, a: Key, b: Key) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            self.same.insert(b, a);
        }
    }

    fn find(&self, mut key: Key) -> Key {
        while let Some(next) = self.same.get(&key) {
            key = *next;
        }
        key
    }

    /// Each position's lifetime, numbered as each is first met.
    fn labelled(self) -> Lifetimes {
        let mut numbers: HashMap<Key, u32> = HashMap::new();
        let labels = self
            .keys
            .iter()
            .map(|key| {
                let next = u32::try_from(numbers.len()).expect("a signature has few lifetimes");
                *numbers.entry(self.find(*key)).or_insert(next)
            })
            .collect();
        Lifetimes::Labelled(labels)
    }
}

/// What the reference `layer` is to.
fn referent_of(layer: &Layer) -> Variable {
    layer.places[&Place::Reference(reference::Part::Referent)]
}

//! A small type system to drive the solver with: two references, a vector,
//! a slice, an option, two integer types, integer literals, the coercion
//! that takes a reference off a reference, and one declared cast,
//! `as_slice_ref(&Vec<T>) -> &[T]`.
//!
//! It is no more than the programs that are solved with it need. Parts are
//! invariant: once a conversion has made the shapes of two types the same,
//! their parts are the same types.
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
    /// One candidate of a name: its parameters are its parts, and its
    /// result is the last of them.
    Sig,
    /// The candidates of a name: each part is a `Sig`.
    Overload,
    /// A call: its first part is an `Overload`, and the rest are the
    /// arguments. It is no type; a class that has it as a lower bound is the
    /// result of the candidate the arguments select.
    Call,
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

    fn is_ref(self) -> bool {
        matches!(self, Ty::Ref | Ty::RefMut)
    }
}

/// How many references a type is looked through, and how deep two types are
/// compared. A graph in which a class is among its own parts has no end to
/// look for.
pub const DEPTH: usize = 16;

pub fn quotient<'a>(view: &mut View<'a, Open>, class: ClassId) -> Option<&'a Known<Ty>> {
    match view.class(class) {
        Class::Quotient(known) => Some(view.known(*known)),
        Class::Set { .. } => None,
    }
}

/// The classes the nodes of `set` name on one side, without the class
/// itself.
pub fn bounds<F>(view: &mut View<'_, Open>, set: &[NodeId], me: ClassId, side: F) -> Vec<ClassId>
where
    F: Fn(&Node) -> &[ClassId],
{
    let mut classes = Vec::new();
    for node in set {
        for class in side(view.node(*node)) {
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

#[derive(PartialEq)]
pub enum Same {
    Yes,
    No,
    /// One of the two, or a part of one, is not known.
    Open,
}

/// Whether two classes are the same type, as far as what is known says.
pub fn same(view: &mut View<'_, Open>, a: ClassId, b: ClassId, depth: usize) -> Same {
    if view.find(a) == view.find(b) {
        return Same::Yes;
    }
    let (Some(a), Some(b)) = (quotient(view, a), quotient(view, b)) else {
        return Same::Open;
    };
    if a.value != b.value || a.parts.len() != b.parts.len() {
        return Same::No;
    }
    if depth == DEPTH {
        return Same::Open;
    }
    let mut all = Same::Yes;
    for (a, b) in a.parts.iter().zip(&b.parts) {
        match same(view, *a, *b, depth + 1) {
            Same::Yes => {}
            Same::No => return Same::No,
            Same::Open => all = Same::Open,
        }
    }
    all
}

/// One way a lower type could fit an upper type.
pub enum Way {
    /// It fits this way, and these classes are then one type.
    Yes(Vec<(ClassId, ClassId)>),
    No,
    /// It reads a class that is not known. The pairs, where there are any,
    /// are what makes it fit if the unknown classes are the types across
    /// from them.
    Open(Option<Vec<(ClassId, ClassId)>>),
}

/// As it is: the upper value is at or above the lower, and the parts are
/// the same types.
pub fn as_it_is(view: &mut View<'_, Open>, lower: &Known<Ty>, upper: &Known<Ty>) -> Way {
    if !lower.value.below(upper.value) || lower.parts.len() != upper.parts.len() {
        return Way::No;
    }
    let pairs: Vec<(ClassId, ClassId)> = lower
        .parts
        .iter()
        .copied()
        .zip(upper.parts.iter().copied())
        .collect();
    let mut open = false;
    for (a, b) in &pairs {
        match same(view, *a, *b, 0) {
            Same::Yes => {}
            Same::No => return Way::No,
            Same::Open => open = true,
        }
    }
    if open {
        Way::Open(Some(pairs))
    } else {
        Way::Yes(pairs)
    }
}

/// Through `as_slice_ref(&Vec<T>) -> &[T]`: the `T` below and the `T` above
/// are then one type.
pub fn cast(view: &mut View<'_, Open>, lower: &Known<Ty>, upper: &Known<Ty>) -> Way {
    if !lower.value.is_ref() || upper.value != Ty::Ref {
        return Way::No;
    }
    let from = quotient(view, lower.parts[0]);
    let to = quotient(view, upper.parts[0]);
    if from.is_some_and(|from| from.value != Ty::Vec) || to.is_some_and(|to| to.value != Ty::Slice)
    {
        return Way::No;
    }
    let (Some(from), Some(to)) = (from, to) else {
        return Way::Open(None);
    };
    Way::Yes(vec![(from.parts[0], to.parts[0])])
}

pub enum Fit {
    /// It fits, and these classes are one type.
    Pairs(Vec<(ClassId, ClassId)>),
    /// It fits in no way.
    Fail,
    /// Which way it fits is not known.
    Open,
}

/// One conversion, tried on one shape of the lower type.
type Conversion = fn(&mut View<'_, Open>, &Known<Ty>, &Known<Ty>) -> Way;

/// How `lower` fits `upper`.
///
/// The ways are: as it is; with references taken off the outside, one at a
/// time, and then as it is; and each of those followed by the cast. They are
/// in that order, which is the order they are preferred in.
///
/// A way is looked at only when the ways before it have not settled the
/// answer, so the classes read are no more than the answer depends on.
pub fn fit(view: &mut View<'_, Open>, lower: &Known<Ty>, upper: &Known<Ty>, stage: Stage) -> Fit {
    // `lower`, and each reference found by taking one reference off the one
    // before. `deeper` says the last of them refers to a class that is not
    // known, which may be a reference too.
    let mut shapes = vec![lower];
    let mut deeper = false;
    loop {
        let shape = shapes[shapes.len() - 1];
        if !shape.value.is_ref() {
            break;
        }
        match quotient(view, shape.parts[0]) {
            Some(inner) if inner.value.is_ref() && shapes.len() < DEPTH => shapes.push(inner),
            Some(_) => break,
            None => {
                deeper = true;
                break;
            }
        }
    }

    let conversions: [Conversion; 2] = [as_it_is, cast];
    let mut live = conversions
        .iter()
        .flat_map(|conversion| shapes.iter().map(move |shape| (conversion, *shape)))
        .map(|(conversion, shape)| conversion(view, shape, upper))
        .filter(|way| !matches!(way, Way::No));

    match stage {
        // It fits in exactly one way, and no way is left that reads a class
        // not yet known: what that way makes the same is the same in every
        // solution.
        Stage::Infer => match (live.next(), live.next()) {
            (None, _) if !deeper => Fit::Fail,
            (Some(Way::Yes(pairs)), None) if !deeper => Fit::Pairs(pairs),
            _ => Fit::Open,
        },
        // The first way that fits, with a class that is not known taken to
        // be the type across from it.
        Stage::Choose => {
            let mut open = deeper;
            for way in live {
                match way {
                    Way::Yes(pairs) | Way::Open(Some(pairs)) => return Fit::Pairs(pairs),
                    Way::Open(None) => open = true,
                    Way::No => {}
                }
            }
            if open { Fit::Open } else { Fit::Fail }
        }
    }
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

/// Whether `class` is an integer literal that nothing has given a type yet.
fn is_literal(view: &mut View<'_, Open>, class: ClassId) -> bool {
    let Class::Set { set, known, .. } = view.class(class) else {
        return false;
    };
    let me = view.find(class);
    let lowers = bounds(view, set, me, |node| &node.lower_bound);
    known.is_empty()
        && !lowers.is_empty()
        && lowers
            .iter()
            .all(|lower| quotient(view, *lower).is_some_and(|known| known.value == Ty::Literal))
}

/// Whether an argument can be handed to a parameter of a candidate. An
/// argument that is not known can, except a literal to a parameter that is
/// no integer.
fn takes(view: &mut View<'_, Open>, arg: ClassId, param: ClassId) -> Same {
    match same(view, arg, param, 0) {
        Same::Open
            if is_literal(view, arg)
                && quotient(view, param)
                    .is_some_and(|param| !matches!(param.value, Ty::U8 | Ty::I32)) =>
        {
            Same::No
        }
        other => other,
    }
}

/// Whether every argument is handed to the parameter of `sig` across from
/// it `by` the given test.
fn takes_all<F>(sig: &Known<Ty>, args: &[ClassId], mut by: F) -> bool
where
    F: FnMut(ClassId, ClassId) -> bool,
{
    let params = &sig.parts[..sig.parts.len() - 1];
    params.len() == args.len() && args.iter().zip(params).all(|(arg, param)| by(*arg, *param))
}

enum Selection<'a> {
    /// The call is of this candidate.
    Sig(&'a Known<Ty>),
    /// No candidate takes the arguments.
    Fail,
    /// More than one candidate may.
    Open,
}

/// The candidate `call` is a call of.
///
/// The candidates are all there are, so a call that only one of them can
/// take is a call of that one in every solution. When more than one can and
/// nothing more can be inferred, a literal among the arguments is taken to
/// be its default, and the call is of the one candidate that takes it so.
fn select<'a>(view: &mut View<'a, Open>, call: &Known<Ty>, stage: Stage) -> Selection<'a> {
    let overload = quotient(view, call.parts[0]).expect("the candidates are written out");
    let args = &call.parts[1..];

    let mut live: Vec<&Known<Ty>> = Vec::new();
    for sig in &overload.parts {
        let sig = quotient(view, *sig).expect("a candidate is written out");
        if takes_all(sig, args, |arg, param| takes(view, arg, param) != Same::No) {
            live.push(sig);
        }
    }
    let chosen: Vec<&Known<Ty>> = match (live.len(), stage) {
        (0, _) => return Selection::Fail,
        (1, _) | (_, Stage::Infer) => live,
        (_, Stage::Choose) => live
            .into_iter()
            .filter(|sig| {
                takes_all(sig, args, |arg, param| {
                    !is_literal(view, arg)
                        || quotient(view, param).is_some_and(|param| param.value == Ty::I32)
                })
            })
            .collect(),
    };
    match chosen.as_slice() {
        [sig] => Selection::Sig(sig),
        _ => Selection::Open,
    }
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
        let (calls, lowers): (Vec<ClassId>, Vec<ClassId>) =
            bounds(view, set, me, |node| &node.lower_bound)
                .into_iter()
                .partition(|lower| {
                    quotient(view, *lower).is_some_and(|known| known.value == Ty::Call)
                });
        let uppers = bounds(view, set, me, |node| &node.upper_bound);

        // A call below the class stands for the result of the candidate it
        // is a call of: the arguments are the parameters of that candidate,
        // and the class is its result.
        let mut pairs: Vec<(ClassId, ClassId)> = Vec::new();
        let mut unselected = false;
        for call in calls {
            let call = quotient(view, call).expect("a call is written out");
            match select(view, call, stage) {
                Selection::Sig(sig) => {
                    let (result, params) =
                        sig.parts.split_last().expect("a candidate has a result");
                    pairs.extend(call.parts[1..].iter().copied().zip(params.iter().copied()));
                    pairs.push((me, *result));
                }
                Selection::Fail => return decided(Ty::Fail, Vec::new()),
                Selection::Open => unselected = true,
            }
        }

        let below: Vec<&Known<Ty>> = lowers
            .iter()
            .filter_map(|class| quotient(view, *class))
            .collect();
        let waiting = unselected || below.len() < lowers.len();

        // The known types merged into the class have to be one type; the
        // known types below have to have a join, at or below that type.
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

        // Whatever the class is merged with or is above has its shape, so
        // their parts are the same types.
        let mut sources = merged
            .iter()
            .copied()
            .chain(below.iter().copied())
            .filter(|known| !known.parts.is_empty());
        let parts = sources
            .next()
            .map(|known| known.parts.clone())
            .unwrap_or_default();
        pairs.extend(
            sources.flat_map(|known| parts.iter().copied().zip(known.parts.iter().copied())),
        );

        if waiting {
            return transfer_or(view, pairs, Outcome::Unknown);
        }

        match value {
            // Nothing below and nothing merged in: the class is whatever is
            // above it, once nothing more can be inferred. With nothing
            // above either, it is a parameter. A class above that has its
            // type is made one with no class, and gives this one nothing.
            None => {
                if stage == Stage::Choose {
                    for upper in &uppers {
                        if quotient(view, *upper).is_none() {
                            pairs.push((me, *upper));
                        }
                    }
                }
                transfer_or(view, pairs, Outcome::Unknown)
            }
            Some(Ty::Never) => decided(Ty::Never, Vec::new()),
            // A literal is the integer type above it, and `i32` when nothing
            // is above it. `Literal` written out is a type like any other:
            // it is what is below a literal.
            Some(Ty::Literal) if fixed.is_none() => {
                for upper in &uppers {
                    match quotient(view, *upper) {
                        Some(known) if matches!(known.value, Ty::U8 | Ty::I32) => {
                            pairs.push((me, *upper));
                        }
                        Some(_) => return decided(Ty::Fail, Vec::new()),
                        None if stage == Stage::Choose => pairs.push((me, *upper)),
                        None => {}
                    }
                }
                let default = if uppers.is_empty() && stage == Stage::Choose {
                    decided(Ty::I32, Vec::new())
                } else {
                    Outcome::Unknown
                };
                transfer_or(view, pairs, default)
            }
            Some(value) => {
                let mine = Known { value, parts };
                let mut open = false;
                for upper in &uppers {
                    // A class above that is not known has this class as its
                    // lower bound, and says for itself whether that fits.
                    let Some(upper) = quotient(view, *upper) else {
                        continue;
                    };
                    match fit(view, &mine, upper, stage) {
                        Fit::Pairs(more) => pairs.extend(more),
                        Fit::Fail => return decided(Ty::Fail, Vec::new()),
                        Fit::Open => open = true,
                    }
                }
                let otherwise = if open {
                    Outcome::Unknown
                } else {
                    decided(mine.value, mine.parts)
                };
                transfer_or(view, pairs, otherwise)
            }
        }
    }
}

// Building a graph.

pub fn ty(store: &mut Store<Open>, value: Ty, parts: &[ClassId]) -> ClassId {
    store.written(value, parts.to_vec())
}

/// The candidates of `add`, written out for one call: `add(u8, u8) -> u8`
/// and `add(i32, i32) -> i32`. A call makes its arguments the parameters of
/// the candidate it is a call of, so each call is given candidates of its
/// own.
pub fn add_candidates(store: &mut Store<Open>) -> ClassId {
    let candidates: Vec<ClassId> = [Ty::U8, Ty::I32]
        .into_iter()
        .map(|int| {
            let positions = [
                ty(store, int, &[]),
                ty(store, int, &[]),
                ty(store, int, &[]),
            ];
            ty(store, Ty::Sig, &positions)
        })
        .collect();
    ty(store, Ty::Overload, &candidates)
}

/// A call of one of `candidates` with `args`. The class returned is the
/// result of the call.
pub fn call(store: &mut Store<Open>, candidates: ClassId, args: &[ClassId]) -> ClassId {
    let mut parts = vec![candidates];
    parts.extend_from_slice(args);
    let call = ty(store, Ty::Call, &parts);
    let result = store.set(Open);
    flow(store, call, result);
    result
}

pub fn is_set(store: &Store<Open>, class: ClassId) -> bool {
    matches!(store[class], Class::Set { .. })
}

/// Whether `class` is still to be decided and holds no known type to be
/// decided from.
fn holds_no_type(store: &Store<Open>, class: ClassId) -> bool {
    matches!(&store[class], Class::Set { known, .. } if known.is_empty())
}

/// A value of type `from` flows into `to`, which is still to be decided:
/// `to` is at least `from`. Both ends are told, so that `from`, if nothing
/// else decides it, can take the type of `to`.
pub fn flow(store: &mut Store<Open>, from: ClassId, to: ClassId) {
    store.node(
        to,
        Node {
            lower_bound: vec![from],
            upper_bound: Vec::new(),
        },
    );
    if holds_no_type(store, from) {
        store.node(
            from,
            Node {
                lower_bound: Vec::new(),
                upper_bound: vec![to],
            },
        );
    }
}

/// An argument of type `arg` is handed to a parameter whose type is written
/// out as `param`. The class returned is the argument at that call: it is
/// what has to fit the parameter.
pub fn pass(store: &mut Store<Open>, arg: ClassId, param: ClassId) -> ClassId {
    let site = store.set(Open);
    store.node(
        site,
        Node {
            lower_bound: vec![arg],
            upper_bound: vec![param],
        },
    );
    if holds_no_type(store, arg) {
        store.node(
            arg,
            Node {
                lower_bound: Vec::new(),
                upper_bound: vec![site],
            },
        );
    }
    site
}

pub fn literal(store: &mut Store<Open>) -> ClassId {
    let bound = ty(store, Ty::Literal, &[]);
    let class = store.set(Open);
    flow(store, bound, class);
    class
}

/// `&[elem]`, as a parameter writes it.
pub fn ref_slice(store: &mut Store<Open>, elem: ClassId) -> ClassId {
    let slice = ty(store, Ty::Slice, &[elem]);
    ty(store, Ty::Ref, &[slice])
}

/// `x` and its element type, for `let x = Vec::new();`.
pub fn new_vec(store: &mut Store<Open>) -> (ClassId, ClassId) {
    let elem = store.set(Open);
    let result = ty(store, Ty::Vec, &[elem]);
    let x = store.set(Open);
    flow(store, result, x);
    (x, elem)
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

//! A graph together with what solving keeps beside it.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::mem;
use std::ops::Index;

use super::graph::{Decision, Graph, Merged};
use super::memo::Memo;
use super::slots::Witness;
use super::{Class, ClassId, Known, KnownId, Part, Value, View};

/// A graph, and what solving keeps beside it.
///
/// A graph is built with [`Store::written`], [`Store::holding`],
/// [`Store::set`] and [`Store::add_below`], and is then solved. Solving merges
/// classes and takes their quotients. It adds the classes that the types it
/// decides have as parts and the graph did not have, and puts classes below
/// the parts the graph did have.
///
/// A class that has its type is never changed: it is given no bound, and
/// it is made one class with no other. What is to be one type with it comes
/// to hold its type, and what is to be below it is put below a class that
/// holds its type.
///
/// A graph that has been solved can be built further and solved again, and
/// is then asked only about what the addition reaches.
///
/// Two things are kept beside the graph, and both are told of every change
/// to a class by the graph itself, which changes none without a witness:
/// which answers are still valid, and which classes have had their bounds
/// changed since classes below one another were last looked for.
///
/// Reading a store records nothing. The type system, while it decides a
/// class, reads through a [`View`] instead.
pub struct Store<V>
where
    V: Value,
{
    graph: Graph<V>,
    memo: Memo<Decision<V>>,
    /// How many times the type system has been asked.
    asked: usize,
    /// The classes that changed and hold bounds, since
    /// [`Store::merge_cycles`]: in no order, some more than once, some no
    /// longer standing for a class. A cycle of lower bounds that was not
    /// there then goes through one of them.
    rebounded: Vec<ClassId>,
    /// How many classes have been gone through in search of classes that
    /// are below one another.
    walked: usize,
}

/// What is told of each change to the graph of a store.
struct Told<'a, D> {
    memo: &'a mut Memo<D>,
    rebounded: &'a mut Vec<ClassId>,
}

impl<D> Witness for Told<'_, D> {
    fn added(&mut self, class: ClassId) {
        self.memo.added(class);
    }

    fn changed(&mut self, class: ClassId, bounded: bool) {
        self.memo.changed(class, bounded);
        if bounded {
            self.rebounded.push(class);
        }
    }
}

impl<V> Default for Store<V>
where
    V: Value,
{
    fn default() -> Self {
        Self {
            graph: Graph::default(),
            memo: Memo::default(),
            asked: 0,
            rebounded: Vec::new(),
            walked: 0,
        }
    }
}

impl<V> Store<V>
where
    V: Value,
{
    /// Adds a class that is written out as a type.
    ///
    /// A type whose parts all have their types is a type with nothing left
    /// to decide, and the class has it from the start. With a part that is
    /// still to be decided, the class holds the type and is asked about like
    /// any other: a class that has it as a hole may make it one class with
    /// another before it is.
    pub fn written(&mut self, value: V::Decided, parts: Vec<ClassId>) -> ClassId {
        let decided = parts
            .iter()
            .all(|part| matches!(self.graph.class(*part), Class::Quotient(_)));
        let known = self.graph.add_known(Known { value, parts });
        let class = if decided {
            Class::Quotient(known)
        } else {
            Class::Set {
                known: vec![known],
                values: Vec::new(),
            }
        };
        let (graph, mut told) = self.changing();
        graph.add(class, &mut told)
    }

    /// Adds a class that holds the type `class` has and is still to be asked
    /// about: `let x: T = e;` puts `e` below such a class and not below `T`,
    /// which is given no bound. Whether what is below fits the type is said
    /// of this class.
    ///
    /// # Panics
    /// `class` does not have its type.
    pub fn holding(&mut self, class: ClassId) -> ClassId {
        let Class::Quotient(known) = *self.graph.class(class) else {
            panic!("{class:?} is still to be decided and has no type to hold");
        };
        let class = Class::Set {
            known: vec![known],
            values: Vec::new(),
        };
        let (graph, mut told) = self.changing();
        graph.add(class, &mut told)
    }

    /// Adds a class whose type is still to be decided, bounded by nothing
    /// yet, and gives it `value`. Its id can be named, as a part or as a
    /// bound, before anything is put below it.
    pub fn set(&mut self, value: V) -> ClassId {
        let class = Class::Set {
            known: Vec::new(),
            values: vec![value],
        };
        let (graph, mut told) = self.changing();
        graph.add(class, &mut told)
    }

    /// Puts `lower` below `class`: the type of `class` is at least that of
    /// `lower`.
    ///
    /// # Panics
    /// `class` has its type, and `lower` is not below it already.
    pub fn add_below(&mut self, class: ClassId, lower: ClassId) {
        let (graph, mut told) = self.changing();
        graph.add_below(class, [lower], &mut told);
    }

    /// The id that stands for the class `class` is in. Two ids are of one
    /// class exactly when this is the same for both.
    pub fn find(&self, class: ClassId) -> ClassId {
        self.graph.root(class)
    }

    /// Every class, once each, by the id that stands for it.
    pub fn classes(&self) -> impl Iterator<Item = ClassId> + '_ {
        self.graph.roots()
    }

    /// How many times the type system has been asked about a class of this
    /// graph.
    pub fn asked(&self) -> usize {
        self.asked
    }

    /// How many classes solving has gone through in search of classes that
    /// are below one another.
    pub fn walked(&self) -> usize {
        self.walked
    }

    /// How many times a class has lost the answers it had.
    #[cfg(test)]
    pub(crate) fn staled(&self) -> usize {
        self.memo.staled()
    }

    /// The graph, to be read for one answer that nothing is remembered of.
    #[cfg(test)]
    pub(crate) fn view(&self) -> View<'_, V> {
        View::new(&self.graph)
    }

    /// Has `ask` asked about every class that has no valid answer and waits
    /// for no class, each once. Returns each with its answer and the classes
    /// the answer read, the class itself among them.
    ///
    /// A class waits for a class that has it as a hole. Every class reads
    /// its holes before any is asked about, so a class finds what it waits
    /// for among its readers, and is asked about once that has changed.
    ///
    /// `ask` reads the graph through the view it is given and through
    /// nothing else, and what it returns holds nothing of the view.
    pub(crate) fn ask_stale<F, R>(
        &mut self,
        mut ask: F,
    ) -> impl Iterator<Item = (ClassId, R, HashSet<ClassId>)>
    where
        F: for<'a> FnMut(ClassId, &mut View<'a, V>) -> R,
    {
        let (graph, asked) = (&self.graph, &mut self.asked);
        let holes = RefCell::new(Holes::new());
        let before = |class| {
            let mut view = View::new(graph);
            let found = view.holes(class);
            holes.borrow_mut().insert(class, found);
            view.into_reads()
        };
        let answers = self.memo.ask_stale(before, |class, readers| {
            match waits(graph, &mut holes.borrow_mut(), class, readers) {
                Some(reads) => (None, reads),
                None => {
                    *asked += 1;
                    let (answer, reads) = answer(graph, class, &mut ask);
                    (Some(answer), reads)
                }
            }
        });
        let asked = |(class, answer, reads): (_, Option<R>, _)| Some((class, answer?, reads));
        answers.into_iter().filter_map(asked)
    }

    /// Has `ask` asked about every class that has a valid answer in
    /// inferring and none at the fixpoint, as [`Store::ask_stale`] does.
    /// `ask` returns the decision its answer is, if it is one to keep for
    /// [`Store::take_held`].
    pub(crate) fn ask_inferred<F>(&mut self, mut ask: F)
    where
        F: for<'a> FnMut(ClassId, &mut View<'a, V>) -> Option<Decision<V>>,
    {
        let (graph, asked) = (&self.graph, &mut self.asked);
        let mut holes = Holes::new();
        self.memo.ask_inferred(
            |class, readers| match waits(graph, &mut holes, class, readers) {
                Some(reads) => (reads, None),
                None => {
                    *asked += 1;
                    let (decision, reads) = answer(graph, class, &mut ask);
                    (reads, decision)
                }
            },
        );
    }

    /// The decisions that were kept, each with its class, whose answers are
    /// still valid.
    pub(crate) fn take_held(&mut self) -> Vec<(ClassId, Decision<V>)> {
        self.memo.take_held()
    }

    /// Makes the classes of `a` and `b` one type, and puts into `changed`
    /// the ids that stood for the classes this changed.
    ///
    /// Two classes that are still to be decided are made one class. A class
    /// that has its type is not changed: a class still to be decided that
    /// is to be one type with it comes to hold that type.
    ///
    /// # Panics
    /// The two are two classes that have their types. Whether those are one
    /// type is for the type system to see, and nothing here makes them so.
    pub(crate) fn make_one(&mut self, a: ClassId, b: ClassId, changed: &mut HashSet<ClassId>) {
        let (a, b) = (self.graph.root(a), self.graph.root(b));
        if a == b {
            return;
        }
        let (graph, mut told) = self.changing();
        let (set, decided) = match (graph.is_root_with_bounds(a), graph.is_root_with_bounds(b)) {
            (true, true) => {
                if let Some(Merged { into, from }) = graph.merge(a, b, &mut told) {
                    changed.extend([into, from]);
                }
                return;
            }
            (true, false) => (a, b),
            (false, true) => (b, a),
            (false, false) => panic!("two classes that have their types are not made one class"),
        };
        if graph.hold(set, decided, &mut told) {
            changed.insert(set);
        }
    }

    /// Makes one class of each group of classes that are below one another
    /// by way of lower bounds, and says whether there was one. Being below
    /// is an order, so such classes are one type whatever the type system
    /// is. After this no two classes that hold bounds are below one another.
    ///
    /// The groups are looked for below the classes that have changed since
    /// this was last done: a cycle that was not there then needs a bound or
    /// a merge that was not there, and so goes through one of them.
    pub(crate) fn merge_cycles(&mut self) -> bool {
        let changed = mem::take(&mut self.rebounded);
        let found = self.graph.below_one_another(&changed);
        self.walked += found.walked;
        let merged = !found.groups.is_empty();
        let mut changed = HashSet::new();
        for group in found.groups {
            for pair in group.windows(2) {
                self.make_one(pair[0], pair[1], &mut changed);
            }
        }
        // The classes these merges changed are on no cycle. Were two of them
        // on one, or one of them and a class below it, they were below one
        // another before, and are one class now.
        self.rebounded.clear();
        merged
    }

    /// Takes the quotient of `class`: what it holds is replaced by the
    /// known type it is decided to.
    ///
    /// Each part is found or added as [`Part`] says. The known type is one
    /// the class holds or is above, where one is of this value and has
    /// exactly these parts; it is a new one otherwise. Finding it goes once
    /// through the known types the class holds and the classes below it.
    pub(crate) fn take_quotient(&mut self, class: ClassId, decision: Decision<V>) {
        let Decision { value, parts } = decision;
        let mut classes = Vec::with_capacity(parts.len());
        for part in parts {
            classes.push(self.part(part));
        }
        let graph = &self.graph;
        let held = graph.held(class).iter().copied();
        let below = graph.below(class).iter();
        let below = below.filter_map(|lower| match graph.class(*lower) {
            Class::Quotient(known) => Some(*known),
            Class::Set { .. } => None,
        });
        let same = held.chain(below).find(|known| {
            graph.known(*known).value == value && self.are_parts_of(&classes, *known)
        });
        let known = match same {
            Some(known) => known,
            None => self.graph.add_known(Known {
                value,
                parts: classes,
            }),
        };
        let (graph, mut told) = self.changing();
        graph.take_quotient(class, known, &mut told);
    }

    /// The class that is the part `part` says: see [`Part`].
    fn part(&mut self, part: Part) -> ClassId {
        if part.one_type.is_empty() {
            return self.above(&part.above);
        }
        let (graph, mut told) = self.changing();
        let standing = graph.standing_for(&part.one_type);
        graph.put_below(part.above, standing, &mut told)
    }

    /// The class above exactly `below`, added now if the graph does not have
    /// it.
    ///
    /// # Panics
    /// `below` is empty.
    fn above(&mut self, below: &[ClassId]) -> ClassId {
        assert!(
            !below.is_empty(),
            "a class is added above at least one class"
        );
        let set = self.graph.set_below(below);
        if let Some(class) = self.graph.above(&set) {
            return class;
        }
        let (graph, mut told) = self.changing();
        graph.add_above(set, &mut told)
    }

    /// Whether `parts` are the parts of `known`, class for class.
    fn are_parts_of(&self, parts: &[ClassId], known: KnownId) -> bool {
        let held = &self.graph.known(known).parts;
        parts.len() == held.len()
            && parts
                .iter()
                .zip(held)
                .all(|(part, held)| self.graph.root(*part) == self.graph.root(*held))
    }

    /// The graph, to be changed, with what is told of each change to it.
    fn changing(&mut self) -> (&mut Graph<V>, Told<'_, Decision<V>>) {
        let told = Told {
            memo: &mut self.memo,
            rebounded: &mut self.rebounded,
        };
        (&mut self.graph, told)
    }

    /// Whether which answers are valid agrees with the graph: a class id
    /// has a state exactly when it stands for a class that holds bounds.
    pub(crate) fn is_coherent(&self) -> bool {
        self.memo
            .is_coherent(self.graph.ids(), |id| self.graph.is_root_with_bounds(id))
    }
}

/// Asks about `class` through a view of `graph`, and returns with the answer
/// the classes it read, each once. The class itself is among them.
fn answer<V, F, R>(graph: &Graph<V>, class: ClassId, ask: &mut F) -> (R, HashSet<ClassId>)
where
    V: Value,
    F: for<'a> FnMut(ClassId, &mut View<'a, V>) -> R,
{
    let mut view = View::new(graph);
    view.find(class);
    let answer = ask(class, &mut view);
    (answer, view.into_reads())
}

/// The holes of the classes looked at while classes are asked about, which
/// the graph does not change during: what [`View::holes`] says of each.
type Holes = HashMap<ClassId, HashSet<ClassId>>;

/// What was read to find that `class`, a representative, waits for one of
/// `readers`: a class that has it as a hole. `None` when it waits for none.
///
/// What was read is the class and that reader. The class is a hole of the
/// reader until the reader changes: the types the reader holds stay with
/// it, and a class below it that has its type keeps that type.
fn waits<V>(
    graph: &Graph<V>,
    holes: &mut Holes,
    class: ClassId,
    readers: &[ClassId],
) -> Option<HashSet<ClassId>>
where
    V: Value,
{
    let has_as_hole = |reader: &ClassId| {
        let holes = holes.entry(*reader);
        let holes = holes.or_insert_with(|| View::new(graph).holes(*reader));
        holes.contains(&class)
    };
    let mut readers = readers.iter().map(|reader| graph.root(*reader));
    let reader = readers.find(has_as_hole)?;
    Some(HashSet::from([reader, class]))
}

impl<V> Index<ClassId> for Store<V>
where
    V: Value,
{
    type Output = Class<V>;

    /// The class `id` is in, whichever of its ids `id` is.
    fn index(&self, id: ClassId) -> &Class<V> {
        self.graph.class(id)
    }
}

impl<V> Index<KnownId> for Store<V>
where
    V: Value,
{
    type Output = Known<V::Decided>;

    fn index(&self, id: KnownId) -> &Known<V::Decided> {
        self.graph.known(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::{Outcome, Stage};

    /// A value that says nothing.
    struct Nothing;

    impl Value for Nothing {
        type Decided = char;
        type Context = ();

        fn decide(_: ClassId, _: &mut View<'_, Nothing>, _: Stage, _: &mut ()) -> Outcome<Nothing> {
            Outcome::Unknown
        }
    }

    /// `r` is written out as a type whose part is `y`. It is above a class
    /// that has its type, whose part is `x`, and above one that is still to
    /// be asked about, whose part is `z`. `other` is above `x`.
    #[test]
    fn a_class_waits_for_a_reader_that_has_it_as_a_hole() {
        let mut store = Store::<Nothing>::default();
        let [x, y, z] = [(); 3].map(|()| store.set(Nothing));
        let decided = store.written('d', vec![x]);
        let part = Part {
            one_type: vec![x],
            above: Vec::new(),
        };
        let decision = Decision {
            value: 'd',
            parts: vec![part],
        };
        store.take_quotient(decided, decision);
        let undecided = store.written('u', vec![z]);
        let r = store.written('r', vec![y]);
        for (class, below) in [(r, decided), (r, undecided), (store.set(Nothing), x)] {
            store.add_below(class, below);
        }
        let other = store.classes().last().expect("it was just added");
        let mut holes = Holes::new();
        let mut waits =
            |class, readers: &[ClassId]| waits(&store.graph, &mut holes, class, readers);

        assert_eq!(waits(x, &[other, r]), Some(HashSet::from([r, x])));
        assert_eq!(waits(y, &[r]), Some(HashSet::from([r, y])));
        assert_eq!(
            waits(x, &[other]),
            None,
            "it is below `other`, and no hole of it"
        );
        assert_eq!(waits(r, &[r, other]), None);
        assert_eq!(
            waits(z, &[r]),
            None,
            "the class it is a part of has no type yet"
        );
        assert_eq!(waits(z, &[undecided]), Some(HashSet::from([undecided, z])));
    }
}

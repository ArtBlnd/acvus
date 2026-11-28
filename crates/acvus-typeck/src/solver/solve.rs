//! Solving a graph: asking the type system about the classes whose answers
//! can have changed, until it has nothing more to say.

use std::collections::HashMap;

use super::graph::{Decision, Merged};
use super::{Class, ClassId, Outcome, Stage, Store, Value, View};

/// Decides every class of `store` that its bounds decide.
///
/// # What is done
///
/// The classes are asked in rounds. In a round every class that is asked is
/// asked about the same graph, and only then are the answers applied, so no
/// answer depends on which class was asked first.
///
/// A round of [`Stage::Infer`] merges every pair it is given, and then takes
/// the quotient of each class that answered with a value, unless a class
/// that answer read was merged in the same round. A value that names classes
/// for parts the class had already puts them below those parts, once the
/// quotients of the round are taken. Such rounds are run until
/// one changes nothing.
///
/// Classes that are below one another by way of lower bounds are then made
/// one class, and inferring goes on from that. Being below is an order, so
/// they are one type whatever the type system is. Each waits for the other,
/// so they are among the classes still to be decided when nothing more can
/// be inferred, which is where they are looked for.
///
/// When there are none, one round of [`Stage::Choose`] is run. If it is
/// given pairs that merge, it merges them and holds the values back, so that
/// taking the type above comes before taking a default; otherwise it takes
/// the quotients. Inferring then starts again from what was chosen, and
/// solving ends when a round of choosing changes nothing either. A class
/// that is still a set then is one its bounds do not decide.
///
/// # What is asked
///
/// An answer is a function of the classes the type system read to give it. So
/// a class is asked only when it is new, or when a class its last answer read
/// has changed since; and then at most twice, once in each stage. The result
/// is the same as asking every class that holds bounds in every round.
///
/// A class changes when it is merged, when its quotient is taken, and when
/// it is given a bound. Let `n` be the classes of the graph once it is
/// solved, `s` of them sets when they were added: the classes it was built
/// with, and the classes solving added. Let `b` be the classes solving puts
/// below parts. There are fewer than `s + 3n + 2b` such changes in solving:
/// fewer than `n` merges, each of which changes two classes; `b` bounds; and
/// fewer than `s + n + b` quotients, because a class that has been
/// quotiented is quotiented again only after it is merged or given a bound.
///
/// Solving adds a class only as a part that [`Parts::Covariant`] names, and
/// there is one such class for each set of classes that were not added. So
/// `n` is bounded by the graph that was built, whether or not a type is
/// among its own parts. For types that are not, a class is added only for a
/// place of a type that is decided from the types below it.
///
/// A class is put below a part only when the part does not hold it, and a
/// part that has its type goes on holding it. So `b` is bounded as well,
/// also where a type is among its own parts: a class that comes round to a
/// part it is below already is not put again.
///
/// [`Parts::Covariant`]: crate::solver::Parts::Covariant
///
/// So the type system is asked at most `2s + 2b + 2c` times, where `c`
/// counts, over all changes, the classes whose answers had read the class
/// that changed. When no class is read by the answers of more than `r`
/// classes, that is fewer than `2s + 2b + 2r(s + 3n + 2b)` asks, which is
/// linear in the graph and in `b` for a bounded `r`. The worst case, a class
/// that every other class reads and that is merged again and again, is
/// quadratic.
///
/// Beyond asking, solving does work in proportion to the classes each
/// answer read and to the classes each change reaches. Classes that are
/// below one another are looked for when nothing more can be inferred, and
/// only below the classes whose bounds have changed since they were last
/// looked for, among the classes that still hold bounds then. A graph whose
/// classes are all decided by inferring is not gone through at all.
pub fn solve<V>(store: &mut Store<V>, context: &mut V::Context)
where
    V: Value,
{
    loop {
        while infer(store, context) {}
        if store.merge_cycles() {
            continue;
        }
        if !choose(store, context) {
            break;
        }
    }
}

/// Asks the type system about `class`, and returns with the answer the
/// classes it read, each once, in the order of their ids. The class itself is
/// among them: an answer about a class depends on that class.
fn ask<V>(
    store: &mut Store<V>,
    context: &mut V::Context,
    class: ClassId,
    stage: Stage,
) -> (Outcome<V>, Vec<ClassId>)
where
    V: Value,
{
    let mut view = View::new(&store.graph);
    view.find(class);
    let outcome = V::decide(class, &mut view, stage, context);
    let reads = view.into_reads();
    store.memo.answered(class, stage, &reads);
    (outcome, reads)
}

/// Merges every pair and returns the classes that were merged, each by the
/// id that stood for it before, in the order of their ids.
fn merge_all<V>(store: &mut Store<V>, pairs: Vec<(ClassId, ClassId)>) -> Vec<ClassId>
where
    V: Value,
{
    let mut merged = Vec::new();
    for (a, b) in pairs {
        if let Some(Merged { into, from }) = store.merge(a, b) {
            merged.push(into);
            merged.push(from);
        }
    }
    merged.sort();
    merged.dedup();
    merged
}

/// One round of inferring over the classes that are stale; says whether the
/// graph changed.
fn infer<V>(store: &mut Store<V>, context: &mut V::Context) -> bool
where
    V: Value,
{
    let mut pairs = Vec::new();
    let mut decided = Vec::new();
    for class in store.memo.take_stale() {
        let (outcome, reads) = ask(store, context, class, Stage::Infer);
        match outcome {
            Outcome::Decided { value, parts } => {
                decided.push((class, Decision::New { value, parts }, reads));
            }
            Outcome::DecidedAs(known) => decided.push((class, Decision::Existing(known), reads)),
            Outcome::Transfer(more) => pairs.extend(more),
            Outcome::Unknown => {}
        }
    }

    // A value is applied only while its answer is valid. Merging is the only
    // change so far in the round, and every value was answered about the
    // same graph, so taking one quotient does not hold back another.
    let merged = merge_all(store, pairs);
    let valid = decided
        .into_iter()
        .filter(|(_, _, reads)| reads.iter().all(|read| merged.binary_search(read).is_err()))
        .map(|(class, decision, _)| (class, decision));
    let changed = take_quotients(store, valid);
    changed || !merged.is_empty()
}

/// Takes the quotient of each class with its decision, and then puts the
/// bounds those left to put. Says whether the graph changed.
///
/// The bounds come last because a class that is given one may be quotiented
/// here too, on an answer that was given without it. Quotiented first, it
/// holds the bound and is asked about it; bounded first, it would let go of
/// the bound with the bounds it was decided from.
fn take_quotients<V, I>(store: &mut Store<V>, decided: I) -> bool
where
    V: Value,
    I: IntoIterator<Item = (ClassId, Decision<V>)>,
{
    let mut changed = false;
    let mut bounds = Vec::new();
    for (class, decision) in decided {
        let taken = store.take_quotient(class, decision);
        changed |= taken.changed;
        bounds.extend(taken.bounds);
    }
    for (lower, part) in bounds {
        changed |= store.put_below(lower, part);
    }
    changed
}

/// One round of choosing, run when no class is stale; says whether the
/// graph changed.
fn choose<V>(store: &mut Store<V>, context: &mut V::Context) -> bool
where
    V: Value,
{
    let mut pairs = Vec::new();
    for class in store.memo.take_inferred() {
        let (outcome, _) = ask(store, context, class, Stage::Choose);
        match outcome {
            Outcome::Decided { value, parts } => {
                store.memo.hold(class, Decision::New { value, parts });
            }
            Outcome::DecidedAs(known) => store.memo.hold(class, Decision::Existing(known)),
            Outcome::Transfer(more) => pairs.extend(more),
            Outcome::Unknown => {}
        }
    }

    if !merge_all(store, pairs).is_empty() {
        return true;
    }

    // A value is held only by a class whose answer is still valid, whichever
    // round it was given in. All of them are taken before any is applied:
    // taking one quotient changes a class the others may have read, and what
    // they answered was answered about the graph as it is now.
    let held = store.memo.take_held();
    take_quotients(store, held)
}

/// The classes that have no finite type: a class that is among its own
/// parts, at any depth, and every class that has such a class among its
/// parts.
///
/// Merging is never undone, so a class that is infinite stays infinite, and
/// looking once, after solving, finds every one.
pub fn infinite<V>(store: &Store<V>) -> Vec<ClassId>
where
    V: Value,
{
    // A class is finite when all its parts are. `left` counts the parts of a
    // class not yet shown finite; a class with none left is finite, and is
    // then taken off the count of every class it is a part of.
    let mut left: HashMap<ClassId, usize> = HashMap::new();
    let mut part_of: HashMap<ClassId, Vec<ClassId>> = HashMap::new();
    let mut finite = Vec::new();
    for class in store.classes() {
        let parts = parts(store, class);
        if parts.is_empty() {
            finite.push(class);
        }
        left.insert(class, parts.len());
        for part in parts {
            part_of.entry(part).or_default().push(class);
        }
    }
    while let Some(class) = finite.pop() {
        for whole in part_of.remove(&class).unwrap_or_default() {
            let left = left.get_mut(&whole).expect("every class was counted");
            *left -= 1;
            if *left == 0 {
                finite.push(whole);
            }
        }
    }
    store.classes().filter(|class| left[class] > 0).collect()
}

/// The parts of `class`, one entry for each time a known type of the class
/// names a part.
fn parts<V>(store: &Store<V>, class: ClassId) -> Vec<ClassId>
where
    V: Value,
{
    let known = match &store[class] {
        Class::Quotient(known) | Class::Decided { known, .. } => std::slice::from_ref(known),
        Class::Set { known, .. } => known.as_slice(),
    };
    known
        .iter()
        .flat_map(|known| &store[*known].parts)
        .map(|part| store.find(*part))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toy::{self, Open, Ty};

    /// Solving, with every undecided class asked in every round and nothing
    /// remembered between rounds. Returns how many times it asked.
    fn solve_asking_every_class(store: &mut Store<Open>) -> usize {
        let mut asked = 0;
        loop {
            if round(store, Stage::Infer, &mut asked) {
                continue;
            }
            if store.merge_cycles() {
                continue;
            }
            if !round(store, Stage::Choose, &mut asked) {
                break;
            }
        }
        asked
    }

    fn round(store: &mut Store<Open>, stage: Stage, asked: &mut usize) -> bool {
        let classes: Vec<ClassId> = store
            .classes()
            .filter(|class| toy::is_set(store, *class))
            .collect();
        let mut pairs = Vec::new();
        let mut decided = Vec::new();
        for class in classes {
            *asked += 1;
            let mut view = View::new(&store.graph);
            let outcome = Open::decide(class, &mut view, stage, &mut ());
            let reads = view.into_reads();
            match outcome {
                Outcome::Decided { value, parts } => {
                    decided.push((class, Decision::New { value, parts }, reads));
                }
                Outcome::DecidedAs(known) => {
                    decided.push((class, Decision::Existing(known), reads));
                }
                Outcome::Transfer(more) => pairs.extend(more),
                Outcome::Unknown => {}
            }
        }
        let merged = merge_all(store, pairs);
        let valid = decided
            .into_iter()
            .filter(|(_, _, reads)| match stage {
                Stage::Infer => reads.iter().all(|read| merged.binary_search(read).is_err()),
                Stage::Choose => merged.is_empty(),
            })
            .map(|(class, decision, _)| (class, decision));
        let changed = take_quotients(store, valid);
        changed || !merged.is_empty()
    }

    /// A sequence of numbers that is the same for the same seed.
    struct Random(usize);

    impl Random {
        fn new(seed: usize) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9).wrapping_add(1))
        }

        fn below(&mut self, bound: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % bound
        }
    }

    /// A graph of a few classes with bounds between them at random, and the
    /// id of every class in it.
    fn random_graph(seed: usize) -> (Store<Open>, Vec<ClassId>) {
        const BARE: [Ty; 4] = [Ty::Never, Ty::Literal, Ty::U8, Ty::I32];
        const WITH_A_PART: [Ty; 5] = [Ty::Ref, Ty::RefMut, Ty::Vec, Ty::Slice, Ty::Option];

        let mut random = Random::new(seed);
        let mut store = Store::default();
        let mut classes = vec![store.set(Open)];
        for _ in 0..3 + random.below(12) {
            let class = match random.below(4) {
                0 => store.set(Open),
                1 => toy::ty(&mut store, BARE[random.below(BARE.len())], &[]),
                _ => {
                    let part = classes[random.below(classes.len())];
                    let value = WITH_A_PART[random.below(WITH_A_PART.len())];
                    toy::ty(&mut store, value, &[part])
                }
            };
            classes.push(class);
        }
        for _ in 0..random.below(2 * classes.len()) {
            let a = classes[random.below(classes.len())];
            let b = classes[random.below(classes.len())];
            if random.below(2) == 0 && toy::is_set(&store, b) {
                toy::flow(&mut store, a, b);
            } else {
                let site = toy::pass(&mut store, a, b);
                classes.push(site);
            }
        }
        (store, classes)
    }

    /// What solving left of one class: the first class it is one with, and,
    /// if it is decided, its value and the first classes its parts are one
    /// with.
    type Solved = (usize, Option<(Ty, Vec<usize>)>);

    fn outcome(store: &Store<Open>, classes: &[ClassId]) -> Vec<Solved> {
        let first = |class: ClassId| {
            let root = store.find(class);
            classes
                .iter()
                .position(|other| store.find(*other) == root)
                .expect("a class is one with itself")
        };
        classes
            .iter()
            .map(|class| {
                let known = match &store[*class] {
                    Class::Quotient(known) | Class::Decided { known, .. } => Some((
                        store[*known].value,
                        store[*known]
                            .parts
                            .iter()
                            .map(|part| first(*part))
                            .collect(),
                    )),
                    Class::Set { .. } => None,
                };
                (first(*class), known)
            })
            .collect()
    }

    #[test]
    fn asking_only_stale_classes_decides_what_asking_every_class_decides() {
        for seed in 0..2000 {
            let (mut remembered, classes) = random_graph(seed);
            let (mut every, _) = random_graph(seed);

            solve(&mut remembered, &mut ());
            let asked_of_every = solve_asking_every_class(&mut every);

            assert_eq!(
                outcome(&remembered, &classes),
                outcome(&every, &classes),
                "seed {seed}",
            );
            assert!(remembered.asked() <= asked_of_every, "seed {seed}");
        }
    }

    #[test]
    fn a_class_is_asked_at_most_twice_for_each_time_it_goes_stale() {
        for seed in 0..2000 {
            let (mut store, _) = random_graph(seed);

            solve(&mut store, &mut ());

            assert!(
                store.asked() <= 2 * store.memo.staled(),
                "seed {seed}: asked {} times for {} times a class went stale",
                store.asked(),
                store.memo.staled(),
            );
        }
    }

    #[test]
    fn solving_a_solved_graph_asks_nothing() {
        for seed in 0..200 {
            let (mut store, _) = random_graph(seed);
            solve(&mut store, &mut ());
            let asked = store.asked();

            solve(&mut store, &mut ());

            assert_eq!(store.asked(), asked, "seed {seed}");
        }
    }
}

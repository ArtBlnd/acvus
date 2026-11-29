//! Solving a graph: asking the type system about the classes whose answers
//! can have changed, until it has nothing more to say.

use std::collections::HashSet;

use super::graph::Decision;
use super::{ClassId, Outcome, Stage, Store, Value};

/// Decides every class of `store` that its bounds decide.
///
/// # Which classes are asked about
///
/// A class waits for each class that holds bounds and has it as a hole: a
/// part of a type that class holds, or that a class below it has. Deciding
/// that class may make the part one class with others. A class is asked
/// about once it waits for none, and so with every bound it will have.
///
/// Classes that wait for one another are not asked about, and stay as they
/// are.
///
/// # What is done
///
/// The classes are asked in rounds. In a round every class that is asked is
/// asked about the same graph, and only then are the answers applied, so no
/// answer depends on which class was asked first.
///
/// A round of [`Stage::Infer`] makes every pair it is given one type, and
/// then takes the quotient of each class that answered with a value, unless
/// a class that answer read was changed by that in the same round. A value
/// that names classes for parts the class had already puts them below those
/// parts. Such rounds are run until one changes nothing.
///
/// Classes that are below one another by way of lower bounds are then made
/// one class, and inferring goes on from that. Being below is an order, so
/// they are one type whatever the type system is. Each waits for the other,
/// so they are among the classes still to be decided when nothing more can
/// be inferred, which is where they are looked for.
///
/// When there are none, the graph is a fixpoint of inferring, and one round
/// of [`Stage::Fixpoint`] is run. If it is given pairs that change the
/// graph, it applies them and holds the values back: a value is applied
/// only in a round whose pairs change nothing. Otherwise it takes the
/// quotients. Inferring then starts again from what was answered, and
/// solving ends when a round at the fixpoint changes nothing either. A
/// class that still holds bounds then is one its bounds do not decide, or
/// one that waits.
///
/// # What is asked
///
/// An answer is a function of the classes that were read to give it. So a
/// class is asked about only when it is new, or when a class its last answer
/// read has changed since; and then at most twice, once in each stage. The
/// result is the same as going through every class that holds bounds in
/// every round.
///
/// A class changes when it is merged, when its quotient is taken, when
/// classes are put below it, and when it comes to hold a type. The first
/// three happen fewer than `3n + p` times in all, for `n` classes in the
/// solved graph and `p` parts of the types that classes hold: there are
/// fewer than `n` merges, each of which changes two classes; the quotient of
/// a class is taken once; and classes are put below a part once, when the
/// class that holds its type is decided. A class comes to hold a type once
/// for each type it is to be one type with.
///
/// A class is added above a set of classes that were not added, and, where
/// classes are put below a part that has its type, to hold that type: once
/// for each such part of each class that is decided.
///
/// The type system is asked at most twice about a class that is added, and
/// twice about a class each time a class its answer had read has changed.
/// The worst case, a class that every other class reads and that is merged
/// again and again, is quadratic.
///
/// Classes that are below one another are looked for only when nothing more
/// can be inferred, below the classes that have changed since they were last
/// looked for. A graph whose classes are all decided by inferring is not
/// gone through at all.
pub fn solve<V>(store: &mut Store<V>, context: &mut V::Context)
where
    V: Value,
{
    loop {
        while infer(store, context) {}
        if store.merge_cycles() {
            continue;
        }
        if !ask_at_fixpoint(store, context) {
            break;
        }
    }
    debug_assert!(
        store.is_coherent(),
        "which answers are valid agrees with the graph"
    );
}

/// Makes each pair one type, and returns the classes that changed, each by
/// the id that stood for it before: see [`Store::make_one`].
fn make_all_one<V>(store: &mut Store<V>, pairs: Vec<(ClassId, ClassId)>) -> HashSet<ClassId>
where
    V: Value,
{
    let mut changed = HashSet::new();
    for (a, b) in pairs {
        store.make_one(a, b, &mut changed);
    }
    changed
}

/// One round of inferring; says whether the graph changed.
fn infer<V>(store: &mut Store<V>, context: &mut V::Context) -> bool
where
    V: Value,
{
    let mut pairs = Vec::new();
    let mut decided = Vec::new();
    let answers = store.ask_stale(|class, view| V::decide(class, view, Stage::Infer, context));
    for (class, outcome, reads) in answers {
        match outcome {
            Outcome::Decided { value, parts } => {
                decided.push((class, Decision { value, parts }, reads));
            }
            Outcome::Transfer(more) => pairs.extend(more),
            Outcome::Unknown => {}
        }
    }

    // A value is applied only while its answer is valid. Making the pairs
    // one type is the only change so far in the round, and every value was
    // answered about the same graph, so taking one quotient does not hold
    // back another.
    let changed = make_all_one(store, pairs);
    let valid = decided
        .into_iter()
        .filter(|(_, _, reads)| reads.is_disjoint(&changed))
        .map(|(class, decision, _)| (class, decision));
    take_quotients(store, valid) || !changed.is_empty()
}

/// Takes the quotient of each class with its decision, and says whether
/// there was one.
fn take_quotients<V, I>(store: &mut Store<V>, decided: I) -> bool
where
    V: Value,
    I: IntoIterator<Item = (ClassId, Decision<V>)>,
{
    let mut taken = false;
    for (class, decision) in decided {
        store.take_quotient(class, decision);
        taken = true;
    }
    taken
}

/// One round of asking at the fixpoint of inferring; says whether the graph
/// changed.
fn ask_at_fixpoint<V>(store: &mut Store<V>, context: &mut V::Context) -> bool
where
    V: Value,
{
    // An answer is pairs, or a value that is kept until it is known that no
    // pair of the round changes the graph.
    let mut pairs = Vec::new();
    store.ask_inferred(
        |class, view| match V::decide(class, view, Stage::Fixpoint, context) {
            Outcome::Decided { value, parts } => Some(Decision { value, parts }),
            Outcome::Transfer(more) => {
                pairs.extend(more);
                None
            }
            Outcome::Unknown => None,
        },
    );
    if !make_all_one(store, pairs).is_empty() {
        return true;
    }

    // A value is held only by a class whose answer is still valid, whichever
    // round it was given in. All of them are taken before any is applied:
    // taking one quotient changes a class the others may have read, and what
    // they answered was answered about the graph as it is now.
    let held = store.take_held();
    take_quotients(store, held)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::Class;
    use crate::toy::{self, Open, Ty};

    /// Solving, with every class that is still to be decided and waits for
    /// none asked in every round, and nothing remembered between rounds.
    /// Returns how many times it asked.
    fn solve_asking_every_class(store: &mut Store<Open>) -> usize {
        let mut asked = 0;
        loop {
            if round(store, Stage::Infer, &mut asked) {
                continue;
            }
            if store.merge_cycles() {
                continue;
            }
            if !round(store, Stage::Fixpoint, &mut asked) {
                break;
            }
        }
        asked
    }

    fn round(store: &mut Store<Open>, stage: Stage, asked: &mut usize) -> bool {
        // A class waits for each class that holds bounds and has it as a
        // hole, which is looked for over the whole graph here.
        let classes: Vec<ClassId> = store
            .classes()
            .filter(|class| toy::is_set(store, *class))
            .collect();
        let holes: HashSet<ClassId> = classes
            .iter()
            .flat_map(|class| store.view().holes(*class))
            .collect();
        let mut pairs = Vec::new();
        let mut decided = Vec::new();
        for class in classes {
            if holes.contains(&class) {
                continue;
            }
            *asked += 1;
            let mut view = store.view();
            let outcome = Open::decide(class, &mut view, stage, &mut ());
            let reads = view.into_reads();
            match outcome {
                Outcome::Decided { value, parts } => {
                    decided.push((class, Decision { value, parts }, reads));
                }
                Outcome::Transfer(more) => pairs.extend(more),
                Outcome::Unknown => {}
            }
        }
        let changed = make_all_one(store, pairs);
        let valid = decided
            .into_iter()
            .filter(|(_, _, reads)| match stage {
                Stage::Infer => reads.is_disjoint(&changed),
                Stage::Fixpoint => changed.is_empty(),
            })
            .map(|(class, decision, _)| (class, decision));
        take_quotients(store, valid) || !changed.is_empty()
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
            if toy::is_set(&store, b) {
                toy::flow(&mut store, a, b);
            }
        }
        (store, classes)
    }

    /// What solving left of one class: the first class it is one with, and
    /// its type, if it is decided.
    type Solved = (usize, Option<Type>);

    /// A type: its value, and for each part its type, or, where the part is
    /// still to be decided, the first class it is one with. Which class a
    /// part is, of several that are that type, is no part of it.
    #[derive(Debug, PartialEq)]
    struct Type(Ty, Vec<Result<Type, usize>>);

    fn outcome(store: &Store<Open>, classes: &[ClassId]) -> Vec<Solved> {
        fn first(store: &Store<Open>, classes: &[ClassId], class: ClassId) -> usize {
            let root = store.find(class);
            let first = classes.iter().position(|other| store.find(*other) == root);
            first.expect("a class is one with itself")
        }
        fn type_of(
            store: &Store<Open>,
            classes: &[ClassId],
            class: ClassId,
        ) -> Result<Type, usize> {
            match &store[class] {
                Class::Quotient(known) => {
                    let parts = store[*known].parts.iter();
                    let parts = parts.map(|part| type_of(store, classes, *part));
                    Ok(Type(store[*known].value, parts.collect()))
                }
                Class::Set { .. } => Err(first(store, classes, class)),
            }
        }
        let solved = |class: &ClassId| {
            let ty = type_of(store, classes, *class).ok();
            (first(store, classes, *class), ty)
        };
        classes.iter().map(solved).collect()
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
                store.asked() <= 2 * store.staled(),
                "seed {seed}: asked {} times for {} times a class went stale",
                store.asked(),
                store.staled(),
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

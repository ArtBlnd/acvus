//! Solving a graph: asking the domain about the classes whose answers can
//! have changed, until it has nothing more to say.

use std::collections::HashMap;
use std::mem;

use acvus_utils::{LocalFactory, LocalVec};

use crate::{Class, ClassId, Domain, Known, Outcome, Stage, Store};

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
/// that answer read was merged in the same round. Such rounds are run until
/// one changes nothing. Then one round of [`Stage::Choose`] is run. If it is
/// given pairs that merge, it merges them and holds the values back, so that
/// taking the type above comes before taking a default; otherwise it takes
/// the quotients. Inferring then starts again from what was chosen, and
/// solving ends when a round of choosing changes nothing either. A class
/// that is still a set then is one its bounds do not decide.
///
/// # What is asked
///
/// An answer is a function of the classes the domain read to give it. So a
/// class is asked only when it is new, or when a class its last answer read
/// has changed since; and then at most twice, once in each stage. The
/// result is the same as asking every undecided class in every round.
///
/// A class changes when it is merged, when its quotient is taken, and when
/// it is given a node. For a graph of `n` classes, `s` of them sets, there
/// are fewer than `s + 3n` such changes in solving: fewer than `n` merges,
/// each of which changes two classes, and fewer than `s + n` quotients,
/// because a class that has been quotiented is a set again only by being
/// merged.
///
/// So the domain is asked at most `2s + 2c` times, where `c` counts, over
/// all changes, the classes whose answers had read the class that changed.
/// When no class is read by the answers of more than `r` classes, that is
/// fewer than `2s + 2r(s + 3n)` asks, which is linear in the graph for a
/// bounded `r`. The worst case, a class that every other class reads and
/// that is merged again and again, is quadratic.
///
/// Beyond asking, solving does work in proportion to the classes each
/// answer read and to the classes each change reaches. It looks at no class
/// it does not ask about, so solving a graph again after adding to it costs
/// what the addition reaches.
pub fn solve<D>(store: &mut Store<D>)
where
    D: Domain,
{
    loop {
        while infer(store) {}
        if !choose(store) {
            break;
        }
    }
}

/// What solving remembers of a graph between asks.
pub(crate) struct Progress<D> {
    marks: LocalVec<ClassId, Mark<D>>,
    /// The ids whose `stale` is set: classes to be asked in the next round
    /// of inferring.
    stale: Vec<ClassId>,
    /// Classes that a round of inferring left as they were, and that have
    /// not been asked to choose since.
    unchosen: Vec<ClassId>,
    /// Classes whose `choice` is a value that was held back.
    held: Vec<ClassId>,
    pub(crate) asked: usize,
    /// How many times a class has gone from settled to stale.
    #[cfg(test)]
    staled: usize,
}

/// What solving remembers of one class id.
struct Mark<D> {
    /// The classes whose answers read this one, each by its representative
    /// when it was asked. A class is listed once for each answer since this
    /// class last changed.
    readers: Vec<ClassId>,
    /// A class this one's last answer read has changed, or this class is
    /// new, and it has not been asked since.
    stale: bool,
    choice: Choice<D>,
}

/// What a class has answered in [`Stage::Choose`] since it was last stale.
enum Choice<D> {
    Unasked,
    /// Nothing that is still to be applied.
    Asked,
    /// A value, held back because the round it was given in merged classes.
    Held(Known<D>),
}

impl<D> Default for Progress<D> {
    fn default() -> Self {
        Self {
            marks: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            stale: Vec::new(),
            unchosen: Vec::new(),
            held: Vec::new(),
            asked: 0,
            #[cfg(test)]
            staled: 0,
        }
    }
}

impl<D> Progress<D> {
    /// Makes room for a class; the id is the one the store gives the class.
    pub(crate) fn add(&mut self) -> ClassId {
        self.marks.push(Mark {
            readers: Vec::new(),
            stale: false,
            choice: Choice::Unasked,
        })
    }

    /// `class`, a representative, has to be asked again: whatever it
    /// answered was answered about a graph that has changed.
    pub(crate) fn touch(&mut self, class: ClassId) {
        let mark = &mut self.marks[class];
        mark.choice = Choice::Unasked;
        if !mark.stale {
            mark.stale = true;
            self.stale.push(class);
            #[cfg(test)]
            {
                self.staled += 1;
            }
        }
    }

    /// The classes whose answers read `class`, which are no longer listed.
    pub(crate) fn take_readers(&mut self, class: ClassId) -> Vec<ClassId> {
        mem::take(&mut self.marks[class].readers)
    }
}

/// Asks about `class` and lists it with every class the answer read.
fn ask<D>(store: &mut Store<D>, class: ClassId, stage: Stage) -> (Outcome<D>, Vec<ClassId>)
where
    D: Domain,
{
    let (outcome, reads) = store.recorded(|| D::decide(class, store, stage));
    store.progress.asked += 1;
    for read in &reads {
        store.progress.marks[*read].readers.push(class);
    }
    (outcome, reads)
}

/// Merges every pair and returns the classes that were merged, each by the
/// id that stood for it before, in the order of their ids.
fn merge_all<D>(store: &mut Store<D>, pairs: Vec<(ClassId, ClassId)>) -> Vec<ClassId> {
    let mut merged = Vec::new();
    for (a, b) in pairs {
        let (a, b) = (store.root(a), store.root(b));
        if store.merge(a, b) {
            merged.push(a);
            merged.push(b);
        }
    }
    merged.sort();
    merged.dedup();
    merged
}

fn is_set<D>(store: &Store<D>, class: ClassId) -> bool {
    matches!(store.class(class), Class::Set { .. })
}

/// One round of inferring over the classes that are stale; says whether the
/// graph changed.
fn infer<D>(store: &mut Store<D>) -> bool
where
    D: Domain,
{
    let mut classes = Vec::new();
    for id in mem::take(&mut store.progress.stale) {
        store.progress.marks[id].stale = false;
        let class = store.root(id);
        if is_set(store, class) {
            classes.push(class);
        }
    }
    classes.sort();
    classes.dedup();

    let mut pairs = Vec::new();
    let mut decided = Vec::new();
    for class in &classes {
        let (outcome, reads) = ask(store, *class, Stage::Infer);
        match outcome {
            Outcome::Decided(known) => decided.push((*class, known, reads)),
            Outcome::Transfer(more) => pairs.extend(more),
            Outcome::Unknown => {}
        }
    }

    let merged = merge_all(store, pairs);
    let mut changed = !merged.is_empty();
    for (class, known, reads) in decided {
        if reads.iter().all(|read| merged.binary_search(read).is_err()) {
            store.take_quotient(class, known);
            changed = true;
        }
    }

    for class in classes {
        if store.root(class) == class && is_set(store, class) && !store.progress.marks[class].stale
        {
            store.progress.unchosen.push(class);
        }
    }
    changed
}

/// One round of choosing, run when no class is stale; says whether the
/// graph changed.
fn choose<D>(store: &mut Store<D>) -> bool
where
    D: Domain,
{
    let mut classes: Vec<ClassId> = mem::take(&mut store.progress.unchosen)
        .into_iter()
        .filter(|class| {
            store.root(*class) == *class
                && is_set(store, *class)
                && matches!(store.progress.marks[*class].choice, Choice::Unasked)
        })
        .collect();
    classes.sort();
    classes.dedup();

    let mut pairs = Vec::new();
    for class in classes {
        let (outcome, _) = ask(store, class, Stage::Choose);
        store.progress.marks[class].choice = match outcome {
            Outcome::Decided(known) => {
                store.progress.held.push(class);
                Choice::Held(known)
            }
            Outcome::Transfer(more) => {
                pairs.extend(more);
                Choice::Asked
            }
            Outcome::Unknown => Choice::Asked,
        };
    }

    if !merge_all(store, pairs).is_empty() {
        return true;
    }

    // A value is still held only by a class that nothing has touched since
    // it answered; an id that has been merged away may hold one too, and is
    // passed over. The values are gathered before any is applied: taking one
    // quotient touches the classes that read it, and what those answered was
    // answered about the same graph and is applied with it.
    let mut decided = Vec::new();
    for class in mem::take(&mut store.progress.held) {
        let stands = store.root(class) == class;
        let choice = &mut store.progress.marks[class].choice;
        match mem::replace(choice, Choice::Asked) {
            Choice::Held(known) if stands => decided.push((class, known)),
            Choice::Held(_) => {}
            other => *choice = other,
        }
    }
    let changed = !decided.is_empty();
    for (class, known) in decided {
        store.take_quotient(class, known);
    }
    changed
}

/// The classes that have no finite type: a class that is among its own
/// parts, at any depth, and every class that has such a class among its
/// parts.
///
/// Merging is never undone, so a class that is infinite stays infinite, and
/// looking once, after solving, finds every one.
pub fn infinite<D>(store: &Store<D>) -> Vec<ClassId> {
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
fn parts<D>(store: &Store<D>, class: ClassId) -> Vec<ClassId> {
    let known = match store.class(class) {
        Class::Quotient(known) => std::slice::from_ref(known),
        Class::Set { known, .. } => known.as_slice(),
    };
    known
        .iter()
        .flat_map(|known| &known.parts)
        .map(|part| store.root(*part))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::toy::{self, Ty};

    /// Solving, with every undecided class asked in every round and nothing
    /// remembered between rounds. Returns how many times it asked.
    fn solve_asking_every_class(store: &mut Store<Ty>) -> usize {
        let mut asked = 0;
        loop {
            if round(store, Stage::Infer, &mut asked) {
                continue;
            }
            if !round(store, Stage::Choose, &mut asked) {
                break;
            }
        }
        asked
    }

    fn round(store: &mut Store<Ty>, stage: Stage, asked: &mut usize) -> bool {
        let classes: Vec<ClassId> = store
            .classes()
            .filter(|class| is_set(store, *class))
            .collect();
        let mut pairs = Vec::new();
        let mut decided = Vec::new();
        for class in classes {
            *asked += 1;
            let (outcome, reads) = store.recorded(|| Ty::decide(class, store, stage));
            match outcome {
                Outcome::Decided(known) => decided.push((class, known, reads)),
                Outcome::Transfer(more) => pairs.extend(more),
                Outcome::Unknown => {}
            }
        }
        let merged = merge_all(store, pairs);
        let mut changed = !merged.is_empty();
        for (class, known, reads) in decided {
            let apply = match stage {
                Stage::Infer => reads.iter().all(|read| merged.binary_search(read).is_err()),
                Stage::Choose => merged.is_empty(),
            };
            if apply {
                store.take_quotient(class, known);
                changed = true;
            }
        }
        changed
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
    fn random_graph(seed: usize) -> (Store<Ty>, Vec<ClassId>) {
        const BARE: [Ty; 4] = [Ty::Never, Ty::Literal, Ty::U8, Ty::I32];
        const WITH_A_PART: [Ty; 5] = [Ty::Ref, Ty::RefMut, Ty::Vec, Ty::Slice, Ty::Option];

        let mut random = Random::new(seed);
        let mut store = Store::default();
        let mut classes = vec![store.set()];
        for _ in 0..3 + random.below(12) {
            let class = match random.below(4) {
                0 => store.set(),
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

    fn outcome(store: &Store<Ty>, classes: &[ClassId]) -> Vec<Solved> {
        let first = |class: ClassId| {
            let root = store.root(class);
            classes
                .iter()
                .position(|other| store.root(*other) == root)
                .expect("a class is one with itself")
        };
        classes
            .iter()
            .map(|class| {
                let known = match store.class(*class) {
                    Class::Quotient(known) => Some((
                        known.value,
                        known.parts.iter().map(|part| first(*part)).collect(),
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

            solve(&mut remembered);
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

            solve(&mut store);

            assert!(
                store.asked() <= 2 * store.progress.staled,
                "seed {seed}: asked {} times for {} times a class went stale",
                store.asked(),
                store.progress.staled,
            );
        }
    }

    #[test]
    fn solving_a_solved_graph_asks_nothing() {
        for seed in 0..200 {
            let (mut store, _) = random_graph(seed);
            solve(&mut store);
            let asked = store.asked();

            solve(&mut store);

            assert_eq!(store.asked(), asked, "seed {seed}");
        }
    }
}

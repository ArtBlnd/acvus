//! Which answers are still valid.
//!
//! An *answer* is what was said of a class in one stage, with the classes
//! that were read to say so. It is *valid* while none of those classes has
//! changed: the same would be said again, so the class need not be asked
//! about. That is all a memo is for: knowing which classes are to be asked
//! about.
//!
//! It holds no answer but one that is kept for later, and nothing of what a
//! type is. Going through every class in every round, without it, reaches
//! the same graph. And it never looks at the graph: it is told what happens
//! to it.

use std::collections::HashSet;
use std::mem;

use acvus_utils::{LocalFactory, LocalVec};

use super::ClassId;

/// How far a class that holds bounds has been asked.
///
/// Every state but `Stale` names answers that are valid, so a change to a
/// class takes every class that read it back to `Stale`. A state is left in
/// these ways and in no other:
///
/// | from | by | to |
/// |---|---|---|
/// | any, or none | [`Memo::changed`], of a class that holds bounds | `Stale` |
/// | any | [`Memo::changed`], of a class that holds none | none |
/// | any | [`Memo::changed`], of a class its answer read | `Stale` |
/// | `Stale` | [`Memo::ask_stale`] | `Inferred` |
/// | `Inferred` | [`Memo::ask_inferred`] | `AskedAtFixpoint`, or `Held` |
/// | `Held` | [`Memo::take_held`] | `AskedAtFixpoint` |
enum State<D> {
    /// The class has no valid answer.
    Stale,
    /// The class has a valid answer in inferring.
    Inferred,
    /// The class has, beside that, a valid answer at the fixpoint of
    /// inferring.
    AskedAtFixpoint,
    /// The same, and the answer at the fixpoint was this decision, which is
    /// kept here until it is taken.
    Held(D),
}

/// What is remembered of one class id.
struct Mark<D> {
    /// The classes whose answers read this one, each by the id that stood
    /// for it when it was asked.
    readers: Vec<ClassId>,
    /// `Some` only while the id is the representative of a class that holds
    /// bounds.
    state: Option<State<D>>,
}

/// Which answers are still valid. `D` is a decision that is kept for later,
/// which a memo holds and never looks at.
///
/// # What it is told
///
/// That a class id was added ([`Memo::added`]) and that a class is no
/// longer what it was ([`Memo::changed`]): once for each, by whoever is the
/// [`Witness`](super::slots::Witness) of the graph.
///
/// # What it is asked
///
/// To have every class asked that is to be asked, in inferring
/// ([`Memo::ask_stale`]) and at the fixpoint of inferring
/// ([`Memo::ask_inferred`]), and for the decisions that were kept
/// ([`Memo::take_held`]). A class is taken to be asked and what its answer
/// read is recorded in the one call, so no class is taken that is not
/// asked, and nothing is told of a change meanwhile. What else an answer is
/// passes through unlooked at.
///
/// # What holds
///
/// Between any two of those, as [`Memo::is_coherent`] says again:
///
/// - **States.** An id has a state exactly when it is the representative of
///   a class that holds bounds, by what [`Memo::changed`] was last told of
///   it.
/// - **Lists.** Every id in a state is in the list of that state. A list
///   may hold more than that, and an id more than once; an id is put on a
///   list once for each time it enters the state.
///
/// And one thing it cannot say again, having only the readers of a class
/// and not what an answer read:
///
/// - **Readers.** If a valid answer of a class read `r`, the class is among
///   the readers of `r`. The readers of `r` may hold more than that: a class
///   whose answer has been replaced, an id that stands for no class any
///   more. What more they hold costs an ask that was not needed, and never
///   an answer that is out of date.
///
/// What a memo cannot see is whether an answer that is not kept is put into
/// the graph before any class is asked again. That is for whoever asks.
pub(crate) struct Memo<D> {
    marks: LocalVec<ClassId, Mark<D>>,
    stale: Vec<ClassId>,
    inferred: Vec<ClassId>,
    held: Vec<ClassId>,
    /// How many times a class has entered `Stale`.
    #[cfg(test)]
    staled: usize,
}

impl<D> Default for Memo<D> {
    fn default() -> Self {
        Self {
            marks: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            stale: Vec::new(),
            inferred: Vec::new(),
            held: Vec::new(),
            #[cfg(test)]
            staled: 0,
        }
    }
}

impl<D> Memo<D> {
    /// The class id `class` was added. It has no state.
    ///
    /// # Panics
    /// In a debug build, when `class` is not the id after the last one that
    /// was added.
    pub(crate) fn added(&mut self, class: ClassId) {
        let mark = self.marks.push(Mark {
            readers: Vec::new(),
            state: None,
        });
        debug_assert_eq!(
            class, mark,
            "a class and what is remembered of it share an id"
        );
    }

    /// `class`, which was or is the representative of a class, is no longer
    /// what it was. `bounded` says whether it now stands for a class that
    /// holds bounds.
    ///
    /// Every answer that read it is no longer valid. The class itself is
    /// `Stale` if it is `bounded`, and has no state otherwise.
    pub(crate) fn changed(&mut self, class: ClassId, bounded: bool) {
        for reader in mem::take(&mut self.marks[class].readers) {
            // An id without a state stands for no class that holds bounds:
            // nothing is asked of it. If it was merged away, the class it
            // went into was told of the merge.
            if self.marks[reader].state.is_some() {
                self.enter_stale(reader);
            }
        }
        if bounded {
            self.enter_stale(class);
        } else {
            self.marks[class].state = None;
        }
    }

    fn enter_stale(&mut self, class: ClassId) {
        let state = &mut self.marks[class].state;
        if !matches!(state, Some(State::Stale)) {
            *state = Some(State::Stale);
            self.stale.push(class);
            #[cfg(test)]
            {
                self.staled += 1;
            }
        }
    }

    /// Has `ask` asked about every class that is `Stale`, each once, and
    /// returns each with its answer and what the answer read. The class is
    /// `Inferred`.
    ///
    /// Each class is first recorded as reading what `before` returns for it,
    /// so that what one of them reads of another is among that class's
    /// readers whichever is asked about first. `ask` is given the class and
    /// its readers.
    pub(crate) fn ask_stale<B, F, R>(
        &mut self,
        mut before: B,
        mut ask: F,
    ) -> Vec<(ClassId, R, Vec<ClassId>)>
    where
        B: FnMut(ClassId) -> Vec<ClassId>,
        F: FnMut(ClassId, &[ClassId]) -> (R, Vec<ClassId>),
    {
        let marks = &self.marks;
        let stale = in_state(mem::take(&mut self.stale), |class| {
            matches!(marks[class].state, Some(State::Stale))
        });
        for class in &stale {
            let reads = before(*class);
            self.read(*class, &reads);
        }
        let mut answers = Vec::with_capacity(stale.len());
        for class in stale {
            let (answer, reads) = ask(class, &self.marks[class].readers);
            self.read(class, &reads);
            self.marks[class].state = Some(State::Inferred);
            self.inferred.push(class);
            answers.push((class, answer, reads));
        }
        answers
    }

    /// Has `ask` asked about every class that is `Inferred`, each once.
    /// `ask` is given the class and its readers, and
    /// returns with its answer the classes the answer read, and the decision
    /// the answer is, if it is one to keep for later: the class is then
    /// `Held`, and `AskedAtFixpoint` otherwise. Returns the answers.
    pub(crate) fn ask_inferred<F, R>(&mut self, mut ask: F) -> Vec<R>
    where
        F: FnMut(ClassId, &[ClassId]) -> (R, Vec<ClassId>, Option<D>),
    {
        let marks = &self.marks;
        let inferred = in_state(mem::take(&mut self.inferred), |class| {
            matches!(marks[class].state, Some(State::Inferred))
        });
        let mut answers = Vec::with_capacity(inferred.len());
        for class in inferred {
            let (answer, reads, decision) = ask(class, &self.marks[class].readers);
            self.read(class, &reads);
            self.marks[class].state = Some(match decision {
                Some(decision) => {
                    self.held.push(class);
                    State::Held(decision)
                }
                None => State::AskedAtFixpoint,
            });
            answers.push(answer);
        }
        answers
    }

    /// The answer of `class` read `reads`.
    fn read(&mut self, class: ClassId, reads: &[ClassId]) {
        for read in reads {
            self.marks[*read].readers.push(class);
        }
    }

    /// The classes that are `Held`, each with its decision. They are
    /// `AskedAtFixpoint` from here.
    pub(crate) fn take_held(&mut self) -> Vec<(ClassId, D)> {
        let mut held = Vec::new();
        for class in mem::take(&mut self.held) {
            let state = &mut self.marks[class].state;
            match state.take() {
                Some(State::Held(decision)) => {
                    *state = Some(State::AskedAtFixpoint);
                    held.push((class, decision));
                }
                other => *state = other,
            }
        }
        held
    }

    #[cfg(test)]
    pub(crate) fn staled(&self) -> usize {
        self.staled
    }

    /// Whether the states and the lists are what [`Memo`] says they are,
    /// for the class ids `ids`, of which `bounded` says which stand for a
    /// class that holds bounds.
    pub(crate) fn is_coherent<F>(&self, ids: &[ClassId], bounded: F) -> bool
    where
        F: Fn(ClassId) -> bool,
    {
        let [stale, inferred, held] = [&self.stale, &self.inferred, &self.held]
            .map(|list| -> HashSet<ClassId> { list.iter().copied().collect() });
        ids.iter().all(|id| {
            let state = &self.marks[*id].state;
            let listed = match state {
                None | Some(State::AskedAtFixpoint) => true,
                Some(State::Stale) => stale.contains(id),
                Some(State::Inferred) => inferred.contains(id),
                Some(State::Held(_)) => held.contains(id),
            };
            listed && state.is_some() == bounded(*id)
        })
    }
}

/// The ids of `list` that `is_in_state`, each once.
fn in_state<F>(mut list: Vec<ClassId>, is_in_state: F) -> Vec<ClassId>
where
    F: Fn(ClassId) -> bool,
{
    let mut seen = HashSet::new();
    list.retain(|class| is_in_state(*class) && seen.insert(*class));
    list
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A memo of `classes` class ids, each told as a new class that holds
    /// bounds.
    fn memo(classes: usize) -> (Memo<char>, Vec<ClassId>) {
        let mut memo = Memo::default();
        let mut factory = LocalFactory::<ClassId>::new();
        let ids: Vec<ClassId> = (0..classes).map(|_| factory.next()).collect();
        for id in &ids {
            memo.added(*id);
            memo.changed(*id, true);
        }
        (memo, ids)
    }

    /// The classes `ask_stale` asks, when each answer reads the class
    /// itself and what `also` names for it.
    fn ask_stale(memo: &mut Memo<char>, also: &[(ClassId, ClassId)]) -> Vec<ClassId> {
        let before = |_| Vec::new();
        let asked = memo.ask_stale(before, |class, _| {
            let mut reads = vec![class];
            reads.extend(
                also.iter()
                    .filter(|(by, _)| *by == class)
                    .map(|(_, read)| *read),
            );
            ((), reads)
        });
        asked.into_iter().map(|(class, (), _)| class).collect()
    }

    /// Whether `asked` are `classes`, each once, in any order.
    fn are(asked: &[ClassId], classes: &[ClassId]) -> bool {
        asked.len() == classes.len() && classes.iter().all(|class| asked.contains(class))
    }

    /// The classes `ask_inferred` asks, when each answer reads the class
    /// itself and is the decision `decide` names for it, if it names one.
    fn ask_inferred(memo: &mut Memo<char>, decide: &[(ClassId, char)]) -> Vec<ClassId> {
        memo.ask_inferred(|class, _| {
            let decision = decide
                .iter()
                .find(|(of, _)| *of == class)
                .map(|(_, to)| *to);
            (class, vec![class], decision)
        })
    }

    #[test]
    fn a_class_is_asked_once_in_each_stage_and_then_no_more() {
        let (mut memo, ids) = memo(2);
        let [a, b] = ids[..] else { unreachable!() };

        assert!(are(&ask_stale(&mut memo, &[]), &[a, b]));
        assert!(ask_stale(&mut memo, &[]).is_empty());
        assert!(memo.is_coherent(&ids, |_| true));

        assert!(are(&ask_inferred(&mut memo, &[]), &[a, b]));
        assert!(ask_inferred(&mut memo, &[]).is_empty());
        assert!(ask_stale(&mut memo, &[]).is_empty());
        assert!(memo.is_coherent(&ids, |_| true));
    }

    #[test]
    fn a_change_to_a_class_takes_the_classes_that_read_it_back_to_stale() {
        let (mut memo, ids) = memo(3);
        let [a, b, c] = ids[..] else { unreachable!() };
        ask_stale(&mut memo, &[(b, a)]);

        memo.changed(a, true);

        assert!(memo.is_coherent(&ids, |_| true));
        assert!(are(&ask_stale(&mut memo, &[(b, a)]), &[a, b]));
        assert!(are(&ask_inferred(&mut memo, &[]), &[a, b, c]));
    }

    #[test]
    fn a_class_that_holds_no_bounds_has_no_state_and_is_not_asked() {
        let (mut memo, ids) = memo(2);
        let [a, b] = ids[..] else { unreachable!() };
        ask_stale(&mut memo, &[(b, a)]);

        // `a` is quotiented: it holds no bounds, and `b` read it.
        memo.changed(a, false);

        assert!(memo.is_coherent(&ids, |id| id == b));
        assert!(!memo.is_coherent(&ids, |_| true));
        assert_eq!(ask_stale(&mut memo, &[(b, a)]), [b]);
        assert_eq!(ask_inferred(&mut memo, &[]), [b]);

        // `b` changes again, and `a` is asked nothing.
        memo.changed(b, true);
        assert_eq!(ask_stale(&mut memo, &[]), [b]);
    }

    #[test]
    fn a_class_that_went_stale_more_than_once_before_it_is_asked_is_asked_once() {
        let (mut memo, ids) = memo(1);
        let [a] = ids[..] else { unreachable!() };

        // `a` is told of twice, before it is asked.
        memo.changed(a, false);
        memo.changed(a, true);

        assert!(memo.is_coherent(&ids, |_| true));
        assert_eq!(ask_stale(&mut memo, &[]), [a]);
    }

    #[test]
    fn what_a_class_reads_before_any_is_asked_is_among_the_readers_the_other_is_asked_with() {
        let (mut memo, ids) = memo(2);
        let [a, b] = ids[..] else { unreachable!() };

        // `b` reads `a` before, whichever of the two is asked about first.
        let before = |class| if class == b { vec![a] } else { Vec::new() };
        let asked = memo.ask_stale(before, |class, readers| (readers.to_vec(), vec![class]));

        let readers_of = |class| {
            asked
                .iter()
                .find(|(asked, _, _)| *asked == class)
                .map(|(_, readers, _)| readers.clone())
        };
        assert_eq!(readers_of(a), Some(vec![b]));
        assert_eq!(readers_of(b), Some(Vec::new()));

        // What was read before is read: a change to `a` takes `b` back.
        memo.changed(a, true);
        assert!(are(&ask_stale(&mut memo, &[]), &[a, b]));
    }

    #[test]
    fn a_decision_that_is_held_is_taken_once_unless_its_answer_is_valid_no_more() {
        let (mut memo, ids) = memo(3);
        let [a, b, c] = ids[..] else { unreachable!() };
        ask_stale(&mut memo, &[(b, c)]);
        assert!(are(
            &ask_inferred(&mut memo, &[(a, 'a'), (b, 'b')]),
            &[a, b, c]
        ));
        assert!(memo.is_coherent(&ids, |_| true));

        // `b` read `c`, which changes before the decisions are taken.
        memo.changed(c, true);

        assert!(memo.is_coherent(&ids, |_| true));
        assert_eq!(memo.take_held(), [(a, 'a')]);
        assert!(memo.take_held().is_empty());
        assert!(are(&ask_stale(&mut memo, &[]), &[b, c]));
    }
}

//! What solving remembers of a graph between asks: which answers are still
//! good, and whose answer read which class.

use std::mem;

use acvus_utils::{LocalFactory, LocalVec};

use super::graph::{Decision, Graph};
use super::{ClassId, Stage, Value};

/// How far a class that holds bounds has been asked.
///
/// An *answer* is what the type system said of the class in one stage, with
/// the classes it read to say so. An answer is *valid* while none of those
/// classes has changed: the type system would say the same again. An answer
/// is *applied* when the graph holds what it said: always, for an answer that
/// said nothing; when every pair is one class, for an answer of pairs; when
/// the class is decided to it, for an answer of a value.
///
/// Every state but `Stale` names answers that are valid, so a change to a
/// class takes every class that read it back to `Stale`.
enum State<V>
where
    V: Value,
{
    /// The class has no valid answer. It is asked in the next round of
    /// [`Stage::Infer`].
    Stale,
    /// The class has a valid answer in [`Stage::Infer`], which is applied.
    /// It is asked in the next round of [`Stage::Choose`].
    Inferred,
    /// The class has, beside that, a valid answer in [`Stage::Choose`],
    /// which is applied. It is asked nothing more.
    Chosen,
    /// The class has, beside its answer in [`Stage::Infer`], a valid answer
    /// of this type in [`Stage::Choose`], which is not applied yet.
    Held(Decision<V>),
}

/// What is remembered of one class id.
struct Mark<V>
where
    V: Value,
{
    /// The classes whose answers read this one, each by the id that stood
    /// for it when it was asked.
    readers: Vec<ClassId>,
    /// `Some` only while the id is the representative of a class that holds
    /// bounds.
    state: Option<State<V>>,
}

/// What solving remembers of a graph between asks.
///
/// Three things hold whenever the graph is not in the middle of a round:
///
/// - **States.** An id has a state exactly when it is the representative of
///   a class that holds bounds, and the state says what [`State`] says of
///   it.
/// - **Readers.** If a valid answer of a class read `r`, the class is among
///   the readers of `r`. The readers of `r` may hold more than that: a class
///   whose answer has been replaced, an id that stands for no class any
///   more.
/// - **Lists.** Every id in a state is in the list of that state. A list
///   may hold more than that, and an id more than once; an id is put on a
///   list once for each time it enters the state.
///
/// A change is told with [`Memo::changed`], and that is the only way a
/// class goes back to `Stale`.
pub(crate) struct Memo<V>
where
    V: Value,
{
    marks: LocalVec<ClassId, Mark<V>>,
    stale: Vec<ClassId>,
    inferred: Vec<ClassId>,
    held: Vec<ClassId>,
    /// The classes that hold bounds and have changed since
    /// [`Memo::take_rebounded`]. A cycle of lower bounds that was not there
    /// then goes through one of them.
    rebounded: Vec<ClassId>,
    /// How many times the type system has been asked.
    asked: usize,
    /// How many classes have been gone through in search of cycles of lower
    /// bounds.
    walked: usize,
    /// How many times a class has entered `Stale`.
    #[cfg(test)]
    staled: usize,
}

impl<V> Default for Memo<V>
where
    V: Value,
{
    fn default() -> Self {
        Self {
            marks: LocalFactory::new()
                .build_vec(|| unreachable!("the factory has allocated no id")),
            stale: Vec::new(),
            inferred: Vec::new(),
            held: Vec::new(),
            rebounded: Vec::new(),
            asked: 0,
            walked: 0,
            #[cfg(test)]
            staled: 0,
        }
    }
}

impl<V> Memo<V>
where
    V: Value,
{
    /// Makes room for a class id, with no state. The id returned is the
    /// next one of the graph, when one is added here for each class added
    /// there.
    pub(crate) fn add(&mut self) -> ClassId {
        self.marks.push(Mark {
            readers: Vec::new(),
            state: None,
        })
    }

    /// `class`, which was or is a representative in `graph`, is no longer
    /// what it was: it is new, it was given a bound, it was merged, or its
    /// quotient was taken.
    ///
    /// Every answer that read it is no longer valid. The class itself is
    /// `Stale` if it now holds bounds and the id stands for it, and has no
    /// state otherwise.
    pub(crate) fn changed(&mut self, graph: &Graph<V>, class: ClassId) {
        for reader in mem::take(&mut self.marks[class].readers) {
            // An id without a state stands for no class that holds bounds:
            // nothing is asked of it. If it was merged away, the class it
            // went into was told of the merge.
            if self.marks[reader].state.is_some() {
                self.enter_stale(reader);
            }
        }
        if graph.is_root_with_bounds(class) {
            self.rebounded.push(class);
            self.enter_stale(class);
        } else {
            self.marks[class].state = None;
        }
    }

    /// The classes that hold bounds and have changed since this was last
    /// taken, in no order, some more than once, some no longer standing for
    /// a class.
    pub(crate) fn take_rebounded(&mut self) -> Vec<ClassId> {
        mem::take(&mut self.rebounded)
    }

    /// `classes` more classes were gone through in search of cycles of lower
    /// bounds.
    pub(crate) fn walked_more(&mut self, classes: usize) {
        self.walked += classes;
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

    /// The classes that are `Stale`, each once, in the order of their ids.
    /// They stay `Stale` until [`Memo::answered`] is told of each.
    pub(crate) fn take_stale(&mut self) -> Vec<ClassId> {
        let marks = &self.marks;
        in_state(mem::take(&mut self.stale), |class| {
            matches!(marks[class].state, Some(State::Stale))
        })
    }

    /// The classes that are `Inferred`, each once, in the order of their
    /// ids. They stay `Inferred` until [`Memo::answered`] is told of each.
    pub(crate) fn take_inferred(&mut self) -> Vec<ClassId> {
        let marks = &self.marks;
        in_state(mem::take(&mut self.inferred), |class| {
            matches!(marks[class].state, Some(State::Inferred))
        })
    }

    /// The type system was asked about `class` in `stage`, and read `reads`
    /// to answer. The class is `Inferred` after [`Stage::Infer`] and `Chosen`
    /// after [`Stage::Choose`]: the answer is valid now, and whoever asked
    /// applies it before the round is over.
    pub(crate) fn answered(&mut self, class: ClassId, stage: Stage, reads: &[ClassId]) {
        self.asked += 1;
        for read in reads {
            self.marks[*read].readers.push(class);
        }
        let state = &mut self.marks[class].state;
        match stage {
            Stage::Infer => {
                debug_assert!(matches!(state, Some(State::Stale)));
                *state = Some(State::Inferred);
                self.inferred.push(class);
            }
            Stage::Choose => {
                debug_assert!(matches!(state, Some(State::Inferred)));
                *state = Some(State::Chosen);
            }
        }
    }

    /// The answer `class` was just given in [`Stage::Choose`] is this type,
    /// and is not applied yet.
    pub(crate) fn hold(&mut self, class: ClassId, decision: Decision<V>) {
        let state = &mut self.marks[class].state;
        debug_assert!(matches!(state, Some(State::Chosen)));
        *state = Some(State::Held(decision));
        self.held.push(class);
    }

    /// The classes that are `Held`, each with its type. They are `Chosen`
    /// from here: whoever takes them takes the quotient of each before
    /// doing anything else.
    pub(crate) fn take_held(&mut self) -> Vec<(ClassId, Decision<V>)> {
        let mut held = Vec::new();
        for class in mem::take(&mut self.held) {
            let state = &mut self.marks[class].state;
            match state.take() {
                Some(State::Held(decision)) => {
                    *state = Some(State::Chosen);
                    held.push((class, decision));
                }
                other => *state = other,
            }
        }
        held
    }

    pub(crate) fn asked(&self) -> usize {
        self.asked
    }

    pub(crate) fn walked(&self) -> usize {
        self.walked
    }

    #[cfg(test)]
    pub(crate) fn staled(&self) -> usize {
        self.staled
    }
}

/// The ids of `list` that `is_in_state`, each once, in the order of their
/// ids.
fn in_state<F>(mut list: Vec<ClassId>, is_in_state: F) -> Vec<ClassId>
where
    F: Fn(ClassId) -> bool,
{
    list.retain(|class| is_in_state(*class));
    list.sort();
    list.dedup();
    list
}

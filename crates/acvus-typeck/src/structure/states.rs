//! For every variable, the one state it is in, which moves forward only.
//!
//! # Terms
//!
//! - A *variable* is a key of type `V` that this structure issued.
//! - At every moment a variable is in exactly one *state*: it is *open* and
//!   has a *content* of type `C`; or it is *settled* and has an *outcome* of
//!   type `O`.
//! - An open variable can be *absorbed* into another open variable. From
//!   then on the two are one variable: both keys name it.
//!
//! This structure gives no meaning to contents or outcomes and compares
//! neither.
//!
//! # Operations
//!
//! - `open` issues a new open variable with a content.
//! - `settled` issues a new variable that is settled from the start.
//! - `settle` makes an open variable settled, and gives back its content.
//! - `absorb` absorbs one open variable into another; the content of the one
//!   variable they become is made from the contents of the two.
//! - `get` gives the state of a variable, with its content or its outcome.
//! - `named` gives the key under which the state of a variable is kept.
//!
//! # What holds
//!
//! 1. A settled variable stays settled and its outcome never changes.
//! 2. An open variable becomes settled only by `settle` on it. Its content
//!    changes only by `absorb`, and leaves this structure only by `settle`,
//!    which gives it back exactly once.
//! 3. Two keys name one variable exactly when `named` gives the same key for
//!    both, and two keys that name one variable name one variable after
//!    every later operation. `named` of a key changes only when `absorb`
//!    absorbs the variable it names, and is then the key `absorb` kept.
//! 4. Variables are issued in sequence: the first has the key of index 0,
//!    the next the key of index 1, and so on.
//!
//! # How it is held
//!
//! A key either holds the state of its variable or names the key it was
//! absorbed into; following those names ends at the key that holds the
//! state. Statements 1 to 3 are checked by a test that applies random
//! operations to this structure and to a list of groups of keys, each with
//! its state, and compares the two after each operation.
//!
//! # Panics
//!
//! `settle` is applied to a settled variable; `absorb` is applied to a
//! settled variable, or to two keys of one variable.

use acvus_utils::{LocalFactory, LocalIdOps, LocalVec};

enum Slot<V, C, O> {
    Open(C),
    Settled(O),
    /// The variable of this key is the variable of that other key.
    AbsorbedInto(V),
    /// A content was taken out and the slot is about to be written again.
    Moving,
}

/// The state of a variable, with what it has in that state.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State<C, O> {
    Open(C),
    Settled(O),
}

pub struct States<V, C, O>
where
    V: LocalIdOps,
{
    slots: LocalVec<V, Slot<V, C, O>>,
}

impl<V, C, O> Default for States<V, C, O>
where
    V: LocalIdOps,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<V, C, O> States<V, C, O>
where
    V: LocalIdOps,
{
    pub fn new() -> Self {
        Self {
            slots: LocalFactory::new().build_vec(|| unreachable!("no variable was issued")),
        }
    }

    /// Issues a new open variable with `content`.
    pub fn open(&mut self, content: C) -> V {
        self.slots.push(Slot::Open(content))
    }

    /// Issues a new variable that is settled with `outcome`.
    pub fn settled(&mut self, outcome: O) -> V {
        self.slots.push(Slot::Settled(outcome))
    }

    /// The key under which the state of the variable `variable` names is
    /// kept.
    pub fn named(&self, variable: V) -> V {
        let mut at = variable;
        while let Slot::AbsorbedInto(into) = self.slots[at] {
            at = into;
        }
        at
    }

    /// The state of `variable`.
    pub fn get(&self, variable: V) -> State<&C, &O> {
        match &self.slots[self.named(variable)] {
            Slot::Open(content) => State::Open(content),
            Slot::Settled(outcome) => State::Settled(outcome),
            Slot::AbsorbedInto(_) | Slot::Moving => {
                unreachable!("the named key holds the state of its variable")
            }
        }
    }

    /// Takes the content out of an open variable, leaving the slot to be
    /// written by the caller.
    fn take(&mut self, named: V, refused: &str) -> C {
        match std::mem::replace(&mut self.slots[named], Slot::Moving) {
            Slot::Open(content) => content,
            Slot::Settled(_) => panic!("{refused}"),
            Slot::AbsorbedInto(_) | Slot::Moving => {
                unreachable!("the named key holds the state of its variable")
            }
        }
    }

    /// Makes `variable` settled with `outcome` and gives back the content it
    /// had.
    ///
    /// # Panics
    /// `variable` is settled.
    pub fn settle(&mut self, variable: V, outcome: O) -> C {
        let named = self.named(variable);
        let content = self.take(named, "a variable is settled at most once");
        self.slots[named] = Slot::Settled(outcome);
        content
    }

    /// Absorbs `absorbed` into `kept`. The content of the one variable is
    /// `merge` of the content of `kept` and the content of `absorbed`.
    ///
    /// # Panics
    /// Either variable is settled, or the two keys name one variable.
    pub fn absorb<F>(&mut self, kept: V, absorbed: V, merge: F)
    where
        F: FnOnce(C, C) -> C,
    {
        let (kept, absorbed) = (self.named(kept), self.named(absorbed));
        assert!(
            kept != absorbed,
            "a variable is absorbed into another variable"
        );
        let refused = "only an open variable absorbs or is absorbed";
        let (left, right) = (self.take(kept, refused), self.take(absorbed, refused));
        self.slots[kept] = Slot::Open(merge(left, right));
        self.slots[absorbed] = Slot::AbsorbedInto(kept);
    }
}

#[cfg(test)]
mod tests {
    use super::{State, States};
    use crate::sample::Sample;
    use acvus_utils::LocalIdOps;

    acvus_utils::declare_local_id!(Var);

    #[test]
    fn states_are_those_of_a_list_of_groups_after_every_operation() {
        for seed in 0..300 {
            let mut sample = Sample::new(seed);
            // A content is the list of the numbers its variables were opened with.
            let mut states = States::<Var, Vec<usize>, usize>::new();
            let mut keys: Vec<Var> = Vec::new();
            // `group_of[key]` is the index in `groups` of the variable the key names,
            // and `kept[group]` is the key index `named` must give for it.
            let mut group_of: Vec<usize> = Vec::new();
            let mut groups: Vec<State<Vec<usize>, usize>> = Vec::new();
            let mut kept: Vec<usize> = Vec::new();
            for step in 0..80 {
                let choice = sample.below(10);
                if keys.is_empty() || choice <= 2 {
                    let born_settled = choice == 0;
                    let key = if born_settled {
                        states.settled(step)
                    } else {
                        states.open(vec![step])
                    };
                    assert_eq!(key.to_raw(), keys.len(), "seed {seed}");
                    kept.push(keys.len());
                    group_of.push(groups.len());
                    keys.push(key);
                    groups.push(if born_settled {
                        State::Settled(step)
                    } else {
                        State::Open(vec![step])
                    });
                } else if choice <= 5 {
                    let key = sample.below(keys.len());
                    let group = group_of[key];
                    let State::Open(content) = &groups[group] else {
                        continue;
                    };
                    let mut expected = content.clone();
                    let mut given = states.settle(keys[key], step);
                    expected.sort_unstable();
                    given.sort_unstable();
                    assert_eq!(given, expected, "seed {seed}");
                    groups[group] = State::Settled(step);
                } else {
                    let (into, from) = (sample.below(keys.len()), sample.below(keys.len()));
                    let (into_group, from_group) = (group_of[into], group_of[from]);
                    let both_open = matches!(groups[into_group], State::Open(_))
                        && matches!(groups[from_group], State::Open(_));
                    if into_group == from_group || !both_open {
                        continue;
                    }
                    states.absorb(keys[into], keys[from], |mut left, right| {
                        left.extend(right);
                        left
                    });
                    let State::Open(moved) =
                        std::mem::replace(&mut groups[from_group], State::Settled(usize::MAX))
                    else {
                        unreachable!("both groups were open");
                    };
                    let State::Open(content) = &mut groups[into_group] else {
                        unreachable!("both groups were open");
                    };
                    content.extend(moved);
                    for group in &mut group_of {
                        if *group == from_group {
                            *group = into_group;
                        }
                    }
                }
                for (at, &key) in keys.iter().enumerate() {
                    let group = group_of[at];
                    assert_eq!(states.named(key), keys[kept[group]], "seed {seed}");
                    match (states.get(key), &groups[group]) {
                        (State::Open(given), State::Open(expected)) => {
                            let (mut given, mut expected) = (given.clone(), expected.clone());
                            given.sort_unstable();
                            expected.sort_unstable();
                            assert_eq!(given, expected, "seed {seed}");
                        }
                        (State::Settled(given), State::Settled(expected)) => {
                            assert_eq!(given, expected, "seed {seed}");
                        }
                        _ => panic!("seed {seed}: one is open and the other settled"),
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "a variable is settled at most once")]
    fn a_variable_is_not_settled_twice() {
        let mut states = States::<Var, (), u8>::new();
        let variable = states.open(());
        states.settle(variable, 1);
        states.settle(variable, 2);
    }

    #[test]
    #[should_panic(expected = "only an open variable absorbs or is absorbed")]
    fn a_settled_variable_is_not_absorbed() {
        let mut states = States::<Var, (), u8>::new();
        let (open, settled) = (states.open(()), states.settled(1));
        states.absorb(open, settled, |(), ()| ());
    }
}

//! The decision of a node that chooses an alternative (§5.7, §5.8).
//!
//! The conditions of a choice are a partial map from its alternatives to
//! true or false: a condition has a value when all it names is decided. The
//! decision of the choice is a function of the alternatives whose value is
//! not false, and [`Store::choose`] is that function. Which of §5.8 and
//! §5.7 applies is not the caller's to say: the store sees whether what the
//! choice waits for waits for the choice.

use std::collections::BTreeSet;
use std::marker::PhantomData;

use crate::order::Vocabulary;
use crate::recording::{Chooser, Guarded, Mode, Named, Witness};

use super::decide::Dependency;
use super::{Brand, Node, State, Store};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ChoiceId<'s> {
    ix: u32,
    brand: Brand<'s>,
}

impl<'s> ChoiceId<'s> {
    fn new(ix: usize) -> Self {
        ChoiceId {
            ix: ix as u32,
            brand: PhantomData,
        }
    }
}

pub(super) struct Registered<'s, V>
where
    V: Vocabulary,
{
    chooser: Chooser<Node<'s>, V>,
    /// The call the choice belongs to (§6.1). A choice an alternative
    /// records belongs to the call of the choice that recorded it.
    unit: u32,
    decided: bool,
}

/// What a choice or a node waits for.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Awaited<'s> {
    Node(Node<'s>),
    Choice(ChoiceId<'s>),
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Outcome<'s, V>
where
    V: Vocabulary,
{
    /// The alternative is chosen and what it records is recorded.
    Chosen {
        alternative: usize,
        origin: V::Origin,
    },
    /// Something a condition names is not decided, and does not wait for
    /// this choice (§5.3, fifth row). Nothing is recorded.
    Waiting(Vec<Named<Node<'s>>>),
    /// The alternative whose condition holds is not one (§11): these are
    /// the alternatives whose value is not false, or all of them if there
    /// is none.
    Rejected { alternatives: Vec<V::Origin> },
    /// The choice was decided before. A choice is decided once.
    Decided,
}

/// The values of the conditions of one choice, as far as they have one.
struct Values<'s> {
    /// For each alternative, the value of its condition.
    conditions: Vec<Option<bool>>,
    /// What is named and has no value, with what each waits for.
    missing: Vec<(Named<Node<'s>>, Vec<Awaited<'s>>)>,
}

impl<'s, V> Store<'s, V>
where
    V: Vocabulary,
{
    pub(super) fn register(
        &mut self,
        chooser: Chooser<Node<'s>, V>,
        unit: Option<u32>,
    ) -> ChoiceId<'s> {
        let unit = unit.unwrap_or_else(|| {
            self.units += 1;
            self.units - 1
        });
        self.choices.push(Registered {
            chooser,
            unit,
            decided: false,
        });
        ChoiceId::new(self.choices.len() - 1)
    }

    fn undecided(&self) -> impl Iterator<Item = (usize, &Registered<'s, V>)> + '_ {
        self.choices
            .iter()
            .enumerate()
            .filter(|(_, registered)| !registered.decided)
    }

    /// The choices not yet decided that may record on `class`, whose
    /// ancestors are `ancestors`.
    pub(super) fn choosing_on<'a>(
        &'a self,
        class: u32,
        ancestors: &'a BTreeSet<u32>,
    ) -> impl Iterator<Item = ChoiceId<'s>> + 'a {
        self.undecided()
            .filter(move |(_, registered)| {
                let chooser = &registered.chooser;
                let named = chooser.bounded.iter().chain(&chooser.given);
                // A lower bound relation given to a node reaches its parts
                // when the upper bound is decided (§5.2), so what may give
                // a node may record on its parts.
                let above = chooser.owners.iter().chain(&chooser.given);
                named.clone().any(|at| self.class(at.ix) == class)
                    || above
                        .clone()
                        .any(|owner| ancestors.contains(&self.class(owner.ix)))
            })
            .map(|(ix, _)| ChoiceId::new(ix))
    }

    /// What may still give `component` a constructor, apart from the call
    /// `unit` itself (§1.3): choices of other calls that declared it,
    /// operands of `as` not yet decided, and decisions that will record on
    /// its nodes as parts.
    fn may_give(&self, component: u32, unit: u32) -> Vec<Awaited<'s>> {
        let within = |at: u32| self.component_root(at) == component;
        let choices = self
            .undecided()
            .filter(|(_, registered)| registered.unit != unit)
            .filter(|(_, registered)| {
                let chooser = &registered.chooser;
                let above = chooser.owners.iter().chain(&chooser.given);
                chooser.given.iter().any(|at| within(at.ix))
                    || above
                        .clone()
                        .any(|owner| self.descendants(owner.ix).into_iter().any(within))
            })
            .map(|(ix, _)| Awaited::Choice(ChoiceId::new(ix)));
        let operands = self
            .ases
            .iter()
            .filter(|(_, result, _)| within(*result))
            .map(|(operand, _, _)| self.class(*operand))
            .filter(|operand| self.awaited(*operand))
            .map(|operand| Awaited::Node(Node::new(operand)));
        let as_parts = self
            .classes()
            .filter(|class| within(*class))
            .flat_map(|class| self.dependencies(Node::new(class)))
            .filter_map(|dependency| match dependency {
                Dependency::Owner(node) | Dependency::Above(node) => Some(Awaited::Node(node)),
                Dependency::Lower(_)
                | Dependency::Upper(_)
                | Dependency::Parameter(_)
                | Dependency::Choice(_) => None,
            });
        choices
            .chain(operands)
            .chain(as_parts)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// The nodes in the type of `class` that are not decided.
    fn incomplete(&self, class: u32, above: &mut BTreeSet<u32>) -> Vec<Awaited<'s>> {
        let Some(head) = self.head_of(class) else {
            return match self.state(class) {
                State::Undecided => vec![Awaited::Node(Node::new(class))],
                State::Decided(_) | State::Mismatch | State::Rejected => Vec::new(),
            };
        };
        if !above.insert(class) {
            return Vec::new();
        }
        let mut waits = Vec::new();
        for key in V::keys(&head) {
            let Some(part) = self.parts.get(&(class, key)) else {
                continue;
            };
            waits.extend(self.incomplete(self.class(*part), above));
        }
        above.remove(&class);
        waits
    }

    /// The value of what `name` names, read by a choice of the call `unit`,
    /// or what it waits for. What waits for nothing and has no value never
    /// has one: the program is rejected elsewhere.
    fn witness(&self, unit: u32, name: &Named<Node<'s>>) -> Result<Witness<V>, Vec<Awaited<'s>>> {
        match name {
            Named::Constructor(node) => {
                let component = self.component_root(node.ix);
                let mut constructors = self.shared(component).constructors().into_iter();
                match (constructors.next(), constructors.next()) {
                    (Some(constructor), None) => Ok(Witness::Constructor(Some(constructor))),
                    (Some(_), Some(_)) => Err(Vec::new()),
                    (None, _) => {
                        let waits = self.may_give(component, unit);
                        if waits.is_empty() {
                            Ok(Witness::Constructor(None))
                        } else {
                            Err(waits)
                        }
                    }
                }
            }
            Named::Decided(node) => {
                let class = self.class(node.ix);
                match self.state(class) {
                    State::Decided(head) => Ok(Witness::Decided(head)),
                    State::Undecided => Err(vec![Awaited::Node(Node::new(class))]),
                    State::Mismatch | State::Rejected => Err(Vec::new()),
                }
            }
            Named::Complete(node) => match self.complete(*node) {
                Some(complete) => Ok(Witness::Complete(complete.ty)),
                None => Err(self.incomplete(self.class(node.ix), &mut BTreeSet::new())),
            },
        }
    }

    fn witnesses(&self, unit: u32, names: &[Named<Node<'s>>]) -> Option<Vec<Witness<V>>> {
        names
            .iter()
            .map(|name| self.witness(unit, name).ok())
            .collect()
    }

    fn values(&self, registered: &Registered<'s, V>) -> Values<'s> {
        let unit = registered.unit;
        let alternatives = &registered.chooser.alternatives;
        let conditions = alternatives
            .iter()
            .map(|alternative| {
                let witnesses = self.witnesses(unit, &alternative.condition_names)?;
                Some((alternative.condition)(&witnesses))
            })
            .collect();
        let missing = alternatives
            .iter()
            .flat_map(|alternative| {
                alternative
                    .condition_names
                    .iter()
                    .chain(&alternative.records_names)
            })
            .filter_map(|name| {
                let waits = self.witness(unit, name).err()?;
                Some((name.clone(), waits))
            })
            .collect();
        Values {
            conditions,
            missing,
        }
    }

    /// What `awaited` itself waits for.
    fn waits(&self, awaited: Awaited<'s>) -> Vec<Awaited<'s>> {
        match awaited {
            Awaited::Node(node) => self
                .dependencies(node)
                .into_iter()
                .map(|dependency| match dependency {
                    Dependency::Lower(node)
                    | Dependency::Upper(node)
                    | Dependency::Parameter(node)
                    | Dependency::Owner(node)
                    | Dependency::Above(node) => Awaited::Node(node),
                    Dependency::Choice(choice) => Awaited::Choice(choice),
                })
                .filter(|_| matches!(self.state(node.ix), State::Undecided))
                .collect(),
            Awaited::Choice(choice) => {
                let registered = &self.choices[choice.ix as usize];
                if registered.decided {
                    return Vec::new();
                }
                let missing = self.values(registered).missing;
                missing.into_iter().flat_map(|(_, waits)| waits).collect()
            }
        }
    }

    /// Whether `from` waits, directly or through others, for `choice`.
    fn waits_for(&self, from: Awaited<'s>, choice: ChoiceId<'s>) -> bool {
        let mut seen = BTreeSet::from([from]);
        let mut pending = vec![from];
        while let Some(awaited) = pending.pop() {
            if awaited == Awaited::Choice(choice) {
                return true;
            }
            for next in self.waits(awaited) {
                if seen.insert(next) {
                    pending.push(next);
                }
            }
        }
        false
    }

    /// The choices not yet decided, those an alternative recorded included.
    pub fn undecided_choices(&self) -> Vec<ChoiceId<'s>> {
        self.undecided().map(|(ix, _)| ChoiceId::new(ix)).collect()
    }

    /// What `choice` waits for now (§5.3, fifth row).
    pub fn awaited_by(&self, choice: ChoiceId<'s>) -> Vec<Awaited<'s>> {
        self.waits(Awaited::Choice(choice))
            .into_iter()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// Whether all that `choice` waits for waits for `choice`: it is in an
    /// SCC of the dependence, and no order of deciding gives its conditions
    /// more values than they have (§5.7).
    fn in_cycle(&self, choice: ChoiceId<'s>, values: &Values<'s>) -> bool {
        values
            .missing
            .iter()
            .all(|(_, waits)| waits.iter().any(|awaited| self.waits_for(*awaited, choice)))
    }

    /// The alternative §5.7 decides a choice in a cycle to: the one whose
    /// value is not false, if it is one and what it records can be written.
    fn sole(&self, registered: &Registered<'s, V>, values: &Values<'s>) -> Option<usize> {
        let mut open = values
            .conditions
            .iter()
            .enumerate()
            .filter(|(_, value)| **value != Some(false))
            .map(|(alternative, _)| alternative);
        let (Some(alternative), None) = (open.next(), open.next()) else {
            return None;
        };
        let names = &registered.chooser.alternatives[alternative].records_names;
        self.witnesses(registered.unit, names).map(|_| alternative)
    }

    /// Whether another choice of the SCC of `choice` can still be decided:
    /// §5.7 rejects only when none in the SCC can.
    fn cycle_can_move(&self, choice: ChoiceId<'s>) -> bool {
        self.undecided()
            .map(|(ix, registered)| (ChoiceId::new(ix), registered))
            .filter(|(other, _)| *other != choice)
            .filter(|(other, _)| {
                self.waits_for(Awaited::Choice(*other), choice)
                    && self.waits_for(Awaited::Choice(choice), *other)
            })
            .any(|(other, registered)| {
                let values = self.values(registered);
                values.missing.is_empty()
                    || !self.in_cycle(other, &values)
                    || self.sole(registered, &values).is_some()
            })
    }

    fn commit(&mut self, choice: ChoiceId<'s>, alternative: usize) -> Outcome<'s, V> {
        let registered = &self.choices[choice.ix as usize];
        let (chooser, unit) = (registered.chooser.clone(), registered.unit);
        let Guarded {
            origin,
            records_names,
            records,
            ..
        } = &chooser.alternatives[alternative];
        let Some(witnesses) = self.witnesses(unit, records_names) else {
            // `choose` commits only to an alternative whose names have values.
            return Outcome::Waiting(records_names.clone());
        };
        let body = records(&witnesses);
        self.choices[choice.ix as usize].decided = true;
        self.apply(
            &body,
            &chooser.bounded,
            &chooser.given,
            &chooser.owners,
            origin,
            Some(unit),
        );
        Outcome::Chosen {
            alternative,
            origin: origin.clone(),
        }
    }

    fn reject(&mut self, choice: ChoiceId<'s>, alternatives: Vec<usize>) -> Outcome<'s, V> {
        let registered = &mut self.choices[choice.ix as usize];
        registered.decided = true;
        let every: Vec<usize> = (0..registered.chooser.alternatives.len()).collect();
        // With no alternative left, the cause is all of them (§11).
        let named = if alternatives.is_empty() {
            every
        } else {
            alternatives
        };
        Outcome::Rejected {
            alternatives: named
                .into_iter()
                .map(|alternative| registered.chooser.alternatives[alternative].origin.clone())
                .collect(),
        }
    }

    /// Decides the choice, if it can be decided now.
    ///
    /// When all its conditions have a value, the first that holds is chosen
    /// if the alternatives have an order, and the one that holds if they
    /// have none (§5.8). When a condition has no value and what it names
    /// does not wait for this choice, the choice waits. When all that has no
    /// value waits for this choice, it is decided to the one alternative
    /// whose value is not false, and rejected if there is not one and no
    /// other choice of the cycle can be decided (§5.7).
    pub fn choose(&mut self, choice: ChoiceId<'s>) -> Outcome<'s, V> {
        let registered = &self.choices[choice.ix as usize];
        if registered.decided {
            return Outcome::Decided;
        }
        let values = self.values(registered);
        let holding: Vec<usize> = values
            .conditions
            .iter()
            .enumerate()
            .filter(|(_, value)| **value == Some(true))
            .map(|(alternative, _)| alternative)
            .collect();
        let open: Vec<usize> = values
            .conditions
            .iter()
            .enumerate()
            .filter(|(_, value)| **value != Some(false))
            .map(|(alternative, _)| alternative)
            .collect();

        if values.missing.is_empty() {
            return match (registered.chooser.mode, holding.as_slice()) {
                (Mode::Ordered, [first, ..]) => self.commit(choice, *first),
                (Mode::Unordered, [only]) => self.commit(choice, *only),
                (Mode::Ordered | Mode::Unordered, _) => self.reject(choice, holding),
            };
        }
        let waiting = || {
            let names = values.missing.iter().map(|(name, _)| name.clone());
            Outcome::Waiting(names.collect::<BTreeSet<_>>().into_iter().collect())
        };
        if !self.in_cycle(choice, &values) {
            return waiting();
        }
        if let Some(alternative) = self.sole(registered, &values) {
            return self.commit(choice, alternative);
        }
        if self.cycle_can_move(choice) {
            return waiting();
        }
        self.reject(choice, open)
    }
}

//! A small domain for tests.
//!
//! Its values are a unit, a number, a pair, a box and a reference. A pair
//! has parts at positions 0 and 1; a box and a reference have one part, at
//! position 0; a unit and a number have none. A reference is either
//! exclusive or shared. The content of a part the solver makes is 100 plus
//! its position.
//!
//! It has two labels. A labelled relation with `Flow` says that the value of its
//! source goes where the value of its target is expected. A labelled relation with
//! `Cast` says that its target is a new vertex with the value of its
//! source.
//!
//! It uses four kinds.
//!
//! | Kind    | Brought                       | Read at | Shares | Decides |
//! |---------|-------------------------------|---------|--------|---------|
//! | `LOWER` | by a `Flow` to its target     | 0       | yes    | yes     |
//! | `UPPER` | by a `Flow` to its source     | 1       | yes    | yes     |
//! | `SAME`  | by being the same to each end | 0       | yes    | yes     |
//! | `CAST`  | by a `Cast` to its target     | 0       | no     | no      |
//!
//! A `Cast` brings nothing to its source.
//!
//! So there are three levels, the third being the last; vertices whose
//! values come from one another along `Flow` are one vertex, and along
//! `Cast` they are not; and a `Flow` from a vertex to itself asks nothing,
//! while a `Cast` from a vertex to itself is not accepted.
//!
//! A `Flow` between two values is handed down as follows.
//! - Between two pairs: a labelled relation between their parts at 0, and one between
//!   their parts at 1.
//! - Between two boxes: their parts are the same.
//! - From any reference to a shared reference: a labelled relation between their
//!   parts.
//! - Between two exclusive references: their parts are the same.
//! - From a shared reference to an exclusive one, and between two values of
//!   different constructors: refused.
//!
//! A `Cast` between two equal values is handed down as a `Cast` between
//! their parts at every position, and two values being the same as their
//! parts at every position being the same; both are refused between two
//! values that are not equal.
//!
//! A vertex is decided as follows. Its contents are not looked at.
//! - At the first level: with nothing to read, the next level is asked.
//!   Otherwise it takes the join of the values it is the target of
//!   labelled relations from, of either label, which must be the value it is the same
//!   as where it is the same as one. Two equal values join to that value, an
//!   exclusive and a shared reference join to a shared reference, and no
//!   other two values join.
//! - At the second level: with no `Flow` it is the source of, the next level
//!   is asked. Otherwise it takes the value those labelled relations go to, which
//!   must be one value.
//! - At the last level it takes a unit.
//!
//! Its rules read their first operand and record at their second.
//! - `Idle` asks nothing and fires with no record. Its number tells such
//!   rules apart.
//! - `Choose` asks for the shared constructor of its first operand. Where
//!   that is a number, it fires with a new number and a `Flow` from it to
//!   the second operand; where it is another constructor, with a `Cast` from
//!   the first operand to the second; where there is none, it refuses.
//! - `First` asks for the value its first operand has taken. Where that
//!   value has a part at 0, it fires with a `Flow` from that part to the
//!   second operand; otherwise it refuses.
//! - `Mirror` asks for the value its first operand has taken. It fires
//!   with a new vertex for every part of that value, a new vertex that
//!   has taken the same value with those for parts, a `Flow` from it to
//!   the second operand, and for every position a further `Mirror` whose
//!   first operand is the part of the first operand there and whose second
//!   is the new vertex for that position.
//!
//! - `Pick` has a third operand, and can fire in two ways: where its first
//!   and third operands both have the constructor of a number, with a new
//!   number and a `Flow` from it to the second operand; where they have
//!   those of a pair and of a unit, with a new pair instead. It asks for the
//!   two shared constructors and fires in the one way they allow, or refuses
//!   where they allow none.
//!
//! With an answer withheld, `Choose`, `First` and `Mirror` are stuck. `Pick`
//! takes a withheld answer as allowing either way: it fires where the
//! answers it has leave one way, refuses where they leave none, and is stuck
//! where they leave both.
//!
//! The number of `Choose`, `First`, `Mirror` and `Pick` is the origin of
//! what they record, of their refusal, and what they give when stuck.

use crate::domain::{
    Answer, Ask, Decides, Declared, End, Fact, Handed, HandedDown, Input, Known, Last, Named,
    Nature, Place, Record, Relation, Rules, Start, Step, Values, Verdict,
};
use crate::structure::pending::{Kinds, Table};

pub(crate) const LOWER: Kinds = Kinds::only(0);
pub(crate) const UPPER: Kinds = Kinds::only(1);
pub(crate) const SAME: Kinds = Kinds::only(2);
pub(crate) const CAST: Kinds = Kinds::only(3);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Exclusive,
    Shared,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Value {
    Unit,
    Number,
    Pair,
    Boxed,
    Reference(Mode),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Constructor {
    Unit,
    Number,
    Pair,
    Boxed,
    Reference,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Label {
    Flow,
    Cast,
}

pub(crate) use Label::{Cast, Flow};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Rule {
    Idle(u32),
    Choose(u32),
    First(u32),
    Mirror(u32),
    Pick(u32),
}

pub(crate) use Rule::{Choose, First, Idle, Mirror, Pick};

pub(crate) struct Toy;

impl Declared for Toy {
    type Label = Label;

    fn brings(relation: Relation<Label>, end: End) -> Kinds {
        match (relation, end) {
            (Relation::Labelled(Flow), End::Source) => UPPER,
            (Relation::Labelled(Flow), End::Target) => LOWER,
            (Relation::Labelled(Cast), End::Source) => Kinds::NONE,
            (Relation::Labelled(Cast), End::Target) => CAST,
            (Relation::Same, _) => SAME,
        }
    }

    fn nature(kind: usize) -> Nature {
        let (level, shares, contracts) = match kind {
            // `LOWER` and `SAME`.
            0 | 2 => (Some(0), true, true),
            // `UPPER`.
            1 => (Some(1), true, true),
            // `CAST`.
            3 => (Some(0), false, false),
            _ => (None, false, false),
        };
        Nature {
            level,
            shares,
            contracts,
        }
    }
}

/// How many parts `value` has: at the positions below this number.
fn positions(value: &Value) -> u8 {
    match value {
        Value::Unit | Value::Number => 0,
        Value::Boxed | Value::Reference(_) => 1,
        Value::Pair => 2,
    }
}

/// The relation between the parts at `position` of two values.
fn at(position: u8, relation: Relation<Label>) -> Handed<u8, Label> {
    Handed {
        source: position,
        target: position,
        relation,
    }
}

impl Values for Toy {
    type Value = Value;
    type Position = u8;
    type Constructor = Constructor;
    /// A number to tell vertices apart.
    type Content = u32;
    type Origin = u32;
    type Refusal = String;

    fn constructor(&self, value: &Value) -> Constructor {
        match value {
            Value::Unit => Constructor::Unit,
            Value::Number => Constructor::Number,
            Value::Pair => Constructor::Pair,
            Value::Boxed => Constructor::Boxed,
            Value::Reference(_) => Constructor::Reference,
        }
    }

    fn position(&self, value: &Value, position: &u8) -> Option<Place<u32>> {
        if *position >= positions(value) {
            return None;
        }
        let (lower, upper, same) = (0, 1, 2);
        let rest = match value {
            Value::Unit | Value::Number => unreachable!("a value without a part was answered"),
            // A part of a pair is brought what the pair is brought.
            Value::Pair => Table::new(|kind| {
                if kind <= same {
                    Kinds::only(kind)
                } else {
                    Kinds::NONE
                }
            }),
            // Whatever a box is brought, its part is the same as another.
            Value::Boxed => Table::new(|kind| if kind <= same { SAME } else { Kinds::NONE }),
            // A shared reference is the source only of a labelled relation to a shared
            // reference, and the target only of labelled relations between parts.
            Value::Reference(Mode::Shared) => Table::new(|kind| {
                if kind <= same {
                    Kinds::only(kind)
                } else {
                    Kinds::NONE
                }
            }),
            // An exclusive reference as a source may meet a shared or an
            // exclusive one; as a target it meets only an exclusive one.
            Value::Reference(Mode::Exclusive) => Table::new(|kind| {
                if kind == upper {
                    UPPER.with(SAME)
                } else if kind == lower || kind == same {
                    SAME
                } else {
                    Kinds::NONE
                }
            }),
        };
        // Whatever the value, what a cast brings to it a cast brings to its
        // part.
        let cast = 3;
        let below = Table::new(|kind| if kind == cast { CAST } else { rest.gives(kind) });
        Some(Place {
            below,
            content: 100 + u32::from(*position),
        })
    }

    fn hand_down(
        &self,
        relation: Relation<Label>,
        source: &Value,
        target: &Value,
    ) -> HandedDown<Self> {
        let flow = Relation::Labelled(Flow);
        let alike = match relation {
            Relation::Labelled(Flow) => {
                return match (source, target) {
                    (Value::Unit, Value::Unit) | (Value::Number, Value::Number) => Ok(Vec::new()),
                    (Value::Pair, Value::Pair) => Ok(vec![at(0, flow), at(1, flow)]),
                    (Value::Boxed, Value::Boxed) => Ok(vec![at(0, Relation::Same)]),
                    (Value::Reference(_), Value::Reference(Mode::Shared)) => Ok(vec![at(0, flow)]),
                    (Value::Reference(Mode::Exclusive), Value::Reference(Mode::Exclusive)) => {
                        Ok(vec![at(0, Relation::Same)])
                    }
                    _ => Err(format!(
                        "{source:?} does not go where {target:?} is expected"
                    )),
                };
            }
            Relation::Labelled(Cast) => "cast to",
            Relation::Same => "the same as",
        };
        if source != target {
            return Err(format!("{source:?} is not {alike} {target:?}"));
        }
        Ok(match source {
            Value::Unit | Value::Number => Vec::new(),
            Value::Pair => vec![at(0, relation), at(1, relation)],
            Value::Boxed | Value::Reference(_) => vec![at(0, relation)],
        })
    }
}

/// The join of two values, where they have one.
fn join(left: Value, right: Value) -> Option<Value> {
    match (left, right) {
        _ if left == right => Some(left),
        (Value::Reference(_), Value::Reference(_)) => Some(Value::Reference(Mode::Shared)),
        _ => None,
    }
}

impl Decides for Toy {
    fn decide_vertex(
        &self,
        level: usize,
        _: &[u32],
        inputs: &[Input<'_, Self>],
    ) -> Verdict<Value, String> {
        let of = |wanted: fn(&Input<'_, Self>) -> bool| -> Vec<Value> {
            let wanted = inputs.iter().filter(|input| wanted(input));
            wanted.map(|input| *input.value).collect()
        };
        let lower =
            of(|input| matches!(input.relation, Relation::Labelled(_)) && input.end == End::Target);
        let same = of(|input| matches!(input.relation, Relation::Same));
        let upper =
            of(|input| matches!(input.relation, Relation::Labelled(_)) && input.end == End::Source);
        if level == 0 {
            let mut joined: Option<Value> = None;
            for value in lower {
                let Some(next) = joined.map_or(Some(value), |so_far| join(so_far, value)) else {
                    return Verdict::Refused(format!("{joined:?} and {value:?} have no join"));
                };
                joined = Some(next);
            }
            for value in same {
                // What comes in must go where the value it is the same as is.
                if joined.is_some_and(|so_far| join(so_far, value) != Some(value)) {
                    return Verdict::Refused(format!("{joined:?} is not the same as {value:?}"));
                }
                joined = Some(value);
            }
            return joined.map_or(Verdict::Next, Verdict::Value);
        }
        let Some(&first) = upper.first() else {
            return Verdict::Next;
        };
        if upper.iter().any(|&value| value != first) {
            return Verdict::Refused("it goes where two different values are expected".to_string());
        }
        Verdict::Value(first)
    }

    fn decide_vertex_at_last(&self, _: &[u32], _: &[Input<'_, Self>]) -> Last<Value, String> {
        Last::Value(Value::Unit)
    }
}

/// The answer `known_answers` has to the question about operand `index` itself that
/// asks for `fact`.
fn answered<'a>(
    known: &'a [Known<'a, Toy>],
    index: usize,
    fact: Fact,
) -> Option<&'a Answer<'a, Toy>> {
    let about = known
        .iter()
        .find(|(ask, _)| ask.operand == index && ask.path.is_empty() && ask.fact == fact);
    about.map(|(_, answer)| answer)
}

/// The question about operand `index` itself that asks for `fact`.
fn about(index: usize, fact: Fact) -> Step<Toy> {
    Step::Ask(Ask {
        operand: index,
        path: Vec::new(),
        fact,
    })
}

fn operand(index: usize) -> Named<u8> {
    Named {
        start: Start::Operand(index),
        path: Vec::new(),
    }
}

fn made(index: usize) -> Named<u8> {
    Named {
        start: Start::Made(index),
        path: Vec::new(),
    }
}

/// The part at `position` of the first operand.
fn part_of_first(position: u8) -> Named<u8> {
    Named {
        start: Start::Operand(0),
        path: vec![position],
    }
}

impl Rules for Toy {
    type Rule = Rule;

    fn poll(&self, rule: &Rule, known: &[Known<'_, Self>]) -> Step<Self> {
        match *rule {
            Idle(_) => Step::Fire(Vec::new()),
            Choose(origin) => match answered(known, 0, Fact::SharedConstructor) {
                None => about(0, Fact::SharedConstructor),
                Some(Answer::Withheld) => Step::Stuck {
                    origins: vec![origin],
                },
                Some(Answer::NoConstructor) => Step::Refuse {
                    origins: vec![origin],
                    refusal: "there is no constructor to choose by".to_string(),
                },
                Some(Answer::Constructor(Constructor::Number)) => Step::Fire(vec![
                    Record::AddValuedVertex {
                        value: Value::Number,
                        parts: Vec::new(),
                    },
                    Record::Relate {
                        source: made(0),
                        label: Flow,
                        target: operand(1),
                        origin,
                    },
                ]),
                Some(Answer::Constructor(_)) => Step::Fire(vec![Record::Relate {
                    source: operand(0),
                    label: Cast,
                    target: operand(1),
                    origin,
                }]),
                Some(Answer::NoPart | Answer::Value(_)) => {
                    unreachable!("a shared constructor was asked for")
                }
            },
            First(origin) => match answered(known, 0, Fact::Decision) {
                None => about(0, Fact::Decision),
                Some(Answer::Withheld) => Step::Stuck {
                    origins: vec![origin],
                },
                Some(Answer::Value(value)) if positions(value) == 0 => Step::Refuse {
                    origins: vec![origin],
                    refusal: format!("{value:?} has no first part"),
                },
                Some(Answer::Value(_)) => Step::Fire(vec![Record::Relate {
                    source: part_of_first(0),
                    label: Flow,
                    target: operand(1),
                    origin,
                }]),
                Some(_) => unreachable!("a decision was asked for"),
            },
            Mirror(origin) => match answered(known, 0, Fact::Decision) {
                None => about(0, Fact::Decision),
                Some(Answer::Withheld) => Step::Stuck {
                    origins: vec![origin],
                },
                Some(Answer::Value(value)) => {
                    let value: Value = **value;
                    let count = positions(&value);
                    // The first `count` vertices made are the parts, and
                    // the one after them is the value.
                    let mut records: Vec<Record<Self>> = (0..count)
                        .map(|position| Record::AddVertex(200 + u32::from(position)))
                        .collect();
                    records.push(Record::AddValuedVertex {
                        value,
                        parts: (0..count)
                            .map(|position| (position, made(usize::from(position))))
                            .collect(),
                    });
                    records.push(Record::Relate {
                        source: made(usize::from(count)),
                        label: Flow,
                        target: operand(1),
                        origin,
                    });
                    records.extend((0..count).map(|position| Record::Defer {
                        rule: Mirror(origin),
                        operands: vec![
                            (part_of_first(position), Kinds::NONE),
                            (made(usize::from(position)), LOWER),
                        ],
                    }));
                    Step::Fire(records)
                }
                Some(_) => unreachable!("a decision was asked for"),
            },
            Pick(origin) => {
                let Some(first) = answered(known, 0, Fact::SharedConstructor) else {
                    return about(0, Fact::SharedConstructor);
                };
                let Some(third) = answered(known, 2, Fact::SharedConstructor) else {
                    return about(2, Fact::SharedConstructor);
                };
                // The two ways: what the first and the third operand must
                // be, and what is then recorded.
                let ways = [
                    (Constructor::Number, Constructor::Number, Value::Number),
                    (Constructor::Pair, Constructor::Unit, Value::Pair),
                ];
                let allows = |answer: &Answer<'_, Toy>, wanted: Constructor| match answer {
                    Answer::Constructor(constructor) => **constructor == wanted,
                    Answer::Withheld => true,
                    Answer::NoConstructor => false,
                    Answer::NoPart | Answer::Value(_) => {
                        unreachable!("a shared constructor was asked for")
                    }
                };
                let allowed: Vec<Value> = ways
                    .into_iter()
                    .filter(|&(of_first, of_third, _)| {
                        allows(first, of_first) && allows(third, of_third)
                    })
                    .map(|(_, _, value)| value)
                    .collect();
                match allowed.as_slice() {
                    [] => Step::Refuse {
                        origins: vec![origin],
                        refusal: "there is no way to pick".to_string(),
                    },
                    [value] => Step::Fire(vec![
                        Record::AddValuedVertex {
                            value: *value,
                            parts: Vec::new(),
                        },
                        Record::Relate {
                            source: made(0),
                            label: Flow,
                            target: operand(1),
                            origin,
                        },
                    ]),
                    _ => Step::Stuck {
                        origins: vec![origin],
                    },
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Cast, Flow, Label, Mode, Toy, Value};
    use crate::domain::{Declared, End, Handed, Relation, Values};

    const VALUES: [Value; 6] = [
        Value::Unit,
        Value::Number,
        Value::Pair,
        Value::Boxed,
        Value::Reference(Mode::Exclusive),
        Value::Reference(Mode::Shared),
    ];

    /// What a relation handed down brings to each of the two parts is within
    /// what the table at the position gives for what the relation above brought
    /// to each value.
    fn check(
        toy: &Toy,
        above: Relation<Label>,
        source: &Value,
        target: &Value,
        handed: &[Handed<u8, Label>],
    ) {
        for part in handed {
            for (end, value, position) in [
                (End::Source, source, part.source),
                (End::Target, target, part.target),
            ] {
                let place = toy.position(value, &position);
                let place = place.expect("a relation is handed down to a part the value has");
                let allowed = place.below.image(Toy::brings(above, end));
                let brought = Toy::brings(part.relation, end);
                assert!(
                    brought.without(allowed).is_empty(),
                    "{above:?} from {source:?} to {target:?}, at {position} of the {end:?}"
                );
            }
        }
    }

    #[test]
    fn what_is_handed_down_is_within_what_the_table_at_the_position_gives() {
        let toy = Toy;
        let mut handed_down = 0;
        for source in &VALUES {
            for target in &VALUES {
                for relation in [
                    Relation::Labelled(Flow),
                    Relation::Labelled(Cast),
                    Relation::Same,
                ] {
                    if let Ok(handed) = toy.hand_down(relation, source, target) {
                        check(&toy, relation, source, target, &handed);
                        handed_down += 1;
                    }
                }
            }
        }
        // Six pairs of equal values are the same and are cast, and a `Flow`
        // is handed down between those six and from an exclusive reference to
        // a shared one.
        assert_eq!(handed_down, 19);
    }

    #[test]
    fn a_value_has_a_part_at_the_positions_below_its_number_of_parts() {
        let toy = Toy;
        let parts = |value: &Value| {
            (0..4u8)
                .filter(|at| toy.position(value, at).is_some())
                .count()
        };
        assert_eq!(VALUES.map(|value| parts(&value)), [0, 0, 2, 1, 1, 1]);
        let place = toy
            .position(&Value::Pair, &1)
            .expect("a pair has a part at 1");
        assert_eq!(place.content, 101);
    }
}

//! A small domain for tests.
//!
//! Its wholes are a unit, a number, a pair, a box and a reference. A pair
//! has parts at positions 0 and 1; a box and a reference have one part, at
//! position 0; a unit and a number have none. A reference is either
//! exclusive or shared. The content of a part the solver makes is 100 plus
//! its position.
//!
//! It has two labels. A relation with `Flow` says that the type of its
//! source goes where the type of its target is expected. A relation with
//! `Cast` says that its target is a new variable with the type of its
//! source.
//!
//! It uses four kinds.
//!
//! | Kind        | Brought                       | Read at | Shares | Contracts |
//! |-------------|-------------------------------|---------|--------|-----------|
//! | `LOWER`     | by a `Flow` to its target     | 0       | yes    | yes       |
//! | `UPPER`     | by a `Flow` to its source     | 1       | yes    | yes       |
//! | `SAME`      | by being the same to each end | 0       | yes    | yes       |
//! | `CAST`      | by a `Cast` to its target     | 0       | no     | no        |
//!
//! A `Cast` brings nothing to its source.
//!
//! So there are three levels, the third being the last; variables whose
//! types come from one another along `Flow` are one variable, and along
//! `Cast` they are not; and a `Flow` from a variable to itself asks nothing,
//! while a `Cast` from a variable to itself is not accepted.
//!
//! A `Flow` between two wholes is handed down as follows.
//! - Between two pairs: a relation between their parts at 0, and one between
//!   their parts at 1.
//! - Between two boxes: their parts are the same.
//! - From any reference to a shared reference: a relation between their
//!   parts.
//! - Between two exclusive references: their parts are the same.
//! - From a shared reference to an exclusive one, and between two wholes of
//!   different categories: refused.
//!
//! A `Cast` between two equal wholes is handed down as a `Cast` between
//! their parts at every position, and two wholes being the same as their
//! parts at every position being the same; both are refused between two
//! wholes that are not equal.
//!
//! A variable is contracted as follows. Its contents are not looked at.
//! - At the first level: with nothing to read, the next level is asked.
//!   Otherwise it becomes the join of the wholes it is the target of
//!   relations from, of either label, which must be the whole it is the same
//!   as where it is the same as one. Two equal wholes join to that whole, an
//!   exclusive and a shared reference join to a shared reference, and no
//!   other two wholes join.
//! - At the second level: with no `Flow` it is the source of, the next level
//!   is asked. Otherwise it becomes the whole those relations go to, which
//!   must be one whole.
//! - At the last level it becomes a unit.
//!
//! Its rules read their first operand and record at their second.
//! - `Idle` asks nothing and fires with no record. Its number tells such
//!   rules apart.
//! - `Choose` asks for the shared category of its first operand. Where
//!   that is a number, it fires with a new number and a `Flow` from it to
//!   the second operand; where it is another category, with a `Cast` from
//!   the first operand to the second; where there is none, it refuses.
//! - `First` asks for the whole its first operand has become. Where that
//!   whole has a part at 0, it fires with a `Flow` from that part to the
//!   second operand; otherwise it refuses.
//! - `Mirror` asks for the whole its first operand has become. It fires
//!   with a new variable for every part of that whole, a new variable that
//!   has become the same whole with those for parts, a `Flow` from it to
//!   the second operand, and for every position a further `Mirror` whose
//!   first operand is the part of the first operand there and whose second
//!   is the new variable for that position.
//!
//! - `Pick` has a third operand, and can fire in two ways: where its first
//!   and third operands both have the category of a number, with a new
//!   number and a `Flow` from it to the second operand; where they have
//!   those of a pair and of a unit, with a new pair instead. It asks for the
//!   two shared categories and fires in the one way they allow, or refuses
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
    Answer, Ask, Bond, Contracts, Declared, End, Fact, Handed, HandedDown, Input, Known, Last,
    Named, Nature, Place, Record, Rules, Start, Step, Verdict, Wholes,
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
pub(crate) enum Whole {
    Unit,
    Number,
    Pair,
    Boxed,
    Reference(Mode),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Category {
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

    fn brings(bond: Bond<Label>, end: End) -> Kinds {
        match (bond, end) {
            (Bond::Relation(Flow), End::Source) => UPPER,
            (Bond::Relation(Flow), End::Target) => LOWER,
            (Bond::Relation(Cast), End::Source) => Kinds::NONE,
            (Bond::Relation(Cast), End::Target) => CAST,
            (Bond::Same, _) => SAME,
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

/// How many parts `whole` has: at the positions below this number.
fn positions(whole: &Whole) -> u8 {
    match whole {
        Whole::Unit | Whole::Number => 0,
        Whole::Boxed | Whole::Reference(_) => 1,
        Whole::Pair => 2,
    }
}

/// The bond between the parts at `position` of two wholes.
fn at(position: u8, bond: Bond<Label>) -> Handed<u8, Label> {
    Handed {
        source: position,
        target: position,
        bond,
    }
}

impl Wholes for Toy {
    type Whole = Whole;
    type Position = u8;
    type Category = Category;
    /// A number to tell variables apart.
    type Content = u32;
    type Origin = u32;
    type Refusal = String;

    fn category(&self, whole: &Whole) -> Category {
        match whole {
            Whole::Unit => Category::Unit,
            Whole::Number => Category::Number,
            Whole::Pair => Category::Pair,
            Whole::Boxed => Category::Boxed,
            Whole::Reference(_) => Category::Reference,
        }
    }

    fn position(&self, whole: &Whole, position: &u8) -> Option<Place<u32>> {
        if *position >= positions(whole) {
            return None;
        }
        let (lower, upper, same) = (0, 1, 2);
        let rest = match whole {
            Whole::Unit | Whole::Number => unreachable!("a whole without a part was answered"),
            // A part of a pair is brought what the pair is brought.
            Whole::Pair => Table::new(|kind| {
                if kind <= same {
                    Kinds::only(kind)
                } else {
                    Kinds::NONE
                }
            }),
            // Whatever a box is brought, its part is the same as another.
            Whole::Boxed => Table::new(|kind| if kind <= same { SAME } else { Kinds::NONE }),
            // A shared reference is the source only of a relation to a shared
            // reference, and the target only of relations between parts.
            Whole::Reference(Mode::Shared) => Table::new(|kind| {
                if kind <= same {
                    Kinds::only(kind)
                } else {
                    Kinds::NONE
                }
            }),
            // An exclusive reference as a source may meet a shared or an
            // exclusive one; as a target it meets only an exclusive one.
            Whole::Reference(Mode::Exclusive) => Table::new(|kind| {
                if kind == upper {
                    UPPER.with(SAME)
                } else if kind == lower || kind == same {
                    SAME
                } else {
                    Kinds::NONE
                }
            }),
        };
        // Whatever the whole, what a cast brings to it a cast brings to its
        // part.
        let cast = 3;
        let below = Table::new(|kind| if kind == cast { CAST } else { rest.gives(kind) });
        Some(Place {
            below,
            content: 100 + u32::from(*position),
        })
    }

    fn hand_down(&self, bond: Bond<Label>, source: &Whole, target: &Whole) -> HandedDown<Self> {
        let flow = Bond::Relation(Flow);
        let alike = match bond {
            Bond::Relation(Flow) => {
                return match (source, target) {
                    (Whole::Unit, Whole::Unit) | (Whole::Number, Whole::Number) => Ok(Vec::new()),
                    (Whole::Pair, Whole::Pair) => Ok(vec![at(0, flow), at(1, flow)]),
                    (Whole::Boxed, Whole::Boxed) => Ok(vec![at(0, Bond::Same)]),
                    (Whole::Reference(_), Whole::Reference(Mode::Shared)) => Ok(vec![at(0, flow)]),
                    (Whole::Reference(Mode::Exclusive), Whole::Reference(Mode::Exclusive)) => {
                        Ok(vec![at(0, Bond::Same)])
                    }
                    _ => Err(format!(
                        "{source:?} does not go where {target:?} is expected"
                    )),
                };
            }
            Bond::Relation(Cast) => "cast to",
            Bond::Same => "the same as",
        };
        if source != target {
            return Err(format!("{source:?} is not {alike} {target:?}"));
        }
        Ok(match source {
            Whole::Unit | Whole::Number => Vec::new(),
            Whole::Pair => vec![at(0, bond), at(1, bond)],
            Whole::Boxed | Whole::Reference(_) => vec![at(0, bond)],
        })
    }
}

/// The join of two wholes, where they have one.
fn join(left: Whole, right: Whole) -> Option<Whole> {
    match (left, right) {
        _ if left == right => Some(left),
        (Whole::Reference(_), Whole::Reference(_)) => Some(Whole::Reference(Mode::Shared)),
        _ => None,
    }
}

impl Contracts for Toy {
    fn contract(
        &self,
        level: usize,
        _: &[u32],
        inputs: &[Input<'_, Self>],
    ) -> Verdict<Whole, String> {
        let of = |wanted: fn(&Input<'_, Self>) -> bool| -> Vec<Whole> {
            let wanted = inputs.iter().filter(|input| wanted(input));
            wanted.map(|input| *input.whole).collect()
        };
        let lower = of(|input| matches!(input.bond, Bond::Relation(_)) && input.end == End::Target);
        let same = of(|input| matches!(input.bond, Bond::Same));
        let upper = of(|input| matches!(input.bond, Bond::Relation(_)) && input.end == End::Source);
        if level == 0 {
            let mut joined: Option<Whole> = None;
            for whole in lower {
                let Some(next) = joined.map_or(Some(whole), |so_far| join(so_far, whole)) else {
                    return Verdict::Refused(format!("{joined:?} and {whole:?} have no join"));
                };
                joined = Some(next);
            }
            for whole in same {
                // What comes in must go where the whole it is the same as is.
                if joined.is_some_and(|so_far| join(so_far, whole) != Some(whole)) {
                    return Verdict::Refused(format!("{joined:?} is not the same as {whole:?}"));
                }
                joined = Some(whole);
            }
            return joined.map_or(Verdict::Next, Verdict::Whole);
        }
        let Some(&first) = upper.first() else {
            return Verdict::Next;
        };
        if upper.iter().any(|&whole| whole != first) {
            return Verdict::Refused("it goes where two different wholes are expected".to_string());
        }
        Verdict::Whole(first)
    }

    fn contract_last(&self, _: &[u32], _: &[Input<'_, Self>]) -> Last<Whole, String> {
        Last::Whole(Whole::Unit)
    }
}

/// The answer `known` has to the question about operand `index` itself that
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
            Choose(origin) => match answered(known, 0, Fact::SharedCategory) {
                None => about(0, Fact::SharedCategory),
                Some(Answer::Withheld) => Step::Stuck {
                    origins: vec![origin],
                },
                Some(Answer::NoCategory) => Step::Refuse {
                    origins: vec![origin],
                    refusal: "there is no category to choose by".to_string(),
                },
                Some(Answer::Category(Category::Number)) => Step::Fire(vec![
                    Record::Born {
                        whole: Whole::Number,
                        parts: Vec::new(),
                    },
                    Record::Relate {
                        source: made(0),
                        label: Flow,
                        target: operand(1),
                        origin,
                    },
                ]),
                Some(Answer::Category(_)) => Step::Fire(vec![Record::Relate {
                    source: operand(0),
                    label: Cast,
                    target: operand(1),
                    origin,
                }]),
                Some(Answer::NoPart | Answer::Whole(_)) => {
                    unreachable!("a shared category was asked for")
                }
            },
            First(origin) => match answered(known, 0, Fact::Outcome) {
                None => about(0, Fact::Outcome),
                Some(Answer::Withheld) => Step::Stuck {
                    origins: vec![origin],
                },
                Some(Answer::Whole(whole)) if positions(whole) == 0 => Step::Refuse {
                    origins: vec![origin],
                    refusal: format!("{whole:?} has no first part"),
                },
                Some(Answer::Whole(_)) => Step::Fire(vec![Record::Relate {
                    source: part_of_first(0),
                    label: Flow,
                    target: operand(1),
                    origin,
                }]),
                Some(_) => unreachable!("an outcome was asked for"),
            },
            Mirror(origin) => match answered(known, 0, Fact::Outcome) {
                None => about(0, Fact::Outcome),
                Some(Answer::Withheld) => Step::Stuck {
                    origins: vec![origin],
                },
                Some(Answer::Whole(whole)) => {
                    let whole: Whole = **whole;
                    let count = positions(&whole);
                    // The first `count` variables made are the parts, and
                    // the one after them is the whole.
                    let mut records: Vec<Record<Self>> = (0..count)
                        .map(|position| Record::Open(200 + u32::from(position)))
                        .collect();
                    records.push(Record::Born {
                        whole,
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
                Some(_) => unreachable!("an outcome was asked for"),
            },
            Pick(origin) => {
                let Some(first) = answered(known, 0, Fact::SharedCategory) else {
                    return about(0, Fact::SharedCategory);
                };
                let Some(third) = answered(known, 2, Fact::SharedCategory) else {
                    return about(2, Fact::SharedCategory);
                };
                // The two ways: what the first and the third operand must
                // be, and what is then recorded.
                let ways = [
                    (Category::Number, Category::Number, Whole::Number),
                    (Category::Pair, Category::Unit, Whole::Pair),
                ];
                let allows = |answer: &Answer<'_, Toy>, wanted: Category| match answer {
                    Answer::Category(category) => **category == wanted,
                    Answer::Withheld => true,
                    Answer::NoCategory => false,
                    Answer::NoPart | Answer::Whole(_) => {
                        unreachable!("a shared category was asked for")
                    }
                };
                let allowed: Vec<Whole> = ways
                    .into_iter()
                    .filter(|&(of_first, of_third, _)| {
                        allows(first, of_first) && allows(third, of_third)
                    })
                    .map(|(_, _, whole)| whole)
                    .collect();
                match allowed.as_slice() {
                    [] => Step::Refuse {
                        origins: vec![origin],
                        refusal: "there is no way to pick".to_string(),
                    },
                    [whole] => Step::Fire(vec![
                        Record::Born {
                            whole: *whole,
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
    use super::{Cast, Flow, Label, Mode, Toy, Whole};
    use crate::domain::{Bond, Declared, End, Handed, Wholes};

    const WHOLES: [Whole; 6] = [
        Whole::Unit,
        Whole::Number,
        Whole::Pair,
        Whole::Boxed,
        Whole::Reference(Mode::Exclusive),
        Whole::Reference(Mode::Shared),
    ];

    /// What a bond handed down brings to each of the two parts is within
    /// what the table at the position gives for what the bond above brought
    /// to each whole.
    fn check(
        toy: &Toy,
        above: Bond<Label>,
        source: &Whole,
        target: &Whole,
        handed: &[Handed<u8, Label>],
    ) {
        for part in handed {
            for (end, whole, position) in [
                (End::Source, source, part.source),
                (End::Target, target, part.target),
            ] {
                let place = toy.position(whole, &position);
                let place = place.expect("a bond is handed down to a part the whole has");
                let allowed = place.below.image(Toy::brings(above, end));
                let brought = Toy::brings(part.bond, end);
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
        for source in &WHOLES {
            for target in &WHOLES {
                for bond in [Bond::Relation(Flow), Bond::Relation(Cast), Bond::Same] {
                    if let Ok(handed) = toy.hand_down(bond, source, target) {
                        check(&toy, bond, source, target, &handed);
                        handed_down += 1;
                    }
                }
            }
        }
        // Six pairs of equal wholes are the same and are cast, and a `Flow`
        // is handed down between those six and from an exclusive reference to
        // a shared one.
        assert_eq!(handed_down, 19);
    }

    #[test]
    fn a_whole_has_a_part_at_the_positions_below_its_number_of_parts() {
        let toy = Toy;
        let parts = |whole: &Whole| {
            (0..4u8)
                .filter(|at| toy.position(whole, at).is_some())
                .count()
        };
        assert_eq!(WHOLES.map(|whole| parts(&whole)), [0, 0, 2, 1, 1, 1]);
        let place = toy
            .position(&Whole::Pair, &1)
            .expect("a pair has a part at 1");
        assert_eq!(place.content, 101);
    }
}

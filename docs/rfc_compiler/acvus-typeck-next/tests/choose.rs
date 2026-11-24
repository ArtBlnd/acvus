//! The decision of a node that chooses an alternative (§5.3, §5.7, §5.8):
//! D1 to D6.

mod common;

use std::collections::{BTreeMap, BTreeSet};

use acvus_typeck_next::order::{Borrow, Constructor, Head};
use acvus_typeck_next::recording::{
    Alternative, Choice, Condition, Mode, Named, Read, Records, Witness,
};
use acvus_typeck_next::sample::{Literal, Sample};
use acvus_typeck_next::store::{
    Awaited, ChoiceId, Decision, InStore, Node, Outcome, Store, Text, with_text,
};

use common::permutations;

type Call<'s, const A: usize, const G: usize> = Choice<InStore<'s>, Sample, A, G, 0>;
type Candidate<'s, const A: usize, const G: usize> = Alternative<InStore<'s>, Sample, A, G, 0>;

fn shared() -> Head<Sample> {
    Head::Reference(Borrow::Shared)
}

fn unique() -> Head<Sample> {
    Head::Reference(Borrow::Mut)
}

fn has<'s>(
    node: Node<'s>,
    constructor: Option<Constructor<Sample>>,
) -> Condition<InStore<'s>, Sample> {
    Condition::new([Named::Constructor(node)], move |[witness]| {
        witness == Witness::Constructor(constructor.clone())
    })
}

fn is<'s>(node: Node<'s>, head: Head<Sample>) -> Condition<InStore<'s>, Sample> {
    Condition::new([Named::Decided(node)], move |[witness]| {
        witness == Witness::Decided(head.clone())
    })
}

/// An alternative that records nothing.
fn silent<'s, const A: usize, const G: usize>(
    origin: &'static str,
    condition: Condition<InStore<'s>, Sample>,
) -> Candidate<'s, A, G> {
    Alternative {
        origin,
        condition,
        records: Records::nothing(),
    }
}

/// A candidate whose result type is `head`: the node its choice may give a
/// constructor is the same node as a new one `head` is written at.
fn returning<'s, const A: usize>(
    origin: &'static str,
    condition: Condition<InStore<'s>, Sample>,
    head: Head<Sample>,
) -> Candidate<'s, A, 1> {
    Alternative {
        origin,
        condition,
        records: Records::new([], move |[], targets, recording| {
            let [result] = targets.given;
            let declared = recording.fresh();
            recording.written(declared.clone(), head.clone());
            recording.same(result, declared);
        }),
    }
}

/// The adjustment of a receiver, as far as a primitive goes: "as is" when
/// the receiver has the constructor reference, else `&x`.
fn adjustment<'s>(text: &mut Text<'s, Sample>, receiver: Node<'s>) -> ChoiceId<'s> {
    text.choice(Choice {
        origin: "x.f()",
        mode: Mode::Ordered,
        bounded: [receiver],
        given: [],
        owners: [],
        alternatives: vec![
            silent("as is", has(receiver, Some(Constructor::Reference))),
            Alternative {
                origin: "&x",
                condition: Condition::always(),
                records: Records::new([], |[], targets, recording| {
                    let [receiver] = targets.bounded;
                    recording.term(
                        Head::Reference(Borrow::Shared),
                        BTreeMap::from([("target", receiver)]),
                    );
                }),
            },
        ],
    })
}

fn chosen<'s>(store: &mut Store<'s, Sample>, choice: ChoiceId<'s>) -> &'static str {
    let Outcome::Chosen { origin, .. } = store.choose(choice) else {
        panic!("an alternative is chosen");
    };
    origin
}

/// D4, ordered: the first alternative whose condition holds is chosen, and
/// what it records is recorded on its targets and on nodes it makes.
#[test]
fn d4_ordered_chooses_the_first_alternative_that_holds() {
    with_text::<Sample, _, _>(|mut text| {
        let x = text.fresh();
        let receiver = adjustment(&mut text, x);
        let mut store = text.solve();
        assert_eq!(chosen(&mut store, receiver), "&x");
        let [(reference, "target", "&x")] = store.owners(x)[..] else {
            panic!("`x` is the target of one node");
        };
        assert_eq!(*store.decided(reference).unwrap().head(), shared());
    });
    with_text::<Sample, _, _>(|mut text| {
        let x = text.fresh();
        text.written(x, shared(), "text");
        let receiver = adjustment(&mut text, x);
        let mut store = text.solve();
        assert_eq!(chosen(&mut store, receiver), "as is");
        assert!(store.owners(x).is_empty());
    });
}

fn candidates<'s>(argument: Node<'s>, order: &[usize]) -> Vec<Candidate<'s, 1, 0>> {
    let declared = [
        silent("(u8)", has(argument, Some(Constructor::Point("u8")))),
        silent("(i32)", has(argument, Some(Constructor::Point("i32")))),
        silent("(&A)", has(argument, Some(Constructor::Reference))),
    ];
    order.iter().map(|index| declared[*index].clone()).collect()
}

fn pick<'s>(
    text: &mut Text<'s, Sample>,
    argument: Node<'s>,
    alternatives: Vec<Candidate<'s, 1, 0>>,
) -> ChoiceId<'s> {
    text.choice(Choice {
        origin: "pick(x)",
        mode: Mode::Unordered,
        bounded: [argument],
        given: [],
        owners: [],
        alternatives,
    })
}

/// D4, unordered: the condition that holds must be one, and which
/// alternative is chosen does not depend on the order they are declared in.
#[test]
fn d4_unordered_chooses_the_one_alternative_that_holds_in_every_order() {
    let chosen: BTreeSet<&'static str> = permutations(3)
        .iter()
        .map(|order| {
            with_text::<Sample, _, _>(|mut text| {
                let argument = text.fresh();
                text.written(argument, Head::Point("i32"), "1i32");
                let call = pick(&mut text, argument, candidates(argument, order));
                chosen(&mut text.solve(), call)
            })
        })
        .collect();
    assert_eq!(chosen, BTreeSet::from(["(i32)"]));
}

/// D4, §11: when the condition that holds is not one, the cause is every
/// alternative whose value is not false, and all of them when there is none.
#[test]
fn d4_a_rejection_names_the_alternatives_that_are_not_false() {
    with_text::<Sample, _, _>(|mut text| {
        let argument = text.fresh();
        text.written(argument, Head::Point("str"), "text");
        let none = pick(&mut text, argument, candidates(argument, &[0, 1, 2]));
        let several = pick(
            &mut text,
            argument,
            vec![
                silent("(str)", has(argument, Some(Constructor::Point("str")))),
                silent("(u8)", has(argument, Some(Constructor::Point("u8")))),
                silent("(T)", Condition::always()),
            ],
        );
        let mut store = text.solve();
        assert_eq!(
            store.choose(none),
            Outcome::Rejected {
                alternatives: vec!["(u8)", "(i32)", "(&A)"]
            }
        );
        assert_eq!(
            store.choose(several),
            Outcome::Rejected {
                alternatives: vec!["(str)", "(T)"]
            }
        );
    });
}

/// D1: a choice is decided once. Choosing again records nothing.
#[test]
fn d1_a_choice_is_decided_once() {
    with_text::<Sample, _, _>(|mut text| {
        let x = text.fresh();
        let receiver = adjustment(&mut text, x);
        let mut store = text.solve();
        assert_eq!(chosen(&mut store, receiver), "&x");
        let owners = store.owners(x);
        assert_eq!(store.choose(receiver), Outcome::Decided);
        assert_eq!(store.owners(x), owners);
        assert!(store.undecided_choices().is_empty());
    });
}

/// D2: a condition is given the values of what it names, in the order it
/// names them. What it does not name is not waited for.
#[test]
fn d2_a_condition_is_given_what_it_names() {
    with_text::<Sample, _, _>(|mut text| {
        let (first, unnamed, third) = (text.fresh(), text.fresh(), text.fresh());
        text.written(first, shared(), "text");
        text.written(third, Head::Point("u8"), "text");
        let call: ChoiceId<'_> = text.choice(Call::<0, 0> {
            origin: "call",
            mode: Mode::Ordered,
            bounded: [],
            given: [],
            owners: [],
            alternatives: vec![silent(
                "only",
                Condition::new(
                    [Named::Decided(third), Named::Constructor(first)],
                    |[decided, constructor]| {
                        decided == Witness::Decided(Head::Point("u8"))
                            && constructor == Witness::Constructor(Some(Constructor::Reference))
                    },
                ),
            )],
        });
        let mut store = text.solve();
        assert!(store.decided(unnamed).is_none());
        assert_eq!(chosen(&mut store, call), "only");
    });
}

/// §5.3, fifth row: a choice waits for the decisions its conditions name
/// and records nothing until they are there.
#[test]
fn row5_a_choice_waits_for_what_its_conditions_name() {
    with_text::<Sample, _, _>(|mut text| {
        let (argument, result) = (text.fresh(), text.fresh());
        let call = text.choice(Call::<0, 1> {
            origin: "g(x)",
            mode: Mode::Ordered,
            bounded: [],
            given: [result],
            owners: [],
            alternatives: vec![returning(
                "g(!)",
                is(argument, Head::Never),
                Head::Point("u8"),
            )],
        });
        let mut store = text.solve();
        assert_eq!(
            store.choose(call),
            Outcome::Waiting(vec![Named::Decided(argument)])
        );
        assert_eq!(store.awaited_by(call), [Awaited::Node(argument)]);
        assert!(store.decided(result).is_none());

        assert!(matches!(
            store.decide(argument, "x", |_, _, _| {}),
            Ok(Decision::Decided(_))
        ));
        assert_eq!(chosen(&mut store, call), "g(!)");
        assert_eq!(*store.decided(result).unwrap().head(), Head::Point("u8"));
    });
}

/// `x = g(x)` where `x` has another lower bound `&mut A`: the result of the
/// call is a lower bound of `x`, and the candidates are told apart by the
/// rest of the head of `x`.
fn feeding_back<'s>(
    text: &mut Text<'s, Sample>,
    alternatives: impl FnOnce(Node<'s>) -> Vec<Candidate<'s, 1, 1>>,
) -> (Node<'s>, ChoiceId<'s>) {
    let (x, other, result) = (text.fresh(), text.fresh(), text.fresh());
    text.written(other, unique(), "&mut a");
    text.lower(other, x, "let x");
    text.lower(result, x, "x = g(x)");
    let call = text.choice(Choice {
        origin: "g(x)",
        mode: Mode::Unordered,
        bounded: [x],
        given: [result],
        owners: [],
        alternatives: alternatives(x),
    });
    (x, call)
}

/// D5, §5.7: the choice waits for `x` and `x` for the choice. Neither
/// condition has a value, two alternatives are not false, and the choice is
/// rejected with both.
#[test]
fn d5_in_a_cycle_two_alternatives_that_are_not_false_are_a_rejection() {
    with_text::<Sample, _, _>(|mut text| {
        let (x, call) = feeding_back(&mut text, |x| {
            vec![
                returning("g(&mut A) -> &mut A", is(x, unique()), unique()),
                returning("g(&A) -> &A", is(x, shared()), shared()),
            ]
        });
        let mut store = text.solve();
        assert_eq!(store.awaited_by(call), [Awaited::Node(x)]);
        assert_eq!(
            store.choose(call),
            Outcome::Rejected {
                alternatives: vec!["g(&mut A) -> &mut A", "g(&A) -> &A"],
            }
        );
    });
}

/// D5, §5.7: a condition that has a value and is false leaves one
/// alternative, and the choice is decided to it though its own condition
/// has no value. Nothing else is inferred.
#[test]
fn d5_in_a_cycle_the_one_alternative_that_is_not_false_is_chosen() {
    with_text::<Sample, _, _>(|mut text| {
        let (x, call) = feeding_back(&mut text, |x| {
            vec![
                returning(
                    "g(u8) -> u8",
                    has(x, Some(Constructor::Point("u8"))),
                    Head::Point("u8"),
                ),
                returning("g(&A) -> &A", is(x, shared()), shared()),
            ]
        });
        let mut store = text.solve();
        assert_eq!(chosen(&mut store, call), "g(&A) -> &A");
        assert!(matches!(
            store.decide(x, "x", |_, _, _| {}),
            Ok(Decision::Decided(_))
        ));
        assert_eq!(*store.decided(x).unwrap().head(), shared());
    });
}

/// A call with `argument` for its argument and `result` for its result.
fn call_on<'s>(
    text: &mut Text<'s, Sample>,
    origin: &'static str,
    argument: Node<'s>,
    result: Node<'s>,
    alternatives: Vec<Candidate<'s, 1, 1>>,
) -> ChoiceId<'s> {
    text.choice(Choice {
        origin,
        mode: Mode::Unordered,
        bounded: [argument],
        given: [result],
        owners: [],
        alternatives,
    })
}

/// D5, §5.7: a choice in a cycle is rejected only when no choice of the
/// cycle can be decided. While another can, it waits.
#[test]
fn d5_a_choice_in_a_cycle_waits_while_another_of_the_cycle_can_be_decided() {
    with_text::<Sample, _, _>(|mut text| {
        let (x, other, first_result, second_result) =
            (text.fresh(), text.fresh(), text.fresh(), text.fresh());
        text.written(other, unique(), "&mut a");
        text.lower(other, x, "let x");
        text.lower(first_result, x, "x = g(x)");
        text.lower(second_result, x, "x = h(x)");
        let undecidable = call_on(
            &mut text,
            "g(x)",
            x,
            first_result,
            vec![
                returning("g(&mut A)", is(x, unique()), unique()),
                returning("g(&A)", is(x, shared()), shared()),
            ],
        );
        let decidable = call_on(
            &mut text,
            "h(x)",
            x,
            second_result,
            vec![
                returning(
                    "h(u8)",
                    has(x, Some(Constructor::Point("u8"))),
                    Head::Point("u8"),
                ),
                returning("h(&A)", is(x, shared()), shared()),
            ],
        );
        let mut store = text.solve();
        assert_eq!(
            store.choose(undecidable),
            Outcome::Waiting(vec![Named::Decided(x)])
        );
        assert_eq!(chosen(&mut store, decidable), "h(&A)");
        assert_eq!(
            store.choose(undecidable),
            Outcome::Rejected {
                alternatives: vec!["g(&mut A)", "g(&A)"]
            }
        );
    });
}

/// `let y = 0u8; let x = h(y); x.f();` with `h(u8) -> &A` and `h(u16) -> A`:
/// the head of the call's result is written only when a candidate is chosen.
fn result_of_a_choice<'s>(text: &mut Text<'s, Sample>) -> (Node<'s>, ChoiceId<'s>, ChoiceId<'s>) {
    let (y, result, x) = (text.fresh(), text.fresh(), text.fresh());
    text.written(y, Head::Point("u8"), "0u8");
    text.lower(result, x, "let x");
    let selection = text.choice(Choice {
        origin: "h(y)",
        mode: Mode::Unordered,
        bounded: [y],
        given: [result],
        owners: [],
        alternatives: vec![
            returning(
                "h(u8) -> &A",
                has(y, Some(Constructor::Point("u8"))),
                shared(),
            ),
            returning(
                "h(u16) -> A",
                has(y, Some(Constructor::Point("u16"))),
                Head::Point("A"),
            ),
        ],
    });
    let receiver = adjustment(text, x);
    (x, selection, receiver)
}

/// D6, §1.3: that `x` has no constructor is not read while the choice among
/// the candidates of `h` may still write one. The adjustment waits, and is
/// "as is" in either order.
#[test]
fn d6_no_constructor_is_read_only_when_nothing_may_give_one() {
    for adjustment_first in [true, false] {
        with_text::<Sample, _, _>(|mut text| {
            let (x, selection, receiver) = result_of_a_choice(&mut text);
            let mut store = text.solve();
            assert_eq!(store.awaited_by(receiver), [Awaited::Choice(selection)]);
            if adjustment_first {
                assert_eq!(
                    store.choose(receiver),
                    Outcome::Waiting(vec![Named::Constructor(x)])
                );
                assert!(store.owners(x).is_empty());
            }
            assert_eq!(chosen(&mut store, selection), "h(u8) -> &A");
            assert!(store.awaited_by(receiver).is_empty());
            assert_eq!(chosen(&mut store, receiver), "as is");
        });
    }
}

/// D6, §1.3, and §5.8 table, second row: `let x; x = x.clone();`. The one
/// that depends is not counted among what may give: `x` has no constructor.
#[test]
fn d6_what_only_the_call_itself_may_give_is_not_waited_for() {
    with_text::<Sample, _, _>(|mut text| {
        let (x, result) = (text.fresh(), text.fresh());
        text.lower(result, x, "x = ");
        let call = text.choice(Call::<1, 1> {
            origin: "x.clone()",
            mode: Mode::Ordered,
            bounded: [x],
            given: [result],
            owners: [],
            alternatives: vec![silent("no constructor", has(x, None))],
        });
        let mut store = text.solve();
        assert_eq!(chosen(&mut store, call), "no constructor");
    });
}

/// D6, §6.1: a call is one unit. A choice that an alternative records is of
/// the call of the choice that recorded it, so what it may give does not
/// hold back its own reading; the first choice of the call declared it.
#[test]
fn d6_the_choices_of_one_call_do_not_wait_for_each_other() {
    with_text::<Sample, _, _>(|mut text| {
        let (x, result) = (text.fresh(), text.fresh());
        text.lower(result, x, "x = ");
        let first = text.choice(Call::<1, 1> {
            origin: "x.clone()",
            mode: Mode::Ordered,
            bounded: [x],
            given: [result],
            owners: [],
            alternatives: vec![Alternative {
                origin: "as is",
                condition: has(x, None),
                records: Records::new([], |[], targets, recording| {
                    let ([x], [result]) = (targets.bounded, targets.given);
                    recording.choice(Choice {
                        origin: "clone(x)",
                        mode: Mode::Unordered,
                        bounded: [],
                        given: [result],
                        owners: [],
                        alternatives: vec![Alternative {
                            origin: "clone<T>(T) -> T",
                            condition: Condition::new(
                                [Named::Constructor(x.into())],
                                |[witness]| witness == Witness::Constructor(None),
                            ),
                            records: Records::nothing(),
                        }],
                    });
                }),
            }],
        });
        let mut store = text.solve();
        assert_eq!(chosen(&mut store, first), "as is");
        let [second] = store.undecided_choices()[..] else {
            panic!("the alternative recorded one choice");
        };
        assert!(store.awaited_by(second).is_empty());
        assert_eq!(chosen(&mut store, second), "clone<T>(T) -> T");
    });
}

/// A call that gives its argument a parameter when the argument has no
/// constructor (§6.4, third row).
fn giving_a_parameter<'s>(
    text: &mut Text<'s, Sample>,
    origin: &'static str,
    argument: Node<'s>,
    parameter: Head<Sample>,
) -> ChoiceId<'s> {
    text.choice(Call::<1, 0> {
        origin,
        mode: Mode::Ordered,
        bounded: [argument],
        given: [],
        owners: [],
        alternatives: vec![Alternative {
            origin,
            condition: has(argument, None),
            records: Records::new([], move |[], targets, recording| {
                let [argument] = targets.bounded;
                let written = recording.fresh();
                recording.written(written.clone(), parameter.clone());
                recording.parameter(argument, written);
            }),
        }],
    })
}

/// D6, §1.3: what can give a component a constructor is what can record a
/// lower bound relation or "the same node" on it. A choice that records only
/// upper bounds on a node holds back no reading of that node. `let a; g(a); h(a);`: both parameters are upper
/// bounds of `a`, in either order, and `a` is rejected for having two.
#[test]
fn d6_recording_an_upper_bound_holds_no_reading_back() {
    for order in permutations(2) {
        with_text::<Sample, _, _>(|mut text| {
            let a = text.fresh();
            let calls = [
                giving_a_parameter(&mut text, "g(a)", a, Head::Point("slice")),
                giving_a_parameter(&mut text, "h(a)", a, Head::Point("Vec")),
            ];
            let mut store = text.solve();
            for index in order {
                assert!(store.awaited_by(calls[index]).is_empty());
                assert!(matches!(store.choose(calls[index]), Outcome::Chosen { .. }));
            }
            assert_eq!(store.parameters(a).len(), 2);
            assert!(matches!(
                store.decide(a, "a", |_, _, _| {}),
                Ok(Decision::Rejected { .. })
            ));
        });
    }
}

/// D6, §10: `pick2(0 as _, y)`. That the result of an `as` has no
/// constructor is not read before the operand is decided: the decided head
/// of the operand is the constructor.
#[test]
fn d6_the_result_of_as_has_no_constructor_only_once_the_operand_is_decided() {
    with_text::<Sample, _, _>(|mut text| {
        let (operand, result) = (text.fresh(), text.fresh());
        text.domain(operand, Literal::Integer, "0");
        text.as_(operand, result, "0 as _");
        let call = pick(
            &mut text,
            result,
            vec![
                silent("(i32, i32)", has(result, Some(Constructor::Point("i32")))),
                silent("(u8, u8)", has(result, None)),
            ],
        );
        let mut store = text.solve();
        assert_eq!(
            store.choose(call),
            Outcome::Waiting(vec![Named::Constructor(result)])
        );
        assert_eq!(store.awaited_by(call), [Awaited::Node(operand)]);
        assert!(matches!(
            store.decide(operand, "0", |_, _, _| {}),
            Ok(Decision::Decided(_))
        ));
        assert_eq!(chosen(&mut store, call), "(i32, i32)");
    });
}

/// D6, §5.2: that a part has no constructor is not read before the
/// decisions that record on it as a part.
#[test]
fn d6_a_part_has_no_constructor_only_once_its_owner_is_decided() {
    with_text::<Sample, _, _>(|mut text| {
        let owner = text.fresh();
        let part = text.part_of(owner, "T", "text");
        let call = pick(&mut text, part, vec![silent("(T)", has(part, None))]);
        let mut store = text.solve();
        assert_eq!(
            store.choose(call),
            Outcome::Waiting(vec![Named::Constructor(part)])
        );
        assert_eq!(store.awaited_by(call), [Awaited::Node(owner)]);
        assert!(matches!(
            store.decide(owner, "owner", |_, _, _| {}),
            Ok(Decision::Decided(_))
        ));
        assert_eq!(chosen(&mut store, call), "(T)");
    });
}

/// D6, §5.2: a choice that may give a node a lower bound may, through the
/// decision of the upper bound, give the node's parts a constructor. That a
/// part has none is not read before that choice is decided.
#[test]
fn d6_what_may_give_a_node_a_lower_bound_holds_back_its_parts() {
    with_text::<Sample, _, _>(|mut text| {
        let (owner, pending) = (text.fresh(), text.fresh());
        text.written(owner, Head::Point("Vec"), "Vec::new()");
        let part = text.part_of(owner, "T", "text");
        let lowering = text.choice(Call::<0, 1> {
            origin: "return v",
            mode: Mode::Ordered,
            bounded: [],
            given: [owner],
            owners: [],
            alternatives: vec![silent("only", is(pending, Head::Never))],
        });
        let reading = pick(&mut text, part, vec![silent("(T)", has(part, None))]);
        let mut store = text.solve();
        assert_eq!(store.awaited_by(reading), [Awaited::Choice(lowering)]);
        assert!(matches!(
            store.decide(pending, "pending", |_, _, _| {}),
            Ok(Decision::Decided(_))
        ));
        assert_eq!(chosen(&mut store, lowering), "only");
        assert_eq!(chosen(&mut store, reading), "(T)");
    });
}

/// D6, §6.3: the condition of a candidate names the constructors of the
/// argument's nodes, below its head too. A choice an alternative records
/// names a part of a node it was given only to bound, and is given nothing
/// to record there.
#[test]
fn d6_a_condition_names_a_part_it_does_not_own() {
    with_text::<Sample, _, _>(|mut text| {
        let argument = text.fresh();
        text.written(argument, Head::Point("Vec"), "make()");
        let element = text.part_of(argument, "T", "Vec<u8>");
        text.written(element, Head::Point("u8"), "u8");
        let call = text.choice(Call::<1, 0> {
            origin: "g(a)",
            mode: Mode::Ordered,
            bounded: [argument],
            given: [],
            owners: [],
            alternatives: vec![Alternative {
                origin: "as is",
                condition: Condition::always(),
                records: Records::new([], |[], targets, recording| {
                    let [argument] = targets.bounded;
                    let element = Read::from(argument).part("T");
                    recording.choice(Choice {
                        origin: "g(Vec<u8>)",
                        mode: Mode::Unordered,
                        bounded: [],
                        given: [],
                        owners: [],
                        alternatives: vec![Alternative {
                            origin: "g(Vec<u8>)",
                            condition: Condition::new(
                                [Named::Constructor(element)],
                                |[witness]| {
                                    witness == Witness::Constructor(Some(Constructor::Point("u8")))
                                },
                            ),
                            records: Records::nothing(),
                        }],
                    });
                }),
            }],
        });
        let mut store = text.solve();
        assert_eq!(chosen(&mut store, call), "as is");
        let [candidates] = store.undecided_choices()[..] else {
            panic!("the alternative recorded one choice");
        };
        assert_eq!(store.dependencies(element), []);
        assert_eq!(chosen(&mut store, candidates), "g(Vec<u8>)");
    });
}

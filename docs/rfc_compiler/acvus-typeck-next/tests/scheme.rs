//! A graph as a value and its instances (§1.4, §7): E1 to E4.

mod common;

use acvus_typeck_next::order::{Borrow, Constructor, Head};
use acvus_typeck_next::recording::{
    Alternative, Choice, Condition, Mode, Named, Records, Scheme, Witness,
};
use acvus_typeck_next::sample::Sample;
use acvus_typeck_next::store::{Awaited, Decision, Dependency, Outcome, with_text};

/// The template of `|x| last = x`: a parameter, and a capture that receives
/// a bound from it. It exports the parameter.
fn remember() -> Scheme<Sample, 0, 1, 0, 1> {
    Scheme::new(|captures, recording| {
        let [last] = captures.given;
        let parameter = recording.fresh();
        recording.lower(parameter.clone(), last);
        [parameter]
    })
}

/// The declaration of `id<T>: T -> T`: a hole and a result, and no capture.
fn identity() -> Scheme<Sample, 0, 0, 0, 2> {
    Scheme::new(|_, recording| {
        let (hole, result) = (recording.fresh(), recording.fresh());
        recording.lower(hole.clone(), result.clone());
        [hole, result]
    })
}

/// E2: instantiation keeps the relations. A generalized node goes to a new
/// node in each instance, and a captured node to itself.
#[test]
fn e2_generalized_nodes_are_new_per_instance_and_captures_are_themselves() {
    with_text::<Sample, _, _>(|mut text| {
        let scheme = remember();
        let last = text.fresh();
        let [one] = text.instantiate(&scheme, [], [last], [], "remember(1u8)");
        let [other] = text.instantiate(&scheme, [], [last], [], "remember(1u16)");
        let store = text.solve();
        assert_ne!(one, other);
        assert!(!store.is_same(one, other));
        assert_eq!(
            store.lowers(last),
            [(one, "remember(1u8)"), (other, "remember(1u16)")]
        );
        assert_eq!(store.uppers(one), [(last, "remember(1u8)")]);
    });
}

/// E2, §6.1: a choice in a scheme is, in each instance, a call of its own.
#[test]
fn e2_a_choice_in_a_scheme_is_a_call_of_each_instance() {
    let scheme: Scheme<Sample, 0, 0, 0, 1> = Scheme::new(|_, recording| {
        let (argument, result) = (recording.fresh(), recording.fresh());
        recording.choice(Choice {
            origin: "f(x)",
            mode: Mode::Ordered,
            bounded: [argument.into()],
            given: [result.clone().into()],
            owners: [],
            alternatives: vec![Alternative {
                origin: "only",
                condition: Condition::always(),
                records: Records::new([], |[], targets, recording| {
                    let [result] = targets.given;
                    let declared = recording.fresh();
                    recording.written(declared.clone(), Head::Point("u8"));
                    recording.same(result, declared);
                }),
            }],
        });
        [result]
    });
    with_text::<Sample, _, _>(|mut text| {
        let [one] = text.instantiate(&scheme, [], [], [], "call 1");
        let [other] = text.instantiate(&scheme, [], [], [], "call 2");
        let mut store = text.solve();
        let [Dependency::Choice(of_one)] = store.dependencies(one)[..] else {
            panic!("the result waits for the choice of its instance");
        };
        let [Dependency::Choice(of_other)] = store.dependencies(other)[..] else {
            panic!("the result waits for the choice of its instance");
        };
        assert_ne!(of_one, of_other);
        assert!(matches!(store.choose(of_one), Outcome::Chosen { .. }));
        assert!(store.decided(one).is_some());
        assert!(store.decided(other).is_none());
    });
}

/// E3: an alternative records an instance on its own targets, and relates
/// what the instance exports.
#[test]
fn e3_an_alternative_records_an_instance() {
    with_text::<Sample, _, _>(|mut text| {
        let (argument, result) = (text.fresh(), text.fresh());
        text.written(argument, Head::Reference(Borrow::Mut), "&mut a");
        let declaration = identity();
        let call = text.choice(Choice {
            origin: "id(x)",
            mode: Mode::Ordered,
            bounded: [],
            given: [argument, result],
            owners: [],
            alternatives: vec![Alternative {
                origin: "id<T>: T -> T",
                condition: Condition::new([Named::Constructor(argument)], |[witness]| {
                    witness == Witness::Constructor(Some(Constructor::Reference))
                }),
                records: Records::new([], move |[], targets, recording| {
                    let [argument, result] = targets.given;
                    let [hole, returned] = recording.instantiate(&declaration, [], [], []);
                    recording.lower(argument, hole);
                    recording.lower(returned, result);
                }),
            }],
        });
        let mut store = text.solve();
        assert!(matches!(store.choose(call), Outcome::Chosen { .. }));
        let [(returned, _)] = store.lowers(result)[..] else {
            panic!("the result has the instance's result below it");
        };
        let [(hole, _)] = store.lowers(returned)[..] else {
            panic!("the instance keeps the relation of the scheme");
        };
        assert_eq!(store.lowers(hole), [(argument, "id<T>: T -> T")]);
        for node in [hole, returned, result] {
            assert!(matches!(
                store.decide(node, "decision", |_, _, _| {}),
                Ok(Decision::Decided(_))
            ));
        }
        assert_eq!(
            *store.decided(result).unwrap().head(),
            Head::Reference(Borrow::Mut)
        );
    });
}

/// E3: a scheme may be an instance of another and export what that exports.
#[test]
fn e3_a_scheme_exports_what_an_instance_in_it_exports() {
    let inner = identity();
    let outer: Scheme<Sample, 0, 1, 0, 1> = Scheme::new(move |captures, recording| {
        let [capture] = captures.given;
        let [hole, result] = recording.instantiate(&inner, [], [], []);
        recording.lower(result, capture);
        [hole]
    });
    with_text::<Sample, _, _>(|mut text| {
        let capture = text.fresh();
        let [hole] = text.instantiate(&outer, [], [capture], [], "outer");
        let store = text.solve();
        let [(result, "outer")] = store.lowers(capture)[..] else {
            panic!("the inner result is below the capture");
        };
        assert_eq!(store.lowers(result), [(hole, "outer")]);
    });
}

/// E4: a scheme holds no node, so one value is instantiated in two stores.
#[test]
fn e4_one_scheme_is_instantiated_in_any_store() {
    let scheme = identity();
    for call in ["id(1u8)", "id(\"a\")"] {
        with_text::<Sample, _, _>(|mut text| {
            let [hole, result] = text.instantiate(&scheme, [], [], [], call);
            text.written(hole, Head::Reference(Borrow::Mut), call);
            let store = text.solve();
            assert_eq!(store.lowers(result), [(hole, call)]);
            assert!(store.constructor(result).is_some());
        });
    }
}

/// E2, §6.1: a choice of an instance is not of the call that made the
/// instance. A later choice of that call waits for it as for any other
/// call's choice that may give the node a constructor.
#[test]
fn e2_a_choice_of_an_instance_is_another_call() {
    let body: Scheme<Sample, 0, 1, 0, 0> = Scheme::new(|captures, recording| {
        let [capture] = captures.given;
        let pending = recording.fresh();
        recording.choice(Choice {
            origin: "a call in the body",
            mode: Mode::Ordered,
            bounded: [],
            given: [capture],
            owners: [],
            alternatives: vec![Alternative {
                origin: "only",
                condition: Condition::new([Named::Decided(pending.into())], |[_]| true),
                records: Records::nothing(),
            }],
        });
        []
    });
    with_text::<Sample, _, _>(|mut text| {
        let node = text.fresh();
        let call = text.choice(Choice {
            origin: "f()",
            mode: Mode::Ordered,
            bounded: [],
            given: [node],
            owners: [],
            alternatives: vec![Alternative {
                origin: "the closure",
                condition: Condition::always(),
                records: Records::new([], move |[], targets, recording| {
                    let [node] = targets.given;
                    let [] = recording.instantiate(&body, [], [node.clone()], []);
                    recording.choice(Choice {
                        origin: "the same call",
                        mode: Mode::Ordered,
                        bounded: [],
                        given: [node.clone()],
                        owners: [],
                        alternatives: vec![Alternative {
                            origin: "no constructor",
                            condition: Condition::new(
                                [Named::Constructor(node.into())],
                                |[witness]| witness == Witness::Constructor(None),
                            ),
                            records: Records::nothing(),
                        }],
                    });
                }),
            }],
        });
        let mut store = text.solve();
        assert!(matches!(store.choose(call), Outcome::Chosen { .. }));
        let [in_the_body, of_the_call] = store.undecided_choices()[..] else {
            panic!("the instance and the alternative each recorded a choice");
        };
        assert_eq!(
            store.awaited_by(of_the_call),
            [Awaited::Choice(in_the_body)]
        );
    });
}

//! The decision of a node (§5.1, §5.2, §5.3, §5.5): C1 to C5, the rows of
//! dependence, the three steps, and the two cases of the same node.

mod common;

use std::collections::BTreeMap;

use acvus_typeck_next::order::{Borrow, Head, Type};
use acvus_typeck_next::recording::{Alternative, Choice, Condition, Mode, Records};
use acvus_typeck_next::sample::{Literal, Sample};
use acvus_typeck_next::store::{
    Decision, Dependency, Mismatch, Node, NotSame, Outcome, Pending, Store, Why, with_text,
};

use common::{Fact, fresh, record, solved};

fn shared() -> Head<Sample> {
    Head::Reference(Borrow::Shared)
}

fn unique() -> Head<Sample> {
    Head::Reference(Borrow::Mut)
}

/// Decides `node` with a decision that records nothing on parts.
fn decide<'s>(
    store: &mut Store<'s, Sample>,
    node: Node<'s>,
) -> Result<Decision<'s, Sample>, Pending<'s>> {
    store.decide(node, "decision", |_, _, _| {})
}

fn decided<'s>(store: &mut Store<'s, Sample>, node: Node<'s>) -> Head<Sample> {
    let Ok(Decision::Decided(decided)) = decide(store, node) else {
        panic!("the node is decided to a head");
    };
    decided.head().clone()
}

fn rejected<'s>(store: &mut Store<'s, Sample>, node: Node<'s>) -> Why {
    let Ok(Decision::Rejected { why, .. }) = decide(store, node) else {
        panic!("the decision of the node is a rejection");
    };
    why
}

/// The decision of an opaque head: the parts of the lower bounds at `key`
/// and the part of the node are the same node (§5.2).
fn decide_opaque<'s>(
    store: &mut Store<'s, Sample>,
    node: Node<'s>,
    key: &'static str,
) -> Result<Decision<'s, Sample>, Pending<'s>> {
    store.decide(node, "decision", move |_, related, recording| {
        for lower in related.lowers {
            recording.same(lower.part(key), related.own.part(key));
        }
    })
}

/// C1: a node has one decision.
#[test]
fn c1_a_node_is_decided_once() {
    solved(
        1,
        &[(Fact::Domain(0, Literal::Integer), "0")],
        |mut store, nodes| {
            assert_eq!(decided(&mut store, nodes[0]), Head::Point("i32"));
            assert_eq!(decide(&mut store, nodes[0]), Err(Pending::Decided));
            assert_eq!(*store.decided(nodes[0]).unwrap().head(), Head::Point("i32"));
        },
    );
}

/// C5: a node the text writes a head at is decided from the start.
#[test]
fn c5_a_written_node_is_decided_from_the_start() {
    solved(
        1,
        &[(Fact::Written(0, shared()), "&")],
        |mut store, nodes| {
            assert_eq!(*store.decided(nodes[0]).unwrap().head(), shared());
            assert_eq!(decide(&mut store, nodes[0]), Err(Pending::Decided));
        },
    );
}

/// §5.3, first row: a node waits for its lower bounds, and one that a lower
/// bound gives a head does not wait for what is above it.
#[test]
fn row1_a_node_waits_for_its_lower_bounds() {
    let (source, middle, top) = (0, 1, 2);
    let chain = [
        (Fact::Lower(source, middle), "a"),
        (Fact::Lower(middle, top), "b"),
    ];
    solved(3, &chain, |mut store, nodes| {
        assert_eq!(
            store.dependencies(nodes[top]),
            [Dependency::Lower(nodes[middle])]
        );
        assert_eq!(
            decide(&mut store, nodes[top]),
            Err(Pending::Waits(vec![Dependency::Lower(nodes[middle])]))
        );
        assert!(store.decided(nodes[top]).is_none());
    });
    let written = [(Fact::Written(source, shared()), "&")];
    solved(
        3,
        &[&chain[..], &written[..]].concat(),
        |mut store, nodes| {
            assert_eq!(store.dependencies(nodes[middle]), []);
            assert_eq!(decided(&mut store, nodes[middle]), shared());
            assert_eq!(decided(&mut store, nodes[top]), shared());
        },
    );
}

/// §5.3, second row, and §5.5, second case: a node whose lower bounds join
/// to `!`, as one without a lower bound, waits for its upper bounds, and it
/// and its upper bound are the same node.
#[test]
fn row2_a_node_without_lower_bounds_waits_for_its_upper_bounds() {
    let (x, y, parameter) = (0, 1, 2);
    let facts = [
        (Fact::Lower(x, y), "let y = x"),
        (Fact::Parameter(x, parameter), "g(x)"),
    ];
    solved(3, &facts, |mut store, nodes| {
        assert_eq!(
            store.dependencies(nodes[x]),
            [
                Dependency::Upper(nodes[y]),
                Dependency::Parameter(nodes[parameter])
            ]
        );
        assert_eq!(store.dependencies(nodes[y]), [Dependency::Lower(nodes[x])]);
        // It waits for more than its upper bound: not yet the same node.
        assert_eq!(
            store.same_as_upper_bound(nodes[x], nodes[y], "same"),
            Err(NotSame)
        );
    });
    let written = [(Fact::Written(parameter, Head::Point("slice")), "g(&[u8])")];
    solved(
        3,
        &[&facts[..], &written[..]].concat(),
        |mut store, nodes| {
            assert_eq!(store.dependencies(nodes[x]), [Dependency::Upper(nodes[y])]);
            assert_eq!(
                store.same_as_upper_bound(nodes[y], nodes[x], "same"),
                Err(NotSame)
            );
            assert_eq!(
                store.same_as_upper_bound(nodes[x], nodes[y], "same"),
                Ok(())
            );
            assert!(store.is_same(nodes[x], nodes[y]));
            assert_eq!(store.dependencies(nodes[x]), []);
            assert_eq!(decided(&mut store, nodes[y]), Head::Point("slice"));
        },
    );
}

/// §5.1 with §5.3, second row: lower bounds that are all `!` are as none.
#[test]
fn row2_lower_bounds_that_are_all_never_are_as_none() {
    let (diverges, x, y) = (0, 1, 2);
    let facts = [
        (Fact::Written(diverges, Head::Never), "return"),
        (Fact::Lower(diverges, x), "then"),
        (Fact::Lower(x, y), "let y = x"),
    ];
    solved(3, &facts, |mut store, nodes| {
        assert_eq!(store.dependencies(nodes[x]), [Dependency::Upper(nodes[y])]);
        assert_eq!(store.dependencies(nodes[y]), [Dependency::Lower(nodes[x])]);
        assert_eq!(
            store.same_as_upper_bound(nodes[x], nodes[y], "same"),
            Ok(())
        );
        assert_eq!(decided(&mut store, nodes[x]), Head::Never);
    });
}

/// §5.3, third row: a node waits for every choice that may record on it:
/// one that names the node, one that owns a node it is a part of, and one
/// that may give such a node a lower bound.
#[test]
fn row3_a_node_waits_for_choices_that_may_record_on_it() {
    with_text::<Sample, _, _>(|mut text| {
        let nodes = fresh(&mut text, 4);
        let (argument, result, owner, other) = (nodes[0], nodes[1], nodes[2], nodes[3]);
        text.written(owner, shared(), "&");
        let part = text.part_of(owner, "target", "text");
        let deep = text.part_of(part, "target", "text");
        text.written(part, shared(), "&");
        text.written(result, Head::Point("Vec"), "Vec::new()");
        let element = text.part_of(result, "T", "text");
        let call = text.choice(Choice {
            origin: "call",
            mode: Mode::Ordered,
            bounded: [argument],
            given: [result],
            owners: [owner],
            alternatives: vec![Alternative {
                origin: "only",
                condition: Condition::always(),
                records: Records::nothing(),
            }],
        });
        let mut store = text.solve();
        // A lower bound the choice gives `result` reaches its parts (§5.2).
        for waiting in [argument, deep, element] {
            assert_eq!(store.dependencies(waiting), [Dependency::Choice(call)]);
        }
        assert_eq!(store.dependencies(other), []);
        assert!(matches!(store.choose(call), Outcome::Chosen { .. }));
        for free in [argument, deep, element] {
            assert_eq!(store.dependencies(free), []);
        }
    });
}

/// §5.3, fourth row, and the decision named in the third: a part waits for
/// the nodes it is a part of, and for the nodes those are lower bounds of.
#[test]
fn row4_a_part_waits_for_its_owners_and_for_what_they_are_below() {
    with_text::<Sample, _, _>(|mut text| {
        let nodes = fresh(&mut text, 3);
        let (owner, above, source) = (nodes[0], nodes[1], nodes[2]);
        let part = text.part_of(owner, "T", "text");
        let deep = text.part_of(part, "T", "text");
        text.lower(owner, above, "let");
        text.lower(source, owner, "let");
        text.written(source, Head::Point("Vec"), "Vec::new()");
        let mut store = text.solve();
        assert_eq!(
            store.dependencies(part),
            [Dependency::Owner(owner), Dependency::Above(above)]
        );
        assert_eq!(
            store.dependencies(deep),
            [
                Dependency::Owner(owner),
                Dependency::Owner(part),
                Dependency::Above(above)
            ]
        );
        assert_eq!(decided(&mut store, owner), Head::Point("Vec"));
        assert_eq!(store.dependencies(part), [Dependency::Above(above)]);
        assert_eq!(decided(&mut store, above), Head::Point("Vec"));
        assert_eq!(store.dependencies(part), []);
        assert_eq!(store.dependencies(deep), [Dependency::Owner(part)]);
    });
}

/// §5.1, first step: the head is the join of the lower bounds, and the
/// upper bounds are not read.
#[test]
fn step1_the_head_is_the_join_of_the_lower_bounds() {
    let facts = [
        (Fact::Written(0, unique()), "&mut"),
        (Fact::Lower(0, 1), "let"),
        (Fact::Written(2, Head::Point("u8")), "take(u8)"),
        (Fact::Parameter(1, 2), "take(x)"),
    ];
    solved(3, &facts, |mut store, nodes| {
        assert_eq!(store.dependencies(nodes[1]), []);
        assert_eq!(decided(&mut store, nodes[1]), unique());
    });
}

/// §5.1, first step: a join outside the domain is a rejection, with all the
/// bounds as its cause.
#[test]
fn step1_a_join_outside_the_domain_is_rejected() {
    let facts = [
        (Fact::Written(0, Head::Point("str")), "\"a\""),
        (Fact::Lower(0, 1), "let"),
        (Fact::Domain(1, Literal::Integer), "0"),
    ];
    solved(2, &facts, |mut store, nodes| {
        let Ok(Decision::Rejected { why, bounds, .. }) = decide(&mut store, nodes[1]) else {
            panic!("`str` is outside the domain");
        };
        assert_eq!(why, Why::OutsideDomain);
        assert_eq!(bounds.lowers, [(nodes[0], "let")]);
        assert_eq!(bounds.domains, [(Literal::Integer, "0")]);
        assert_eq!(decide(&mut store, nodes[1]), Err(Pending::Decided));
        assert!(store.decided(nodes[1]).is_none());
    });
}

/// §5.1, second step: the upper bounds in the domain must be one head. They
/// are not joined: `g(&mut u8)` and `h(&u8)` reject the argument.
#[test]
fn step2_upper_bounds_are_one_head_or_a_rejection() {
    let parameters = |one: Head<Sample>, other: Head<Sample>| {
        [
            (Fact::Written(1, one), "g"),
            (Fact::Written(2, other), "h"),
            (Fact::Parameter(0, 1), "g(x)"),
            (Fact::Parameter(0, 2), "h(x)"),
        ]
    };
    solved(3, &parameters(shared(), shared()), |mut store, nodes| {
        assert_eq!(decided(&mut store, nodes[0]), shared());
    });
    solved(3, &parameters(unique(), shared()), |mut store, nodes| {
        let Ok(Decision::Rejected { why, bounds, .. }) = decide(&mut store, nodes[0]) else {
            panic!("the upper bounds are two heads");
        };
        assert_eq!(why, Why::NotOneUpperBound);
        assert_eq!(
            bounds.parameters,
            [(nodes[1], unique(), "g(x)"), (nodes[2], shared(), "h(x)")]
        );
    });
    // Of the upper bounds, those in the domain count.
    let literal = [(Fact::Domain(0, Literal::Integer), "0")];
    let facts = parameters(Head::Point("u8"), Head::Point("String"));
    solved(
        3,
        &[&facts[..], &literal[..]].concat(),
        |mut store, nodes| {
            assert_eq!(decided(&mut store, nodes[0]), Head::Point("u8"));
        },
    );
    let facts = parameters(Head::Point("str"), Head::Point("String"));
    solved(
        3,
        &[&facts[..], &literal[..]].concat(),
        |mut store, nodes| {
            assert_eq!(rejected(&mut store, nodes[0]), Why::NotOneUpperBound);
        },
    );
}

/// §5.1, third step: without a bound the head is the fallback of the
/// domain, and `!` without a domain. Domains with no type together reject.
#[test]
fn step3_the_fallback_of_the_domain() {
    solved(1, &[], |mut store, nodes| {
        assert_eq!(decided(&mut store, nodes[0]), Head::Never);
    });
    solved(
        1,
        &[(Fact::Domain(0, Literal::Float), "0.0")],
        |mut store, nodes| {
            assert_eq!(decided(&mut store, nodes[0]), Head::Point("f64"));
        },
    );
    let both = [
        (Fact::Domain(0, Literal::Float), "0.0"),
        (Fact::Domain(0, Literal::Integer), "0"),
    ];
    solved(1, &both, |mut store, nodes| {
        assert_eq!(rejected(&mut store, nodes[0]), Why::EmptyDomain);
    });
}

/// §5.2: what a decision records on parts is recorded with the decision.
/// `Some(1u8)` below `x`: the payload of the lower bound is a lower bound of
/// the payload of `x`, from the moment `x` is decided.
#[test]
fn a_decision_records_the_relations_of_its_parts() {
    with_text::<Sample, _, _>(|mut text| {
        let nodes = fresh(&mut text, 3);
        let (some, payload, x) = (nodes[0], nodes[1], nodes[2]);
        text.written(some, Head::Point("Option"), "Some");
        text.part(some, "Some", payload, "Some(1u8)");
        text.written(payload, Head::Point("u8"), "1u8");
        text.lower(some, x, "let x");
        let mut store = text.solve();
        assert_eq!(store.part(x, &"Some"), None);

        let decision = store.decide(x, "x", |head, related, recording| {
            assert_eq!(*head, Head::Point("Option"));
            let [lower] = related.lowers.as_slice() else {
                panic!("`x` has one lower bound");
            };
            recording.lower(lower.part("Some"), related.own.part("Some"));
        });
        assert!(matches!(decision, Ok(Decision::Decided(_))));
        let part = store.part(x, &"Some").unwrap();
        assert_eq!(store.lowers(part), [(payload, "x")]);
        assert_eq!(decided(&mut store, part), Head::Point("u8"));
        let u8_type = Type {
            head: Head::Point("u8"),
            parts: BTreeMap::new(),
        };
        assert_eq!(
            *store.complete(x).unwrap().ty(),
            Type {
                head: Head::Point("Option"),
                parts: BTreeMap::from([("Some", u8_type)])
            }
        );
    });
}

/// §5.2, §5.3: `if c { vec_of(&mut a) } else { vec_of(&b) }`. The holes wait
/// for the decision of the node their owners are lower bounds of. That
/// decision says they are the same node, and the one node is `&`.
#[test]
fn parts_under_an_opaque_head_are_the_same_node_before_they_are_decided() {
    with_text::<Sample, _, _>(|mut text| {
        let nodes = fresh(&mut text, 5);
        let (first, second, argument, other, node) =
            (nodes[0], nodes[1], nodes[2], nodes[3], nodes[4]);
        text.written(first, Head::Point("Vec"), "vec_of");
        text.written(second, Head::Point("Vec"), "vec_of");
        let (hole, other_hole) = (
            text.part_of(first, "T", "vec_of"),
            text.part_of(second, "T", "vec_of"),
        );
        text.written(argument, unique(), "&mut a");
        text.written(other, shared(), "&b");
        text.lower(argument, hole, "vec_of(&mut a)");
        text.lower(other, other_hole, "vec_of(&b)");
        text.lower(first, node, "then");
        text.lower(second, node, "else");
        let mut store = text.solve();

        assert_eq!(
            decide(&mut store, hole),
            Err(Pending::Waits(vec![Dependency::Above(node)]))
        );
        assert!(matches!(
            decide_opaque(&mut store, node, "T"),
            Ok(Decision::Decided(_))
        ));
        assert!(store.is_same(hole, other_hole));
        assert_eq!(store.part(node, &"T"), Some(store.representative(hole)));
        assert_eq!(decided(&mut store, hole), shared());
        assert!(store.mismatches().is_empty());
    });
}

/// §5.2, §11: `Vec<&mut A>` and `Vec<&A>` below one node. Their parts must
/// be the same node and are not the same type, so the lower bounds have no
/// join. The rejection is the decision of that node, with both as its
/// cause; it is not `&`, and it is not a rejection at the part.
#[test]
fn lower_bounds_whose_parts_are_not_the_same_type_have_no_join() {
    with_text::<Sample, _, _>(|mut text| {
        let nodes = fresh(&mut text, 3);
        let (ms, ss, node) = (nodes[0], nodes[1], nodes[2]);
        text.written(ms, Head::Point("Vec"), "ms()");
        text.written(ss, Head::Point("Vec"), "ss()");
        let (unique_part, shared_part) =
            (text.part_of(ms, "T", "ms()"), text.part_of(ss, "T", "ss()"));
        text.written(unique_part, unique(), "ms()");
        text.written(shared_part, shared(), "ss()");
        text.lower(ms, node, "then");
        text.lower(ss, node, "else");
        let mut store = text.solve();

        let Ok(Decision::Rejected {
            node: at,
            why,
            bounds,
        }) = decide_opaque(&mut store, node, "T")
        else {
            panic!("the lower bounds have no join");
        };
        assert_eq!((at, why), (node, Why::NoJoin));
        assert_eq!(bounds.lowers, [(ms, "then"), (ss, "else")]);
        assert!(store.decided(node).is_none());
        assert_eq!(store.rejected(node), Some(Why::NoJoin));
        assert!(matches!(
            store.mismatches().as_slice(),
            [Mismatch::SameNode { same, .. }] if same.iter().all(|(_, _, origin)| *origin == "decision")
        ));
    });
}

/// §5.5, first case: nodes that are lower bounds of each other are the same
/// node. `acc = id(acc)`: `acc`, the hole and the result.
#[test]
fn mutual_lower_bounds_are_the_same_node() {
    let (acc, hole, result, apart) = (0, 1, 2, 3);
    let facts = [
        (Fact::Lower(acc, hole), "id(acc)"),
        (Fact::Lower(hole, result), "id"),
        (Fact::Lower(result, acc), "acc ="),
        (Fact::Lower(acc, apart), "let"),
    ];
    solved(4, &facts, |mut store, nodes| {
        let (acc, hole, result, apart) = (nodes[acc], nodes[hole], nodes[result], nodes[apart]);
        assert_eq!(
            store.same_as_mutual_lower_bounds(acc, apart, "same"),
            Err(NotSame)
        );
        assert_eq!(
            store.same_as_mutual_lower_bounds(acc, result, "same"),
            Ok(())
        );
        assert_eq!(store.same_as_mutual_lower_bounds(hole, acc, "same"), Ok(()));
        assert!(store.is_same(hole, result));
        assert!(!store.is_same(acc, apart));
    });
}

/// §5.5, second case, is of a node that waits for nothing but its upper
/// bound: not of one a lower bound gives a head, nor of one a choice may
/// still record on.
#[test]
fn a_node_is_the_same_as_its_upper_bound_only_when_it_waits_for_it_alone() {
    let facts = [
        (Fact::Written(0, shared()), "&"),
        (Fact::Lower(0, 1), "a"),
        (Fact::Lower(1, 2), "b"),
    ];
    solved(3, &facts, |mut store, nodes| {
        assert_eq!(
            store.same_as_upper_bound(nodes[1], nodes[2], "same"),
            Err(NotSame)
        );
        assert_eq!(
            store.same_as_upper_bound(nodes[0], nodes[1], "same"),
            Err(NotSame)
        );
    });
    with_text::<Sample, _, _>(|mut text| {
        let nodes = fresh(&mut text, 2);
        record(&mut text, &nodes, Fact::Lower(0, 1), "let");
        let call = text.choice(Choice {
            origin: "call",
            mode: Mode::Ordered,
            bounded: [nodes[0]],
            given: [],
            owners: [],
            alternatives: vec![Alternative {
                origin: "only",
                condition: Condition::always(),
                records: Records::nothing(),
            }],
        });
        let mut store = text.solve();
        assert_eq!(
            store.same_as_upper_bound(nodes[0], nodes[1], "same"),
            Err(NotSame)
        );
        assert!(matches!(store.choose(call), Outcome::Chosen { .. }));
        assert_eq!(
            store.same_as_upper_bound(nodes[0], nodes[1], "same"),
            Ok(())
        );
    });
}

/// A node is completely decided when it and all its parts are.
#[test]
fn complete_is_decided_with_every_part_complete() {
    with_text::<Sample, _, _>(|mut text| {
        let reference = text.fresh();
        text.written(reference, shared(), "&");
        let target = text.part_of(reference, "target", "&x");
        let mut store = text.solve();
        assert!(store.complete(reference).is_none());
        assert_eq!(decided(&mut store, target), Head::Never);
        let never = Type {
            head: Head::Never,
            parts: BTreeMap::new(),
        };
        assert_eq!(
            *store.complete(reference).unwrap().ty(),
            Type {
                head: shared(),
                parts: BTreeMap::from([("target", never)])
            }
        );
    });
}

/// §10: `e as _` under an opaque head. The part of the operand and the part
/// of the result are different nodes, and the first is a lower bound of the
/// second as `as` makes it. The decision of the result reads the operand's
/// parts and records nothing on them.
#[test]
fn the_parts_of_an_operand_are_read_and_not_recorded_on() {
    with_text::<Sample, _, _>(|mut text| {
        let nodes = fresh(&mut text, 2);
        let (operand, result) = (nodes[0], nodes[1]);
        text.written(operand, Head::Point("Vec"), "Vec::new()");
        let element = text.part_of(operand, "T", "Vec<u8>");
        text.written(element, Head::Point("u8"), "u8");
        text.as_(operand, result, "as _");
        let mut store = text.solve();

        let decision = store.decide(result, "result", |_, related, recording| {
            for operand in related.operands {
                recording.as_(operand.part("T"), related.own.part("T"));
            }
        });
        assert!(matches!(decision, Ok(Decision::Decided(_))));
        let copied = store.part(result, &"T").unwrap();
        assert!(!store.is_same(copied, element));
        assert_eq!(store.operands(copied), [(element, "result")]);
        assert!(store.uppers(element).is_empty());
        assert_eq!(decided(&mut store, copied), Head::Point("u8"));
    });
}

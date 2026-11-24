//! The axioms of the store (§4): B1 to B5, and K1 to K7 of the component.

mod common;

use std::collections::BTreeSet;

use acvus_typeck_next::order::{Borrow, Constructor, Head, Members};
use acvus_typeck_next::recording::{Alternative, Choice, Condition, Mode, Records};
use acvus_typeck_next::sample::{Literal, Sample};
use acvus_typeck_next::store::{
    Decision, Dependency, Mismatch, Node, Outcome, Pending, Store, Why, with_text,
};

use common::{Fact, fresh, permutations, record, snapshot, solved};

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

fn snapshots_over_every_order(
    count: usize,
    facts: &[(Fact, &'static str)],
) -> BTreeSet<Vec<String>> {
    permutations(facts.len())
        .iter()
        .map(|order| {
            let ordered: Vec<_> = order.iter().map(|index| facts[*index].clone()).collect();
            solved(count, &ordered, |store, nodes| snapshot(&store, &nodes))
        })
        .collect()
}

/// The lower bound relations and the head of each node, as text.
fn read<'s>(store: &Store<'s, Sample>, nodes: &[Node<'s>]) -> Vec<String> {
    nodes
        .iter()
        .map(|node| {
            format!(
                "{:?}",
                (
                    store.lowers(*node),
                    store.uppers(*node),
                    store.decided(*node)
                )
            )
        })
        .collect()
}

/// B1: what is read of a node before a choice and a decision record more is
/// read after them.
#[test]
fn b1_what_is_recorded_stays_recorded() {
    with_text::<Sample, _, _>(|mut text| {
        let nodes = fresh(&mut text, 3);
        let (source, x, y) = (nodes[0], nodes[1], nodes[2]);
        text.written(source, shared(), "&");
        text.lower(source, x, "let x");
        text.lower(x, y, "let y");
        let call = text.choice(Choice {
            origin: "h(x)",
            mode: Mode::Ordered,
            bounded: [x],
            given: [],
            owners: [],
            alternatives: vec![Alternative {
                origin: "h(&S)",
                condition: Condition::always(),
                records: Records::new([], |[], targets, recording| {
                    let [x] = targets.bounded;
                    let parameter = recording.fresh();
                    recording.written(parameter.clone(), Head::Reference(Borrow::Shared));
                    recording.parameter(x, parameter);
                }),
            }],
        });
        let mut store = text.solve();
        let before = read(&store, &nodes);
        assert!(store.parameters(x).is_empty());
        assert!(matches!(store.choose(call), Outcome::Chosen { .. }));
        assert_eq!(store.parameters(x).len(), 1);
        assert_eq!(read(&store, &nodes), before);
        assert_eq!(decided(&mut store, x), shared());
        assert_eq!(store.lowers(x), [(source, "let x")]);
        assert_eq!(store.parameters(x).len(), 1);
    });
}

/// B2: "same node" is an equivalence, and relations are of the class.
#[test]
fn b2_same_is_an_equivalence_and_relations_follow_the_class() {
    let facts = [
        (Fact::Same(0, 1), "a"),
        (Fact::Same(2, 1), "b"),
        (Fact::Lower(3, 2), "c"),
        (Fact::Lower(0, 4), "d"),
    ];
    solved(5, &facts, |store, nodes| {
        assert!(store.is_same(nodes[0], nodes[0]));
        assert!(store.is_same(nodes[1], nodes[0]));
        assert!(store.is_same(nodes[0], nodes[2]));
        assert!(!store.is_same(nodes[0], nodes[3]));
        for node in &nodes[..3] {
            assert_eq!(store.representative(*node), nodes[0]);
            assert_eq!(store.lowers(*node), [(nodes[3], "c")]);
            assert_eq!(store.uppers(*node), [(nodes[4], "d")]);
        }
    });
}

/// B2: the parts of one node at one key are one node.
#[test]
fn b2_parts_of_the_same_node_at_the_same_key_are_the_same_node() {
    let facts = [
        (Fact::Part(0, "target", 2), "a"),
        (Fact::Part(1, "target", 3), "b"),
        (Fact::Part(2, "target", 4), "c"),
        (Fact::Part(3, "target", 5), "d"),
    ];
    solved(6, &facts, |store, nodes| {
        assert!(!store.is_same(nodes[2], nodes[3]));
        assert!(!store.is_same(nodes[4], nodes[5]));
    });
    let same = [(Fact::Same(0, 1), "e")];
    solved(6, &[&facts[..], &same[..]].concat(), |store, nodes| {
        assert!(store.is_same(nodes[2], nodes[3]));
        assert!(store.is_same(nodes[4], nodes[5]));
        assert_eq!(store.part(nodes[1], &"target"), Some(nodes[2]));
        assert_eq!(
            store.parts(nodes[0]),
            [("target", nodes[2], "a"), ("target", nodes[2], "b")]
        );
    });
}

/// B3: what is read does not depend on the order relations were recorded in.
#[test]
fn b3_every_order_of_recording_reads_the_same() {
    let facts = [
        (Fact::Lower(0, 1), "a"),
        (Fact::Lower(2, 1), "b"),
        (Fact::Written(0, unique()), "c"),
        (Fact::Written(2, shared()), "d"),
        (Fact::Same(3, 1), "e"),
        (Fact::Part(3, "target", 4), "f"),
        (Fact::Part(1, "target", 5), "g"),
        (Fact::Domain(5, Literal::Integer), "h"),
    ];
    assert_eq!(snapshots_over_every_order(6, &facts).len(), 1);
}

/// B3 and K3: a mismatch, too, is the same state in every order, and names
/// every head.
#[test]
fn b3_a_mismatch_is_the_same_in_every_order() {
    let facts = [
        (Fact::Written(0, Head::Point("u8")), "1u8"),
        (Fact::Written(2, Head::Point("str")), "\"a\""),
        (Fact::Lower(0, 1), "then"),
        (Fact::Lower(2, 1), "else"),
        (Fact::Written(3, Head::Never), "return"),
        (Fact::Lower(3, 1), "third"),
        (Fact::Same(4, 0), "same"),
        (Fact::Written(4, Head::Never), "never"),
    ];
    assert_eq!(snapshots_over_every_order(5, &facts).len(), 1);
    solved(5, &facts, |store, nodes| {
        assert_eq!(
            store.mismatches(),
            [
                Mismatch::Constructors {
                    component: store.component(nodes[1]),
                    heads: vec![
                        (nodes[2], Head::Point("str"), "\"a\""),
                        (nodes[0], Head::Point("u8"), "1u8"),
                        (nodes[0], Head::Never, "never"),
                        (nodes[3], Head::Never, "return"),
                    ],
                },
                Mismatch::SameNode {
                    node: nodes[0],
                    heads: vec![(Head::Point("u8"), "1u8"), (Head::Never, "never")],
                    same: vec![(nodes[0], nodes[4], "same")],
                },
            ]
        );
    });
}

/// B3 for `as`: the order of recording does not change what the result has.
#[test]
fn b3_as_reads_the_same_in_every_order() {
    let facts = [
        (Fact::As(0, 1), "as"),
        (Fact::Written(0, unique()), "a"),
        (Fact::Written(0, Head::Point("u8")), "b"),
        (Fact::Lower(2, 1), "c"),
        (Fact::Written(2, shared()), "d"),
        (Fact::As(1, 3), "as again"),
    ];
    assert_eq!(snapshots_over_every_order(4, &facts).len(), 1);
}

/// B5: an undecided node has no head to read.
#[test]
fn b5_an_undecided_node_yields_no_head() {
    let facts = [
        (Fact::Lower(0, 1), "a"),
        (Fact::Written(0, unique()), "b"),
        (Fact::Lower(1, 2), "c"),
    ];
    solved(3, &facts, |store, nodes| {
        assert!(store.decided(nodes[0]).is_some());
        assert!(store.decided(nodes[1]).is_none());
        assert!(store.complete(nodes[1]).is_none());
    });
}

/// K1: a lower bound relation puts both ends in one component, whichever way
/// it points; a parameter and an `as` do not.
#[test]
fn k1_lower_bounds_connect_a_component_in_either_direction() {
    let facts = [
        (Fact::Lower(0, 1), "a"),
        (Fact::Lower(2, 1), "b"),
        (Fact::Parameter(0, 3), "c"),
        (Fact::As(0, 4), "d"),
    ];
    solved(6, &facts, |store, nodes| {
        assert_eq!(store.component(nodes[0]), store.component(nodes[1]));
        assert_eq!(store.component(nodes[0]), store.component(nodes[2]));
        for apart in &nodes[3..] {
            assert_ne!(store.component(nodes[0]), store.component(*apart));
        }
    });
}

/// K2, §4 table, first row: `let x; let y = x; y = make_ref();`. `x` has the
/// reference together with `y`, though nothing is a lower bound of `x`.
#[test]
fn k2_a_head_written_anywhere_in_the_component_is_the_constructor_of_all() {
    let (x, y, make_ref) = (0, 1, 2);
    let facts = [
        (Fact::Lower(x, y), "let y = x"),
        (Fact::Lower(make_ref, y), "y = make_ref()"),
        (Fact::Written(make_ref, shared()), "make_ref"),
    ];
    solved(3, &facts, |store, nodes| {
        for node in &nodes {
            let has = store.constructor(*node).unwrap();
            assert_eq!(*has.constructor(), Constructor::Reference);
        }
        assert!(store.decided(nodes[x]).is_none());
        assert!(store.mismatches().is_empty());
    });
    solved(3, &facts[..2], |store, nodes| {
        assert!(store.constructor(nodes[x]).is_none());
    });
}

/// K3, §11: `let x = if c { 1u8 } else { "a" };`. Two constructors in one
/// component have no join. The rejection is the decision of the node that
/// has the two as lower bounds, and its cause is both.
#[test]
fn k3_two_constructors_have_no_join_at_the_node_they_meet_at() {
    let (then, node, otherwise) = (0, 1, 2);
    let facts = [
        (Fact::Written(then, Head::Point("u8")), "1u8"),
        (Fact::Written(otherwise, Head::Point("str")), "\"a\""),
        (Fact::Lower(then, node), "then"),
        (Fact::Lower(otherwise, node), "else"),
    ];
    solved(3, &facts, |mut store, nodes| {
        assert!(matches!(
            store.mismatches().as_slice(),
            [Mismatch::Constructors { .. }]
        ));
        assert!(store.constructor(nodes[node]).is_none());
        let Ok(Decision::Rejected {
            node: at,
            why,
            bounds,
        }) = decide(&mut store, nodes[node])
        else {
            panic!("the lower bounds have no join");
        };
        assert_eq!((at, why), (nodes[node], Why::NoJoin));
        assert_eq!(
            bounds.lowers,
            [(nodes[then], "then"), (nodes[otherwise], "else")]
        );
        assert_eq!(store.rejected(nodes[node]), Some(Why::NoJoin));
    });
}

/// K4: `&mut` and `&` below one node are one constructor, and the decision
/// is the join of the rests, in every order of recording.
#[test]
fn k4_rests_of_a_component_are_joined_in_one_semilattice() {
    let facts = [
        (Fact::Written(0, unique()), "a"),
        (Fact::Written(2, shared()), "b"),
        (Fact::Lower(0, 1), "c"),
        (Fact::Lower(2, 1), "d"),
    ];
    for order in permutations(facts.len()) {
        let ordered: Vec<_> = order.iter().map(|index| facts[*index].clone()).collect();
        solved(3, &ordered, |mut store, nodes| {
            assert!(store.mismatches().is_empty());
            assert_eq!(decided(&mut store, nodes[1]), shared());
        });
    }
}

/// K5 and A2, §5.1: `let x = if c { 1 } else { return };`. `!` gives no
/// constructor and is the identity of the join: `x` is the fallback of the
/// literal's domain.
#[test]
fn k5_never_gives_no_constructor_and_no_head() {
    let (diverges, x) = (0, 1);
    let facts = [
        (Fact::Written(diverges, Head::Never), "return"),
        (Fact::Lower(diverges, x), "else"),
        (Fact::Domain(x, Literal::Integer), "1"),
    ];
    solved(2, &facts, |mut store, nodes| {
        assert_eq!(*store.decided(nodes[diverges]).unwrap().head(), Head::Never);
        assert!(store.constructor(nodes[x]).is_none());
        assert_eq!(decided(&mut store, nodes[x]), Head::Point("i32"));
        assert_eq!(*store.decided(nodes[diverges]).unwrap().head(), Head::Never);
    });
}

/// K6, §4 table, second row: `let x; h(x);` with `h(&S)`. The parameter is an
/// upper bound of `x` and they have no constructor together: `x` is decided
/// `&S` from it, and still has no constructor to read.
#[test]
fn k6_a_decision_is_not_read_as_a_constructor() {
    let (x, parameter) = (0, 1);
    let facts = [
        (Fact::Written(parameter, shared()), "h(&S)"),
        (Fact::Parameter(x, parameter), "h(x)"),
    ];
    solved(2, &facts, |mut store, nodes| {
        assert!(store.constructor(nodes[x]).is_none());
        assert_eq!(store.parameters(nodes[x]), [(nodes[parameter], "h(x)")]);
        assert!(store.lowers(nodes[parameter]).is_empty());
        assert_eq!(decided(&mut store, nodes[x]), shared());
        assert!(store.constructor(nodes[x]).is_none());
        assert!(store.mismatches().is_empty());
    });
}

/// K7, §4 table, third row: `let x; let o = x as _; o = make_ref(); x.f();`.
/// `as` has the order and not the constructor: `x` does not have the
/// reference, `o` is not an upper bound of `x`, and `x` does not wait for
/// `o`. `x` is `A`, and the lower bounds of `o` are `A` and `&A`.
#[test]
fn k7_as_is_a_lower_bound_without_a_constructor_together() {
    let (x, o, make_ref, parameter) = (0, 1, 2, 3);
    let facts = [
        (Fact::As(x, o), "x as _"),
        (Fact::Lower(make_ref, o), "o = make_ref()"),
        (Fact::Written(make_ref, shared()), "make_ref"),
        (Fact::Written(parameter, Head::Point("A")), "f(&A)"),
        (Fact::Parameter(x, parameter), "f(&x)"),
    ];
    solved(4, &facts, |mut store, nodes| {
        assert_ne!(store.component(nodes[x]), store.component(nodes[o]));
        assert!(store.constructor(nodes[x]).is_none());
        assert_eq!(
            *store.constructor(nodes[o]).unwrap().constructor(),
            Constructor::Reference
        );
        assert_eq!(store.operands(nodes[o]), [(nodes[x], "x as _")]);
        assert_eq!(
            store.lowers(nodes[o]),
            [(nodes[make_ref], "o = make_ref()")]
        );
        assert!(store.uppers(nodes[x]).is_empty());
        assert_eq!(store.dependencies(nodes[o]), [Dependency::Lower(nodes[x])]);

        assert_eq!(decided(&mut store, nodes[x]), Head::Point("A"));
        assert!(store.constructor(nodes[x]).is_none());
        assert!(store.constructor(nodes[o]).is_none());
        let Ok(Decision::Rejected { node, why, bounds }) = decide(&mut store, nodes[o]) else {
            panic!("`A` and `&A` have no join");
        };
        assert_eq!((node, why), (nodes[o], Why::NoJoin));
        assert_eq!(bounds.lowers, [(nodes[make_ref], "o = make_ref()")]);
        assert_eq!(bounds.operands, [(nodes[x], "x as _")]);
    });
}

/// K7, §4, §10: `0 as _`. The constructor the result has is that of the
/// decided head of the operand, whatever the operand was decided from, and
/// the operand has none.
#[test]
fn k7_the_decided_head_of_the_operand_is_the_constructor_of_the_result() {
    let (operand, result, upper) = (0, 1, 2);
    let facts = [
        (Fact::Domain(operand, Literal::Integer), "0"),
        (Fact::As(operand, result), "0 as _"),
        (Fact::Lower(result, upper), "let"),
    ];
    solved(3, &facts, |mut store, nodes| {
        assert!(store.constructor(nodes[result]).is_none());
        assert_eq!(decided(&mut store, nodes[operand]), Head::Point("i32"));
        assert!(store.constructor(nodes[operand]).is_none());
        for node in [nodes[result], nodes[upper]] {
            assert_eq!(
                *store.constructor(node).unwrap().constructor(),
                Constructor::Point("i32")
            );
        }
        assert_eq!(decided(&mut store, nodes[result]), Head::Point("i32"));
    });
}

/// Same node, same type: two heads at one node are not joined.
#[test]
fn same_node_with_two_heads_is_a_mismatch_not_a_join() {
    let facts = [
        (Fact::Written(0, unique()), "a"),
        (Fact::Written(1, shared()), "b"),
        (Fact::Same(0, 1), "same"),
    ];
    solved(2, &facts, |store, nodes| {
        assert!(store.decided(nodes[0]).is_none());
        assert_eq!(
            store.mismatches(),
            [Mismatch::SameNode {
                node: nodes[0],
                heads: vec![(unique(), "a"), (shared(), "b")],
                same: vec![(nodes[0], nodes[1], "same")],
            }]
        );
    });
}

/// The text is one phase and the store another: a fact of the text is in
/// the store whatever was recorded after it.
#[test]
fn the_text_ends_before_anything_is_decided() {
    with_text::<Sample, _, _>(|mut text| {
        let nodes = fresh(&mut text, 2);
        record(&mut text, &nodes, Fact::Lower(0, 1), "let");
        record(&mut text, &nodes, Fact::Written(0, shared()), "&");
        let mut store = text.solve();
        assert_eq!(decided(&mut store, nodes[1]), shared());
    });
}

/// A1 and §3: `let mut a = None; a = Some(x);`. The variants of an enum are
/// the rest of its head and join by union; each enum is a constructor of its
/// own, so two enums have no join.
#[test]
fn k4_variants_of_one_enum_join_by_union() {
    let variants = |name, variant| Head::Enum(name, Members::from_iter([variant]));
    let facts = |other: Head<Sample>| {
        [
            (Fact::Written(0, variants("Option", "None")), "None"),
            (Fact::Written(2, other), "Some(x)"),
            (Fact::Lower(0, 1), "let a"),
            (Fact::Lower(2, 1), "a ="),
        ]
    };
    solved(3, &facts(variants("Option", "Some")), |mut store, nodes| {
        assert_eq!(
            decided(&mut store, nodes[1]),
            Head::Enum("Option", Members::from_iter(["None", "Some"]))
        );
    });
    solved(3, &facts(variants("Side", "Some")), |mut store, nodes| {
        let Ok(Decision::Rejected { why, .. }) = decide(&mut store, nodes[1]) else {
            panic!("two enums have no join");
        };
        assert_eq!(why, Why::NoJoin);
    });
}

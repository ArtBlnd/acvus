#![allow(dead_code)]

use acvus_typeck_next::order::Head;
use acvus_typeck_next::sample::{Literal, Sample};
use acvus_typeck_next::store::{Node, Store, Text, with_text};

/// Every order of `0..len`.
pub fn permutations(len: usize) -> Vec<Vec<usize>> {
    if len == 0 {
        return vec![Vec::new()];
    }
    permutations(len - 1)
        .into_iter()
        .flat_map(|shorter| {
            (0..len).map(move |at| {
                let mut longer = shorter.clone();
                longer.insert(at, len - 1);
                longer
            })
        })
        .collect()
}

/// One thing the text records, over indices into the nodes of a test.
#[derive(Clone)]
pub enum Fact {
    Lower(usize, usize),
    Parameter(usize, usize),
    As(usize, usize),
    Same(usize, usize),
    Part(usize, &'static str, usize),
    Written(usize, Head<Sample>),
    Domain(usize, Literal),
}

pub fn record<'s>(
    text: &mut Text<'s, Sample>,
    nodes: &[Node<'s>],
    fact: Fact,
    origin: &'static str,
) {
    match fact {
        Fact::Lower(lower, upper) => text.lower(nodes[lower], nodes[upper], origin),
        Fact::Parameter(argument, parameter) => {
            text.parameter(nodes[argument], nodes[parameter], origin)
        }
        Fact::As(operand, result) => text.as_(nodes[operand], nodes[result], origin),
        Fact::Same(one, other) => text.same(nodes[one], nodes[other], origin),
        Fact::Part(owner, key, part) => text.part(nodes[owner], key, nodes[part], origin),
        Fact::Written(node, head) => text.written(nodes[node], head, origin),
        Fact::Domain(node, domain) => text.domain(nodes[node], domain, origin),
    }
}

pub fn fresh<'s>(text: &mut Text<'s, Sample>, count: usize) -> Vec<Node<'s>> {
    let mut nodes = Vec::with_capacity(count);
    for _ in 0..count {
        nodes.push(text.fresh());
    }
    nodes
}

/// Runs `body` on the store of a text that made `count` nodes and recorded
/// `facts` in the order given, each with the fact's own origin.
pub fn solved<R, F>(count: usize, facts: &[(Fact, &'static str)], body: F) -> R
where
    F: for<'s> FnOnce(Store<'s, Sample>, Vec<Node<'s>>) -> R,
{
    with_text::<Sample, _, _>(|mut text| {
        let nodes = fresh(&mut text, count);
        for (fact, origin) in facts {
            record(&mut text, &nodes, fact.clone(), origin);
        }
        body(text.solve(), nodes)
    })
}

/// Everything the store lets be read, as text, so that two stores compare.
pub fn snapshot<'s>(store: &Store<'s, Sample>, nodes: &[Node<'s>]) -> Vec<String> {
    nodes
        .iter()
        .flat_map(|node| {
            [
                format!(
                    "{:?}",
                    (
                        store.representative(*node),
                        store.component(*node),
                        store.lowers(*node),
                        store.uppers(*node),
                        store.parameters(*node),
                        store.operands(*node),
                        store.parts(*node),
                        store.owners(*node),
                    )
                ),
                format!(
                    "{:?}",
                    (
                        store.domains(*node),
                        store.sames(*node),
                        store.constructor(*node),
                        store.decided(*node),
                        store.complete(*node),
                        store.dependencies(*node),
                    )
                ),
            ]
        })
        .chain([format!("{:?}", store.mismatches())])
        .collect()
}

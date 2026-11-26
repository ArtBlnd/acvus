//! The strongly connected components of a directed graph, and what the
//! arrows inside each component carry.
//!
//! # Terms
//!
//! - The *nodes* are the numbers `0..nodes`.
//! - An *arrow* goes from one node to one node and carries a set of *marks*.
//!   A set of marks is a set of numbers in `0..8`. Two arrows may go from the
//!   same node to the same node, and an arrow may go from a node to itself.
//! - A node *reaches* a node when the two are the same node, or when some
//!   sequence of arrows leads from the first to the second, each arrow
//!   starting at the node the one before it ends at.
//! - A *component* is a set of nodes that all reach one another and to which
//!   no further node can be added with that still true. Every node is in
//!   exactly one component.
//! - An arrow is *inside* a component when the node it goes from and the node
//!   it goes to are both in that component.
//!
//! # Operation
//!
//! `components` takes the number of nodes and the arrows, and returns the
//! components. It keeps nothing between calls.
//!
//! # What holds of the result
//!
//! 1. The members of the returned components are the components of the
//!    graph: every node is a member of exactly one, and two nodes are members
//!    of the same one exactly when each reaches the other.
//! 2. The members of a component are listed in increasing order.
//! 3. For every arrow that goes from a node of one component to a node of a
//!    different component, the component of the node it goes to comes
//!    earlier in the result than the component of the node it goes from.
//! 4. `inside` of a component is absent when no arrow is inside it, and is
//!    otherwise the union of the marks of the arrows inside it. A component
//!    of one node with no arrow from that node to itself has no arrow inside
//!    it; every other component has at least one.
//!
//! # How it is held
//!
//! The result is computed by a depth-first search that keeps its own stack of
//! the nodes it is in the middle of, so its depth is not bounded by the call
//! stack. Statements 1, 3 and 4 are checked by a test that compares the
//! result, on random graphs, with what follows from a table of which node
//! reaches which.
//!
//! # Panics
//!
//! An arrow names a node that is not below `nodes`.

/// A set of numbers in `0..8`.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Marks(u8);

impl Marks {
    pub const NONE: Marks = Marks(0);

    /// The set that holds `mark` alone.
    ///
    /// # Panics
    /// `mark` is not below 8.
    pub fn only(mark: u8) -> Marks {
        assert!(mark < 8, "a mark is a number below 8");
        Marks(1 << mark)
    }

    #[must_use]
    pub fn with(self, other: Marks) -> Marks {
        Marks(self.0 | other.0)
    }

    pub fn has(self, mark: u8) -> bool {
        mark < 8 && self.0 & (1 << mark) != 0
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Arrow {
    pub from: usize,
    pub to: usize,
    pub marks: Marks,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Component {
    /// The nodes of the component, in increasing order.
    pub members: Vec<usize>,
    /// The union of the marks of the arrows inside the component; absent
    /// when no arrow is inside it.
    pub inside: Option<Marks>,
}

/// A node the search has entered and not yet left, and how many of the
/// arrows from it the search has followed.
struct Entered {
    node: usize,
    followed: usize,
}

const UNSEEN: usize = usize::MAX;

pub fn components(nodes: usize, arrows: &[Arrow]) -> Vec<Component> {
    for arrow in arrows {
        assert!(
            arrow.from < nodes && arrow.to < nodes,
            "an arrow names a node below the node count"
        );
    }

    // `targets[starts[node]..starts[node + 1]]` are the nodes the arrows from
    // `node` go to.
    let mut starts = vec![0usize; nodes + 1];
    for arrow in arrows {
        starts[arrow.from + 1] += 1;
    }
    for node in 0..nodes {
        starts[node + 1] += starts[node];
    }
    let mut filled = starts.clone();
    let mut targets = vec![0usize; arrows.len()];
    for arrow in arrows {
        targets[filled[arrow.from]] = arrow.to;
        filled[arrow.from] += 1;
    }

    // `order[node]` is when the search entered `node`. `lowest[node]` is the
    // earliest entry time among the nodes still waiting that `node` is known
    // to reach. `component_of[node]` is set when the node's component is
    // complete.
    let mut order = vec![UNSEEN; nodes];
    let mut lowest = vec![0usize; nodes];
    let mut component_of = vec![UNSEEN; nodes];
    let mut waiting: Vec<usize> = Vec::new();
    let mut entered: Vec<Entered> = Vec::new();
    let mut found: Vec<Component> = Vec::new();
    let mut clock = 0usize;

    for root in 0..nodes {
        if order[root] != UNSEEN {
            continue;
        }
        entered.push(Entered {
            node: root,
            followed: 0,
        });
        while let Some(top) = entered.last_mut() {
            let node = top.node;
            if top.followed == 0 && order[node] == UNSEEN {
                order[node] = clock;
                lowest[node] = clock;
                clock += 1;
                waiting.push(node);
            }
            let at = starts[node] + top.followed;
            if at < starts[node + 1] {
                top.followed += 1;
                let target = targets[at];
                if order[target] == UNSEEN {
                    entered.push(Entered {
                        node: target,
                        followed: 0,
                    });
                } else if component_of[target] == UNSEEN {
                    lowest[node] = lowest[node].min(order[target]);
                }
                continue;
            }
            entered.pop();
            if let Some(below) = entered.last() {
                lowest[below.node] = lowest[below.node].min(lowest[node]);
            }
            if lowest[node] != order[node] {
                continue;
            }
            // `node` reaches no node entered before it that is still waiting,
            // so the nodes waiting since it was entered are its component.
            let mut members = Vec::new();
            loop {
                let member = waiting
                    .pop()
                    .expect("the node that closes a component is still waiting");
                component_of[member] = found.len();
                members.push(member);
                if member == node {
                    break;
                }
            }
            members.sort_unstable();
            found.push(Component {
                members,
                inside: None,
            });
        }
    }

    for arrow in arrows {
        let component = component_of[arrow.from];
        if component != component_of[arrow.to] {
            continue;
        }
        let inside = &mut found[component].inside;
        *inside = Some(inside.unwrap_or(Marks::NONE).with(arrow.marks));
    }
    found
}

#[cfg(test)]
mod tests {
    use super::{Arrow, Marks, components};
    use crate::sample::Sample;

    /// `reaches[from][to]`, computed by closing the arrows under composition.
    fn reaches(nodes: usize, arrows: &[Arrow]) -> Vec<Vec<bool>> {
        let mut table = vec![vec![false; nodes]; nodes];
        for (node, row) in table.iter_mut().enumerate() {
            row[node] = true;
        }
        for arrow in arrows {
            table[arrow.from][arrow.to] = true;
        }
        for through in 0..nodes {
            for from in 0..nodes {
                for to in 0..nodes {
                    if table[from][through] && table[through][to] {
                        table[from][to] = true;
                    }
                }
            }
        }
        table
    }

    #[test]
    fn the_result_is_what_the_table_of_reaching_says() {
        for seed in 0..400 {
            let mut sample = Sample::new(seed);
            let nodes = 1 + sample.below(7);
            let arrows: Vec<Arrow> = (0..sample.below(2 * nodes + 1))
                .map(|_| Arrow {
                    from: sample.below(nodes),
                    to: sample.below(nodes),
                    marks: Marks::only(
                        u8::try_from(sample.below(3)).expect("a number below 3 is a u8"),
                    ),
                })
                .collect();
            let table = reaches(nodes, &arrows);
            let found = components(nodes, &arrows);

            let mut place = vec![usize::MAX; nodes];
            for (at, component) in found.iter().enumerate() {
                assert!(component.members.is_sorted(), "seed {seed}");
                for &member in &component.members {
                    assert_eq!(
                        place[member],
                        usize::MAX,
                        "seed {seed}: a node is in one component"
                    );
                    place[member] = at;
                }
            }
            for left in 0..nodes {
                assert_ne!(
                    place[left],
                    usize::MAX,
                    "seed {seed}: every node is in a component"
                );
                for right in 0..nodes {
                    let together = table[left][right] && table[right][left];
                    assert_eq!(place[left] == place[right], together, "seed {seed}");
                }
            }
            for arrow in &arrows {
                assert!(
                    place[arrow.to] <= place[arrow.from],
                    "seed {seed}: an arrow goes to an earlier component"
                );
            }
            for (at, component) in found.iter().enumerate() {
                let inside = arrows
                    .iter()
                    .filter(|arrow| place[arrow.from] == at && place[arrow.to] == at)
                    .map(|arrow| arrow.marks)
                    .reduce(Marks::with);
                assert_eq!(component.inside, inside, "seed {seed}");
            }
        }
    }

    #[test]
    fn a_node_alone_has_an_arrow_inside_only_when_it_has_one_to_itself() {
        let alone = components(1, &[]);
        assert_eq!(alone[0].inside, None);
        let looped = components(
            1,
            &[Arrow {
                from: 0,
                to: 0,
                marks: Marks::only(2),
            }],
        );
        assert_eq!(looped[0].inside, Some(Marks::only(2)));
    }

    #[test]
    fn a_long_chain_does_not_exhaust_the_call_stack() {
        let nodes = 200_000;
        let arrows: Vec<Arrow> = (0..nodes - 1)
            .map(|node| Arrow {
                from: node,
                to: node + 1,
                marks: Marks::NONE,
            })
            .collect();
        assert_eq!(components(nodes, &arrows).len(), nodes);
    }
}

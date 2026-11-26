//! Incremental occurs-check graph (`S7`).
//!
//! Maintains a monotonically growing directed multigraph with two edge kinds:
//! - [`EdgeKind::Zero`]: height-preserving propagation edges ($A \to B$ general
//!   lower bound, $I_k \to O_k$ `as _`, and activated Stage-2 parameter upper
//!   bound $B \to A$).
//! - [`EdgeKind::Positive`]: strict child-to-parent structural edges ($P \to O$).
//!
//! Strongly connected components of zero-weight edges are contracted into a
//! condensation directed acyclic graph with strictly increasing topological
//! levels (`level[src] < level[dst]`). Whenever an edge insertion or node merge
//! forms a strongly connected component containing at least one
//! [`EdgeKind::Positive`] edge, the exact participating nodes and cycle edge
//! labels are immediately reported.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::mem;

use super::id::define_id;
use super::union_find::{DisjointSet, Merge};

define_id! {
    /// Identifier of a node in [`OccursGraph`].
    pub OccNodeId,
}

/// Weight classification of an edge in [`OccursGraph`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum EdgeKind {
    /// Height-preserving edge (weight 0).
    Zero,
    /// Child-to-parent structural edge (weight 1).
    Positive,
}

/// Witness of an occurs-check cycle (`S7`, `R1`): every raw node and edge label
/// participating in cycles of a strongly connected component that contains at
/// least one [`EdgeKind::Positive`] edge.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OccursCycle<L> {
    pub nodes: BTreeSet<OccNodeId>,
    pub labels: BTreeSet<L>,
}

#[derive(Clone, Debug)]
struct RawEdge<L> {
    from: OccNodeId,
    to: OccNodeId,
    kind: EdgeKind,
    label: L,
}

#[derive(Clone, Debug)]
struct ZeroComp<L> {
    level: u32,
    has_positive: bool,
    members: Vec<OccNodeId>,
    internal_edges: Vec<RawEdge<L>>,
    out_edges: Vec<RawEdge<L>>,
    in_edges: Vec<RawEdge<L>>,
}

impl<L> Merge for ZeroComp<L> {
    fn merge(&mut self, other: Self) {
        self.level = self.level.max(other.level);
        self.has_positive |= other.has_positive;
        self.members.extend(other.members);
        self.internal_edges.extend(other.internal_edges);
        self.out_edges.extend(other.out_edges);
        self.in_edges.extend(other.in_edges);
    }
}

/// Incremental cycle detector for zero-weight and positive-weight directed edges.
#[derive(Clone, Debug)]
pub struct OccursGraph<L> {
    comps: DisjointSet<OccNodeId, ZeroComp<L>>,
}

impl<L> Default for OccursGraph<L> {
    fn default() -> Self {
        Self {
            comps: DisjointSet::new(),
        }
    }
}

impl<L> OccursGraph<L>
where
    L: Clone + Ord,
{
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a fresh isolated node.
    pub fn add_node(&mut self) -> OccNodeId {
        let next_idx = self.comps.len();
        let placeholder = super::id::Arena::<OccNodeId, ()>::id_at(next_idx);
        self.comps.push(ZeroComp {
            level: 0,
            has_positive: false,
            members: vec![placeholder],
            internal_edges: Vec::new(),
            out_edges: Vec::new(),
            in_edges: Vec::new(),
        })
    }

    /// Returns whether `node`'s strongly connected component contains at least
    /// one [`EdgeKind::Positive`] edge (`S7`).
    pub fn is_failed(&self, node: OccNodeId) -> bool {
        self.comps.get(node).has_positive
    }

    /// Returns the raw members of `node`'s component when it is an `S7` knot.
    pub fn knot_members(&self, node: OccNodeId) -> Option<&[OccNodeId]> {
        let root = self.comps.find(node);
        let comp = self.comps.get(root);
        comp.has_positive.then_some(comp.members.as_slice())
    }

    /// Extracts one [`OccursCycle`] witness for every root component containing
    /// at least one [`EdgeKind::Positive`] edge (`S7`, `R1`).
    pub fn failed_cycles(&self) -> Vec<OccursCycle<L>> {
        self.comps
            .roots()
            .into_iter()
            .filter(|&root| self.comps.get(root).has_positive)
            .map(|root| self.extract_cycle_witness(root))
            .collect()
    }

    /// Contracts `a` and `b` (`S1` vertex equivalence) with provenance `label`.
    /// Returns `true` if the resulting component is an `S7` knot (`has_positive`).
    pub fn merge_nodes(&mut self, a: OccNodeId, b: OccNodeId, label: L) -> bool {
        if a == b {
            return self.comps.get(a).has_positive;
        }
        let ca = self.comps.find(a);
        let cb = self.comps.find(b);
        if ca == cb {
            let e1 = RawEdge {
                from: a,
                to: b,
                kind: EdgeKind::Zero,
                label: label.clone(),
            };
            let e2 = RawEdge {
                from: b,
                to: a,
                kind: EdgeKind::Zero,
                label,
            };
            let comp = self.comps.get_mut(ca);
            comp.internal_edges.push(e1);
            comp.internal_edges.push(e2);
            let hp = comp.has_positive;
            self.comps.add_weight(ca, 2);
            return hp;
        }

        let la = self.comps.get(ca).level;
        let lb = self.comps.get(cb).level;
        let (comp_lo, lo_level, comp_hi, hi_level) = if la <= lb {
            (ca, la, cb, lb)
        } else {
            (cb, lb, ca, la)
        };

        // Since every inter-component edge satisfies `level[src] < level[dst]`,
        // `comp_hi` can never reach `comp_lo`, and `comp_lo` can reach `comp_hi`
        // only when `lo_level < hi_level`.
        let lo_reaches_hi = lo_level < hi_level && self.can_reach_up_to(comp_lo, comp_hi, hi_level);
        if lo_reaches_hi {
            let _ = self.add_edge(a, b, EdgeKind::Zero, label.clone());
            let _ = self.add_edge(b, a, EdgeKind::Zero, label);
            return self.comps.get(a).has_positive;
        }

        let stale_dsts: Vec<OccNodeId> = if lo_level < hi_level {
            self.comps
                .get(comp_lo)
                .out_edges
                .iter()
                .map(|e| self.comps.find(e.to))
                .filter(|&dst| dst != comp_lo && dst != comp_hi)
                .filter(|&dst| self.comps.get(dst).level <= hi_level)
                .collect()
        } else {
            Vec::new()
        };

        let outcome = self.comps.unite(comp_hi, comp_lo).expect("comp_hi != comp_lo");
        let merged_root = outcome.kept;
        self.comps.get_mut(merged_root).level = hi_level;
        self.comps.get_mut(merged_root).internal_edges.push(RawEdge {
            from: a,
            to: b,
            kind: EdgeKind::Zero,
            label: label.clone(),
        });
        self.comps.get_mut(merged_root).internal_edges.push(RawEdge {
            from: b,
            to: a,
            kind: EdgeKind::Zero,
            label,
        });
        self.comps.add_weight(merged_root, 2);

        for raw_dst in stale_dsts {
            let dst = self.comps.find(raw_dst);
            if dst != merged_root && self.comps.get(dst).level <= hi_level {
                self.comps.get_mut(dst).level = hi_level + 1;
                self.propagate_levels_from(dst);
            }
        }
        self.comps.get(merged_root).has_positive
    }

    fn can_reach_up_to(&self, start: OccNodeId, target: OccNodeId, max_level: u32) -> bool {
        let mut visited = BTreeSet::new();
        let mut stack = vec![start];
        while let Some(curr_raw) = stack.pop() {
            let curr = self.comps.find(curr_raw);
            if curr == target {
                return true;
            }
            if !visited.insert(curr) {
                continue;
            }
            if self.comps.get(curr).level >= max_level {
                continue;
            }
            for edge in &self.comps.get(curr).out_edges {
                let dst = self.comps.find(edge.to);
                if dst == target {
                    return true;
                }
                if dst != curr
                    && self.comps.get(dst).level < max_level
                    && !visited.contains(&dst)
                {
                    stack.push(dst);
                }
            }
        }
        false
    }

    /// Adds a directed edge `from -> to` of `kind` with provenance `label`.
    /// Contracts any newly closed strongly connected component and returns `true`
    /// if `from` and `to` now lie in an `S7` knot (`has_positive`).
    pub fn add_edge(
        &mut self,
        from: OccNodeId,
        to: OccNodeId,
        kind: EdgeKind,
        label: L,
    ) -> bool {
        let comp_from = self.comps.find(from);
        let comp_to = self.comps.find(to);
        let raw = RawEdge {
            from,
            to,
            kind,
            label,
        };

        if comp_from == comp_to {
            let comp = self.comps.get_mut(comp_from);
            comp.internal_edges.push(raw);
            if kind == EdgeKind::Positive {
                comp.has_positive = true;
            }
            let hp = comp.has_positive;
            self.comps.add_weight(comp_from, 1);
            return hp;
        }

        self.comps.get_mut(comp_from).out_edges.push(raw.clone());
        self.comps.get_mut(comp_to).in_edges.push(raw);
        self.comps.add_weight(comp_from, 1);
        self.comps.add_weight(comp_to, 1);

        let level_from = self.comps.get(comp_from).level;
        let level_to = self.comps.get(comp_to).level;
        if level_from < level_to {
            return false;
        }

        // Bounded forward search from `comp_to` through components with level <= level_from.
        let mut forward_visited = BTreeSet::new();
        let mut stack = vec![comp_to];
        while let Some(curr) = stack.pop() {
            let curr = self.comps.find(curr);
            if !forward_visited.insert(curr) {
                continue;
            }
            let targets: Vec<OccNodeId> = self
                .comps
                .get(curr)
                .out_edges
                .iter()
                .map(|edge| self.comps.find(edge.to))
                .filter(|dst| *dst != curr)
                .filter(|dst| self.comps.get(*dst).level <= level_from)
                .collect();
            for dst in targets {
                if !forward_visited.contains(&dst) {
                    stack.push(dst);
                }
            }
        }

        if !forward_visited.contains(&comp_from) {
            // Acyclic: raise topological levels starting at `comp_to`.
            self.comps.get_mut(comp_to).level = level_from + 1;
            self.propagate_levels_from(comp_to);
            return false;
        }

        // Cycle formed! Backward search from `comp_from` restricted to `forward_visited`
        // identifies the exact strongly connected component `scc_comps`.
        let mut scc_comps = BTreeSet::new();
        let mut back_stack = vec![comp_from];
        while let Some(curr) = back_stack.pop() {
            let curr = self.comps.find(curr);
            if !scc_comps.insert(curr) {
                continue;
            }
            let sources: Vec<OccNodeId> = self
                .comps
                .get(curr)
                .in_edges
                .iter()
                .map(|edge| self.comps.find(edge.from))
                .filter(|src| *src != curr && forward_visited.contains(src))
                .collect();
            for src in sources {
                if !scc_comps.contains(&src) {
                    back_stack.push(src);
                }
            }
        }

        // Contract all components in `scc_comps` into one root component.
        let mut iter = scc_comps.iter().copied();
        let first_comp = iter.next().expect("SCC has at least two components");
        let mut merged_root = first_comp;
        for other_comp in iter {
            if let Some(outcome) = self.comps.unite(merged_root, other_comp) {
                merged_root = outcome.kept;
            }
        }
        merged_root = self.comps.find(merged_root);
        self.comps.get_mut(merged_root).level = level_from;

        // Partition edges of `merged_root` into internal vs external.
        let out_taken = mem::take(&mut self.comps.get_mut(merged_root).out_edges);
        let mut new_out = Vec::new();
        let mut new_internal = Vec::new();
        let mut has_positive_internal = false;
        for edge in out_taken {
            let src_c = self.comps.find(edge.from);
            let dst_c = self.comps.find(edge.to);
            if src_c == merged_root && dst_c == merged_root {
                if edge.kind == EdgeKind::Positive {
                    has_positive_internal = true;
                }
                new_internal.push(edge);
            } else if src_c == merged_root {
                new_out.push(edge);
            }
        }
        let in_taken = mem::take(&mut self.comps.get_mut(merged_root).in_edges);
        let new_in: Vec<RawEdge<L>> = in_taken
            .into_iter()
            .filter(|edge| self.comps.find(edge.from) != merged_root)
            .collect();

        {
            let comp = self.comps.get_mut(merged_root);
            comp.has_positive |= has_positive_internal;
            comp.internal_edges.extend(new_internal);
            comp.out_edges = new_out;
            comp.in_edges = new_in;
        }

        // Restore strict topological levels on outgoing edges from `merged_root`.
        self.propagate_levels_from(merged_root);
        self.comps.get(merged_root).has_positive
    }

    fn propagate_levels_from(&mut self, start: OccNodeId) {
        let mut queue = VecDeque::from([self.comps.find(start)]);
        while let Some(curr) = queue.pop_front() {
            let curr = self.comps.find(curr);
            let curr_level = self.comps.get(curr).level;
            let targets: Vec<OccNodeId> = self
                .comps
                .get(curr)
                .out_edges
                .iter()
                .map(|edge| self.comps.find(edge.to))
                .filter(|dst| *dst != curr)
                .collect();
            for dst in targets {
                if self.comps.get(dst).level <= curr_level {
                    self.comps.get_mut(dst).level = curr_level + 1;
                    queue.push_back(dst);
                }
            }
        }
    }

    /// Extracts the exact raw nodes and edge labels lying on cycles of `comp`
    /// that include at least one [`EdgeKind::Positive`] edge.
    fn extract_cycle_witness(&self, comp: OccNodeId) -> OccursCycle<L> {
        let root = self.comps.find(comp);
        let edges = &self.comps.get(root).internal_edges;
        let mut fwd: BTreeMap<OccNodeId, Vec<(OccNodeId, EdgeKind, L)>> = BTreeMap::new();
        let mut bwd: BTreeMap<OccNodeId, Vec<OccNodeId>> = BTreeMap::new();
        for edge in edges {
            fwd.entry(edge.from)
                .or_default()
                .push((edge.to, edge.kind, edge.label.clone()));
            bwd.entry(edge.to).or_default().push(edge.from);
        }

        let mut cycle_nodes = BTreeSet::new();
        let mut cycle_labels = BTreeSet::new();
        for edge in edges.iter().filter(|e| e.kind == EdgeKind::Positive) {
            let reach_from_to = reachable(edge.to, &fwd);
            if reach_from_to.contains(&edge.from) {
                let reach_to_from = reachable_back(edge.from, &bwd);
                let raw_scc: BTreeSet<OccNodeId> = reach_from_to
                    .intersection(&reach_to_from)
                    .copied()
                    .collect();
                for member in &raw_scc {
                    cycle_nodes.insert(*member);
                }
                cycle_labels.insert(edge.label.clone());
                for inner in edges {
                    if raw_scc.contains(&inner.from) && raw_scc.contains(&inner.to) {
                        cycle_labels.insert(inner.label.clone());
                    }
                }
            }
        }

        OccursCycle {
            nodes: cycle_nodes,
            labels: cycle_labels,
        }
    }
}

fn reachable<L>(
    start: OccNodeId,
    fwd: &BTreeMap<OccNodeId, Vec<(OccNodeId, EdgeKind, L)>>,
) -> BTreeSet<OccNodeId> {
    let mut visited = BTreeSet::from([start]);
    let mut stack = vec![start];
    while let Some(node) = stack.pop() {
        if let Some(neighbors) = fwd.get(&node) {
            for (next, _, _) in neighbors {
                if visited.insert(*next) {
                    stack.push(*next);
                }
            }
        }
    }
    visited
}

fn reachable_back(
    start: OccNodeId,
    bwd: &BTreeMap<OccNodeId, Vec<OccNodeId>>,
) -> BTreeSet<OccNodeId> {
    let mut visited = BTreeSet::from([start]);
    let mut stack = vec![start];
    while let Some(node) = stack.pop() {
        if let Some(neighbors) = bwd.get(&node) {
            for next in neighbors {
                if visited.insert(*next) {
                    stack.push(*next);
                }
            }
        }
    }
    visited
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_cycles_contract_without_refusal_until_positive_edge_closes_loop() {
        let mut g = OccursGraph::<u32>::new();
        let a = g.add_node();
        let b = g.add_node();
        let c = g.add_node();

        assert!(!g.add_edge(a, b, EdgeKind::Zero, 1));
        assert!(!g.add_edge(b, c, EdgeKind::Zero, 2));
        assert!(!g.add_edge(c, a, EdgeKind::Zero, 3));

        let d = g.add_node();
        assert!(!g.add_edge(c, d, EdgeKind::Positive, 4));
        assert!(g.add_edge(d, a, EdgeKind::Zero, 5));
        let cycles = g.failed_cycles();
        assert_eq!(cycles.len(), 1);
        assert_eq!(cycles[0].nodes, BTreeSet::from([a, b, c, d]));
        assert_eq!(cycles[0].labels, BTreeSet::from([1, 2, 3, 4, 5]));
    }

    #[test]
    fn incremental_occurs_matches_ground_truth_reachability_oracle() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = |limit: usize| -> usize {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 33) as usize) % limit
        };

        for _ in 0..1500 {
            let n = 3 + next(7);
            let mut g = OccursGraph::<usize>::new();
            let nodes: Vec<OccNodeId> = (0..n).map(|_| g.add_node()).collect();
            let mut raw_edges: Vec<(usize, usize, EdgeKind)> = Vec::new();

            for step in 0..(2 * n + 4) {
                let u = next(n);
                let v = next(n);
                let mode = next(5);
                let got = if mode == 4 {
                    raw_edges.push((u, v, EdgeKind::Zero));
                    raw_edges.push((v, u, EdgeKind::Zero));
                    g.merge_nodes(nodes[u], nodes[v], step)
                } else {
                    let kind = if mode == 0 {
                        EdgeKind::Positive
                    } else {
                        EdgeKind::Zero
                    };
                    raw_edges.push((u, v, kind));
                    g.add_edge(nodes[u], nodes[v], kind, step)
                };

                let oracle_has_pos_cycle = has_positive_cycle(n, &raw_edges);
                let graph_any_failed = nodes.iter().any(|node| g.is_failed(*node));
                if got {
                    assert!(oracle_has_pos_cycle, "false positive on {raw_edges:?}");
                }
                assert_eq!(
                    graph_any_failed, oracle_has_pos_cycle,
                    "mismatch on {raw_edges:?}"
                );
            }
        }
    }

    fn has_positive_cycle(n: usize, edges: &[(usize, usize, EdgeKind)]) -> bool {
        let mut reach = vec![vec![false; n]; n];
        for (i, row) in reach.iter_mut().enumerate() {
            row[i] = true;
        }
        for (u, v, _) in edges {
            reach[*u][*v] = true;
        }
        for k in 0..n {
            for i in 0..n {
                for j in 0..n {
                    if reach[i][k] && reach[k][j] {
                        reach[i][j] = true;
                    }
                }
            }
        }
        edges
            .iter()
            .any(|(u, v, kind)| *kind == EdgeKind::Positive && reach[*v][*u])
    }
}

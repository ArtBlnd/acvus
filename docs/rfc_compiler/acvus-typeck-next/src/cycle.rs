//! The strongly connected components of a directed graph whose edges only
//! arrive, kept as they arrive (incremental strong component maintenance).
//!
//! A component is a class of a union-find over the nodes. An edge that
//! closes a cycle contracts every component on the cycle into one; an edge
//! within a component, or one a contraction brought within, is kept with
//! the component. Nothing is ever taken apart: what is one component stays
//! one, and what lies within it stays within it. So a property that says
//! "this component holds such an edge" is true from the edge on, whatever
//! order the edges came in.

/// `E`: what is kept of an edge.
#[derive(Debug)]
pub struct Components<E> {
    parent: Vec<u32>,
    /// Per representative: its nodes.
    members: Vec<Vec<u32>>,
    /// Per representative: the edges within the component.
    inside: Vec<Vec<E>>,
    /// Per representative: the edges that leave the component, each with
    /// the node it goes to.
    across: Vec<Vec<(u32, E)>>,
}

impl<E> Default for Components<E> {
    fn default() -> Self {
        Self { parent: Vec::new(), members: Vec::new(), inside: Vec::new(), across: Vec::new() }
    }
}

impl<E> Components<E> {
    /// A new node, alone in its component.
    pub fn node(&mut self) -> u32 {
        let id = self.parent.len() as u32;
        self.parent.push(id);
        self.members.push(vec![id]);
        self.inside.push(Vec::new());
        self.across.push(Vec::new());
        id
    }

    /// The representative of the node's component.
    pub fn find(&self, node: u32) -> u32 {
        let mut at = node;
        while self.parent[at as usize] != at {
            at = self.parent[at as usize];
        }
        at
    }

    /// The nodes of the component of `node`.
    pub fn members(&self, node: u32) -> &[u32] {
        &self.members[self.find(node) as usize]
    }

    /// The edges within the component of `node`.
    pub fn inside(&self, node: u32) -> &[E] {
        &self.inside[self.find(node) as usize]
    }

    /// The representatives of the components.
    pub fn representatives(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.parent.len() as u32).filter(|n| self.parent[*n as usize] == *n)
    }

    /// The edges that leave the component of `node`, each with the node it
    /// goes to.
    pub fn leaving(&self, node: u32) -> &[(u32, E)] {
        &self.across[self.find(node) as usize]
    }

    /// The components the component of `node` has an edge to.
    pub fn successors(&self, node: u32) -> impl Iterator<Item = u32> + '_ {
        self.across[self.find(node) as usize].iter().map(|(to, _)| self.find(*to))
    }

    /// The edge `from -> to` arrives. Where it closes a cycle, the
    /// components on the cycle become one.
    pub fn edge(&mut self, from: u32, to: u32, kept: E) {
        let (f, t) = (self.find(from), self.find(to));
        if f == t {
            self.inside[f as usize].push(kept);
            return;
        }
        self.across[f as usize].push((to, kept));
        self.contract(t, f);
    }

    /// The two nodes are one: their components are, with every component
    /// on a path between them.
    pub fn unite(&mut self, a: u32, b: u32) {
        let (x, y) = (self.find(a), self.find(b));
        if x == y {
            return;
        }
        // One node has the edges of both: a path into either leaves from
        // the other.
        let on_paths: Vec<u32> = self.between(x, y).into_iter().chain(self.between(y, x)).chain([x, y]).collect();
        self.join(on_paths);
    }

    /// Every component on a path `start -> … -> end` becomes one, if there
    /// is such a path.
    fn contract(&mut self, start: u32, end: u32) {
        let on_paths = self.between(start, end);
        if !on_paths.is_empty() {
            self.join(on_paths);
        }
    }

    /// The components on the paths from `start` to `end`, both included;
    /// none if `end` is not reached. The components form no cycle, so the
    /// search ends.
    fn between(&self, start: u32, end: u32) -> Vec<u32> {
        // 1: reaches `end`; 2: does not.
        let mut state = vec![0u8; self.parent.len()];
        state[end as usize] = 1;
        let mut stack = vec![(start, false)];
        while let Some((at, expanded)) = stack.pop() {
            if state[at as usize] != 0 {
                continue;
            }
            let next: Vec<u32> = self.successors(at).collect();
            if expanded {
                let reaches = next.iter().any(|n| state[*n as usize] == 1);
                state[at as usize] = if reaches { 1 } else { 2 };
                continue;
            }
            stack.push((at, true));
            stack.extend(next.into_iter().filter(|n| state[*n as usize] == 0).map(|n| (n, false)));
        }
        if state[start as usize] != 1 {
            return Vec::new();
        }
        // Of what `start` reaches, the components that reach `end`.
        let mut found = Vec::new();
        let mut seen = vec![false; self.parent.len()];
        let mut work = vec![start];
        while let Some(at) = work.pop() {
            if std::mem::replace(&mut seen[at as usize], true) || state[at as usize] != 1 {
                continue;
            }
            found.push(at);
            if at != end {
                work.extend(self.successors(at));
            }
        }
        found
    }

    fn join(&mut self, mut components: Vec<u32>) {
        components.sort();
        components.dedup();
        let Some((root, rest)) = components.split_first() else {
            return;
        };
        for other in rest {
            self.parent[*other as usize] = *root;
            let members = std::mem::take(&mut self.members[*other as usize]);
            self.members[*root as usize].extend(members);
            let inside = std::mem::take(&mut self.inside[*other as usize]);
            self.inside[*root as usize].extend(inside);
            let across = std::mem::take(&mut self.across[*other as usize]);
            self.across[*root as usize].extend(across);
        }
        // What left one of them for another is within the one they are.
        let across = std::mem::take(&mut self.across[*root as usize]);
        for (to, kept) in across {
            if self.find(to) == *root {
                self.inside[*root as usize].push(kept);
            } else {
                self.across[*root as usize].push((to, kept));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_edge_that_closes_a_cycle_makes_the_components_on_it_one() {
        let mut g: Components<&str> = Components::default();
        let [a, b, c, d] = [g.node(), g.node(), g.node(), g.node()];
        g.edge(a, b, "ab");
        g.edge(b, c, "bc");
        g.edge(c, d, "cd");
        assert!(g.find(a) != g.find(c));
        g.edge(c, a, "ca");
        assert_eq!(g.find(a), g.find(b));
        assert_eq!(g.find(a), g.find(c));
        assert!(g.find(a) != g.find(d));
        let mut inside = g.inside(a).to_vec();
        inside.sort();
        assert_eq!(inside, ["ab", "bc", "ca"]);
    }

    #[test]
    fn the_components_are_the_same_in_whatever_order_the_edges_come() {
        let edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 3), (4, 5), (5, 1)];
        let run = |order: &[usize]| {
            let mut g: Components<(u32, u32)> = Components::default();
            let nodes: Vec<u32> = (0..6).map(|_| g.node()).collect();
            for i in order {
                let (from, to) = edges[*i];
                g.edge(nodes[from], nodes[to], (from as u32, to as u32));
            }
            let mut classes: Vec<Vec<u32>> = g.representatives().map(|r| g.members(r).to_vec()).collect();
            classes.iter_mut().for_each(|class| class.sort());
            classes.sort();
            let mut inside: Vec<(u32, u32)> = g.representatives().flat_map(|r| g.inside(r).to_vec()).collect();
            inside.sort();
            (classes, inside)
        };
        let base = run(&[0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(base.0, [vec![0, 1, 2, 3, 4, 5]]);
        assert_eq!(base, run(&[7, 6, 5, 4, 3, 2, 1, 0]));
        assert_eq!(base, run(&[3, 0, 6, 2, 7, 1, 5, 4]));
    }

    #[test]
    fn two_nodes_made_one_take_the_components_between_them() {
        let mut g: Components<&str> = Components::default();
        let [a, b, c] = [g.node(), g.node(), g.node()];
        g.edge(a, b, "ab");
        g.edge(b, c, "bc");
        g.unite(a, c);
        assert_eq!(g.find(a), g.find(b));
        assert_eq!(g.find(a), g.find(c));
        let mut inside = g.inside(a).to_vec();
        inside.sort();
        assert_eq!(inside, ["ab", "bc"]);
    }
}

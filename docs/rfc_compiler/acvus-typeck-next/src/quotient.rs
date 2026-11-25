//! §4.3 S7 and §4.4 S9: the two judgments made on strongly connected
//! components — of the propagation graph (the occurs check) and of the
//! dependency graph (merge, eliminate alternatives, or reject).

use std::collections::{BTreeSet, HashMap};

use crate::graph::{Decision, Site, V};
use crate::reject::Cause;
use crate::rules::Eval;
use crate::solve::{Blocked, DepKind, Effects, Node, Prop, Reader, Solver, can};
use crate::trace::Event;

/// Tarjan's algorithm: the strongly connected components of a graph given
/// by successor lists.
pub fn components(successors: &[Vec<usize>]) -> Vec<Vec<usize>> {
    struct State<'g> {
        successors: &'g [Vec<usize>],
        index: Vec<Option<usize>>,
        low: Vec<usize>,
        on_stack: Vec<bool>,
        stack: Vec<usize>,
        next: usize,
        out: Vec<Vec<usize>>,
    }
    fn visit(state: &mut State, v: usize) {
        state.index[v] = Some(state.next);
        state.low[v] = state.next;
        state.next += 1;
        state.stack.push(v);
        state.on_stack[v] = true;
        for i in 0..state.successors[v].len() {
            let w = state.successors[v][i];
            match state.index[w] {
                None => {
                    visit(state, w);
                    state.low[v] = state.low[v].min(state.low[w]);
                }
                Some(index) if state.on_stack[w] => state.low[v] = state.low[v].min(index),
                Some(_) => {}
            }
        }
        if Some(state.low[v]) != state.index[v] {
            return;
        }
        let mut component = Vec::new();
        while let Some(w) = state.stack.pop() {
            state.on_stack[w] = false;
            component.push(w);
            if w == v {
                break;
            }
        }
        state.out.push(component);
    }
    let n = successors.len();
    let mut state = State {
        successors,
        index: vec![None; n],
        low: vec![0; n],
        on_stack: vec![false; n],
        stack: Vec::new(),
        next: 0,
        out: Vec::new(),
    };
    for v in 0..n {
        if state.index[v].is_none() {
            visit(&mut state, v);
        }
    }
    state.out
}

impl Solver<'_> {
    /// S7: in the graph of height-preserving edges and child edges, the
    /// strongly connected components that hold a child edge — the vertices
    /// of each, what its edges came from, and the vertices that are a
    /// child, within the component, of a vertex of it.
    pub fn cycles(&self) -> Vec<(Vec<V>, Vec<Site>, Vec<V>)> {
        let flow = &self.g.flow;
        let mut cycles = Vec::new();
        for rep in flow.representatives() {
            let inside = flow.inside(rep);
            if !inside.iter().any(|edge| edge.child) {
                continue;
            }
            let members: BTreeSet<V> = flow.members(rep).iter().map(|n| self.g.find(V(*n))).collect();
            let below: BTreeSet<V> = inside.iter().filter(|edge| edge.child).map(|edge| self.g.find(edge.from)).collect();
            let because = inside.iter().map(|edge| edge.site.clone()).collect();
            cycles.push((members.into_iter().collect(), because, below.into_iter().collect()));
        }
        cycles
    }

    /// S7: a cycle that holds a child edge is rejected as soon as the
    /// graph has it. A vertex that is, within the cycle, a child of a
    /// vertex of the cycle would hold itself: it has no finite type, and
    /// its decision is the rejection; what depends on it is absorbed (S4).
    /// Every other vertex of the cycle is decided from its own bounds as
    /// any vertex is (S6) — rejected on its own account where those do not
    /// come to one head, whether the cycle was there yet or not.
    pub fn reject_cycles(&mut self) {
        for (members, _, below) in self.cycles() {
            if below.iter().any(|child| self.g.decision(*child).is_none()) {
                self.g.log(|| Event::Judged { by: "S7", members: members.iter().map(|v| format!("{v:?}")).collect() });
            }
            for child in &below {
                if self.g.decision(*child).is_none() {
                    self.g.decide(*child, Decision::Rejected);
                }
            }
            self.occurs.extend(members.into_iter().map(|v| self.g.find(v)));
        }
    }

    /// R1: each cycle rejected is reported at its vertices, for the
    /// relations that make it — all of them, which is what the cycle has
    /// when nothing more is recorded.
    pub fn report_cycles(&mut self) {
        for (members, because, _) in self.cycles() {
            let at: Vec<Site> = members.iter().map(|v| self.g.site(*v)).collect();
            self.reject(Cause::Occurs, at, because);
        }
    }

    /// The strongly connected components of the dependency graph that
    /// have two nodes or more, or a node that depends on itself (S9), as
    /// indices into `nodes`; with each, whether it depends on nothing
    /// outside itself.
    fn cyclic(&self, nodes: &[Node], deps: &[Vec<(Node, DepKind)>]) -> Vec<(Vec<usize>, bool)> {
        let index: HashMap<Node, usize> = nodes.iter().enumerate().map(|(i, n)| (*n, i)).collect();
        let successors: Vec<Vec<usize>> =
            deps.iter().map(|ds| ds.iter().filter_map(|(n, _)| index.get(n).copied()).collect()).collect();
        let mut out = Vec::new();
        for component in components(&successors) {
            let members: BTreeSet<usize> = component.iter().copied().collect();
            let closed = component.iter().all(|i| successors[*i].iter().all(|s| members.contains(s)));
            if component.len() > 1 || successors[component[0]].contains(&component[0]) {
                out.push((component, closed));
            }
        }
        out
    }

    /// S9-1, wherever a component is one it describes: merging evaluates
    /// no property and no rule, so nothing of S5 holds it back.
    pub fn merge_components(&mut self, nodes: &[Node], deps: &[Vec<(Node, DepKind)>]) -> bool {
        let index: HashMap<Node, usize> = nodes.iter().enumerate().map(|(i, n)| (*n, i)).collect();
        let mut merged = false;
        for (component, _) in self.cyclic(nodes, deps) {
            let members: BTreeSet<usize> = component.iter().copied().collect();
            let inside = |i: usize| {
                let within = deps[i].iter().filter_map(|(n, kind)| index.get(n).map(|j| (*j, *kind)));
                within.filter(|(j, _)| members.contains(j)).collect::<Vec<_>>()
            };
            merged |= self.merge_component(&component, nodes, &inside);
        }
        merged
    }

    /// S9-2 and S9-3, of the components that depend on nothing outside
    /// themselves: these evaluate, and S5 has what a component depends on
    /// settled first. Whether any was judged.
    pub fn judge_components(
        &mut self,
        nodes: &[Node],
        deps: &[Vec<(Node, DepKind)>],
        blocked: &HashMap<usize, Blocked>,
        effects: &Effects,
    ) -> bool {
        let mut judged = false;
        for (component, closed) in self.cyclic(nodes, deps) {
            if !closed {
                continue;
            }
            judged = true;
            if self.holds_itself_within(&component, nodes, blocked, effects) {
                continue;
            }
            if !self.eliminate_alternatives(&component, nodes) {
                self.reject_component(&component, nodes, blocked);
            }
        }
        judged
    }

    /// S9-1: every dependency inside the component is a mutual general
    /// lower bound, or runs between a vertex whose lower bounds join to
    /// `!` and a vertex without a written head that has it as a lower
    /// bound. Then the component is one vertex.
    /// S7 within a component that depends on nothing outside itself: a
    /// vertex of it whose lower bounds give no head, and which only the
    /// rules of the component could still give a lower bound, takes its
    /// head from its parameter upper bounds. With their edges it may hold
    /// itself: it has no finite type, and its decision is the rejection.
    fn holds_itself_within(
        &mut self,
        component: &[usize],
        nodes: &[Node],
        blocked: &HashMap<usize, Blocked>,
        effects: &Effects,
    ) -> bool {
        let members: Vec<Node> = component.iter().map(|i| nodes[*i]).collect();
        // A rule of the component: one of its nodes, or an S8 that waits
        // only for decisions of the component (its dependents wait for
        // those in its place, `Solver::decision_deps`).
        let within = |rule: usize| {
            members.contains(&Node::Rule(rule))
                || blocked.get(&rule).is_some_and(|waits| waits.on.iter().all(|node| members.contains(node)))
        };
        let mut found = false;
        for i in component {
            let Node::Dec(v) = nodes[*i] else {
                continue;
            };
            let v = self.g.find(v);
            let data = self.g.vertex(v);
            let bottom = |a: V| {
                self.g.find(a) == v || self.g.decision(a).and_then(Decision::head) == Some(&crate::order::Head::Bottom)
            };
            let from_uppers = data.written.is_empty()
                && data.lowers.iter().map(|e| e.other).chain(data.as_operands.iter().copied()).all(bottom)
                && self.recorders(effects, v, can::LOWER | can::MERGE).all(within);
            if !from_uppers || self.g.decision(v).is_some() {
                continue;
            }
            self.establish_uppers(v);
            if self.g.holds_itself(v) {
                self.g.log(|| Event::Judged { by: "S7", members: vec![format!("{v:?}")] });
                self.g.decide(v, Decision::Rejected);
                self.occurs.extend([v]);
                found = true;
            }
        }
        found
    }

    fn merge_component(
        &mut self,
        component: &[usize],
        nodes: &[Node],
        inside: &dyn Fn(usize) -> Vec<(usize, DepKind)>,
    ) -> bool {
        let vertex = |i: usize| match nodes[i] {
            Node::Dec(v) => Some(v),
            _ => None,
        };
        let has = |from: usize, to: usize, kind: DepKind| inside(from).into_iter().any(|(j, k)| j == to && k == kind);
        let mergeable = component.iter().all(|i| {
            let Some(v) = vertex(*i) else {
                return false;
            };
            inside(*i).into_iter().all(|(j, kind)| match kind {
                // (a): around a cycle of general lower bounds each vertex is
                // a lower bound of every other.
                DepKind::Lower => true,
                // (b): a vertex whose lower bounds join to `!` waits for a
                // vertex without a written head that has it as a lower bound.
                // The other took it as a general lower bound, and so is a
                // vertex no text wrote the head of (§1.2).
                DepKind::Upper => vertex(j).is_some() && has(j, *i, DepKind::Lower),
                // (b) again: the vertex waits for the other because S8, once
                // the other is decided, records on it; the other has it as
                // a lower bound around the component.
                DepKind::Structure => vertex(j).is_some_and(|b| !self.g.is_written(b)) && !self.g.is_written(v),
                _ => false,
            })
        });
        let vertices: Vec<V> = component.iter().filter_map(|i| vertex(*i)).collect();
        let one = vertices.iter().all(|v| self.g.find(*v) == self.g.find(vertices[0]));
        if !mergeable || one {
            return false;
        }
        self.g.log(|| Event::Judged { by: "S9-1", members: vertices.iter().map(|v| format!("{v:?}")).collect() });
        for other in &vertices[1..] {
            self.g.merge(vertices[0], *other);
        }
        true
    }

    /// S9-2: each conditional rule of the component is evaluated over the
    /// properties settled outside it; the ones that settle on an
    /// alternative record it.
    fn eliminate_alternatives(&mut self, component: &[usize], nodes: &[Node]) -> bool {
        let rules = component.iter().filter_map(|i| match nodes[*i] {
            Node::Rule(id) => Some(id),
            _ => None,
        });
        let conditional: Vec<usize> =
            rules.filter(|id| self.rules[*id].as_ref().is_some_and(|p| p.rule.is_conditional())).collect();
        let mut settled = Vec::new();
        for id in conditional {
            let eval = self.evaluate(id, &Reader::new(&self.g, false));
            if !matches!(eval, Eval::Open | Eval::Blocked) {
                settled.push((id, eval));
            }
        }
        let any = !settled.is_empty();
        if any {
            self.g.log(|| Event::Judged { by: "S9-2", members: settled.iter().map(|(id, _)| format!("#{id}")).collect() });
        }
        for (id, eval) in settled {
            self.apply(id, eval);
        }
        any
    }

    /// S9-3: the component is rejected, and each of its members fails.
    fn reject_component(&mut self, component: &[usize], nodes: &[Node], blocked: &HashMap<usize, Blocked>) {
        let mut sites: Vec<Site> = Vec::new();
        for i in component {
            match nodes[*i] {
                Node::Dec(v) | Node::Full(v) => sites.push(self.g.site(v)),
                Node::Rule(id) => {
                    let pending = self.rules[id].as_ref().expect("a blocked rule is pending");
                    sites.push(pending.rule.site().clone());
                    // The vertices whose constructor the rule waits for.
                    let read = blocked[&id].read.iter().filter_map(|p| match p {
                        Prop::Ctor(v) => Some(self.g.site(*v)),
                        _ => None,
                    });
                    sites.extend(read);
                }
                Node::Ctor(_) => {}
            }
        }
        let members = component.iter().map(|i| match nodes[*i] {
            Node::Dec(v) => format!("decision of {v:?}"),
            Node::Full(v) => format!("full decision of {v:?}"),
            Node::Ctor(class) => format!("constructor of {class:?}"),
            Node::Rule(id) => format!("#{id}"),
        });
        let members: Vec<String> = members.collect();
        self.g.log(|| Event::Judged { by: "S9-3", members });
        self.reject(Cause::Deadlock, sites.clone(), sites);
        for i in component {
            match nodes[*i] {
                Node::Dec(v) => self.g.decide(v, Decision::Rejected),
                Node::Full(v) => self.g.settle_full(v, false),
                Node::Ctor(class) => self.g.fail_ctor(class),
                Node::Rule(id) => self.rules[id] = None,
            }
        }
    }
}

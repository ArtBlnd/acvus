//! §4.3 S7 and §4.4 S9: the two judgments made on strongly connected
//! components — of the propagation graph (the occurs check) and of the
//! dependency graph (merge, eliminate alternatives, or reject).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::graph::{ClassCtor, Decision, Site, V};
use crate::reject::Cause;
use crate::rules::Eval;
use crate::solve::{Blocked, DepKind, Effects, Node, Prop, Reader, Solver};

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
    /// S7: in the graph of height-preserving edges and child edges, no
    /// strongly connected component holds a child edge. A cycle is found
    /// as soon as it exists, and S8 stops unfolding along it at once; with
    /// `report`, at the end of the solve, each cycle is rejected under the
    /// names its vertices have then (merging renames them, and G3 asks
    /// for one name).
    pub fn occurs_check(&mut self, report: bool) {
        let vertices: Vec<V> = self.g.vertices().collect();
        let index: HashMap<V, usize> = vertices.iter().enumerate().map(|(i, v)| (*v, i)).collect();
        let at = |v: V| index[&self.g.find(v)];
        // (from, to, is a child edge, what the edge came from)
        let mut edges: Vec<(usize, usize, bool, Site)> = Vec::new();
        for v in &vertices {
            let data = self.g.vertex(*v);
            let to = at(*v);
            edges.extend(data.lowers.iter().map(|e| (at(e.other), to, false, e.site.clone())));
            edges.extend(data.as_operands.iter().map(|i| (at(*i), to, false, self.g.site(*v))));
            edges.extend(data.children.values().map(|c| (at(*c), to, true, self.g.site(*c))));
            // A vertex whose lower bounds join to `!`, or that has none,
            // takes its head from its parameter upper bounds.
            let bottom = |a: V| {
                self.g.find(a) == *v || self.g.decision(a).and_then(Decision::head) == Some(&crate::order::Head::Bottom)
            };
            let no_lower = data.lowers.iter().all(|e| bottom(e.other)) && data.as_operands.iter().all(|i| bottom(*i));
            if data.written.is_empty() && no_lower {
                edges.extend(data.param_uppers.iter().map(|e| (at(e.other), to, false, e.site.clone())));
            }
        }
        let mut successors = vec![Vec::new(); vertices.len()];
        for (from, to, _, _) in &edges {
            successors[*from].push(*to);
        }
        for component in components(&successors) {
            let members: BTreeSet<usize> = component.iter().copied().collect();
            let inside: Vec<&(usize, usize, bool, Site)> =
                edges.iter().filter(|(f, t, _, _)| members.contains(f) && members.contains(t)).collect();
            if !inside.iter().any(|(_, _, child, _)| *child) {
                continue;
            }
            // The cycle is named by the vertices the program gave; the
            // children S8 had unfolded along it by now are left out, since
            // how far S8 got is a matter of order (G3).
            let given = |i: &usize| !self.g.vertex(vertices[*i]).derived;
            if report {
                let at: Vec<Site> = component.iter().filter(|i| given(i)).map(|i| self.g.site(vertices[*i])).collect();
                let because: Vec<Site> = inside
                    .iter()
                    .filter(|(from, to, _, _)| given(from) && given(to))
                    .map(|(_, _, _, site)| site.clone())
                    .collect();
                self.reject(Cause::Occurs, at, because);
            }
            // S8 does not unfold along the cycle (see `evaluate`), which is
            // what keeps the graph finite (G1).
            self.occurs.extend(component.iter().map(|i| vertices[*i]));
            self.g.cut(component.iter().map(|i| vertices[*i]));
        }
    }

    /// S9: every strongly connected component of the dependency graph
    /// that depends on nothing outside itself is judged at once.
    ///
    /// The caller has no step to take: every unsettled property and every
    /// pending rule has a dependency (S5), which is again unsettled, so
    /// the graph has a cycle and at least one such component exists.
    pub fn judge_components(&mut self, effects: &Effects, blocked: &HashMap<usize, Blocked>) {
        let mut nodes: Vec<Node> = Vec::new();
        let mut deps: Vec<Vec<(Node, DepKind)>> = Vec::new();
        let mut classes = BTreeSet::new();
        for v in self.g.vertices().collect::<Vec<_>>() {
            let class = self.g.class_of(v);
            if self.g.ctor(v).is_none() && classes.insert(class) {
                nodes.push(Node::Ctor(class));
                deps.push(self.ctor_deps(effects, class));
            }
            if self.g.decision(v).is_none() {
                nodes.push(Node::Dec(v));
                deps.push(self.decision_deps(effects, blocked, v));
            }
            if self.g.vertex(v).full.get().is_none() {
                nodes.push(Node::Full(v));
                deps.push(self.full_deps(v));
            }
        }
        let mut rule_ids: Vec<&usize> = blocked.keys().collect();
        rule_ids.sort();
        for id in rule_ids {
            nodes.push(Node::Rule(*id));
            deps.push(blocked[id].on.iter().map(|n| (*n, DepKind::Reads)).collect());
        }
        let index: HashMap<Node, usize> = nodes.iter().enumerate().map(|(i, n)| (*n, i)).collect();
        let successors: Vec<Vec<usize>> = deps
            .iter()
            .map(|ds| ds.iter().filter_map(|(n, _)| index.get(n).copied()).collect())
            .collect();
        let mut judged = false;
        for component in components(&successors) {
            let members: BTreeSet<usize> = component.iter().copied().collect();
            let closed = component.iter().all(|i| successors[*i].iter().all(|s| members.contains(s)));
            let cyclic = component.len() > 1 || successors[component[0]].contains(&component[0]);
            if !closed || !cyclic {
                continue;
            }
            judged = true;
            // A component judged before this one may have recorded a cycle.
            self.occurs_check(false);
            let inside = |i: usize| {
                deps[i].iter().filter_map(|(n, kind)| {
                    index.get(n).filter(|j| members.contains(j)).map(|j| (*j, *kind))
                })
            };
            if self.settle_sourced(&component, &nodes, effects) {
                continue;
            }
            if self.merge_component(&component, &nodes, &inside, blocked) {
                continue;
            }
            if self.eliminate_alternatives(&component, &nodes, effects) {
                continue;
            }
            // After S9-2: a conditional rule that settles may be the one
            // that merges a connection's target.
            if self.connect_within(&component, &nodes) {
                continue;
            }
            self.reject_component(&component, &nodes, blocked);
        }
        assert!(judged, "S5: a state with no step has a closed cycle of dependencies");
    }

    /// §1.2: a target connection waits for the rules that can merge its
    /// target. Where each of those in turn waits on the connection, the
    /// target cannot be merged before the connection is made: whether it
    /// has a written head is what it is now.
    fn connect_within(&mut self, component: &[usize], nodes: &[Node]) -> bool {
        let connections: Vec<usize> = component
            .iter()
            .filter_map(|i| match nodes[*i] {
                Node::Rule(id) if matches!(self.rules[id].as_ref()?.rule, crate::rules::Rule::Connect { .. }) => {
                    Some(id)
                }
                _ => None,
            })
            .collect();
        // Each is read first — over what is settled, as under S9-2 — and
        // the heads P1-1 writes are written before any is applied, so that
        // every connection of the component sees the same heads (G3).
        let mut read = Vec::new();
        for id in &connections {
            let arity = match self.evaluate(*id, &Reader::new(&self.g, false)) {
                Eval::Connect(arity) => arity,
                _ => None,
            };
            read.push((*id, arity));
        }
        for (id, arity) in &read {
            let Some(crate::rules::Rule::Connect { arg, param, site, .. }) = self.rules[*id].as_ref().map(|p| &p.rule)
            else {
                continue;
            };
            let (arg, param, site) = (*arg, *param, site.clone());
            let Some(n) = arity else {
                continue;
            };
            for n in self.scheme_arities(arg).into_iter().chain([*n]) {
                let head = crate::order::Head::of(crate::order::Ctor::Fn(n));
                self.g.write_head(param, head, site.clone());
            }
        }
        for (id, arity) in read {
            self.apply(id, Eval::Connect(arity));
        }
        !connections.is_empty()
    }

    /// S5-3: a class that has a source of constructor depends on no rule.
    /// Where the only rules that could still add a source are the ones
    /// waiting to read it, the constructor is the one the sources give,
    /// and every rule of the component reads it at once — so that none
    /// reads what another has since recorded (G3).
    ///
    /// A class that a target connection of the component can still extend
    /// is not read yet: the connection may bring another source.
    fn settle_sourced(&mut self, component: &[usize], nodes: &[Node], effects: &Effects) -> bool {
        let extended = self.extended_by_connections(component, nodes, effects);
        let sourced: Vec<V> = component
            .iter()
            .filter_map(|i| match nodes[*i] {
                Node::Ctor(class) if self.g.has_ctor_source(class) && !extended.contains(&class) => Some(class),
                _ => None,
            })
            .collect();
        if sourced.is_empty() {
            return false;
        }
        for class in sourced {
            self.g.settle_ctor(class);
        }
        let mut ready = Vec::new();
        for i in component {
            let Node::Rule(id) = nodes[*i] else {
                continue;
            };
            // A target connection waits besides for the rules that can
            // merge its target (§1.2), which reading it does not show: it
            // is taken as a step of its own once they have settled.
            if matches!(self.rules[id].as_ref().map(|p| &p.rule), Some(crate::rules::Rule::Connect { .. })) {
                continue;
            }
            let reader = Reader::new(&self.g, true);
            let eval = self.evaluate(id, &reader);
            if !matches!(eval, Eval::Blocked) && !reader.is_blocked() {
                ready.push((id, eval));
            }
        }
        for (id, eval) in ready {
            self.apply(id, eval);
        }
        true
    }

    /// The classes the target connections of the component can still
    /// record a general lower bound on.
    fn extended_by_connections(&self, component: &[usize], nodes: &[Node], effects: &Effects) -> BTreeSet<V> {
        let connections: BTreeSet<usize> = component
            .iter()
            .filter_map(|i| match nodes[*i] {
                Node::Rule(id) if matches!(self.rules[id].as_ref()?.rule, crate::rules::Rule::Connect { .. }) => {
                    Some(id)
                }
                _ => None,
            })
            .collect();
        let class_mark = |flags: u8| flags & crate::solve::can::CLASS != 0;
        // The classes each connection can unite.
        let mut touched: HashMap<usize, BTreeSet<V>> = HashMap::new();
        for (v, marks) in effects {
            for (rule, _) in marks.iter().filter(|(rule, flags)| class_mark(*flags) && connections.contains(rule)) {
                touched.entry(*rule).or_default().insert(self.g.class_of(*v));
            }
        }
        // A class brings a source if it has one, or if a rule other than
        // the connection can still give it one.
        let brings = |class: V, connection: usize| {
            self.g.has_ctor_source(class)
                || self.g.class_members(class).into_iter().any(|member| {
                    self.recorders(effects, member, crate::solve::can::CLASS).any(|rule| rule != connection)
                })
        };
        let mut extended = BTreeSet::new();
        for (connection, classes) in &touched {
            for class in classes {
                if classes.iter().any(|other| other != class && brings(*other, *connection)) {
                    extended.insert(*class);
                }
            }
        }
        extended
    }

    /// S9-1: every dependency inside the component is a mutual general
    /// lower bound, or runs between a vertex whose lower bounds join to
    /// `!` and a vertex without a written head that has it as a lower
    /// bound. Then the component is one vertex.
    ///
    /// A target connection of a scheme that waits to learn whether its
    /// target is a type vertex (`Solver::kind_waits`) waits for exactly
    /// this merge: it is no dependency of the component of its own.
    fn merge_component<I>(
        &mut self,
        component: &[usize],
        nodes: &[Node],
        inside: &dyn Fn(usize) -> I,
        blocked: &HashMap<usize, Blocked>,
    ) -> bool
    where
        I: Iterator<Item = (usize, DepKind)>,
    {
        let vertex = |i: usize| match nodes[i] {
            Node::Dec(v) => Some(v),
            _ => None,
        };
        let waits_for_kind = |i: usize| matches!(nodes[i], Node::Rule(id) if blocked.get(&id).is_some_and(|b| b.for_kind));
        let has = |from: usize, to: usize, kind: DepKind| inside(from).any(|(j, k)| j == to && k == kind);
        let mergeable = component.iter().all(|i| {
            if waits_for_kind(*i) {
                return true;
            }
            let Some(v) = vertex(*i) else {
                return false;
            };
            inside(*i).filter(|(j, _)| !waits_for_kind(*j)).all(|(j, kind)| match kind {
                // (a): around a cycle of general lower bounds each vertex is
                // a lower bound of every other.
                DepKind::Lower => true,
                // (b): a vertex whose lower bounds join to `!` waits for a
                // vertex without a written head that has it as a lower bound.
                DepKind::Upper => vertex(j).is_some_and(|b| !self.g.is_written(b)) && has(j, *i, DepKind::Lower),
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
        for other in &vertices[1..] {
            self.g.merge(vertices[0], *other);
        }
        true
    }

    /// S9-2: each conditional rule of the component is evaluated over the
    /// properties settled outside it; the ones that settle on an
    /// alternative record it.
    fn eliminate_alternatives(&mut self, component: &[usize], nodes: &[Node], effects: &Effects) -> bool {
        let extended = self.extended_by_connections(component, nodes, effects);
        let rules = component.iter().filter_map(|i| match nodes[*i] {
            Node::Rule(id) => Some(id),
            _ => None,
        });
        let conditional: Vec<usize> = rules
            .filter(|id| self.rules[*id].as_ref().is_some_and(|p| p.rule.is_conditional()))
            .collect();
        // The constructor a class of the component can get from a
        // connection of the component: the argument's — or, where the
        // argument is a scheme and the target may be a type vertex, the
        // `Fn` that P1-1 writes there. A rule that settles on one
        // alternative whichever of them the class gets is settled.
        let mut given: BTreeMap<V, Vec<ClassCtor>> = BTreeMap::new();
        for i in component {
            let Node::Rule(id) = nodes[*i] else {
                continue;
            };
            let Some(crate::rules::Rule::Connect { arg, param, .. }) = self.rules[id].as_ref().map(|p| &p.rule) else {
                continue;
            };
            let from = self.g.written_head(*arg).and_then(|h| h.ctor().cloned()).map(ClassCtor::Has);
            let from = from.or_else(|| self.g.ctor(*arg).cloned()).or_else(|| self.g.ctor_so_far(*arg).cloned());
            let gives = given.entry(self.g.class_of(*param)).or_default();
            match from {
                Some(ClassCtor::Has(crate::order::Ctor::Scheme)) => {
                    gives.push(ClassCtor::Has(crate::order::Ctor::Scheme));
                    gives.extend(self.scheme_arities(*arg).into_iter().map(|n| ClassCtor::Has(crate::order::Ctor::Fn(n))));
                }
                Some(ctor) => gives.push(ctor),
                // Nothing is known of what the connection brings.
                None => gives.push(ClassCtor::Conflict),
            }
        }
        let mut settled = Vec::new();
        for id in conditional {
            let reader = Reader { extended: extended.clone(), ..Reader::new(&self.g, false) };
            let eval = self.evaluate(id, &reader);
            let open = matches!(eval, Eval::Open | Eval::Blocked);
            if !reader.held.get() {
                if !open {
                    settled.push((id, eval));
                }
                continue;
            }
            let unknown = given.values().any(|gives| gives.contains(&ClassCtor::Conflict));
            let most = given.values().map(Vec::len).max().unwrap_or(0);
            if unknown || most == 0 {
                continue;
            }
            let under = |k: usize| {
                let assumed = given.iter().map(|(class, gives)| (*class, gives[k.min(gives.len() - 1)].clone())).collect();
                let reader = Reader { assumed, ..Reader::new(&self.g, false) };
                self.evaluate(id, &reader)
            };
            let evals: Vec<Eval> = (0..most).map(under).collect();
            let same = evals.iter().all(|e| format!("{e:?}") == format!("{:?}", evals[0]));
            let decided = !matches!(evals[0], Eval::Open | Eval::Blocked);
            if let (true, true, Some(eval)) = (same, decided, evals.into_iter().next()) {
                settled.push((id, eval));
            }
        }
        let any = !settled.is_empty();
        for (id, eval) in settled {
            self.apply(id, eval);
        }
        any
    }

    /// Whether `v` is on a cycle S7 rejected, or below a vertex that is.
    fn below_a_cycle(&self, v: V) -> bool {
        let mut seen = BTreeSet::new();
        let mut work = vec![self.g.find(v)];
        while let Some(at) = work.pop() {
            if self.occurs.iter().any(|o| self.g.find(*o) == at) {
                return true;
            }
            if seen.insert(at) {
                work.extend(self.g.vertex(at).parents.iter().map(|p| self.g.find(*p)));
            }
        }
        false
    }

    /// S9-3: the component is rejected, and each of its members fails.
    /// S4: a component that waits on a vertex S7 already rejected fails
    /// without a rejection of its own.
    fn reject_component(&mut self, component: &[usize], nodes: &[Node], blocked: &HashMap<usize, Blocked>) {
        let absorbed = component.iter().any(|i| match nodes[*i] {
            Node::Dec(v) | Node::Full(v) => self.below_a_cycle(v),
            Node::Ctor(_) => false,
            Node::Rule(id) => blocked[&id].read.iter().any(|p| match p {
                Prop::Ctor(v) | Prop::Dec(v) | Prop::Full(v) => self.below_a_cycle(*v),
            }),
        });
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
        if !absorbed {
            self.reject(Cause::Deadlock, sites.clone(), sites);
        }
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

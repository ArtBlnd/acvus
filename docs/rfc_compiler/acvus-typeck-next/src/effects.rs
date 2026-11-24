//! S3-3, S5-1, S5-3, P4: on which vertices a pending rule can still record,
//! and what. The shape of a written parameter is known before the rule
//! settles, so the answer follows the shape: an invariant position merges
//! (S8), a covariant position with a written head adds a parameter upper
//! bound, a position without a written head adds a general lower bound.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::ast::{Sig, Ty};
use crate::graph::{ClassCtor, Decision, Kind, V};
use crate::order::{ClosureId, Ctor, Head, Position, RefKind, Variance};
use crate::rules::Rule;
use crate::solve::{Effects, Solver, can};

/// A parameter before or after its vertices exist.
#[derive(Clone, Copy)]
enum Shape<'t> {
    Vertex(V),
    Ty(&'t Ty, &'t Sig),
    /// A place with no written head and no vertex yet.
    Open,
}

/// Which classes pending rules could still unite: a class mapped to the
/// least class of its group.
type Groups = HashMap<V, V>;

struct Marks<'s, 'a> {
    solver: &'s Solver<'a>,
    marks: HashMap<V, u8>,
    groups: &'s Groups,
    /// The vertices that may still be made one with a type vertex
    /// (`Solver::may_become_types`).
    becoming: &'s HashSet<V>,
    /// S7: the edges between vertices there are that the rule may record
    /// — a general lower bound, a parameter upper bound, a merge (both
    /// ways).
    edges: Vec<(V, V)>,
    /// What the rule relates through one type parameter of a signature:
    /// what flows into it, what is made one with it, what it flows to.
    flows: BTreeMap<String, Flow>,
    /// The rule may instantiate a closure, whose body relates vertices
    /// this walk does not see: any vertex it marks may get an edge to any
    /// other.
    loose: bool,
}

#[derive(Default)]
struct Flow {
    into: Vec<V>,
    same: Vec<V>,
    out: Vec<V>,
}

impl Marks<'_, '_> {
    /// P1-1, P1-2: where a scheme that comes to `v` is instantiated — at a
    /// type vertex, or at a vertex that may still be made one. Every rule
    /// that can pass a scheme on asks this one question.
    fn instantiates_at(&self, v: V) -> bool {
        let g = &self.solver.g;
        g.kind(v) == Kind::Type || self.becoming.contains(&g.find(v))
    }

    fn mark(&mut self, v: V, flags: u8) {
        *self.marks.entry(self.solver.g.find(v)).or_default() |= flags;
    }

    /// `at` on the vertex; anything on the vertices below it, where S8
    /// runs with a variance not known yet.
    fn reach(&mut self, v: V, at: u8) {
        let g = &self.solver.g;
        self.mark(v, at);
        let mut seen = HashSet::from([g.find(v)]);
        let mut work: Vec<V> = g.vertex(v).children.values().map(|c| g.find(*c)).collect();
        while let Some(below) = work.pop() {
            if !seen.insert(below) {
                continue;
            }
            self.mark(below, can::ANY);
            work.extend(g.vertex(below).children.values().map(|c| g.find(*c)));
        }
    }

    /// The head the shape writes. A vertex on a cycle S7 rejected is read
    /// as writing none: the walk down a parameter ends there.
    fn head(&self, shape: Shape) -> Option<Head> {
        match shape {
            Shape::Vertex(v) if self.solver.on_cycle(v) => None,
            Shape::Vertex(v) => self.solver.g.written_head(v).cloned(),
            Shape::Ty(ty, sig) => self.solver.sig_head(sig, ty),
            Shape::Open => None,
        }
    }

    fn child<'t>(&self, shape: Shape<'t>, position: &Position) -> Shape<'t> {
        match shape {
            Shape::Vertex(v) => self.solver.g.existing_child(v, position).map_or(Shape::Open, Shape::Vertex),
            Shape::Ty(ty, sig) => {
                let child = match (ty, position) {
                    (Ty::Ref(_, t) | Ty::Array(t, _) | Ty::Slice(t) | Ty::AnonError(t), _) => Some(&**t),
                    (Ty::Option(t), _) => Some(&**t),
                    (Ty::Tuple(items), Position::Item(i)) => items.get(*i),
                    (Ty::Result(ok, err), Position::Payload(name)) => {
                        Some(if name == "Ok" { &**ok } else { &**err })
                    }
                    (Ty::Fn(params, _), Position::Param(i)) => params.get(*i),
                    (Ty::Fn(_, ret), Position::Ret) => Some(&**ret),
                    (Ty::Record(fields), Position::Field(name))
                    | (Ty::VariantError(fields), Position::Payload(name)) => {
                        fields.iter().find(|(n, _)| n == name).map(|(_, t)| t)
                    }
                    (Ty::Named { args, .. }, Position::TypeParam(i)) => args.get(*i),
                    _ => None,
                };
                child.map_or(Shape::Open, |t| Shape::Ty(t, sig))
            }
            Shape::Open => Shape::Open,
        }
    }

    /// §1.2 target connection of `a` to a target of shape `p`, and S8
    /// below it.
    /// The type parameter a shape is, of the signature it is read in.
    fn parameter(&self, p: Shape) -> Option<String> {
        match p {
            Shape::Ty(Ty::Named { name, args, .. }, sig) if args.is_empty() && sig.generics.contains(name) => {
                Some(format!("{} of {}", name, sig.text))
            }
            _ => None,
        }
    }

    fn boundary(&mut self, a: Option<V>, p: Shape) {
        let Some(head) = self.head(p) else {
            match (a, p, self.parameter(p)) {
                (Some(a), Shape::Vertex(p), _) => self.edges.push((a, p)),
                (Some(a), _, Some(parameter)) => self.flows.entry(parameter).or_default().into.push(a),
                _ => {}
            }
            // A general lower bound `a <= p`; a type vertex may get the
            // head `Fn` from it (P1-1).
            let asks = match p {
                Shape::Vertex(p) => self.instantiates_at(p),
                Shape::Ty(..) | Shape::Open => true,
            };
            if let Some(a) = a {
                self.reach(a, can::UPPER | can::CLASS);
                if asks {
                    self.passed(a);
                }
            }
            if let Shape::Vertex(p) = p {
                self.reach(p, can::LOWER | can::CLASS);
            }
            return;
        };
        // `p` is a parameter upper bound of `a`.
        if let Some(a) = a {
            self.mark(a, can::UPPER);
            if let Shape::Vertex(p) = p {
                self.edges.push((p, a));
            }
        }
        if matches!(head.ctor(), Some(Ctor::Fn(_))) {
            self.captured(a);
        }
        for position in head.positions() {
            let ak = a.and_then(|a| self.solver.g.existing_child(a, &position));
            let pk = self.child(p, &position);
            if head.variance() == Variance::Covariant {
                self.boundary(ak, pk);
                continue;
            }
            if let (Some(ak), Some(parameter)) = (ak, self.parameter(pk)) {
                self.flows.entry(parameter).or_default().same.push(ak);
            }
            let pk = match pk {
                Shape::Vertex(v) => Some(v),
                _ => None,
            };
            if let (Some(ak), Some(pk)) = (ak, pk) {
                self.edges.extend([(ak, pk), (pk, ak)]);
            }
            for merged in ak.into_iter().chain(pk) {
                self.reach(merged, can::ANY);
            }
        }
    }

    /// B2: a conversion places the argument under the parameter of a
    /// declared conversion.
    fn conversions(&mut self, arg: V) {
        let solver = self.solver;
        for conversion in &solver.conversions {
            self.boundary(Some(arg), Shape::Ty(&conversion.sig.params[0], &conversion.sig));
        }
    }

    /// The vertex whose closures the rule may place a call of: the callee
    /// of a call (P3), or a scheme the rule may put under an `Fn` head
    /// (P1-2) — the head its upper vertex has, or the one its connection
    /// may write (P1-1).
    fn placed(&self, rule: &Rule) -> Option<V> {
        let solver = self.solver;
        let fn_head = |v: V| matches!(solver.g.written_head(v).and_then(Head::ctor), Some(Ctor::Fn(_)));
        match rule {
            Rule::Apply { callee, .. } | Rule::Instantiate { callee, .. } => Some(*callee),
            Rule::Propagate { lower, upper, param: true, .. } | Rule::Grade { arg: lower, param: upper, .. } => {
                (fn_head(*upper) && solver.may_be_scheme(*lower)).then_some(*lower)
            }
            Rule::Connect { arg, param, .. } => {
                let places = (fn_head(*param) && solver.may_be_scheme(*arg)) || solver.may_monomorphize(*arg, *param);
                places.then_some(*arg)
            }
            _ => None,
        }
    }

    /// §1.3: the calls a pending rule may add to those placed — from the
    /// closure whose body it is in to each closure it may place.
    fn may_call(&self, rule: &Rule, chain: &crate::solve::Chain) -> Vec<(ClosureId, ClosureId)> {
        let (Some(caller), Some(callee)) = (chain.last(), self.placed(rule)) else {
            return Vec::new();
        };
        self.closures_at(Some(callee)).into_iter().map(|c| (caller.closure, c)).collect()
    }

    /// §1.3, P4: the closures an instance of `closure` may come to
    /// instantiate, from what its body shows (`Lowered::placed`): those
    /// that can sit in the vertices outside the instance it calls or
    /// passes on, and any closure where it does so with one the body
    /// does not show.
    fn body_calls(&self, closure: &crate::solve::Closure) -> Vec<ClosureId> {
        let solver = self.solver;
        let placed = &solver.placed[closure.body.0 as usize];
        if placed.unknown {
            return (0..solver.closures.len() as u32).map(ClosureId).collect();
        }
        let outside = placed.outside.iter().filter_map(|tv| closure.env.get(tv));
        let schemes = outside.filter(|v| solver.g.kind(**v) == Kind::Scheme && solver.may_be_scheme(**v));
        schemes.flat_map(|v| self.closures_at(Some(*v))).collect()
    }

    /// P5: a call within a recursive group (§1.3) shares the callee's
    /// instance — its argument is connected to a parameter vertex there
    /// already is, and the result vertex there is to the call — and a
    /// call that shows a group makes the instances made apart within it
    /// one: their parameter and result vertices are merged. `group`: the
    /// closures of the groups the rule's calls may lie in.
    fn instances(&mut self, group: &HashSet<ClosureId>) {
        let solver = self.solver;
        for instance in solver.instances.iter().filter(|i| group.contains(&i.closure)) {
            for param in &instance.params {
                self.reach(*param, can::LOWER | can::CLASS | can::MERGE);
            }
            self.reach(instance.result, can::UPPER | can::CLASS | can::MERGE);
        }
    }

    /// "A call that can instantiate that closure": the callee's decision
    /// holds it, or the decision is pending and the closure can still
    /// come to the callee — the class of its lambda expression and the
    /// callee's class can still be united.
    fn closures_at(&self, callee: Option<V>) -> Vec<ClosureId> {
        let solver = self.solver;
        let decided = callee.and_then(|c| solver.g.decision(c)).and_then(Decision::head);
        let never_a_scheme = callee.and_then(|c| solver.g.ctor(c)).is_some_and(|ctor| {
            matches!(ctor, ClassCtor::Has(c) if *c != Ctor::Scheme) || *ctor == ClassCtor::Absent
        });
        if never_a_scheme {
            return Vec::new();
        }
        let group = |v: V| {
            let class = solver.g.class_of(v);
            self.groups.get(&class).copied().unwrap_or(class)
        };
        match (decided.and_then(Head::closures), callee) {
            (Some(set), _) => set.iter().copied().collect(),
            (None, Some(callee)) => (0..solver.closures.len() as u32)
                .map(ClosureId)
                .filter(|c| group(solver.closures[c.0 as usize].vertex) == group(callee))
                .collect(),
            (None, None) => Vec::new(),
        }
    }

    /// P4: a rule that may instantiate a closure can record on the
    /// captured vertices its generalized part is related to.
    ///
    /// "Can instantiate" runs on: the instance of a closure places the
    /// calls of its body, and those instantiate the closures they reach
    /// (`body_calls`).
    fn captured(&mut self, callee: Option<V>) {
        let solver = self.solver;
        let mut work = self.closures_at(callee);
        let mut closures = HashSet::new();
        while let Some(closure) = work.pop() {
            if closures.insert(closure) {
                work.extend(self.body_calls(&solver.closures[closure.0 as usize]));
            }
        }
        self.loose |= !closures.is_empty();
        for closure in closures {
            let closure = &solver.closures[closure.0 as usize];
            let body = &solver.lowered.bodies[closure.body.0 as usize];
            // P5: a call of the instance to a function of the recursive
            // group being solved records on the vertices it shares.
            for name in &solver.placed[closure.body.0 as usize].named {
                for sig in solver.candidates(name) {
                    if let Some((params, result)) = solver.shared_signature(&sig) {
                        for vertex in params.into_iter().chain([result]) {
                            self.reach(vertex, can::ANY);
                        }
                    }
                }
            }
            for captured in body.linked_captures.iter().filter_map(|tv| closure.env.get(tv)) {
                self.reach(*captured, can::ANY);
            }
            // P3: the instance's result vertex is connected to the call. A
            // result that is not generalized is one vertex for every
            // instance (P2-2), and each call records on it.
            if let Some(result) = closure.env.get(&body.result) {
                self.reach(*result, can::UPPER | can::CLASS);
            }
            for called in body.called_captures.iter().filter_map(|tv| closure.env.get(tv)) {
                // P1-3: a call records on the parameters and result of an
                // `Fn` callee; P3: on nothing of a scheme callee.
                if solver.g.ctor(*called) != Some(&ClassCtor::Has(Ctor::Scheme)) {
                    self.reach(*called, 0);
                }
                // P1-1: the call in the instance writes the head `Fn` on a
                // callee that is, or is made one with, a type vertex.
                if solver.may_be_written_as_callee(*called) {
                    let writes = solver.g.kind(*called) == Kind::Type && !solver.g.is_written(*called);
                    self.mark(*called, if writes { can::CLASS | can::MERGE } else { can::CLASS });
                }
            }
        }
    }

    /// P1-1, P1-2: a scheme that comes to a type vertex is instantiated
    /// there — `v` itself, or what it holds at a child position, which S8
    /// connects to the child of the target.
    fn passed(&mut self, v: V) {
        let g = &self.solver.g;
        let mut seen = HashSet::new();
        let mut work = vec![g.find(v)];
        while let Some(at) = work.pop() {
            if !seen.insert(at) {
                continue;
            }
            if g.kind(at) == Kind::Scheme {
                self.captured(Some(at));
            }
            work.extend(g.vertex(at).children.values().map(|c| g.find(*c)));
        }
    }

    /// The edges into the result of a call, and the rules whose edges
    /// this walk does not follow.
    fn results(&mut self, rule: &Rule) {
        let solver = self.solver;
        let g = &solver.g;
        match rule {
            Rule::Select { name, args, result, .. } | Rule::Receiver { name, args, result, .. } => {
                let arity = args.len() + usize::from(matches!(rule, Rule::Receiver { .. }));
                for sig in solver.candidates(name).iter().filter(|s| s.params.len() == arity) {
                    let mut mentioned = Vec::new();
                    crate::decl::walk(&sig.ret, &mut |t| mentioned.extend(self.parameter(Shape::Ty(t, sig))));
                    for parameter in mentioned {
                        self.flows.entry(parameter).or_default().out.push(*result);
                    }
                }
            }
            // P1-3: the arguments under the parameters of an `Fn` callee,
            // its result under the call.
            Rule::Apply { callee, args, result, .. } => {
                for (i, arg) in args.iter().enumerate() {
                    if let Some(param) = g.existing_child(*callee, &Position::Param(i)) {
                        self.edges.extend([(*arg, param), (param, *arg)]);
                    }
                }
                if let Some(ret) = g.existing_child(*callee, &Position::Ret) {
                    self.edges.push((ret, *result));
                }
            }
            // §1.2: as a general lower bound, an edge from the argument
            // to the target.
            Rule::Connect { arg, param, .. } => self.edges.push((*arg, *param)),
            // S8 below two vertices one of which has no head yet: which
            // children it relates is not known.
            Rule::Propagate { upper, .. } => {
                let known = g.written_head(*upper).is_some() || g.decision(*upper).is_some();
                self.loose |= !known;
            }
            // B2: the result of a conversion goes under the parameter; a
            // type parameter its result type mentions flows there.
            Rule::Convert { param, .. } | Rule::Grade { param, .. } => {
                for conversion in &solver.conversions {
                    let sig = &conversion.sig;
                    let mut mentioned = Vec::new();
                    crate::decl::walk(&sig.ret, &mut |t| mentioned.extend(self.parameter(Shape::Ty(t, sig))));
                    for parameter in mentioned {
                        self.flows.entry(parameter).or_default().out.push(*param);
                    }
                }
            }
            Rule::Field { .. } | Rule::Try { .. } | Rule::Requirement { .. } => self.loose = true,
            _ => {}
        }
    }

    fn rule(&mut self, rule: &Rule) {
        let solver = self.solver;
        let g = &solver.g;
        match rule {
            Rule::Grade { arg, param, .. } => {
                self.boundary(Some(*arg), Shape::Vertex(*param));
                self.conversions(*arg);
            }
            Rule::Convert { arg, param, .. } => {
                self.boundary(None, Shape::Vertex(*param));
                self.conversions(*arg);
                // B1-1 before the conversions: `(&mut T) -> &T` and the
                // slice signatures take the argument's target at an
                // invariant position, as the grade before this rule
                // could (S8 merges there).
                if g.written_head(*arg) == Some(&Head::reference(RefKind::Mut))
                    && let Some(target) = g.existing_child(*arg, &Position::Target)
                {
                    self.reach(target, can::ANY);
                }
            }
            Rule::Propagate { lower, upper, param, .. } => {
                let head =
                    g.written_head(*upper).or_else(|| g.decision(*upper).and_then(Decision::head)).cloned();
                let Some(head) = head else {
                    let children: Vec<V> = [lower, upper]
                        .into_iter()
                        .flat_map(|v| g.vertex(*v).children.values().copied())
                        .collect();
                    for child in children {
                        self.reach(child, can::ANY);
                    }
                    // P1-2: a scheme is instantiated where it comes under
                    // a type vertex, and nowhere else.
                    if *param || self.instantiates_at(*upper) {
                        self.passed(*lower);
                    }
                    return;
                };
                if *param && matches!(head.ctor(), Some(Ctor::Fn(_))) {
                    self.captured(Some(*lower));
                }
                for position in head.positions() {
                    let (ak, bk) = (g.existing_child(*lower, &position), g.existing_child(*upper, &position));
                    if head.variance() == Variance::Covariant {
                        self.boundary(ak, bk.map_or(Shape::Open, Shape::Vertex));
                        continue;
                    }
                    for merged in ak.into_iter().chain(bk) {
                        self.reach(merged, can::ANY);
                    }
                }
            }
            Rule::Connect { arg, param, conversions, .. } if g.is_written(*param) => {
                self.boundary(Some(*arg), Shape::Vertex(*param));
                if *conversions {
                    self.conversions(*arg);
                }
            }
            // The target may still get a written head: either case of the
            // connection is possible. P1-1 writes the head itself.
            Rule::Connect { arg, param, conversions, .. } => {
                if *conversions {
                    self.conversions(*arg);
                }
                let writes = if solver.may_monomorphize(*arg, *param) { can::MERGE } else { 0 };
                self.reach(*arg, can::UPPER | can::CLASS);
                self.reach(*param, can::LOWER | can::CLASS | writes);
                // P4: a type vertex may come to have the head `Fn`, and a
                // scheme passed to it is then instantiated (P1-2).
                if self.instantiates_at(*param) {
                    self.passed(*arg);
                }
            }
            Rule::Select { name, args, result, .. } => {
                for sig in solver.candidates(name).iter().filter(|s| s.params.len() == args.len()) {
                    // P5: a candidate of the recursive group being solved
                    // stands with its shared vertices.
                    if let Some((params, shared_result)) = solver.shared_signature(sig) {
                        for (arg, param) in args.iter().zip(params) {
                            self.boundary(Some(*arg), Shape::Vertex(param));
                        }
                        self.boundary(Some(shared_result), Shape::Vertex(*result));
                        continue;
                    }
                    for (arg, ty) in args.iter().zip(&sig.params) {
                        self.boundary(Some(*arg), Shape::Ty(ty, sig));
                    }
                }
                for arg in args {
                    self.conversions(*arg);
                }
                self.reach(*result, can::LOWER | can::CLASS);
            }
            Rule::Receiver { name, receiver, args, result, .. } => {
                for sig in solver.candidates(name).iter().filter(|s| s.params.len() == args.len() + 1) {
                    let shared = solver.shared_signature(sig);
                    let shape = |i: usize| match &shared {
                        Some((params, _)) => Shape::Vertex(params[i]),
                        None => Shape::Ty(&sig.params[i], sig),
                    };
                    if let Some((_, shared_result)) = &shared {
                        self.boundary(Some(*shared_result), Shape::Vertex(*result));
                    }
                    let first = shape(0);
                    self.boundary(Some(*receiver), first);
                    // The receiver below an added reference.
                    match self.head(first) {
                        Some(head) if head == Head::reference(RefKind::Mut) => self.reach(*receiver, can::ANY),
                        Some(head) if head == Head::reference(RefKind::Shared) => {
                            let target = self.child(first, &Position::Target);
                            self.boundary(Some(*receiver), target);
                            // The receiver becomes a type vertex.
                            self.mark(*receiver, can::MERGE);
                        }
                        _ => {}
                    }
                    for (i, arg) in args.iter().enumerate() {
                        self.boundary(Some(*arg), shape(i + 1));
                    }
                }
                for arg in args.iter().chain([receiver]) {
                    self.conversions(*arg);
                }
                self.reach(*result, can::LOWER | can::CLASS);
            }
            Rule::Field { object, field, place, assigns, .. } => {
                // B6 is a rule of each layer: the vertex where the field
                // is found gets the record upper bound, and its field
                // vertex — or, in the struct's own `impl`, the declared
                // field type over its type arguments — becomes the place.
                // Of a reference on the way it reads the constructor and
                // records nothing.
                let _ = field;
                let mut at = Some(g.find(*object));
                let mut seen = HashSet::new();
                while let Some(v) = at.filter(|v| seen.insert(*v)) {
                    self.mark(v, can::UPPER);
                    let below: Vec<V> = g
                        .vertex(v)
                        .children
                        .iter()
                        .filter(|(position, _)| **position != Position::Target)
                        .map(|(_, child)| *child)
                        .collect();
                    for child in below {
                        self.reach(child, can::ANY);
                    }
                    at = g.existing_child(v, &Position::Target);
                }
                self.reach(*place, can::ANY);
                for (value, _) in assigns {
                    self.reach(*value, can::UPPER | can::CLASS);
                    self.conversions(*value);
                    self.passed(*value);
                }
            }
            Rule::Apply { callee, args, result, .. } | Rule::Instantiate { callee, args, result, .. } => {
                for arg in args {
                    self.reach(*arg, can::UPPER | can::CLASS);
                    self.conversions(*arg);
                    // P3, P1-3: each is connected to a parameter type vertex.
                    self.passed(*arg);
                }
                self.reach(*result, can::LOWER | can::CLASS);
                if matches!(rule, Rule::Apply { .. }) && solver.may_be_written_as_callee(*callee) {
                    // P1-1: the call writes the head `Fn` on a callee
                    // that is a type vertex without one.
                    let writes = g.kind(*callee) == Kind::Type && !g.is_written(*callee);
                    self.mark(*callee, if writes { can::CLASS | can::MERGE } else { can::CLASS });
                }
                if matches!(rule, Rule::Apply { .. }) {
                    // P1-3: the parameters and result of an `Fn` callee.
                    let children: Vec<V> = g.vertex(*callee).children.values().copied().collect();
                    for child in children {
                        self.reach(child, can::ANY);
                    }
                }
                self.captured(Some(*callee));
            }
            Rule::Try { error, ret, .. } => {
                // B5: the error vertex is passed on inside a new `Result`,
                // as the error itself or below a new error head.
                let err_written = g.written_head(*ret).and_then(Head::ctor) == Some(&Ctor::Result)
                    && g.existing_child(*ret, &Position::Payload("Err".into())).is_some_and(|e| g.is_written(e));
                self.reach(*error, if err_written { can::UPPER } else { can::UPPER | can::CLASS });
                self.boundary(None, Shape::Vertex(*ret));
            }
            // P10: a requirement reads decided types and records nothing
            // on them.
            Rule::Requirement { .. } => {}
        }
    }
}

impl Solver<'_> {
    /// For each vertex, the pending rules that can record on it and what.
    ///
    /// What a call of an undecided callee can instantiate (P4) depends on
    /// which classes can still be united, and that on what the rules can
    /// record: the two are computed together, from no possible union
    /// upward until nothing is added.
    pub fn effects(&self) -> Effects {
        let mut groups = Groups::new();
        let becoming = self.may_become_types();
        loop {
            let mut out = Effects::new();
            let mut potential = HashMap::new();
            let reader = Marks { solver: self, marks: HashMap::new(), groups: &groups, becoming: &becoming, edges: Vec::new(), flows: BTreeMap::new(), loose: false };
            let may_call: Vec<(usize, Vec<(ClosureId, ClosureId)>)> =
                self.pending().map(|(id, pending)| (id, reader.may_call(&pending.rule, &pending.chain))).collect();
            // §1.3: the groups there would be, were every call placed that
            // may be — by a pending rule, or by an instance not made yet.
            let mut successors = vec![Vec::new(); self.closures.len()];
            let edges = self.calls.iter().chain(may_call.iter().flat_map(|(_, calls)| calls));
            for (from, to) in edges {
                successors[from.0 as usize].push(to.0 as usize);
            }
            for (from, closure) in self.closures.iter().enumerate() {
                successors[from].extend(reader.body_calls(closure).into_iter().map(|to| to.0 as usize));
            }
            let component: HashMap<usize, usize> = crate::quotient::components(&successors)
                .into_iter()
                .enumerate()
                .flat_map(|(at, members)| members.into_iter().map(move |m| (m, at)))
                .collect();
            let of = |c: &ClosureId| component[&(c.0 as usize)];
            for ((id, pending), (_, calls)) in self.pending().zip(&may_call) {
                let mut marks = Marks { solver: self, marks: HashMap::new(), groups: &groups, becoming: &becoming, edges: Vec::new(), flows: BTreeMap::new(), loose: false };
                marks.rule(&pending.rule);
                // A call that lies on a cycle of calls is one within a
                // group, shown already or shown by placing it.
                let closing: HashSet<usize> =
                    calls.iter().filter(|call| of(&call.0) == of(&call.1)).map(|call| of(&call.0)).collect();
                let group: HashSet<ClosureId> =
                    (0..self.closures.len() as u32).map(ClosureId).filter(|c| closing.contains(&of(c))).collect();
                marks.loose |= !group.is_empty();
                marks.instances(&group);
                // What the rule's result gets: a type parameter the
                // result type mentions flows to it.
                marks.results(&pending.rule);
                let mut edges = std::mem::take(&mut marks.edges);
                for flow in marks.flows.values() {
                    let from = flow.into.iter().chain(&flow.same);
                    edges.extend(from.flat_map(|a| flow.same.iter().chain(&flow.out).map(move |b| (*a, *b))));
                }
                let edges: Vec<(V, V)> = edges.into_iter().map(|(a, b)| (self.g.find(a), self.g.find(b))).collect();
                potential.insert(id, (edges, marks.loose));
                for (v, flags) in marks.marks.into_iter().filter(|(_, flags)| *flags != 0) {
                    out.entry(v).or_default().push((id, flags));
                }
            }
            let next = self.unitable(&out);
            if next == groups {
                *self.potential.borrow_mut() = potential;
                return out;
            }
            groups = next;
        }
    }

    /// The classes a pending rule can record a general lower bound or an
    /// equivalence on may become one class; so may a class and the class
    /// of an `as _` operand that feeds it (S3).
    fn unitable(&self, effects: &Effects) -> Groups {
        fn find(parent: &mut HashMap<V, V>, v: V) -> V {
            let up = *parent.entry(v).or_insert(v);
            if up == v {
                return v;
            }
            let root = find(parent, up);
            parent.insert(v, root);
            root
        }
        let union = |parent: &mut HashMap<V, V>, a: V, b: V| {
            let (a, b) = (find(parent, a), find(parent, b));
            parent.insert(a.max(b), a.min(b));
        };
        let mut parent: HashMap<V, V> = HashMap::new();
        let mut by_rule: HashMap<usize, V> = HashMap::new();
        let mut vertices: Vec<&V> = effects.keys().collect();
        vertices.sort();
        for v in vertices {
            let class = self.g.class_of(*v);
            for (rule, _) in effects[v].iter().filter(|(_, flags)| flags & can::CLASS != 0) {
                let first = *by_rule.entry(*rule).or_insert(class);
                union(&mut parent, first, class);
            }
        }
        for v in self.g.vertices() {
            for operand in &self.g.vertex(v).as_operands {
                union(&mut parent, self.g.class_of(v), self.g.class_of(*operand));
            }
        }
        let classes: Vec<V> = parent.keys().copied().collect();
        classes.into_iter().map(|class| (class, find(&mut parent, class))).filter(|(c, root)| c != root).collect()
    }
}

//! S3-3, S5-1, S5-3, P4: on which vertices a pending rule can still record,
//! and what. The shape of a written parameter is known before the rule
//! settles, so the answer follows the shape: an invariant position merges
//! (S8), a covariant position with a written head adds a parameter upper
//! bound, a position without a written head adds a general lower bound.

use std::collections::{BTreeSet, HashMap, HashSet};

use crate::ast::{Sig, Ty};
use crate::graph::{ClassCtor, Decision, Kind, V};
use crate::order::{ClosureId, Ctor, Head, Position, RefKind, Variance};
use crate::rules::Rule;
use crate::solve::{Effects, Solver, can};

/// A parameter before or after its vertices exist.
#[derive(Clone, Copy)]
enum Shape<'t> {
    /// A vertex with what the text wrote on it and below it.
    Vertex(V),
    /// A child vertex made on demand: no text wrote on it or below it.
    Bare(V),
    Ty(&'t Ty, &'t Sig),
    /// A place with no written head and no vertex yet.
    Open,
}

/// Which classes pending rules could still unite: a class mapped to the
/// least class of its group.
type Groups = HashMap<V, V>;

/// A vertex, or the child vertex at a path of positions below one, which
/// is not there yet.
type Place = (V, Vec<Position>);

/// What a class-sharing relation not recorded yet would put in one class.
#[derive(Clone, PartialEq, Eq, Hash)]
enum Part {
    Class(V),
    Below(V, Vec<Position>),
}

/// What one pending rule can still record.
struct Reach {
    rule: usize,
    marks: HashMap<V, u8>,
    links: Vec<(Place, Place)>,
    loose: bool,
}

struct Marks<'s, 'a> {
    solver: &'s Solver<'a>,
    marks: HashMap<V, u8>,
    groups: &'s Groups,
    /// The parameter vertices the walk came down through: one met again
    /// below itself writes no finite type (S7), and the walk ends there.
    above: Vec<V>,
    /// S2-1: the pairs of places the rule may put in one class — two
    /// vertices it relates and, by S8, their children position by
    /// position.
    links: Vec<(Place, Place)>,
    /// The marks being made are of a declared conversion (B2), which is
    /// tried on the argument's full decision (B2-2).
    converting: bool,
    /// The rule may relate the vertices it marks otherwise than `links`
    /// says: it selects among signatures, or places the body of a closure.
    loose: bool,
    /// The closures whose bodies the rule may place (`captured`).
    places: HashSet<ClosureId>,
}

impl Marks<'_, '_> {
    /// P1-1, P1-2: a scheme that comes to `v` is instantiated there where
    /// `v` is a type vertex.
    fn instantiates_at(&self, v: V) -> bool {
        self.solver.g.kind(v) == Kind::Type
    }

    fn mark(&mut self, v: V, flags: u8) {
        // What a conversion records below its argument reaches a vertex
        // there as an upper bound, or as an equivalence with a vertex of
        // the conversion's own that brings one (`conversions`).
        let flags = match self.converting {
            true if flags & (can::LOWER | can::UPPER) != 0 => can::UPPER | (flags & can::CLASS),
            _ => flags,
        };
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

    // ---- what a rule can record, as the relations of §1.2 and §4.1 ------

    /// `a` is put under a vertex as its general lower bound (S2): that
    /// vertex is an upper bound of `a`, and the two share their class.
    fn lower_side(&mut self, a: V) {
        self.reach(a, can::UPPER | can::CLASS);
    }

    /// `p` gets a general lower bound (S2), and shares its class with it.
    fn upper_side(&mut self, p: V) {
        self.reach(p, can::LOWER | can::CLASS);
    }

    /// `a` gets a parameter upper bound (§1.2), which shares no class. What
    /// S8 does below it follows the shape of the bound (`boundary`).
    fn parameter_upper(&mut self, a: V) {
        self.mark(a, can::UPPER);
    }

    /// `v` is made one vertex with another (S1), and so is what is below
    /// it with what is below that one.
    fn equivalence(&mut self, v: V) {
        self.reach(v, can::ANY);
    }

    /// A relation on `v` of a kind not known here: P4's "a relation", or
    /// what S8 records where the variance is not known yet.
    fn any_relation(&mut self, v: V) {
        self.reach(v, can::ANY);
    }

    /// A relation of a kind not known here on each vertex below `v`, and
    /// none on `v`.
    fn any_relation_below(&mut self, v: V) {
        self.reach(v, 0);
    }

    /// P1-1: the head `Fn` is written on the type vertex `v` — a head
    /// stage 1 reads, and a source of constructor of its class (S3).
    fn head_written(&mut self, v: V) {
        self.mark(v, can::LOWER | can::CLASS);
    }

    /// P1-1: a head is written on a vertex of the class of `v`, not on
    /// `v`: a source of constructor of the class (S3).
    fn class_source(&mut self, v: V) {
        self.mark(v, can::CLASS);
    }

    /// The head the shape writes.
    fn head(&self, shape: Shape) -> Option<Head> {
        match shape {
            Shape::Vertex(v) if self.above.contains(&v) => None,
            Shape::Vertex(v) => self.solver.g.own_head(v).cloned(),
            Shape::Ty(ty, sig) => self.solver.sig_head(sig, ty),
            Shape::Bare(_) | Shape::Open => None,
        }
    }

    fn child<'t>(&self, shape: Shape<'t>, position: &Position) -> Shape<'t> {
        match shape {
            Shape::Vertex(v) => self.below(v, position),
            Shape::Bare(v) => self.solver.g.existing_child(v, position).map_or(Shape::Open, Shape::Bare),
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

    /// The child of the vertex `v` at a position, as a target.
    fn below<'t>(&self, v: V, position: &Position) -> Shape<'t> {
        let g = &self.solver.g;
        match g.own_child(v, position) {
            Some(own) => Shape::Vertex(own),
            None => g.existing_child(v, position).map_or(Shape::Open, Shape::Bare),
        }
    }

    /// §1.2 target connection of `a` to a target of shape `p`, and S8
    /// below it.
    fn boundary(&mut self, a: Option<V>, p: Shape) {
        let Some(head) = self.head(p) else {
            // A general lower bound `a <= p`; a type vertex may get the
            // head `Fn` from it (P1-1).
            let asks = match p {
                Shape::Vertex(p) | Shape::Bare(p) => self.instantiates_at(p),
                Shape::Ty(..) | Shape::Open => true,
            };
            if let Some(a) = a {
                self.lower_side(a);
                if asks {
                    self.passed(a);
                }
            }
            if let Shape::Vertex(p) | Shape::Bare(p) = p {
                // The head P1-1 writes on `p` is among what this marks.
                self.upper_side(p);
            }
            return;
        };
        // `p` is a parameter upper bound of `a`.
        if let Some(a) = a {
            self.parameter_upper(a);
        }
        if matches!(head.ctor(), Some(Ctor::Fn(_))) {
            self.captured(a);
        }
        let came_through = match p {
            Shape::Vertex(p) => Some(p),
            Shape::Bare(_) | Shape::Ty(..) | Shape::Open => None,
        };
        self.above.extend(came_through);
        for position in head.positions() {
            let ak = a.and_then(|a| self.solver.g.existing_child(a, &position));
            let pk = self.child(p, &position);
            if head.variance() == Variance::Covariant {
                self.boundary(ak, pk);
                self.dereferenced(&head, ak, pk);
                continue;
            }
            self.dereferenced(&head, ak, pk);
            let pk = match pk {
                Shape::Vertex(v) | Shape::Bare(v) => Some(v),
                _ => None,
            };
            for merged in ak.into_iter().chain(pk) {
                self.equivalence(merged);
            }
        }
        if came_through.is_some() {
            self.above.pop();
        }
    }

    /// B1-1 `(&&T) -> &T`: where the parameter is a reference to a written
    /// constructor that is no reference, what a reference below the
    /// argument refers to may stand in that reference's place, under the
    /// parameter's target.
    fn dereferenced(&mut self, head: &Head, ak: Option<V>, pk: Shape) {
        let to_ref = self.head(pk).is_some_and(|below| below.ctor() == Some(&Ctor::Ref));
        if head.ctor() != Some(&Ctor::Ref) || to_ref || self.head(pk).is_none() {
            return;
        }
        let Some(inner) = ak.and_then(|ak| self.solver.g.existing_child(ak, &Position::Target)) else {
            return;
        };
        // S8 relates it to the signature's `T` by the kind of the reference
        // it stands below, which is not known here: a general lower bound
        // below `&`, one vertex below `&mut`.
        self.any_relation(inner);
    }

    /// B2: a conversion places the argument under the parameter of a
    /// declared conversion — itself, or what one coercion makes of it
    /// (B2-2): an instance of a signature of B1-1, or a vertex with the
    /// coerced head and new children (B1-2), which S8 relates to the
    /// argument. Each rule that may come to a conversion marks this, the
    /// conversion itself as the grade and the call before it.
    fn conversions(&mut self, arg: V) {
        self.converting = true;
        self.conversions_below(arg);
        self.converting = false;
    }

    fn conversions_below(&mut self, arg: V) {
        let solver = self.solver;
        let g = &solver.g;
        for conversion in &solver.conversions {
            let (param, sig) = (&conversion.sig.params[0], &conversion.sig);
            self.boundary(Some(arg), Shape::Ty(param, sig));
            match param {
                Ty::Ref(kind, target) => {
                    let Some(below) = g.existing_child(arg, &Position::Target) else {
                        continue;
                    };
                    // `(&mut T) -> &T`: the argument's target is made one
                    // with `T`.
                    let shared = g.written_head(arg) == Some(&Head::reference(RefKind::Shared));
                    if *kind == RefKind::Shared && !shared {
                        self.mark(below, can::LOWER);
                    }
                    // `(&[T; n]) -> &[T]` and its `&mut` form: the array
                    // goes under `[T; n]`, or is made one with it.
                    if matches!(**target, Ty::Slice(_)) {
                        match kind {
                            RefKind::Mut => self.equivalence(below),
                            RefKind::Shared => {
                                self.parameter_upper(below);
                                self.lowered(g.existing_child(below, &Position::Elem));
                            }
                        }
                    }
                }
                // B1-2: each child goes below a new child of the coerced
                // head.
                Ty::Record(_) | Ty::VariantError(_) | Ty::EnumOf { .. } | Ty::Named { .. } => {
                    let positions = solver.sig_head(sig, param).filter(|head| {
                        matches!(head.ctor(), Some(Ctor::Record | Ctor::VariantError | Ctor::Enum(..)))
                    });
                    for position in positions.iter().flat_map(Head::positions) {
                        self.lowered(g.existing_child(arg, &position));
                    }
                }
                _ => {}
            }
        }
    }

    /// `a` becomes a general lower bound of a new type vertex.
    fn lowered(&mut self, a: Option<V>) {
        if let Some(a) = a {
            self.lower_side(a);
            self.passed(a);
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
            Rule::Pass { arg, param, .. } => solver.may_monomorphize(*arg, *param).then_some(*arg),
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
        self.loose |= !group.is_empty();
        for instance in solver.instances.iter().filter(|i| group.contains(&i.closure)) {
            for param in &instance.params {
                self.upper_side(*param);
            }
            self.any_relation(instance.result);
        }
    }

    /// "A call that can instantiate that closure": the callee's decision
    /// holds it, or the decision is pending and the closure can still
    /// come to the callee — the class of its lambda expression and the
    /// callee's class can still be united.
    fn closures_at(&self, callee: Option<V>) -> Vec<ClosureId> {
        let solver = self.solver;
        let decided = callee.and_then(|c| solver.g.decision(c)).and_then(Decision::head);
        if callee.is_some_and(|c| !solver.may_be_scheme(c)) {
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
        self.places.extend(closures.iter().copied());
        for closure in closures {
            let closure = &solver.closures[closure.0 as usize];
            let body = &solver.lowered.bodies[closure.body.0 as usize];
            // P5: a call of the instance to a function of the recursive
            // group being solved records on the vertices it shares.
            for name in &solver.placed[closure.body.0 as usize].named {
                for sig in solver.candidates(name) {
                    if let Some((params, result)) = solver.shared_signature(&sig) {
                        for vertex in params.into_iter().chain([result]) {
                            self.any_relation(vertex);
                        }
                    }
                }
            }
            for captured in body.linked_captures.iter().filter_map(|tv| closure.env.get(tv)) {
                self.any_relation(*captured);
            }
            // P3: the instance's result vertex is connected to the call. A
            // result that is not generalized is one vertex for every
            // instance (P2-2), and each call records on it.
            if let Some(result) = closure.env.get(&body.result) {
                self.lower_side(*result);
            }
            for called in body.called_captures.iter().filter_map(|tv| closure.env.get(tv)) {
                // P1-3: a call records on the parameters and result of an
                // `Fn` callee; P3: on nothing of a scheme callee.
                if solver.g.ctor(*called) != Some(&ClassCtor::Has(Ctor::Scheme)) {
                    self.any_relation_below(*called);
                }
                // P1-1: the call in the instance writes the head `Fn` on a
                // callee that is, or is made one with, a type vertex.
                if solver.may_be_written_as_callee(*called) {
                    let writes = solver.g.kind(*called) == Kind::Type && !solver.g.is_written(*called);
                    match writes {
                        true => self.head_written(*called),
                        false => self.class_source(*called),
                    }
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

    /// B2: through a conversion, what the argument holds at a type
    /// parameter of the conversion's parameter type comes to where its
    /// result type has that parameter, under the call's parameter.
    fn link_conversions(&mut self, arg: V, param: V) {
        let solver = self.solver;
        for conversion in &solver.conversions {
            let sig = &conversion.sig;
            let mut held: HashMap<String, Vec<Place>> = HashMap::new();
            solver.along((solver.g.find(arg), Vec::new()), &sig.params[0], sig, &mut held);
            solver.along((solver.g.find(param), Vec::new()), &sig.ret, sig, &mut held);
            for places in held.into_values() {
                self.links.extend(places.windows(2).map(|pair| (pair[0].clone(), pair[1].clone())));
            }
        }
    }

    fn rule(&mut self, rule: &Rule) {
        let solver = self.solver;
        let g = &solver.g;
        match rule {
            Rule::Grade { arg, param, .. } | Rule::Convert { arg, param, .. } => {
                solver.link_trees(*arg, *param, &mut self.links);
                self.link_conversions(*arg, *param);
            }
            Rule::Pass { arg, param, conversions, .. } => {
                solver.link_trees(*arg, *param, &mut self.links);
                if *conversions {
                    self.link_conversions(*arg, *param);
                }
            }
            Rule::Propagate { lower, upper, .. } => solver.link_trees(*lower, *upper, &mut self.links),
            _ => self.loose = true,
        }
        match rule {
            Rule::Grade { arg, param, .. } => {
                self.boundary(Some(*arg), Shape::Vertex(*param));
                self.conversions(*arg);
            }
            Rule::Convert { arg, param, .. } => {
                self.boundary(None, Shape::Vertex(*param));
                self.conversions(*arg);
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
                        self.any_relation(child);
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
                    let target = self.below(*upper, &position);
                    if *param {
                        self.dereferenced(&head, ak, target);
                    }
                    if head.variance() == Variance::Covariant {
                        self.boundary(ak, target);
                        continue;
                    }
                    for merged in ak.into_iter().chain(bk) {
                        self.equivalence(merged);
                    }
                }
            }
            // Either case of the connection is possible: a general lower
            // bound, or the head `Fn` on the target and a parameter upper
            // bound with what that instantiates (P1-2, P4).
            Rule::Pass { arg, param, conversions, .. } => {
                if *conversions {
                    self.conversions(*arg);
                }
                self.lower_side(*arg);
                self.upper_side(*param);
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
                self.upper_side(*result);
            }
            Rule::Receiver { name, receiver, value, args, result, .. } => {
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
                    self.boundary(Some(*value), first);
                    // The receiver below an added reference.
                    match self.head(first) {
                        Some(head) if head == Head::reference(RefKind::Mut) => self.equivalence(*receiver),
                        Some(head) if head == Head::reference(RefKind::Shared) => {
                            let target = self.child(first, &Position::Target);
                            self.boundary(Some(*receiver), target);
                            // The receiver becomes a type vertex.
                            self.mark(*receiver, can::LOWER);
                        }
                        _ => {}
                    }
                    for (i, arg) in args.iter().enumerate() {
                        self.boundary(Some(*arg), shape(i + 1));
                    }
                }
                for arg in args.iter().chain([receiver, value]) {
                    self.conversions(*arg);
                }
                self.upper_side(*result);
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
                    self.parameter_upper(v);
                    let below: Vec<V> = g
                        .vertex(v)
                        .children
                        .iter()
                        .filter(|(position, _)| **position != Position::Target)
                        .map(|(_, child)| *child)
                        .collect();
                    for child in below {
                        self.any_relation(child);
                    }
                    at = g.existing_child(v, &Position::Target);
                }
                self.any_relation(*place);
                for (value, _) in assigns {
                    self.lower_side(*value);
                    self.conversions(*value);
                    self.passed(*value);
                }
            }
            Rule::Apply { callee, args, result, .. } | Rule::Instantiate { callee, args, result, .. } => {
                for arg in args {
                    self.lower_side(*arg);
                    self.conversions(*arg);
                    // P3, P1-3: each is connected to a parameter type vertex.
                    self.passed(*arg);
                }
                self.upper_side(*result);
                if matches!(rule, Rule::Apply { .. }) && solver.may_be_written_as_callee(*callee) {
                    // P1-1: the call writes the head `Fn` on a callee
                    // that is a type vertex without one.
                    let writes = g.kind(*callee) == Kind::Type && !g.is_written(*callee);
                    match writes {
                        true => self.head_written(*callee),
                        false => self.class_source(*callee),
                    }
                }
                if matches!(rule, Rule::Apply { .. }) {
                    // P1-3: the parameters and result of an `Fn` callee.
                    let children: Vec<V> = g.vertex(*callee).children.values().copied().collect();
                    for child in children {
                        self.any_relation(child);
                    }
                }
                self.captured(Some(*callee));
            }
            Rule::Try { error, ret, .. } => {
                // B5: the error vertex is passed on inside a new `Result`,
                // as the error itself or below a new error head.
                let err_written = g.own_head(*ret).and_then(Head::ctor) == Some(&Ctor::Result)
                    && g.own_child(*ret, &Position::Payload("Err".into())).is_some_and(|e| g.own_head(e).is_some());
                match err_written {
                    true => {
                        self.parameter_upper(*error);
                        self.any_relation_below(*error);
                    }
                    false => self.lower_side(*error),
                }
                self.boundary(None, Shape::Vertex(*ret));
            }
            // P10: a requirement reads decided types and records nothing
            // on them.
            Rule::Requirement { .. } => {}
        }
    }
}

impl Solver<'_> {
    fn marks<'s>(&'s self, groups: &'s Groups) -> Marks<'s, 's> {
        Marks {
            solver: self,
            marks: HashMap::new(),
            groups,
            above: Vec::new(),
            links: Vec::new(),
            converting: false,
            loose: false,
            places: HashSet::new(),
        }
    }

    /// For each vertex, the pending rules that can record on it and what.
    ///
    /// What a call of an undecided callee can instantiate (P4) depends on
    /// which classes can still be united, and that on what the rules can
    /// record: the two are computed together, from no possible union
    /// upward until nothing is added.
    pub fn effects(&self) -> Effects {
        let mut groups = Groups::new();
        loop {
            let reader = self.marks(&groups);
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
            let mut reaches = Vec::new();
            for ((id, pending), (_, calls)) in self.pending().zip(&may_call) {
                let mut marks = self.marks(&groups);
                marks.rule(&pending.rule);
                // A call that lies on a cycle of calls is one within a
                // group, shown already or shown by placing it.
                // So is a call the body of a closure it may place makes:
                // the rule that places the body is what the call's rule
                // comes from, and records what that one can (P5).
                let mut placed: Vec<(ClosureId, ClosureId)> = Vec::new();
                for from in &marks.places {
                    let called = reader.body_calls(&self.closures[from.0 as usize]);
                    placed.extend(called.into_iter().map(|to| (*from, to)));
                }
                let closing: HashSet<usize> =
                    calls.iter().chain(&placed).filter(|call| of(&call.0) == of(&call.1)).map(|call| of(&call.0)).collect();
                let group: HashSet<ClosureId> =
                    (0..self.closures.len() as u32).map(ClosureId).filter(|c| closing.contains(&of(c))).collect();
                marks.instances(&group);
                reaches.push(Reach { rule: id, marks: marks.marks, links: marks.links, loose: marks.loose });
            }
            let next = self.unitable(&reaches);
            if next == groups {
                let mut out = Effects::new();
                for reach in reaches {
                    for (v, flags) in reach.marks.into_iter().filter(|(_, flags)| *flags != 0) {
                        out.entry(self.g.class(v)).or_default().push((reach.rule, flags));
                    }
                }
                return out;
            }
            groups = next;
        }
    }

    fn place_below(&self, place: &Place, position: &Position) -> Place {
        let (v, path) = place;
        let there = path.is_empty().then(|| self.g.existing_child(*v, position)).flatten();
        match there {
            Some(child) => (child, Vec::new()),
            None => (*v, path.iter().cloned().chain([position.clone()]).collect()),
        }
    }

    /// The places a relation between `a` and `b` may come to put in one
    /// class: the two and, position by position, what is below them — by
    /// S8 where the relation is a bound, by B4 where it is an `as _` edge,
    /// by S1 where it is a merge. A child that is not there yet is named
    /// by its path, so that two rules that meet in it are seen to meet.
    fn link_trees(&self, a: V, b: V, links: &mut Vec<(Place, Place)>) {
        fn below(solver: &Solver, a: Place, b: Place, above: &mut Vec<(V, V)>, links: &mut Vec<(Place, Place)>) {
            // S7: a vertex met again below itself ends the walk.
            if above.contains(&(a.0, b.0)) {
                return;
            }
            let positions: BTreeSet<Position> = [&a, &b]
                .into_iter()
                .filter(|(_, path)| path.is_empty())
                .flat_map(|(v, _)| solver.g.vertex(*v).children.keys().cloned())
                .collect();
            above.push((a.0, b.0));
            for position in &positions {
                below(solver, solver.place_below(&a, position), solver.place_below(&b, position), above, links);
            }
            above.pop();
            links.push((a, b));
        }
        below(self, (self.g.find(a), Vec::new()), (self.g.find(b), Vec::new()), &mut Vec::new(), links);
    }

    /// The places below `at` where a written type has each of the type
    /// and brand parameters of its signature.
    fn along(&self, at: Place, ty: &Ty, sig: &Sig, held: &mut HashMap<String, Vec<Place>>) {
        if let Ty::Named { name, args, .. } = ty
            && args.is_empty()
            && sig.generics.contains(name)
        {
            held.entry(name.clone()).or_default().push(at);
            return;
        }
        let Some((_, children)) = self.decls.head_of(ty) else {
            return;
        };
        for (position, child) in &children {
            self.along(self.place_below(&at, position), child, sig, held);
        }
        if let Ty::Named { brands, .. } = ty {
            for (i, brand) in brands.iter().enumerate() {
                held.entry(format!("; {brand}")).or_default().push(self.place_below(&at, &Position::BrandParam(i)));
            }
        }
    }

    /// The classes a pending rule can record a general lower bound or an
    /// equivalence between may become one class (`Reach::links`, or every
    /// class the rule can record on where it is `loose`); so may a class
    /// and the class of an `as _` operand that feeds it (S3).
    fn unitable(&self, reaches: &[Reach]) -> Groups {
        fn find(parent: &mut HashMap<Part, Part>, part: &Part) -> Part {
            let up = parent.entry(part.clone()).or_insert_with(|| part.clone()).clone();
            if up == *part {
                return up;
            }
            let root = find(parent, &up);
            parent.insert(part.clone(), root.clone());
            root
        }
        let part = |(v, path): &Place| match path.is_empty() {
            true => Part::Class(self.g.class_of(*v)),
            false => Part::Below(self.g.find(*v), path.clone()),
        };
        let mut parent: HashMap<Part, Part> = HashMap::new();
        let mut union = |a: Part, b: Part| {
            let (a, b) = (find(&mut parent, &a), find(&mut parent, &b));
            parent.insert(a, b);
        };
        let mut fed = Vec::new();
        for v in self.g.vertices() {
            for operand in &self.g.vertex(v).as_operands {
                self.link_trees(*operand, v, &mut fed);
            }
        }
        for (a, b) in reaches.iter().flat_map(|reach| &reach.links).chain(&fed) {
            union(part(a), part(b));
        }
        for reach in reaches.iter().filter(|reach| reach.loose) {
            let mut classes = reach.marks.iter().filter(|(_, flags)| *flags & can::CLASS != 0).map(|(v, _)| self.g.class_of(*v));
            let Some(first) = classes.next() else {
                continue;
            };
            for class in classes {
                union(Part::Class(first), Part::Class(class));
            }
        }
        // Each class with the least class of its group.
        let parts: Vec<Part> = parent.keys().cloned().collect();
        let mut least: HashMap<Part, V> = HashMap::new();
        let mut classes = Vec::new();
        for part in parts {
            let Part::Class(class) = part else {
                continue;
            };
            let root = find(&mut parent, &Part::Class(class));
            let least = least.entry(root.clone()).or_insert(class);
            *least = (*least).min(class);
            classes.push((class, root));
        }
        classes.into_iter().map(|(class, root)| (class, least[&root])).filter(|(class, least)| class != least).collect()
    }
}

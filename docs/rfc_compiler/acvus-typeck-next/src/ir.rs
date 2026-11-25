//! §6.2: a body as a constrained type scheme — the vertices and relations
//! its text asks for, not yet placed in any graph — and its partition into
//! the part that is generalized and the part that exists once (P2).

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::Ty;
use crate::graph::{Kind, Site};
use crate::order::{Domain, Head, Position, ScopeId};

/// A vertex of a body before instantiation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tv(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BodyId(pub u32);

#[derive(Clone, Debug)]
pub enum Shape {
    /// No written head.
    Plain,
    /// Syntax wrote the head; the children are vertices of the body.
    Head(Head, Vec<(Position, Tv)>),
    /// A written type.
    Ty(Ty),
    /// A lambda expression: a scheme head holding one new closure.
    Lambda(BodyId),
    /// The child vertex of another vertex.
    ChildOf(Tv, Position),
    /// P1-1: a parameter or the result of a vertex used as a callee. It is
    /// a vertex only where the callee is a type vertex, which then has the
    /// head `Fn` and this child; a scheme vertex that is called has none.
    OfCallee,
}

#[derive(Clone, Debug)]
pub struct Spec {
    pub tv: Tv,
    pub kind: Kind,
    pub scope: ScopeId,
    pub site: Site,
    pub shape: Shape,
    pub domain: Option<Domain>,
}

#[derive(Clone, Debug)]
pub enum Op {
    Vertex(Spec),
    /// P1-1: a vertex used as the callee of an n-argument call. Where the
    /// vertex is a type vertex, it is one with the head `Fn` and these
    /// children; a scheme vertex is only read (P3).
    Callee { tv: Tv, arity: usize, children: Vec<(Position, Tv)>, site: Site },
    /// S1: the two are one vertex — a pattern and the type written for it.
    Same { a: Tv, b: Tv },
    /// §1.2 target connection (B3, B8). `conversions` is false where only
    /// coercions are allowed (B5).
    Connect { arg: Tv, target: Tv, site: Site, conversions: bool },
    /// B4.
    As { operand: Tv, result: Tv },
    /// B7/B8: a call of a declared name.
    Call { name: String, args: Vec<Tv>, result: Tv, site: Site, scope: ScopeId },
    /// B6 receiver adjustment, then the call. `value` is the vertex of the
    /// receiver expression — the first argument where it is taken as it
    /// is — and `receiver` the place it stands in, the target of the
    /// reference where one is added; they are one where the expression
    /// names a place.
    Method { name: String, receiver: Tv, value: Tv, args: Vec<Tv>, result: Tv, site: Site, scope: ScopeId },
    /// B6 automatic dereference; `assigns` are the values assigned to the
    /// field once its place is known.
    /// `inside`: the struct whose `impl` block the access is written in.
    Field { object: Tv, field: String, place: Tv, assigns: Vec<(Tv, Site)>, site: Site, inside: Option<String> },
    /// P3 / P1-3: a call of a value.
    Apply { callee: Tv, args: Vec<Tv>, result: Tv, site: Site },
    /// B5: the rule on the error vertex of `e?`.
    Try { error: Tv, ret: Tv, site: Site, scope: ScopeId },
}

impl Op {
    pub fn mentions(&self) -> Vec<Tv> {
        match self {
            Op::Vertex(spec) => {
                let mut out = vec![spec.tv];
                match &spec.shape {
                    Shape::Head(_, children) => out.extend(children.iter().map(|(_, c)| *c)),
                    Shape::ChildOf(parent, _) => out.push(*parent),
                    Shape::Plain | Shape::Ty(_) | Shape::Lambda(_) | Shape::OfCallee => {}
                }
                out
            }
            Op::Callee { tv, children, .. } => {
                std::iter::once(*tv).chain(children.iter().map(|(_, c)| *c)).collect()
            }
            Op::Same { a, b } => vec![*a, *b],
            Op::Connect { arg, target, .. } => vec![*arg, *target],
            Op::As { operand, result } => vec![*operand, *result],
            Op::Call { args, result, .. } => args.iter().copied().chain([*result]).collect(),
            Op::Method { receiver, value, args, result, .. } => {
                args.iter().copied().chain([*receiver, *value, *result]).collect()
            }
            Op::Field { object, place, assigns, .. } => {
                assigns.iter().map(|(a, _)| *a).chain([*object, *place]).collect()
            }
            Op::Apply { callee, args, result, .. } => {
                args.iter().copied().chain([*callee, *result]).collect()
            }
            Op::Try { error, ret, .. } => vec![*error, *ret],
        }
    }

    /// The vertex the op only reads: the callee of a call of a value.
    pub fn callee(&self) -> Option<Tv> {
        match self {
            Op::Apply { callee, .. } | Op::Callee { tv: callee, .. } => Some(*callee),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Body {
    pub id: BodyId,
    pub params: Vec<Tv>,
    pub result: Tv,
    pub ops: Vec<Op>,
    pub owned: BTreeSet<Tv>,
    pub scope: ScopeId,
    pub site: Site,
    /// P2-1, per op: whether the op belongs to the generalized part.
    pub generalized: Vec<bool>,
    /// Vertices of enclosing bodies this body or a lambda inside it uses.
    pub captures: BTreeSet<Tv>,
    /// P4: the captured vertices related to generalized vertices.
    pub linked_captures: BTreeSet<Tv>,
    /// The captured vertices the generalized part only calls. A call
    /// records on the children of an `Fn` callee (P1-3) and on nothing of
    /// a scheme callee (P3).
    pub called_captures: BTreeSet<Tv>,
    /// What `linked_captures` and `called_captures` would be were every
    /// op generalized: what an enclosing body's instance records on.
    pub related_captures: (BTreeSet<Tv>, BTreeSet<Tv>),
}

impl Body {
    /// P2: the connected components of the body's undirected graph —
    /// vertices and ops as nodes, captured vertices left out, an inner
    /// lambda joined to what it captures — and, of them, the ones that
    /// hold a parameter.
    pub fn partition(&mut self, bodies: &[Body]) {
        let ops = self.ops.len();
        let index: BTreeMap<Tv, usize> =
            self.owned.iter().enumerate().map(|(i, tv)| (*tv, ops + i)).collect();
        let mut parent: Vec<usize> = (0..ops + index.len()).collect();
        fn find(parent: &mut [usize], mut at: usize) -> usize {
            while parent[at] != at {
                parent[at] = parent[parent[at]];
                at = parent[at];
            }
            at
        }
        let inner_captures = |op: &Op| -> Vec<Tv> {
            let Op::Vertex(Spec { shape: Shape::Lambda(inner), .. }) = op else {
                return Vec::new();
            };
            bodies[inner.0 as usize].captures.iter().copied().collect()
        };
        for (i, op) in self.ops.iter().enumerate() {
            for tv in op.mentions().into_iter().chain(inner_captures(op)) {
                match index.get(&tv) {
                    Some(node) => {
                        let (a, b) = (find(&mut parent, i), find(&mut parent, *node));
                        parent[a] = b;
                    }
                    None => {
                        self.captures.insert(tv);
                    }
                }
            }
        }
        let roots: BTreeSet<usize> =
            self.params.iter().map(|p| find(&mut parent, index[p])).collect();
        self.generalized = (0..ops).map(|i| roots.contains(&find(&mut parent, i))).collect();
        for (i, op) in self.ops.iter().enumerate() {
            let outside = |tv: &Tv| !self.owned.contains(tv);
            let (inner_linked, inner_called) = match op {
                Op::Vertex(Spec { shape: Shape::Lambda(inner), .. }) => {
                    bodies[inner.0 as usize].related_captures.clone()
                }
                _ => Default::default(),
            };
            let called: Vec<Tv> = op.callee().into_iter().chain(inner_called).filter(outside).collect();
            let linked: Vec<Tv> = op
                .mentions()
                .into_iter()
                .filter(|tv| Some(*tv) != op.callee())
                .chain(inner_linked)
                .filter(outside)
                .collect();
            if self.generalized[i] {
                self.linked_captures.extend(linked.iter().copied());
                self.called_captures.extend(called.iter().copied());
            }
            self.related_captures.0.extend(linked);
            self.related_captures.1.extend(called);
        }
    }
}

/// What an instance of a body may instantiate in turn (P3, P1-2), read
/// off the body: the vertices outside the instance whose closures it
/// calls or passes to a type vertex, and whether it does so with a
/// closure the body does not show — the result of another call.
#[derive(Clone, Debug, Default)]
pub struct Placed {
    pub outside: BTreeSet<Tv>,
    pub unknown: bool,
    /// The declared names the instance calls: a function of the recursive
    /// group being solved shares its parameter and result vertices with
    /// such a call (P5).
    pub named: BTreeSet<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Source {
    Outside(Tv),
    Lambda(BodyId),
    Unknown,
}

impl Lowered {
    /// The kind each vertex is made with.
    pub fn kinds(&self) -> BTreeMap<Tv, Kind> {
        let specs = self.bodies.iter().flat_map(|body| &body.ops).filter_map(|op| match op {
            Op::Vertex(spec) => Some((spec.tv, spec.kind)),
            _ => None,
        });
        specs.collect()
    }

    /// See `Placed`. A set of closures is the value of scheme vertices
    /// only (P1): it comes to one from a lambda expression, from a vertex
    /// outside the instance, or as the result of a call of one, and moves
    /// on by target connections between scheme vertices. It is
    /// instantiated where it is called and where it reaches a type
    /// vertex. A lambda of the body that is instantiated within the
    /// instance places its own body there.
    pub fn placed(&self, body: BodyId, kinds: &BTreeMap<Tv, Kind>) -> Placed {
        let root = &self.bodies[body.0 as usize];
        let mut inner: BTreeSet<BodyId> = BTreeSet::new();
        loop {
            let own = root.ops.iter().zip(&root.generalized).filter(|(_, generalized)| **generalized).map(|(op, _)| op);
            let nested = inner.iter().flat_map(|id| &self.bodies[id.0 as usize].ops);
            let ops: Vec<&Op> = own.chain(nested).collect();
            let mut local: BTreeSet<Tv> = inner.iter().flat_map(|id| &self.bodies[id.0 as usize].owned).copied().collect();
            local.extend(ops.iter().filter_map(|op| match op {
                Op::Vertex(spec) => Some(spec.tv),
                _ => None,
            }));
            let scheme = |tv: &Tv| kinds.get(tv) == Some(&Kind::Scheme);
            let mut sources: BTreeMap<Tv, BTreeSet<Source>> = BTreeMap::new();
            for op in &ops {
                for tv in op.mentions().into_iter().filter(|tv| !local.contains(tv) && scheme(tv)) {
                    sources.entry(tv).or_default().insert(Source::Outside(tv));
                }
                if let Op::Vertex(Spec { tv, shape: Shape::Lambda(lambda), .. }) = op {
                    sources.entry(*tv).or_default().insert(Source::Lambda(*lambda));
                }
            }
            let of = |sources: &BTreeMap<Tv, BTreeSet<Source>>, tv: &Tv| sources.get(tv).cloned().unwrap_or_default();
            let mut changed = true;
            while changed {
                changed = false;
                let mut flow = |sources: &mut BTreeMap<Tv, BTreeSet<Source>>, from: BTreeSet<Source>, to: Tv| {
                    let held = sources.entry(to).or_default();
                    let before = held.len();
                    held.extend(from);
                    changed |= held.len() != before;
                };
                for op in &ops {
                    match op {
                        Op::Connect { arg, target, .. } if scheme(target) => {
                            let from = of(&sources, arg);
                            flow(&mut sources, from, *target);
                        }
                        Op::Same { a, b } => {
                            let (x, y) = (of(&sources, a), of(&sources, b));
                            flow(&mut sources, x, *b);
                            flow(&mut sources, y, *a);
                        }
                        Op::Apply { callee, result, .. } if !of(&sources, callee).is_empty() => {
                            flow(&mut sources, BTreeSet::from([Source::Unknown]), *result);
                        }
                        _ => {}
                    }
                }
            }
            let mut instantiated: BTreeSet<Source> = BTreeSet::new();
            for op in &ops {
                let at: Vec<Tv> = match op {
                    Op::Apply { callee, args, .. } => args.iter().copied().chain([*callee]).collect(),
                    Op::Connect { arg, target, .. } if !scheme(target) => vec![*arg],
                    Op::Call { args, .. } => args.clone(),
                    Op::Method { receiver, value, args, .. } => args.iter().copied().chain([*receiver, *value]).collect(),
                    Op::Field { assigns, .. } => assigns.iter().map(|(value, _)| *value).collect(),
                    Op::Vertex(Spec { shape: Shape::Head(_, children), .. }) => children.iter().map(|(_, c)| *c).collect(),
                    _ => Vec::new(),
                };
                instantiated.extend(at.iter().flat_map(|tv| of(&sources, tv)));
            }
            let lambdas: BTreeSet<BodyId> = instantiated
                .iter()
                .filter_map(|source| match source {
                    Source::Lambda(lambda) => Some(*lambda),
                    _ => None,
                })
                .collect();
            if lambdas.is_subset(&inner) {
                let outside = instantiated
                    .iter()
                    .filter_map(|source| match source {
                        Source::Outside(tv) => Some(*tv),
                        _ => None,
                    })
                    .collect();
                let named = ops
                    .iter()
                    .filter_map(|op| match op {
                        Op::Call { name, .. } | Op::Method { name, .. } => Some(name.clone()),
                        _ => None,
                    })
                    .collect();
                return Placed { outside, unknown: instantiated.contains(&Source::Unknown), named };
            }
            inner.extend(lambdas);
        }
    }
}

/// The bodies of one solve: `bodies[0]` is placed once; the others are
/// lambdas.
#[derive(Clone, Debug, Default)]
pub struct Lowered {
    pub bodies: Vec<Body>,
    /// The named variables whose types are reported.
    pub names: Vec<(String, Tv)>,
    /// P7-1: the `where` signatures visible inside the bodies.
    pub local_sigs: Vec<std::rc::Rc<crate::ast::Sig>>,
    /// P7: the parameter and result vertices of the functions solved here.
    pub signatures: Vec<(std::rc::Rc<crate::ast::Sig>, Vec<Tv>, Tv)>,
    /// P5: whether a call of one of those functions shares its vertices.
    pub shared: bool,
    /// What the text itself gets wrong: a struct value with other fields
    /// than the struct declares.
    pub rejections: Vec<crate::reject::Rejection>,
}

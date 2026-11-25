//! Dimension 2, §4.2–§4.3: the three properties of a vertex, what each
//! depends on (S5), the decision of one vertex (S6), and the loop that
//! evaluates what has its dependencies settled.
//!
//! The structure is the definition's and nothing beside it:
//!
//! - **State.** The graph, the three properties (each settled once, G2),
//!   and the pending rules.
//! - **Dependencies.** The five items of S5 (`decision_deps`, `ctor_deps`,
//!   `full_deps`, and what a rule read: `Blocked`). Nothing else makes
//!   anything wait.
//! - **Evaluation.** A property or rule whose dependencies are settled is
//!   evaluated; which of several is taken next is the implementation's to
//!   pick (G3) and adds no dependency.
//! - **Cycles.** A strongly connected component of the dependency graph is
//!   handled by one of the three rules of S9 (`quotient`). S9-1 records
//!   and evaluates nothing, so it is applied wherever such a component is;
//!   S9-2 and S9-3 evaluate, so by the first sentence of S5 they come when
//!   nothing outside the component is left for it to depend on.
//! - **S7** is read of the graph as it stands, each time it has changed.
//!
//! A target connection (§1.2) depends on nothing (B8-1). It reads whether
//! its target has a written head as the graph stands when it is made. The
//! order in which ready steps are taken puts a connection after the steps
//! that can still change what it reads (`comes_last`); when nothing else
//! is ready it is made as things stand. That is a choice of order, not a
//! dependency: a connection is never part of a cycle.
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use crate::assign::{Conversion, Term};
use crate::decl::Decls;
use crate::graph::{ClassCtor, Decision, Fault, Graph, Kind, Site, Stage, V};
use crate::ir::{BodyId, Lowered, Tv};
use crate::order::{ClosureId, Ctor, Head, Position, Scopes};
use crate::reject::{Cause, Rejection};
use crate::rules::{Eval, Rule};
use crate::schedule::Schedule;

/// §1.3: a lambda body with the vertices it captured.
#[derive(Clone, Debug)]
pub struct Closure {
    pub body: BodyId,
    pub env: Rc<HashMap<Tv, V>>,
    /// The vertex of the lambda expression, whose head holds the closure.
    pub vertex: V,
}

/// One placing of a closure's body, which the rules placed with it carry:
/// an instance for a call (P3), or the part of the body that is not
/// generalized, placed once beside the lambda expression (P2-2).
#[derive(Clone, Debug)]
pub struct Active {
    pub closure: ClosureId,
    /// Names this placing.
    pub id: usize,
}

pub type Chain = Rc<Vec<Active>>;

/// P3: the parameter and result vertices of one instance, and the
/// placings it was made within — its own last.
#[derive(Clone, Debug)]
pub struct Instance {
    pub closure: ClosureId,
    pub params: Vec<V>,
    pub result: V,
    pub within: Vec<usize>,
}

/// A rule that has not recorded yet.
#[derive(Debug)]
pub struct Pending {
    pub rule: Rule,
    pub chain: Chain,
    /// P10: the requirement this rule checks.
    pub requirement: Option<Rc<Requirement>>,
    /// Whether the rule belongs to the call of a declared name (B7, B8),
    /// as against an assignment, a join or a return (B3).
    pub named_call: bool,
    /// R1: the argument and the parameter of the boundary this rule works
    /// below — what a failure of assignability there is put down to.
    pub boundary: Option<(V, V)>,
}

/// A property a rule reads (S5-5). `Ctor` names the vertex read; the
/// property belongs to its class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Prop {
    Ctor(V),
    Dec(V),
    Full(V),
}

/// A node of the dependency graph (S5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Node {
    Ctor(V),
    Dec(V),
    Full(V),
    Rule(usize),
}

/// The clause of S5 a dependency comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepKind {
    /// S5-1(a), S5-3: a pending rule can record on the vertex.
    CanRecord,
    /// S5-1(b).
    Lower,
    AsOperand,
    /// S5-1(c), through a general lower-bound relation.
    Upper,
    /// S5-1(c), through a parameter upper bound.
    ParamUpper,
    /// S5-2.
    Parent,
    /// S5-4.
    Child,
    /// S5-5.
    Reads,
    /// S5-1(a) through S8: S8 can record on the vertex once the vertices
    /// it propagates between are decided, so the vertex waits for those
    /// decisions.
    Structure,
}

/// What a pending rule can still record on a vertex, itself or — by S8 —
/// through a parent of the vertex.
pub mod can {
    /// A lower bound of the vertex.
    pub const LOWER: u8 = 1;
    /// An upper bound of the vertex: a parameter upper bound, or a general
    /// lower-bound relation in which the vertex is the lower side.
    pub const UPPER: u8 = 2;
    /// A vertex equivalence, which shares written heads and domains.
    pub const MERGE: u8 = 4;
    /// S3-3, S5-3: a general lower bound or a vertex equivalence.
    pub const CLASS: u8 = 8;
    pub const ANY: u8 = LOWER | UPPER | MERGE | CLASS;
}

pub type Effects = HashMap<V, Vec<(usize, u8)>>;

/// Reads settled properties. In strict mode an unsettled one blocks the
/// reader (S5); in partial mode it reads as unknown (S9-2).
pub struct Reader<'g> {
    pub g: &'g Graph,
    pub strict: bool,
    pub blocked: RefCell<Vec<Prop>>,
    /// Child vertices the reader needs and the graph does not have yet.
    pub missing: RefCell<Vec<(V, Position)>>,
}

impl<'g> Reader<'g> {
    pub fn new(g: &'g Graph, strict: bool) -> Self {
        Self { g, strict, blocked: RefCell::default(), missing: RefCell::default() }
    }

    /// §1.2: the head the text or a declaration wrote on `v` itself.
    pub fn written_head(&self, v: V) -> Option<&'g Head> {
        self.g.own_head(v)
    }

    pub fn ctor(&self, v: V) -> Option<ClassCtor> {
        let value = self.g.ctor(v).cloned();
        if value.is_none() {
            self.blocked.borrow_mut().push(Prop::Ctor(self.g.find(v)));
        }
        value
    }

    pub fn decision(&self, v: V) -> Option<Decision> {
        let value = self.g.decision(v).cloned();
        if value.is_none() {
            self.blocked.borrow_mut().push(Prop::Dec(self.g.find(v)));
        }
        value
    }

    pub fn full(&self, v: V) -> Option<bool> {
        let value = self.g.vertex(v).full.get().copied();
        if value.is_none() {
            self.blocked.borrow_mut().push(Prop::Full(self.g.find(v)));
        }
        value
    }

    pub fn child(&self, v: V, position: &Position) -> Option<V> {
        let child = self.g.existing_child(v, position);
        if child.is_none() {
            self.missing.borrow_mut().push((self.g.find(v), position.clone()));
        }
        child
    }

    pub fn is_blocked(&self) -> bool {
        !self.blocked.borrow().is_empty() || !self.missing.borrow().is_empty()
    }
}

pub struct Solver<'a> {
    pub g: Graph,
    pub decls: &'a Decls,
    pub lowered: &'a Lowered,
    pub conversions: Vec<Conversion>,
    pub closures: Vec<Closure>,
    pub rules: Vec<Option<Pending>>,
    pub rejections: BTreeSet<Rejection>,
    pub schedule: Schedule,
    /// The vertices of the body placed once.
    pub env: HashMap<Tv, V>,
    /// B1-1, B8-2: the references a grade settled to go through the slice
    /// signature — argument and parameter — with the array's length.
    pub slices: HashMap<(V, V), u64>,
    /// P3: every instance made.
    pub instances: Vec<Instance>,
    /// What an instance of each lambda body may instantiate in turn.
    pub placed: Vec<crate::ir::Placed>,
    /// §1.3: which closure's body calls which closure, as far as the
    /// calls placed have shown. The recursive groups are the strongly
    /// connected components of this.
    pub calls: BTreeSet<(ClosureId, ClosureId)>,
    /// The closure each placing is of.
    pub placings: Vec<ClosureId>,
    /// P1-2: a closure is instantiated once for one `Fn` upper bound.
    pub instantiated: HashSet<(ClosureId, V)>,
    /// P1-1: the type vertices that had no written head when a call of
    /// them was placed, and so have the head `Fn` by that use.
    pub fn_by_use: Vec<V>,
    /// P10: each requirement checked — once — with the places it stands.
    pub requirements: HashMap<Rc<Requirement>, Checked>,
    /// P10: the requirements whose check failed.
    pub unmet: HashSet<Rc<Requirement>>,
    /// S7: the vertices found on a cycle with a child edge.
    pub occurs: HashSet<V>,
    /// Whether the rule being applied belongs to the call of a declared
    /// name; the rules it spawns inherit it.
    pub in_named_call: bool,
    /// The boundary of the rule being applied; the rules it spawns work
    /// below the same one.
    pub boundary: Option<(V, V)>,
    /// How many times each decision and full decision was settled and
    /// each rule chose (G2).
    pub settled: HashMap<Node, u32>,
}

/// §1.3: a requirement — a function name and argument types.
pub type Requirement = (String, Vec<Term>);

/// P10: the places a requirement stands.
#[derive(Default)]
pub struct Checked {
    /// The call that has it and the text it is written as there — and,
    /// where it is a requirement of the candidate chosen for another
    /// requirement, that one.
    pub stands: Vec<(Option<Rc<Requirement>>, Site, Site)>,
}

/// Why a pending rule cannot settle yet.
pub struct Blocked {
    pub on: Vec<Node>,
    /// The properties it read that are not settled.
    pub read: Vec<Prop>,
}

enum Step {
    /// S3: nothing can add a source of constructor to the class any more.
    NoCtor(V),
    Decide(V),
    Full(V),
    Rule(usize, Eval),
}

impl<'a> Solver<'a> {
    pub fn new(decls: &'a Decls, lowered: &'a Lowered, scopes: Scopes, schedule: Schedule) -> Self {
        Solver {
            g: Graph::new(scopes),
            decls,
            lowered,
            conversions: {
                // B2: a conversion on a chain that deepens a type is a
                // rejected declaration, and takes part in no path.
                let all = crate::assign::conversions_of(decls);
                let rejected = crate::assign::deepening(&all);
                all.into_iter().enumerate().filter(|(i, _)| !rejected.contains(i)).map(|(_, c)| c).collect()
            },
            closures: Vec::new(),
            rules: Vec::new(),
            rejections: BTreeSet::new(),
            schedule,
            env: HashMap::new(),
            slices: HashMap::new(),
            instances: Vec::new(),
            placed: {
                let kinds = lowered.kinds();
                lowered.bodies.iter().map(|body| lowered.placed(body.id, &kinds)).collect()
            },
            calls: BTreeSet::new(),
            placings: Vec::new(),
            instantiated: HashSet::new(),
            fn_by_use: Vec::new(),
            requirements: HashMap::new(),
            unmet: HashSet::new(),
            occurs: HashSet::new(),
            in_named_call: false,
            boundary: None,
            settled: HashMap::new(),
        }
    }

    pub fn reject<A, B>(&mut self, cause: Cause, at: A, because: B)
    where
        A: IntoIterator<Item = Site>,
        B: IntoIterator<Item = Site>,
    {
        self.rejections.insert(Rejection::new(cause, at, because));
    }

    /// S7: whether `v` was found on a cycle, and so has no finite type.
    pub fn on_cycle(&self, v: V) -> bool {
        let v = self.g.find(v);
        self.occurs.iter().any(|o| self.g.find(*o) == v)
    }

    pub fn pending(&self) -> impl Iterator<Item = (usize, &Pending)> + '_ {
        self.rules.iter().enumerate().filter_map(|(i, r)| r.as_ref().map(|r| (i, r)))
    }

    pub fn node_of(&self, prop: &Prop) -> Node {
        match prop {
            Prop::Ctor(v) => Node::Ctor(self.g.class_of(*v)),
            Prop::Dec(v) => Node::Dec(self.g.find(*v)),
            Prop::Full(v) => Node::Full(self.g.find(*v)),
        }
    }

    fn count(&mut self, node: Node) {
        *self.settled.entry(node).or_default() += 1;
    }

    // ---- S5: dependencies ----------------------------------------------

    pub fn recorders(&self, effects: &Effects, v: V, flag: u8) -> impl Iterator<Item = usize> + '_ {
        let hits = effects.get(&self.g.find(v)).cloned().unwrap_or_default();
        hits.into_iter().filter(move |(_, flags)| flags & flag != 0).map(|(rule, _)| rule)
    }

    /// S5-1(c): no pending rule can give `v` a lower bound, and every
    /// lower bound outside `v` is decided `!`.
    pub fn lowers_are_bottom(&self, effects: &Effects, v: V) -> bool {
        let v = self.g.find(v);
        let data = self.g.vertex(v);
        let bottom = |a: V| {
            self.g.find(a) == v || self.g.decision(a).and_then(Decision::head) == Some(&Head::Bottom)
        };
        self.recorders(effects, v, can::LOWER | can::MERGE).next().is_none()
            && data.lowers.iter().all(|e| bottom(e.other))
            && data.as_operands.iter().all(|i| bottom(*i))
    }

    /// S5-1, S5-2. A pending rule that can only add an upper bound is a
    /// dependency where the upper bounds are read: S6, "a vertex decided
    /// by stage 1 does not depend on upper bounds".
    pub fn decision_deps(
        &self,
        effects: &Effects,
        blocked: &HashMap<usize, Blocked>,
        v: V,
    ) -> Vec<(Node, DepKind)> {
        let v = self.g.find(v);
        let data = self.g.vertex(v);
        let undecided = |other: V| {
            let other = self.g.find(other);
            (other != v && self.g.decision(other).is_none()).then_some(Node::Dec(other))
        };
        let reads_uppers = data.written.is_empty() && self.lowers_are_bottom(effects, v);
        let relations = if reads_uppers { can::LOWER | can::MERGE | can::UPPER } else { can::LOWER | can::MERGE };
        // S8 has nothing of its own to settle: it waits for two decisions
        // and then records. A vertex it can record on waits for what it
        // waits for.
        let structural = |rule: usize| {
            let pending = self.rules[rule].as_ref()?;
            matches!(pending.rule, Rule::Propagate { .. }).then(|| blocked.get(&rule)).flatten()
        };
        let mut deps: Vec<(Node, DepKind)> = Vec::new();
        for rule in self.recorders(effects, v, relations) {
            match structural(rule) {
                Some(waits) => deps.extend(waits.on.iter().map(|n| (*n, DepKind::Structure))),
                None => deps.push((Node::Rule(rule), DepKind::CanRecord)),
            }
        }
        deps.extend(data.parents.iter().filter_map(|p| undecided(*p)).map(|n| (n, DepKind::Parent)));
        deps.extend(data.lowers.iter().filter_map(|e| undecided(e.other)).map(|n| (n, DepKind::Lower)));
        deps.extend(data.as_operands.iter().filter_map(|i| undecided(*i)).map(|n| (n, DepKind::AsOperand)));
        if reads_uppers {
            deps.extend(data.uppers.iter().filter_map(|e| undecided(e.other)).map(|n| (n, DepKind::Upper)));
            deps.extend(
                data.param_uppers.iter().filter_map(|e| undecided(e.other)).map(|n| (n, DepKind::ParamUpper)),
            );
        }
        deps
    }

    /// S5-3: while the class has no source of constructor, the pending
    /// rules that can record a general lower bound or an equivalence on
    /// it — through a vertex above one of its vertices as well — and the
    /// undecided `as _` operands.
    pub fn ctor_deps(&self, effects: &Effects, class: V) -> Vec<(Node, DepKind)> {
        // S5-3: the dependencies are there "while C is empty".
        if self.g.has_ctor_source(class) {
            return Vec::new();
        }
        let mut deps = Vec::new();
        for member in self.g.class_members(class) {
            deps.extend(
                self.recorders(effects, member, can::CLASS).map(|r| (Node::Rule(r), DepKind::CanRecord)),
            );
            // T3: the decision of an enum writes the declared type on the
            // payload of each variant — an equivalence recorded on the
            // member through the vertex above it (S5-3).
            let data = self.g.vertex(member);
            let an_enum = |p: &V| {
                let ctor = self.g.ctor(*p).or_else(|| self.g.ctor_so_far(*p));
                matches!(ctor, Some(ClassCtor::Has(Ctor::Enum(_))))
            };
            let payload_of = |p: &V| {
                let below = self.g.vertex(*p).children.iter();
                below.filter(|(k, _)| matches!(k, Position::Payload(_))).any(|(_, child)| self.g.find(*child) == member)
            };
            let above = data.parents.iter().map(|p| self.g.find(*p)).filter(|p| self.g.decision(*p).is_none());
            deps.extend(above.filter(|p| an_enum(p) && payload_of(p)).map(|p| (Node::Dec(p), DepKind::Parent)));
            // S3: an undecided `as _` operand — the member's own, or the
            // one that will feed it once its parent's operand is decided
            // (B4, every depth).
            let above = data.parents.iter().flat_map(|p| self.g.vertex(*p).as_operands.iter());
            deps.extend(
                data.as_operands
                    .iter()
                    .chain(above)
                    .filter(|i| self.g.decision(**i).is_none())
                    .map(|i| (Node::Dec(self.g.find(*i)), DepKind::AsOperand)),
            );
        }
        deps
    }

    /// S5-4.
    pub fn full_deps(&self, v: V) -> Vec<(Node, DepKind)> {
        let Some(decision) = self.g.decision(v) else {
            return vec![(Node::Dec(self.g.find(v)), DepKind::Child)];
        };
        let Some(head) = decision.head() else {
            return Vec::new();
        };
        head.positions()
            .iter()
            .filter_map(|k| self.g.existing_child(v, k))
            .filter(|c| self.g.vertex(*c).full.get().is_none())
            .map(|c| (Node::Full(c), DepKind::Child))
            .collect()
    }

    // ---- S6: the decision of one vertex --------------------------------

    fn sites<'s, I>(&self, edges: I) -> Vec<Site>
    where
        I: IntoIterator<Item = &'s crate::graph::Edge>,
    {
        edges.into_iter().map(|e| e.site.clone()).collect()
    }

    /// R1, "every lower bound": what the general lower bounds of a vertex
    /// came from, and its `as _` operands — the decision of each is a
    /// lower head of stage 1 as a lower bound's is (B4).
    fn lower_sites(&self, data: &crate::graph::Vertex) -> Vec<Site> {
        let operands = data.as_operands.iter().map(|operand| self.g.site(*operand));
        data.lowers.iter().map(|e| e.site.clone()).chain(operands).collect()
    }

    /// S7: the vertices `v` takes its head from, by one height-preserving
    /// edge — its general lower bounds, its `as _` operands and, where its
    /// lower bounds join to `!` or it has none, its parameter upper bounds.
    pub fn propagates_into(&self, v: V) -> Vec<V> {
        let data = self.g.vertex(v);
        let lowers = data.lowers.iter().map(|e| e.other).chain(data.as_operands.iter().copied());
        let uppers = data.param_uppers.iter().filter(|_| self.takes_from_uppers(v)).map(|e| e.other);
        lowers.chain(uppers).map(|a| self.g.find(a)).collect()
    }

    /// S7: the lower bounds of `v` join to `!`, or it has none, and it has
    /// no written head.
    pub fn takes_from_uppers(&self, v: V) -> bool {
        let v = self.g.find(v);
        // A vertex found on a cycle stays on it: the edge that put it
        // there was read, and nothing read is taken back (G2).
        if self.on_cycle(v) {
            return true;
        }
        let data = self.g.vertex(v);
        let bottom = |a: V| self.g.find(a) == v || self.g.decision(a).and_then(Decision::head) == Some(&Head::Bottom);
        data.written.is_empty() && data.lowers.iter().map(|e| e.other).chain(data.as_operands.iter().copied()).all(bottom)
    }

    /// S6. Every dependency of `v` is settled.
    fn decide(&mut self, v: V) {
        let v = self.g.find(v);
        let data = self.g.vertex(v).clone();
        let at = [self.g.site(v)];
        let mut lower_heads = Vec::new();
        // S5-2, S4: the decision of a child vertex depends on that of the
        // vertex above it, and fails with it.
        let mut absorbed = data.parents.iter().any(|p| matches!(self.g.decision(*p), Some(Decision::Rejected)));
        let lowers = data.lowers.iter().map(|e| e.other).chain(data.as_operands.iter().copied());
        for lower in lowers.filter(|a| self.g.find(*a) != v) {
            match self.g.decision(lower) {
                Some(Decision::Head(head, _)) => lower_heads.push(head.clone()),
                _ => absorbed = true,
            }
        }
        let written_sites = || data.written.iter().map(|(_, s)| s.clone());
        let domain_sites = || data.domains.iter().map(|(_, s)| s.clone());
        let lower_sites = self.lower_sites(&data);
        let decision = if absorbed {
            // S4: a failed input is absorbed without a new rejection.
            Decision::Rejected
        } else if let Some((head, _)) = data.written.first() {
            let unique = data.written.iter().all(|(h, _)| h == head);
            if !unique || !lower_heads.iter().all(|a| a.leq(head)) {
                self.reject(Cause::HeadConflict, at, written_sites().chain(lower_sites));
                Decision::Rejected
            } else if !self.g.admits(v, head) {
                self.reject(Cause::Domain, at, domain_sites().chain(written_sites()));
                Decision::Rejected
            } else {
                Decision::Head(head.clone(), Stage::Written)
            }
        } else {
            self.decide_unwritten(v, &data, &lower_heads)
        };
        self.g.decide(v, decision.clone());
        self.count(Node::Dec(v));
        let Decision::Head(head, _) = decision else {
            return;
        };
        // §1.2: the head's positions have child vertices.
        for position in head.positions() {
            self.g.child(v, position);
        }
        self.declared_payloads(v, &head);
        // S3: the decision of an operand is a source of constructor for
        // the class of its `as _` result.
        let Some(ctor) = head.ctor().cloned() else {
            return;
        };
        let results: Vec<V> = self
            .g
            .vertices()
            .filter(|o| self.g.vertex(*o).as_operands.iter().any(|i| self.g.find(*i) == v))
            .collect();
        for result in results {
            self.g.add_ctor_source(result, ctor.clone());
            // B4: its children now have the operand's children to pair with.
            self.g.pair_as(result);
        }
    }

    /// T3: the payload of a variant of a declared enum has the type the
    /// declaration writes, of whatever the vertex is — a value, a pattern,
    /// a written type. It is written where the vertex comes to have the
    /// enum's head: where that is written, and where it is decided.
    pub fn declared_payloads(&mut self, v: V, head: &Head) {
        let Head::Of { ctor: Ctor::Enum(name), .. } = head else {
            return;
        };
        let variants = self.decls.enums.get(name).cloned().unwrap_or_default();
        let (scope, site) = (self.g.vertex(v).scope, self.g.site(v));
        for (variant, payload) in variants {
            let position = Position::Payload(variant);
            let (Some(ty), Some(child)) = (payload, self.g.existing_child(v, &position)) else {
                continue;
            };
            if !self.g.is_written(child) {
                let declared = self.build_ty(&ty, &mut crate::apply::TyEnv::default(), scope, &site);
                self.g.same_text(child, declared);
            }
        }
    }

    /// S6, the three stages of a vertex without a written head.
    fn decide_unwritten(&mut self, v: V, data: &crate::graph::Vertex, lower_heads: &[Head]) -> Decision {
        let at = [self.g.site(v)];
        let domain_sites = || data.domains.iter().map(|(_, s)| s.clone());
        let lower_sites = self.lower_sites(data);
        // Stage 1.
        let Some(join) = Head::join_all(lower_heads) else {
            self.reject(Cause::HeadConflict, at, lower_sites);
            return Decision::Rejected;
        };
        if join != Head::Bottom {
            if self.g.admits(v, &join) {
                return Decision::Head(join, Stage::Lower);
            }
            self.reject(Cause::Domain, at, domain_sites().chain(lower_sites));
            return Decision::Rejected;
        }
        // Stage 2.
        let uppers: Vec<&crate::graph::Edge> = data
            .uppers
            .iter()
            .chain(&data.param_uppers)
            .filter(|e| self.g.find(e.other) != v)
            .collect();
        let mut heads = BTreeSet::new();
        for upper in &uppers {
            match self.g.decision(upper.other) {
                Some(Decision::Head(head, _)) => heads.insert(head.clone()),
                _ => return Decision::Rejected,
            };
        }
        if !uppers.is_empty() {
            let admitted: Vec<&Head> = heads.iter().filter(|h| self.g.admits(v, h)).collect();
            if let [only] = admitted[..] {
                return Decision::Head(only.clone(), Stage::Upper);
            }
            let upper_sites = self.sites(uppers.iter().copied());
            self.reject(Cause::UpperNotUnique, at, upper_sites);
            return Decision::Rejected;
        }
        // Stage 3.
        match self.g.default_head(v).filter(|d| self.g.admits(v, d)) {
            Some(default) => Decision::Head(default, Stage::Default),
            None => {
                self.reject(Cause::Domain, at, domain_sites());
                Decision::Rejected
            }
        }
    }

    /// S4-3.
    fn settle_full(&mut self, v: V) {
        let ok = self.g.decision(v).and_then(Decision::head).is_some_and(|head| {
            head.positions().iter().all(|k| {
                self.g.existing_child(v, k).is_some_and(|c| self.g.vertex(c).full.get() == Some(&true))
            })
        });
        self.g.settle_full(v, ok);
        self.count(Node::Full(self.g.find(v)));
    }

    // ---- the loop ------------------------------------------------------

    fn absorb_faults(&mut self) {
        for fault in self.g.take_faults() {
            // T5: an empty intersection of domains is rejected at the vertex.
            let Fault::EmptyDomain(v) = fault;
            let sources: Vec<Site> = self.g.vertex(v).domains.iter().map(|(_, s)| s.clone()).collect();
            let at = [self.g.site(v)];
            self.reject(Cause::Domain, at, sources);
        }
    }

    /// P10, R1: a requirement is checked once, and where it is not met it
    /// is rejected at each call that has it, as written for that call —
    /// its own requirement, or the requirement of the candidate chosen for
    /// one of its requirements that was not met (P10, "transitively").
    fn reject_unmet(&mut self) {
        // The texts of the unmet requirements at and below `key`.
        fn unmet(solver: &Solver, key: &Rc<Requirement>, text: &Site, above: &mut Vec<Rc<Requirement>>) -> Vec<Site> {
            if solver.unmet.contains(key) {
                return vec![text.clone()];
            }
            if above.contains(key) {
                return Vec::new();
            }
            above.push(key.clone());
            let mut texts = Vec::new();
            for (below, checked) in &solver.requirements {
                for (_, _, text) in checked.stands.iter().filter(|(under, _, _)| under.as_ref() == Some(key)) {
                    texts.extend(unmet(solver, below, text, above));
                }
            }
            above.pop();
            texts
        }
        let mut rejections = Vec::new();
        for (key, checked) in &self.requirements {
            for (_, call, text) in checked.stands.iter().filter(|(under, _, _)| under.is_none()) {
                let texts = unmet(self, key, text, &mut Vec::new());
                rejections.extend(texts.into_iter().map(|text| Rejection::new(Cause::Requirement, [call.clone()], [text])));
            }
        }
        self.rejections.extend(rejections);
    }

    /// Writes the names of the vertices into the rejections, now that no
    /// vertex will be merged any more.
    fn name_rejections(&mut self) {
        let named = |sites: &BTreeSet<Site>| sites.iter().map(|s| self.g.resolve(s)).collect();
        let all: Vec<Rejection> = self
            .rejections
            .iter()
            .map(|r| Rejection { cause: r.cause, at: named(&r.at), because: named(&r.because) })
            .collect();
        self.rejections = all.into_iter().collect();
    }

    /// Whether a vertex with no head and no decision can still be made
    /// one with a type vertex by S9-1: such a type vertex is below it
    /// through general lower bounds, or a connection or a call not made
    /// yet would put one there.
    fn may_become_a_type(&self, v: V) -> bool {
        let open = |v: V| self.g.decision(v).is_none() && !self.g.is_written(v);
        let coming: Vec<(V, V)> = self
            .pending()
            .filter_map(|(_, pending)| match &pending.rule {
                Rule::Connect { arg, param, .. } if self.g.own_head(*param).is_none() => {
                    Some((self.g.find(*arg), self.g.find(*param)))
                }
                _ => None,
            })
            .collect();
        // The result of a call not made yet gets the result of what is
        // called: a type vertex of a signature, or what a body returns.
        let results: HashSet<V> =
            self.pending().filter_map(|(_, pending)| pending.rule.result()).map(|v| self.g.find(v)).collect();
        let mut seen = HashSet::from([self.g.find(v)]);
        let mut work = vec![self.g.find(v)];
        while let Some(at) = work.pop() {
            if results.contains(&at) {
                return true;
            }
            let lowers = self.g.vertex(at).lowers.iter().map(|edge| self.g.find(edge.other));
            let passed = coming.iter().filter(|(_, param)| *param == at).map(|(arg, _)| *arg);
            for below in lowers.chain(passed).filter(|below| open(*below)).collect::<Vec<_>>() {
                if self.g.kind(below) == Kind::Type {
                    return true;
                }
                if seen.insert(below) {
                    work.push(below);
                }
            }
        }
        false
    }

    /// P1-1 reads, as the graph stands, two things of a connection whose
    /// target no text wrote the head of: whether what is passed is a
    /// scheme, and whether the target is a type vertex. Among the steps
    /// that are ready, a connection of a scheme vertex whose class has no
    /// constructor yet is taken after the others (`Some(1)`: they are
    /// what can give the class one), and a connection of a scheme to a
    /// scheme vertex that S9-1 can still make one with a type vertex
    /// after those (`Some(2)`). This orders steps that are all ready
    /// (G3); it makes nothing wait on anything.
    fn comes_last(&self, id: usize) -> Option<u8> {
        let Some(Rule::Connect { arg, param, .. }) = self.rules[id].as_ref().map(|p| &p.rule) else {
            return None;
        };
        if self.g.own_head(*param).is_some() || self.g.kind(*arg) == Kind::Type {
            return None;
        }
        let scheme = ClassCtor::Has(Ctor::Scheme);
        let of_class = self.g.ctor(*arg).or_else(|| self.g.ctor_so_far(*arg));
        let is_scheme = match (self.g.written_head(*arg), of_class) {
            (Some(head), _) => Some(head.closures().is_some()),
            (None, Some(ctor)) => Some(*ctor == scheme),
            (None, None) => None,
        };
        match is_scheme {
            Some(false) => None,
            Some(true) if self.g.kind(*param) == Kind::Type => None,
            Some(true) => self.may_become_a_type(*param).then_some(2),
            None => Some(1),
        }
    }

    /// S5: the dependency graph over what is not settled — every property
    /// without a value and every pending rule — as nodes and, for each,
    /// what it depends on.
    pub fn dependencies(
        &self,
        effects: &Effects,
        blocked: &HashMap<usize, Blocked>,
    ) -> (Vec<Node>, Vec<Vec<(Node, DepKind)>>) {
        let mut nodes: Vec<Node> = Vec::new();
        let mut deps: Vec<Vec<(Node, DepKind)>> = Vec::new();
        let mut classes = BTreeSet::new();
        for v in self.g.vertices() {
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
        for (id, _) in self.pending() {
            nodes.push(Node::Rule(id));
            let on = blocked.get(&id).map(|b| b.on.as_slice()).unwrap_or_default();
            deps.push(on.iter().map(|n| (*n, DepKind::Reads)).collect());
        }
        (nodes, deps)
    }

    /// Evaluates until nothing is left to settle.
    ///
    /// Each turn: S7 is read of the graph; every pending rule reads its
    /// inputs (S5-5); a component of the dependency graph that S9-1
    /// describes is merged; otherwise one ready step is taken; otherwise
    /// the components that depend on nothing outside themselves are
    /// judged by S9-2 and S9-3; otherwise a connection that was put last
    /// is made.
    ///
    /// G1: every turn uses up something that is used once — a `Once` of a
    /// vertex is filled, a pending rule stops being pending, or vertices
    /// become one. What a turn adds is bounded by what it used: S8 adds
    /// relations between children of two vertices decided to heads, and
    /// along a cycle comes to a vertex S7 has rejected; an instantiation
    /// adds one copy of a body and is not repeated for a closure already
    /// being placed (P5) or for the same `Fn` upper bound (P1-2); a
    /// requirement is checked once (P10).
    pub fn run(&mut self) {
        loop {
            self.absorb_faults();
            self.reject_cycles();
            let effects = self.effects();
            let mut steps = Vec::new();
            let mut last: [Vec<(usize, Eval)>; 2] = [Vec::new(), Vec::new()];
            let mut blocked: HashMap<usize, Blocked> = HashMap::new();
            let mut missing = Vec::new();
            let ids: Vec<usize> = self.pending().map(|(i, _)| i).collect();
            for id in ids {
                let reader = Reader::new(&self.g, true);
                let eval = self.evaluate(id, &reader);
                missing.extend(reader.missing.take());
                match eval {
                    Eval::Blocked => {
                        let read = reader.blocked.take();
                        let on = read.iter().map(|p| self.node_of(p)).collect();
                        blocked.insert(id, Blocked { on, read });
                    }
                    eval => match self.comes_last(id) {
                        Some(tier) => last[tier as usize - 1].push((id, eval)),
                        None => steps.push(Step::Rule(id, eval)),
                    },
                }
            }
            if !missing.is_empty() {
                for (parent, position) in missing {
                    self.g.child(parent, position);
                }
                continue;
            }
            let (nodes, deps) = self.dependencies(&effects, &blocked);
            if self.merge_components(&nodes, &deps) {
                continue;
            }
            // The rules that are ready go before the properties that are:
            // what can be recorded with nothing more settled is recorded
            // before anything more is settled.
            let rules_ready = !steps.is_empty();
            for (node, deps) in nodes.iter().zip(&deps).filter(|_| !rules_ready) {
                match node {
                    _ if !deps.is_empty() => {}
                    Node::Ctor(class) => steps.push(Step::NoCtor(*class)),
                    Node::Dec(v) => steps.push(Step::Decide(*v)),
                    Node::Full(v) => steps.push(Step::Full(*v)),
                    Node::Rule(_) => {}
                }
            }
            if !steps.is_empty() {
                let pick = self.schedule.pick(steps.len());
                match steps.swap_remove(pick) {
                    // Counted per vertex by the `Once` that holds it.
                    Step::NoCtor(class) => self.g.settle_ctor(class),
                    Step::Decide(v) => self.decide(v),
                    Step::Full(v) => self.settle_full(v),
                    Step::Rule(id, eval) => self.apply(id, eval),
                }
                continue;
            }
            if self.judge_components(&nodes, &deps, &blocked) {
                continue;
            }
            if let Some(tier) = last.iter_mut().find(|tier| !tier.is_empty()) {
                let (id, eval) = tier.swap_remove(self.schedule.pick(tier.len()));
                self.apply(id, eval);
                continue;
            }
            assert!(nodes.is_empty(), "S5: what is not settled has a dependency, and those end in a component");
            self.report_cycles();
            self.reject_unmet();
            self.name_rejections();
            return;
        }
    }
}

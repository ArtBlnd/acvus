//! Dimension 2, §4.2–§4.3: the three properties of a vertex, what each
//! depends on (S5), the decision of one vertex (S6), and the loop that
//! takes one step at a time among those whose dependencies are settled.
//!
//! # The facts that can still change
//!
//! G2 lets a fact be read once. Each of these is read when nothing is
//! left that can change it, and where the wait goes round, S9 says how
//! it ends. A rule reads them through the places named here and nowhere
//! else.
//!
//! - **A vertex has no written head.** Changed by a merge with a vertex
//!   that has one, and by P1-1. Read through `Reader::written_head` (a
//!   grade, a conversion, a callee) and by a target connection of its
//!   target; each waits for the pending rules that can merge the vertex
//!   (`can::MERGE`). Round: S9-2 reads it as it is for the conditional
//!   rules, and `connect_within` for the connections, the heads P1-1
//!   writes first. S8 reads no such thing: B1-1 is settled with the
//!   grade (`Solver::slices`).
//! - **A class has no constructor, or this one.** Changed by a source in
//!   the class and by a union of classes. Read through `Reader::ctor`,
//!   settled by `ctor_deps`: no pending rule can record on the class
//!   (`can::CLASS`), and the class a pending connection may bring has its
//!   own settled. Round: S9 settles a class that has a source
//!   (`settle_sourced`), and S9-2 tries a rule under each constructor a
//!   connection of the component can give the class. That a vertex is a
//!   scheme, and that it is a rigid type parameter, are this fact.
//! - **The lower bounds of a vertex join to `!`, or it has none.** Changed
//!   by a lower bound. Read by `decision_deps`: every pending rule that
//!   can record a lower bound or a merge is waited for, and the upper
//!   bounds only then. Round: S9-1.
//! - **A vertex is a scheme vertex and no type vertex.** Changed one way,
//!   by becoming one vertex with a type vertex: by a pending rule
//!   (`can::MERGE` — S8 at an invariant position, P5, the reference B6
//!   adds) or by S9-1 along general lower bounds (`may_become_types`).
//!   Read by a target connection of a scheme (`kind_waits`) and by a call
//!   that would reject its callee. Round: S9-1 passes over the
//!   connections that wait for it.
//! - **A closure cannot be instantiated, and an instance records only
//!   here.** One definition: `effects::Marks::captured`, over what the
//!   body shows (`Lowered::placed`), asked wherever a scheme can come to
//!   a type vertex (`instantiates_at`).
//! - **No pending rule can record this on a vertex.** Every wait above
//!   ends on it. `effects` bounds what the rules can record from the
//!   graph as it stands, and between two stalls the bound of a vertex
//!   only narrows (`Left`), so that a step that is offered stays offered,
//!   with the same outcome, whatever other step is taken first: then the
//!   steps commute and every order comes to the same stall (G3). This
//!   holds as far as the bound holds what the rules do record; a rule
//!   that records past it meets the assertions of `graph`. Round: S9
//!   judges on the stalled graph, and the bounds start anew from what it
//!   records.
//! - **A vertex is on no cycle of S7.** Changed by any relation that
//!   closes one. Not read while it can change: the decision of a vertex
//!   reads only the cycle its own settled dependencies make
//!   (`contains_itself`); S9-3 reads the cycles of the stalled graph; the
//!   cycles are rejected of the graph as it ends (`reject_cycles`). S6
//!   decides a vertex on a cycle that closes later as it decides any
//!   other, and rejects it as any other.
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

/// G2 for what `effects` reads: what can still be recorded on a vertex,
/// and whether it can still be made one with a type vertex, only narrow.
/// Once no pending rule is left that can record a relation on a vertex,
/// none is — the reading S3-3 makes of "no constructor". `effects` gives
/// an upper bound of what the rules can record, from the graph as it
/// stands; a bound that widens again says nothing of the rules, and what
/// was read under the narrower one stays read.
#[derive(Default)]
pub struct Left {
    /// For each vertex there was at the last turn, what could still be
    /// recorded on it (`can`).
    marks: HashMap<V, u8>,
    /// The vertices that could still be made one with a type vertex.
    becoming: HashSet<V>,
    /// How many vertices had been made by the last turn.
    made: u32,
}

/// Reads settled properties. In strict mode an unsettled one blocks the
/// reader (S5); in partial mode it reads as unknown (S9-2).
pub struct Reader<'g> {
    pub g: &'g Graph,
    pub strict: bool,
    pub blocked: RefCell<Vec<Prop>>,
    /// Child vertices the reader needs and the graph does not have yet.
    pub missing: RefCell<Vec<(V, Position)>>,
    /// S9-2: the classes to which a target connection of the component
    /// can still bring a source of constructor. A rule that reads the
    /// constructor of one is not judged before that connection is made.
    pub extended: BTreeSet<V>,
    /// Whether such a class was read.
    pub held: std::cell::Cell<bool>,
    /// S9-2: a constructor such a class is read as having, where the
    /// rule is tried under each one a connection can give it.
    pub assumed: std::collections::BTreeMap<V, ClassCtor>,
    /// The vertices read as having no written head. A merge may still
    /// give one of them a head: G2 lets that be read once no pending rule
    /// can make such a merge.
    pub unwritten: RefCell<Vec<V>>,
}

impl<'g> Reader<'g> {
    pub fn new(g: &'g Graph, strict: bool) -> Self {
        Self {
            g,
            strict,
            blocked: RefCell::default(),
            missing: RefCell::default(),
            extended: BTreeSet::new(),
            held: std::cell::Cell::new(false),
            assumed: std::collections::BTreeMap::new(),
            unwritten: RefCell::default(),
        }
    }

    /// The written head of `v`; that it has none is noted (`unwritten`).
    pub fn written_head(&self, v: V) -> Option<&'g Head> {
        let head = self.g.written_head(v);
        if head.is_none() {
            self.unwritten.borrow_mut().push(self.g.find(v));
        }
        head
    }

    pub fn ctor(&self, v: V) -> Option<ClassCtor> {
        let value = self.g.ctor(v).cloned();
        if let (None, Some(assumed)) = (&value, self.assumed.get(&self.g.class_of(v))) {
            return Some(assumed.clone());
        }
        if value.is_none() {
            self.blocked.borrow_mut().push(Prop::Ctor(self.g.find(v)));
        }
        // S9-2 judges on what is settled: that a class has a source is
        // settled, and with it that its constructor is that source's or a
        // conflict (S3-1, S3-2).
        if value.is_none() && self.extended.contains(&self.g.class_of(v)) {
            self.held.set(true);
        }
        match self.strict {
            true => value,
            false => value.or_else(|| self.g.ctor_so_far(v).cloned()),
        }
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
    /// S7: the vertices on the cycles of the graph as it stands when
    /// nothing is left to settle.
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
    pub left: Left,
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
    /// A target connection of a scheme that waits to learn whether its
    /// target is a type vertex (`Solver::kind_waits`).
    pub for_kind: bool,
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
            left: Left::default(),
        }
    }

    /// `effects` and the vertices that may become type vertices, narrowed
    /// to what was left at the last turn (`Left`). A vertex made since is
    /// bounded by nothing yet, and neither is one it was merged with: a
    /// merged vertex takes what could be recorded on either.
    fn narrowed(&mut self, mut effects: Effects, becoming: HashSet<V>) -> (Effects, HashSet<V>) {
        let made_since = (self.left.made..self.g.made()).map(V);
        let left = self.left.marks.iter().map(|(v, flags)| (*v, *flags));
        let mut bound: HashMap<V, u8> = HashMap::new();
        for (v, flags) in left.chain(made_since.clone().map(|v| (v, can::ANY))) {
            *bound.entry(self.g.find(v)).or_default() |= flags;
        }
        let may_become: HashSet<V> =
            self.left.becoming.iter().copied().chain(made_since).map(|v| self.g.find(v)).collect();
        for (v, hits) in &mut effects {
            let bound = bound[v];
            for (_, flags) in hits.iter_mut() {
                *flags &= bound;
            }
            hits.retain(|(_, flags)| *flags != 0);
        }
        let marks = |v: &V| effects.get(v).into_iter().flatten().fold(0, |all, (_, flags)| all | flags);
        let becoming: HashSet<V> = becoming.into_iter().filter(|v| may_become.contains(v)).collect();
        let marks = bound.keys().map(|v| (*v, marks(v))).collect();
        self.left = Left { marks, becoming: becoming.clone(), made: self.g.made() };
        (effects, becoming)
    }

    pub fn reject<A, B>(&mut self, cause: Cause, at: A, because: B)
    where
        A: IntoIterator<Item = Site>,
        B: IntoIterator<Item = Site>,
    {
        self.rejections.insert(Rejection::new(cause, at, because));
    }

    /// S7: whether `v` is on a cycle of the final graph, and so has no
    /// finite type.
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

    /// "Is it a type vertex" changes one way — a scheme vertex is made one
    /// with a type vertex (S1) — and S9-1 does that along general lower
    /// bounds: to a vertex with no written head it brings each such
    /// vertex below it that is undecided. These are the vertices that has
    /// been, or by a pending connection can be, recorded for: the type
    /// vertices without head or decision, and what they are, or are
    /// being, connected into — and every vertex a pending rule can give a
    /// lower bound or merge otherwise (`effects`): what that brings is not
    /// known before the rule records.
    pub fn may_become_types(&self, effects: &Effects) -> HashSet<V> {
        let open = |v: V| !self.g.is_written(v) && self.g.decision(v).is_none();
        let mut tainted: HashSet<V> =
            self.g.vertices().filter(|v| self.g.kind(*v) == Kind::Type && open(*v)).collect();
        tainted.extend(effects.keys().copied().filter(|v| open(*v) && self.other_recorders(effects, *v).next().is_some()));
        let connections: Vec<(V, V)> = self
            .pending()
            .filter_map(|(_, pending)| match &pending.rule {
                Rule::Connect { arg, param, .. } => Some((self.g.find(*arg), self.g.find(*param))),
                _ => None,
            })
            .collect();
        // B6: a receiver that may be put behind a reference becomes the
        // target of that reference, a type vertex.
        for (_, pending) in self.pending() {
            let Rule::Receiver { name, receiver, args, .. } = &pending.rule else {
                continue;
            };
            let behind = self.candidates(name).iter().any(|sig| {
                sig.params.len() == args.len() + 1
                    && self.sig_head(sig, &sig.params[0]).is_some_and(|head| head.ctor() == Some(&Ctor::Ref))
            });
            if behind && open(*receiver) {
                tainted.insert(self.g.find(*receiver));
            }
        }
        // The result of a call not made yet gets the result of what is
        // called — a type vertex of a signature, or what a body returns.
        // A declared function whose result type writes a head gives it
        // none without one.
        let open_result = |rule: &Rule| match rule {
            Rule::Select { name, .. } | Rule::Receiver { name, .. } => self.candidates(name).iter().any(|sig| {
                self.sig_head(sig, &sig.ret).is_none() || self.shared_signature(sig).is_some()
            }),
            _ => true,
        };
        let results = self.pending().filter(|(_, pending)| open_result(&pending.rule));
        tainted.extend(results.filter_map(|(_, pending)| pending.rule.result()).filter(|v| open(*v)));
        loop {
            let before = tainted.len();
            for v in self.g.vertices().filter(|v| open(*v)).collect::<Vec<_>>() {
                let below = self.g.vertex(v).lowers.iter().any(|edge| tainted.contains(&self.g.find(edge.other)));
                let coming = connections.iter().any(|(arg, param)| *param == v && tainted.contains(arg));
                if below || coming {
                    tainted.insert(v);
                }
            }
            if tainted.len() == before {
                return tainted;
            }
        }
    }

    /// The pending rules that can give `v` a lower bound or merge it, other
    /// than as `may_become_types` follows them itself: a target connection
    /// to `v`, which brings its argument, and the call `v` is the result
    /// of.
    fn other_recorders<'s>(&'s self, effects: &'s Effects, v: V) -> impl Iterator<Item = usize> + 's {
        let v = self.g.find(v);
        let followed = move |rule: usize| match self.rules[rule].as_ref().map(|p| &p.rule) {
            Some(Rule::Connect { param, .. }) => self.g.find(*param) == v,
            Some(other) => other.result().is_some_and(|result| self.g.find(result) == v),
            None => true,
        };
        self.recorders(effects, v, can::LOWER | can::MERGE).filter(move |rule| !followed(*rule))
    }

    /// P1-1 reads whether the target of a connection is a type vertex. A
    /// scheme is connected to a scheme vertex once that can no longer
    /// change (G2): once the type vertices S9-1 may make it one with are
    /// decided, and the rules that can bring one below it have recorded.
    fn kind_waits(&self, id: usize, effects: &Effects, tainted: &HashSet<V>) -> Vec<Node> {
        let Some(Rule::Connect { arg, param, .. }) = self.rules[id].as_ref().map(|p| &p.rule) else {
            return Vec::new();
        };
        let (arg, param) = (self.g.find(*arg), self.g.find(*param));
        let scheme_to_scheme = self.g.kind(param) == Kind::Scheme
            && !self.g.is_written(param)
            && self.g.kind(arg) == Kind::Scheme
            && match self.g.written_head(arg) {
                Some(head) => head.closures().is_some(),
                None => self.ctor_may_be_scheme(arg),
            };
        if !scheme_to_scheme {
            return Vec::new();
        }
        // The undecided vertices below the target, through general lower
        // bounds.
        let mut below = HashSet::from([param]);
        let mut work = vec![param];
        while let Some(at) = work.pop() {
            for edge in &self.g.vertex(at).lowers {
                let lower = self.g.find(edge.other);
                if tainted.contains(&lower) && below.insert(lower) {
                    work.push(lower);
                }
            }
        }
        let types = below
            .iter()
            .filter(|v| self.g.kind(**v) == Kind::Type && **v != arg)
            .map(|v| Node::Dec(*v));
        let coming = self.pending().filter_map(|(other, pending)| match &pending.rule {
            Rule::Connect { arg: from, param: to, .. }
                if other != id && below.contains(&self.g.find(*to)) && tainted.contains(&self.g.find(*from)) =>
            {
                Some(Node::Rule(other))
            }
            _ => None,
        });
        let calls = self.pending().filter_map(|(other, pending)| {
            let result = pending.rule.result()?;
            below.contains(&self.g.find(result)).then_some(Node::Rule(other))
        });
        let others = below.iter().flat_map(|v| self.other_recorders(effects, *v)).filter(|other| *other != id);
        types.chain(coming).chain(calls).chain(others.map(Node::Rule)).collect()
    }

    fn connection_target(&self, id: usize) -> Option<V> {
        match self.rules[id].as_ref().map(|p| &p.rule) {
            Some(Rule::Connect { param, .. }) => Some(*param),
            _ => None,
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

    /// S5-3. The rules are dependencies also where the class has a source
    /// already: one more source would make the constructor a conflict
    /// (S3-1), and G2 lets it be read once.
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
            // A target connection that may bring another class into this
            // one brings the constructor of that class: whether that is
            // one, and which, is settled before this is read.
            for rule in self.recorders(effects, member, can::CLASS) {
                let Some(Rule::Connect { arg, .. }) = self.rules[rule].as_ref().map(|p| &p.rule) else {
                    continue;
                };
                if self.g.class_of(*arg) != class && self.g.ctor(*arg).is_none() {
                    deps.push((Node::Ctor(self.g.class_of(*arg)), DepKind::CanRecord));
                }
            }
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
        let data = self.g.vertex(v);
        let bottom = |a: V| self.g.find(a) == v || self.g.decision(a).and_then(Decision::head) == Some(&Head::Bottom);
        data.written.is_empty() && data.lowers.iter().map(|e| e.other).chain(data.as_operands.iter().copied()).all(bottom)
    }

    /// S7, for a vertex whose dependencies are settled: whether a vertex
    /// it is a child of, at any depth, is among those its head comes from,
    /// through any number of height-preserving edges. Then the vertex is
    /// on a cycle with a child edge, and has no finite type.
    ///
    /// Both sets are what they will stay (G2). No lower bound comes to a
    /// vertex once it is decided (S5-1), and the vertices its head comes
    /// from were decided before it, so the edges that lead to it are all
    /// there. A vertex gets a parent that was there before only by a
    /// merge — its own or that of a vertex above it — and a rule that
    /// can still merge one of them is waited for (S5-1(a), S5-2).
    fn contains_itself(&self, v: V) -> bool {
        let v = self.g.find(v);
        let mut above = HashSet::new();
        let mut work: Vec<V> = self.g.vertex(v).parents.iter().map(|p| self.g.find(*p)).collect();
        while let Some(at) = work.pop() {
            if above.insert(at) {
                work.extend(self.g.vertex(at).parents.iter().map(|p| self.g.find(*p)));
            }
        }
        let mut seen = HashSet::from([v]);
        let mut work = vec![v];
        while let Some(at) = work.pop() {
            if above.contains(&at) {
                return true;
            }
            work.extend(self.propagates_into(at).into_iter().filter(|from| seen.insert(*from)));
        }
        false
    }

    /// S6. Every dependency of `v` is settled.
    fn decide(&mut self, v: V) {
        let v = self.g.find(v);
        // S7: the cycle is rejected where the solve ends, with everything
        // on it; a vertex that contains itself has no head to take (S4).
        if self.contains_itself(v) {
            self.g.decide(v, Decision::Rejected);
            self.count(Node::Dec(v));
            return;
        }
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
                self.g.merge(child, declared);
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

    /// S9-1, EXPERIMENT: components of decisions that wait for one another
    /// as bounds alone, merged as soon as they are there.
    fn merge_bounds(&mut self, effects: &Effects) -> bool {
        let vertices: Vec<V> = self.g.vertices().filter(|v| self.g.decision(*v).is_none()).collect();
        let index: HashMap<V, usize> = vertices.iter().enumerate().map(|(i, v)| (*v, i)).collect();
        let mut successors = vec![Vec::new(); vertices.len()];
        for (i, v) in vertices.iter().enumerate() {
            let data = self.g.vertex(*v);
            for edge in &data.lowers {
                if let Some(j) = index.get(&self.g.find(edge.other)).filter(|j| **j != i) {
                    successors[i].push(*j);
                }
            }
            if data.written.is_empty() && self.lowers_are_bottom(effects, *v) {
                for edge in &data.uppers {
                    let upper = self.g.find(edge.other);
                    if let Some(j) = index.get(&upper).filter(|j| **j != i && !self.g.is_written(upper)) {
                        successors[i].push(*j);
                    }
                }
            }
        }
        let mut merged = false;
        for component in crate::quotient::components(&successors) {
            if component.len() < 2 {
                continue;
            }
            for other in &component[1..] {
                self.g.merge(vertices[component[0]], vertices[*other]);
            }
            merged = true;
        }
        merged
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
        self.rejections = self
            .rejections
            .iter()
            .map(|r| Rejection { cause: r.cause, at: named(&r.at), because: named(&r.because) })
            .collect();
    }

    /// Takes steps until nothing is left to settle. Each turn takes one
    /// step among those whose dependencies are settled (G3: which one is
    /// the schedule's to pick); when there is none, the strongly connected
    /// components of the dependency graph are judged (S9).
    ///
    /// G1: every turn uses up something that is used once — a `Once` of a
    /// vertex is filled, a pending rule stops being pending, or vertices
    /// become one. What a turn adds is bounded by what it used: S8 adds
    /// relations between children of two vertices decided to heads, and
    /// along a cycle comes to a vertex that contains itself, which is
    /// decided to none (S7, `contains_itself`); an instantiation adds one copy of a body and is not
    /// repeated for a closure already being placed (P5) or for the same
    /// `Fn` upper bound (P1-2); a requirement is checked once (P10).
    pub fn run(&mut self) {
        loop {
            self.absorb_faults();
            let (effects, tainted) = self.effects();
            let (effects, tainted) = self.narrowed(effects, tainted);
            if self.merge_bounds(&effects) {
                self.left = Left::default();
                continue;
            }
            let mut steps = Vec::new();
            let mut blocked: HashMap<usize, Blocked> = HashMap::new();
            let mut missing = Vec::new();
            let ids: Vec<usize> = self.pending().map(|(i, _)| i).collect();

            for id in ids {
                if let Some(target) = self.connection_target(id).filter(|_| false) {
                    // G2: which relation a target connection records is
                    // not taken back, so whether the target has a written
                    // head is read once no pending rule can still merge it
                    // with a vertex that has one.
                    let mut waits: Vec<Node> = self
                        .recorders(&effects, target, can::MERGE)
                        .filter(|other| *other != id)
                        .map(Node::Rule)
                        .collect();
                    if !waits.is_empty() {
                        // It waits as well for what it reads where the
                        // target gets no written head: the constructor
                        // of its argument (P1-1).
                        let reader = Reader::new(&self.g, true);
                        let _ = self.evaluate(id, &reader);
                        missing.extend(reader.missing.take());
                        let read = reader.blocked.take();
                        waits.extend(read.iter().map(|p| self.node_of(p)));
                        blocked.insert(id, Blocked { on: waits, read, for_kind: false });
                        continue;
                    }
                    let waits = self.kind_waits(id, &effects, &tainted);
                    if !waits.is_empty() {
                        blocked.insert(id, Blocked { on: waits, read: Vec::new(), for_kind: true });
                        continue;
                    }
                }
                let reader = Reader::new(&self.g, true);
                let eval = self.evaluate(id, &reader);
                missing.extend(reader.missing.take());
                // The same of every vertex a rule read as having no written
                // head: it is read so once no pending rule can still merge
                // it with a vertex that has one.
                let mut unwritten = reader.unwritten.take();
                unwritten.sort();
                unwritten.dedup();
                let merging: BTreeSet<usize> = unwritten
                    .iter()
                    .flat_map(|v| self.recorders(&effects, *v, can::MERGE))
                    .filter(|other| *other != id)
                    .filter(|_| false)
                    .collect();
                match eval {
                    Eval::Blocked => {
                        let read = reader.blocked.take();
                        let on = read.iter().map(|p| self.node_of(p)).chain(merging.into_iter().map(Node::Rule)).collect();
                        blocked.insert(id, Blocked { on, read, for_kind: false });
                    }
                    _ if !merging.is_empty() => {
                        let read = reader.blocked.take();
                        let on = merging.into_iter().map(Node::Rule).collect();
                        blocked.insert(id, Blocked { on, read, for_kind: false });
                    }
                    eval => steps.push(Step::Rule(id, eval)),
                }
            }
            if !missing.is_empty() {
                for (parent, position) in missing {
                    self.g.child(parent, position);
                }
                continue;
            }
            let vertices: Vec<V> = self.g.vertices().collect();
            let mut classes = BTreeSet::new();
            for v in &vertices {
                let class = self.g.class_of(*v);
                if self.g.ctor(*v).is_none() && classes.insert(class) && self.ctor_deps(&effects, class).is_empty() {
                    steps.push(Step::NoCtor(class));
                }
                if self.g.decision(*v).is_none() {
                    if self.decision_deps(&effects, &blocked, *v).is_empty() {
                        steps.push(Step::Decide(*v));
                    }
                } else if self.g.vertex(*v).full.get().is_none() && self.full_deps(*v).is_empty() {
                    steps.push(Step::Full(*v));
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
            let unsettled = vertices.iter().any(|v| {
                self.g.decision(*v).is_none() || self.g.ctor(*v).is_none() || self.g.vertex(*v).full.get().is_none()
            });
            if !unsettled && blocked.is_empty() {
                self.reject_cycles();
                self.reject_unmet();
                self.name_rejections();
                return;
            }
            self.judge_components(&effects, &blocked);
            // S9 judges on the graph as the stall left it, and what it
            // records there — a merge, a head — is what the rules go on
            // from: what they can record is bounded anew.
            self.left = Left::default();
        }
    }
}

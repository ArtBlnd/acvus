//! Dimension 2, §4.1: vertices, the relations between them, and the two
//! quotients (S1 vertex equivalence, S2-1 lower-bound classes).
//!
//! Signature: `new_vertex`, `write_head`, `register_domain`, `child`,
//! `set_child`, `record_lower`, `record_param_upper`, `record_as`, `merge`,
//! `decide`, `settle_full`, `settle_no_ctor`.
//! Axioms (G2): every operation adds; nothing recorded is removed; a
//! decision is stored in a `Once`, and so is the constructor of a vertex:
//! `settle_ctor` gives it to the members of a class that have none yet,
//! once the caller has established that nothing can add a source.

use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::cycle::Components;
use crate::once::Once;
use crate::order::{Ctor, Domain, Head, Position, ScopeId, Scopes};
use crate::trace::Event;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct V(pub u32);

/// An equivalence class of vertices as it was when the handle was taken
/// (`Graph::class`): its representative and the generation of that class.
///
/// A vertex number names a place of the text and is good for ever; what
/// class it is in changes when vertices are made one. A handle is what
/// may be kept of a class — as a key, or to come back to — and it is good
/// only while the class is the one it was taken of: a class that has been
/// made one with another since is another class, and the handle is stale.
/// Using a stale handle stops the solve (`Graph::vertex_of`); it is never
/// silently read as some other class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Class {
    rep: V,
    generation: u32,
}

/// A lower-bound class (S2-1, S3) as it was when the handle was taken
/// (`Graph::family`): good while no other lower-bound class has been made
/// one with it, and stopping the solve when used after (`Graph::family_vertex`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Family {
    rep: V,
    generation: u32,
}

/// The piece of program text a vertex or relation came from.
pub type Site = Rc<str>;

const NAME_OPEN: char = '\u{1}';
const NAME_CLOSE: char = '\u{2}';

/// §1.2: whether the place demands a type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Type,
    Scheme,
}

/// S6: the stage that decided a vertex.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    Written,
    Lower,
    Upper,
    Default,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Decision {
    Head(Head, Stage),
    Rejected,
}

impl Decision {
    pub fn head(&self) -> Option<&Head> {
        match self {
            Decision::Head(head, _) => Some(head),
            Decision::Rejected => None,
        }
    }
}

/// S3: the constructor of a lower-bound class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClassCtor {
    Has(Ctor),
    Absent,
    Conflict,
}

#[derive(Clone, Debug)]
pub struct Edge {
    pub other: V,
    pub site: Site,
}

#[derive(Clone, Debug)]
pub struct Vertex {
    pub kind: Kind,
    pub scope: ScopeId,
    pub sites: BTreeSet<Site>,
    pub written: Vec<(Head, Site)>,
    pub domains: Vec<(Domain, Site)>,
    pub children: BTreeMap<Position, V>,
    pub parents: Vec<V>,
    pub lowers: Vec<Edge>,
    pub uppers: Vec<Edge>,
    pub param_uppers: Vec<Edge>,
    pub as_operands: Vec<V>,
    /// S1 with a vertex that had its decision already: this vertex is the
    /// same as each of these. A decided vertex does not change (G2), so
    /// the two are not made one record; the decision of this vertex is the
    /// head of theirs, or a rejection (`Solver::decide`).
    pub same_as: Vec<Edge>,
    /// B7: the heads the candidates of a call not selected yet write
    /// where this vertex stands as an argument, one set for each such
    /// call — the upper bounds the vertex will have one of from each.
    pub offered: Vec<(usize, Vec<(Head, Site)>)>,
    pub decision: Once<Decision>,
    pub full: Once<bool>,
    /// S3: the constructor of the vertex's class, as it was when settled.
    pub ctor: Once<ClassCtor>,
}

/// What a recording operation found broken in the vertex it touched (R1:
/// reported where the rule failed).
#[derive(Clone, Debug)]
pub enum Fault {
    EmptyDomain(V),
}

/// S7: an edge along which a head goes on at the same height — a general
/// lower bound, an `as _` edge — or the edge from a child vertex to the
/// vertex it is a child of.
#[derive(Clone, Debug)]
pub struct Flow {
    pub from: V,
    pub child: bool,
    pub site: Site,
}

#[derive(Debug, Default)]
pub struct Graph {
    pub scopes: Scopes,
    /// S7: the strongly connected components of the edges of `Flow`, kept
    /// as the relations are recorded. Relations are only added and
    /// vertices only made one (G2), so a component only grows.
    pub flow: Components<Flow>,
    /// The parameter upper bounds whose edge is in `flow`.
    upper_flow: BTreeSet<(u32, u32)>,
    same: Vec<u32>,
    /// Per vertex: how many times the class it represents has changed —
    /// taken in another, or taken another in.
    generation: Vec<u32>,
    /// How many times two vertices, or two lower-bound classes, were made
    /// one.
    unions: u64,
    /// Per vertex: how many times the lower-bound class it represents has
    /// changed.
    family_generation: Vec<u32>,
    class: Vec<u32>,
    data: Vec<Option<Vertex>>,
    /// What the sources of each class give so far (S3-1, S3-2).
    class_ctor: Vec<Option<ClassCtor>>,
    /// §1.2, "the text or a declaration wrote the head of the vertex
    /// itself": the head written on each vertex as it was made, whatever
    /// it was merged with since, and the children placed below it.
    own: Vec<(Option<Head>, BTreeMap<Position, V>)>,
    /// The vertices the text itself wrote two heads on that differ: S6
    /// rejects each, whatever else comes to it.
    own_clash: Vec<bool>,
    faults: Vec<Fault>,
    /// The piece of text each vertex was made for.
    origin: Vec<Site>,
    /// What the solve does, in order, where a trace was asked for
    /// (`trace`). The solver reads none of it.
    pub trace: Option<Vec<Event>>,
}

impl Graph {
    pub fn new(scopes: Scopes) -> Self {
        Self { scopes, ..Self::default() }
    }

    /// Adds to the trace, where one is kept.
    pub fn log<F>(&mut self, event: F)
    where
        F: FnOnce() -> Event,
    {
        if let Some(trace) = &mut self.trace {
            trace.push(event());
        }
    }

    /// The text `v` itself was made for, whatever it was merged with.
    pub fn own_name(&self, v: V) -> String {
        self.own_text_within(&self.origin[v.0 as usize], &mut vec![v])
    }

    /// `text` with each reference to a vertex written as that vertex's own
    /// name.
    pub fn own_text(&self, text: &str) -> String {
        self.own_text_within(text, &mut Vec::new())
    }

    fn own_text_within(&self, text: &str, naming: &mut Vec<V>) -> String {
        let mut out = String::new();
        let mut rest = text;
        while let Some((before, after)) = rest.split_once(NAME_OPEN) {
            let (id, after) = after.split_once(NAME_CLOSE).expect("a name reference is closed");
            let v = V(id.parse().expect("a name reference holds a vertex"));
            out.push_str(before);
            if naming.contains(&v) {
                out.push('\u{2026}');
            } else {
                naming.push(v);
                out.push_str(&self.own_text_within(&self.origin[v.0 as usize], naming));
                naming.pop();
            }
            rest = after;
        }
        out + rest
    }

    /// The generation of the classes as a whole: it moves whenever two
    /// vertices are made one. What was computed over the classes of one
    /// generation — a map keyed by them, a list of them — is of no use in
    /// the next.
    pub fn generation(&self) -> u64 {
        self.unions
    }

    /// The class `v` is in, as it is now.
    pub fn class(&self, v: V) -> Class {
        let rep = self.find(v);
        Class { rep, generation: self.generation[rep.0 as usize] }
    }

    /// Whether the handle is of a class that is still as it was.
    pub fn is_current(&self, class: Class) -> bool {
        self.find(class.rep) == class.rep && self.generation[class.rep.0 as usize] == class.generation
    }

    /// The representative vertex of a class. A stale handle stops the
    /// solve: what was kept of the class is of a class there no longer is.
    pub fn vertex_of(&self, class: Class) -> V {
        assert!(
            self.is_current(class),
            "a stale class handle: {} was generation {} and is generation {} of {}",
            self.own_name(class.rep),
            class.generation,
            self.generation[self.find(class.rep).0 as usize],
            self.own_name(self.find(class.rep)),
        );
        class.rep
    }

    pub fn find(&self, v: V) -> V {
        let mut at = v.0;
        while self.same[at as usize] != at {
            at = self.same[at as usize];
        }
        V(at)
    }

    /// The lower-bound class `v` is in, as it is now.
    pub fn family(&self, v: V) -> Family {
        let rep = self.class_of(v);
        Family { rep, generation: self.family_generation[rep.0 as usize] }
    }

    /// A vertex that stands for the lower-bound class. A stale handle
    /// stops the solve.
    pub fn family_vertex(&self, family: Family) -> V {
        let current = self.class_of(family.rep) == family.rep
            && self.family_generation[family.rep.0 as usize] == family.generation;
        assert!(current, "a stale lower-bound class handle: of {}", self.own_name(family.rep));
        family.rep
    }

    pub fn class_of(&self, v: V) -> V {
        let mut at = self.find(v).0;
        while self.class[at as usize] != at {
            at = self.class[at as usize];
        }
        V(at)
    }

    pub fn vertex(&self, v: V) -> &Vertex {
        self.data[self.find(v).0 as usize].as_ref().expect("a representative holds its data")
    }

    fn vertex_mut(&mut self, v: V) -> &mut Vertex {
        let root = self.find(v);
        self.data[root.0 as usize].as_mut().expect("a representative holds its data")
    }

    /// How many vertices were ever made; the next one is `V` of this.
    pub fn made(&self) -> u32 {
        self.data.len() as u32
    }

    pub fn vertices(&self) -> impl Iterator<Item = V> + '_ {
        (0..self.data.len() as u32).filter(|i| self.data[*i as usize].is_some()).map(V)
    }

    pub fn class_members(&self, class: V) -> Vec<V> {
        let class = self.class_of(class);
        self.vertices().filter(|v| self.class_of(*v) == class).collect()
    }

    pub fn take_faults(&mut self) -> Vec<Fault> {
        std::mem::take(&mut self.faults)
    }

    pub fn new_vertex(&mut self, kind: Kind, scope: ScopeId, site: Site) -> V {
        let id = self.data.len() as u32;
        self.same.push(id);
        self.generation.push(0);
        self.family_generation.push(0);
        self.class.push(id);
        self.class_ctor.push(None);
        let node = self.flow.node();
        debug_assert_eq!(node, id);
        self.own.push((None, BTreeMap::new()));
        self.own_clash.push(false);
        self.origin.push(site.clone());
        self.log(|| Event::Vertex { v: V(id), kind });
        self.data.push(Some(Vertex {
            kind,
            scope,
            sites: BTreeSet::from([site]),
            written: Vec::new(),
            domains: Vec::new(),
            children: BTreeMap::new(),
            parents: Vec::new(),
            lowers: Vec::new(),
            uppers: Vec::new(),
            param_uppers: Vec::new(),
            as_operands: Vec::new(),
            same_as: Vec::new(),
            offered: Vec::new(),
            decision: Once::new(),
            full: Once::new(),
            ctor: Once::new(),
        }));
        V(id)
    }

    // ---- S3: the constructor of a class -------------------------------

    /// S3: the constructor of the class of `v`, once settled.
    pub fn ctor(&self, v: V) -> Option<&ClassCtor> {
        self.vertex(v).ctor.get()
    }

    /// Whether the class has a source of constructor already (S3-1, S3-2).
    pub fn has_ctor_source(&self, v: V) -> bool {
        self.class_ctor[self.class_of(v).0 as usize].is_some()
    }

    /// S3-1/S3-2: one more source of constructor for the class of `v`.
    pub fn add_ctor_source(&mut self, v: V, ctor: Ctor) {
        let class = self.class_of(v).0 as usize;
        let next = match self.class_ctor[class].take() {
            None | Some(ClassCtor::Absent) => ClassCtor::Has(ctor.clone()),
            Some(ClassCtor::Has(old)) if old == ctor => ClassCtor::Has(old),
            Some(_) => ClassCtor::Conflict,
        };
        let settled = self.vertex(v).ctor.get().cloned();
        self.log(|| Event::Source { v, ctor, class: next.clone(), settled });
        self.class_ctor[class] = Some(next);
    }

    /// S3-1, S3-2: a class that has a source of constructor has its
    /// constructor — the one, or a conflict of two. S5-3 has it depend on
    /// something only while it has no source, so it is settled where the
    /// source is, not where a rule first reads it, and each vertex keeps
    /// what it was given (G2). It is called between steps, and when the
    /// relations a body's text says together have all been recorded: the
    /// sources those bring count as one arrival.
    pub fn settle_sourced(&mut self) {
        for v in self.vertices().collect::<Vec<_>>() {
            if self.vertex(v).ctor.get().is_some() {
                continue;
            }
            let Some(value) = self.class_ctor[self.class_of(v).0 as usize].clone() else {
                continue;
            };
            self.log(|| Event::Ctor { v, value: value.clone() });
            let _ = self.vertex_mut(v).ctor.set(value);
        }
    }

    /// S3-3: the constructor of a class without a source is `Absent`. The
    /// caller has established that nothing can still add a source.
    pub fn settle_ctor(&mut self, v: V) {
        let class = self.class_of(v);
        let value = self.class_ctor[class.0 as usize].clone().unwrap_or(ClassCtor::Absent);
        self.give_ctor(class, value);
    }

    /// S4: a failed dependency is absorbed as a conflict of the class.
    pub fn fail_ctor(&mut self, v: V) {
        let class = self.class_of(v);
        self.class_ctor[class.0 as usize] = Some(ClassCtor::Conflict);
        self.give_ctor(class, ClassCtor::Conflict);
    }

    fn give_ctor(&mut self, class: V, value: ClassCtor) {
        for member in self.class_members(class) {
            // G2: a member that has its constructor keeps it.
            if self.vertex_mut(member).ctor.set(value.clone()).is_ok() {
                self.log(|| Event::Ctor { v: member, value: value.clone() });
            }
        }
    }

    fn union_classes(&mut self, a: V, b: V) {
        let (a, b) = (self.class_of(a), self.class_of(b));
        if a == b {
            return;
        }
        self.family_generation[a.0 as usize] += 1;
        self.family_generation[b.0 as usize] += 1;
        self.unions += 1;
        let (left, right) = (self.class_ctor[a.0 as usize].clone(), self.class_ctor[b.0 as usize].clone());
        if left.is_some() || right.is_some() {
            let settled = [a, b].map(|class| self.vertex(class).ctor.get().cloned());
            self.log(|| Event::Classes { a, b, sources: [left, right], settled });
        }
        let merged = match (self.class_ctor[a.0 as usize].take(), self.class_ctor[b.0 as usize].take())
        {
            (None, other) | (other, None) => other,
            (Some(ClassCtor::Absent), other) | (other, Some(ClassCtor::Absent)) => other,
            (Some(ClassCtor::Has(x)), Some(ClassCtor::Has(y))) if x == y => Some(ClassCtor::Has(x)),
            _ => Some(ClassCtor::Conflict),
        };
        self.class[b.0 as usize] = a.0;
        self.class_ctor[a.0 as usize] = merged;
    }

    // ---- recording ----------------------------------------------------

    /// G2: a decision is taken once every relation it is read from has
    /// been recorded (S5-1). A lower bound, a written head, a domain or an
    /// `as _` operand that comes to a decided vertex is one the
    /// dependencies did not hold.
    fn assert_undecided(&mut self, v: V, what: &'static str) {
        let Some(decision) = self.vertex(v).decision.get().cloned() else {
            return;
        };
        let read = matches!(decision, Decision::Head(..));
        self.late(what, v, decision, read);
    }

    /// A relation a decision is read from comes to a vertex that has its
    /// decision. Of a vertex decided to a head that breaks G2: the trace,
    /// where one is kept, shows it as it happened; otherwise the solve
    /// stops. Of a rejected vertex it changes nothing, and is only noted.
    fn late(&mut self, what: &'static str, v: V, decision: Decision, breaks: bool) {
        if self.trace.is_some() {
            self.log(|| Event::Late { what, on: v, decision, breaks });
            return;
        }
        assert!(!breaks, "G2: {what} recorded on the decided vertex {}", self.site(v));
    }

    /// G2: an upper bound is read by stages 2 and 3 only (S6).
    fn assert_reads_no_upper(&mut self, v: V, what: &'static str) {
        match self.vertex(v).decision.get().cloned() {
            Some(decision @ Decision::Head(_, Stage::Upper | Stage::Default)) => self.late(what, v, decision, true),
            Some(Decision::Rejected) => self.late(what, v, Decision::Rejected, false),
            _ => {}
        }
    }

    /// §1.2: the head is written on `v`. The child vertices at its
    /// positions are there from now on (§1.1) — the ones placed before, or
    /// new ones — so that what is written below `v` can be read, and
    /// recorded on, before `v` is decided.
    pub fn write_head(&mut self, v: V, head: Head, site: Site) {
        self.assert_undecided(v, "a written head");
        self.log(|| Event::Head { v, head: head.clone() });
        let own = self.own[v.0 as usize].0.get_or_insert_with(|| head.clone());
        if *own != head {
            self.own_clash[v.0 as usize] = true;
        }
        if let Some(ctor) = head.ctor() {
            self.add_ctor_source(v, ctor.clone());
        }
        for position in head.eager_positions() {
            self.child(v, position);
        }
        // Kept in one order whatever the order of writing: which of two
        // heads that differ is met first is not for the order to say (G3).
        let written = &mut self.vertex_mut(v).written;
        if !written.iter().any(|(h, s)| *h == head && *s == site) {
            written.push((head, site));
            written.sort();
        }
    }

    pub fn register_domain(&mut self, v: V, domain: Domain, site: Site) {
        self.assert_undecided(v, "a domain");
        self.log(|| Event::Domain { v, domain: domain.clone() });
        self.vertex_mut(v).domains.push((domain, site));
        self.check_domain(v);
    }

    /// §1.2: the child vertex of `parent` at a position: the one the
    /// vertex itself was given or, on first use, a new one — which is one
    /// vertex with the child any vertex merged with `parent` has there
    /// (S1), and has no head of its own. A child at a brand position
    /// carries the domain of its scope (T5).
    pub fn child(&mut self, parent: V, position: Position) -> V {
        if let Some(own) = self.own_child(parent, &position) {
            return own;
        }
        let scope = self.vertex(parent).scope;
        let site = Site::from(format!("{}.{position:?}", self.site(parent)));
        let child = self.new_vertex(Kind::Type, scope, site.clone());
        match self.vertex(parent).children.get(&position).copied() {
            Some(there) => {
                self.own[parent.0 as usize].1.insert(position, child);
                self.merge(there, child);
            }
            None => self.attach(parent, position, child, site),
        }
        child
    }

    /// Places an existing vertex at a child position (S1 if one is there).
    pub fn set_child(&mut self, parent: V, position: Position, child: V) {
        self.own[parent.0 as usize].1.entry(position.clone()).or_insert(child);
        if let Some(old) = self.vertex(parent).children.get(&position).copied() {
            self.merge(old, child);
            return;
        }
        let site = self.vertex(child).sites.iter().next().cloned().unwrap_or_else(|| "?".into());
        self.attach(parent, position, child, site);
    }

    fn attach(&mut self, parent: V, position: Position, child: V, site: Site) {
        self.log(|| Event::Child { parent, position: position.clone(), child });
        self.flow.edge(child.0, parent.0, Flow { from: child, child: true, site: self.site(child) });
        self.own[parent.0 as usize].1.entry(position.clone()).or_insert(child);
        let (parent, child) = (self.find(parent), self.find(child));
        let scope = self.vertex(parent).scope;
        let is_brand = matches!(position, Position::BrandParam(_));
        self.vertex_mut(parent).children.insert(position, child);
        self.vertex_mut(child).parents.push(parent);
        if is_brand {
            self.register_domain(child, Domain::Brand(scope), site);
        }
        self.pair_as(parent);
    }

    /// B4: at every depth the result of `as _` has a vertex of its own,
    /// fed by the operand's vertex at the same depth: once the operand is
    /// decided to a head, at each position of that head.
    pub fn pair_as(&mut self, result: V) {
        let result = self.find(result);
        let operands = self.vertex(result).as_operands.clone();
        for operand in operands {
            let Some(Decision::Head(head, _)) = self.decision(operand).cloned() else {
                continue;
            };
            // "At every depth": the result has a vertex at each position
            // the operand's head has, whatever the result itself comes to.
            let eager = head.eager_positions();
            for position in head.positions() {
                // A payload nothing has come to is the declared type on
                // both sides (T3): there is nothing to pair.
                if !eager.contains(&position) && self.existing_child(operand, &position).is_none() {
                    continue;
                }
                let from = self.child(operand, position.clone());
                let child = self.child(result, position);
                let paired = self.vertex(child).as_operands.iter().any(|i| self.find(*i) == self.find(from));
                if !paired {
                    self.record_as(from, child);
                }
            }
        }
    }

    /// S7: the edge from a parameter upper bound `p` to `a`, a vertex whose
    /// lower bounds give no head — one that takes its head from `p`. It is
    /// recorded where that is established of `a`, and is there from then on.
    pub fn record_upper_flow(&mut self, p: V, a: V, site: Site) -> bool {
        let new = self.upper_flow.insert((p.0, a.0));
        if new {
            self.flow.edge(p.0, a.0, Flow { from: p, child: false, site });
        }
        new
    }

    /// S7: the knot `v` is in, if it is in one — the vertices of its
    /// component of `flow`, where that holds a child edge. Such a
    /// component cannot be a point: a vertex of it would hold itself, so
    /// none of them has a finite type.
    pub fn knot(&self, v: V) -> Option<Vec<V>> {
        let v = self.find(v);
        if !self.flow.inside(v.0).iter().any(|edge| edge.child) {
            return None;
        }
        let members: BTreeSet<V> = self.flow.members(v.0).iter().map(|n| self.find(V(*n))).collect();
        Some(members.into_iter().collect())
    }

    /// S2: `a` is a general lower bound of `b`. The two are of one
    /// lower-bound class from here on (S2-1); the order of their decisions
    /// (S2-2) is read where `b` is decided (S6).
    pub fn record_lower(&mut self, a: V, b: V, site: Site) {
        self.log(|| Event::Lower { lower: a, upper: b });
        self.flow.edge(a.0, b.0, Flow { from: a, child: false, site: site.clone() });
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            self.assert_undecided(b, "a lower bound");
            self.assert_reads_no_upper(a, "an upper bound");
        }
        self.vertex_mut(b).lowers.push(Edge { other: a, site: site.clone() });
        // G2: what is decided does not change. `b` is an upper bound that
        // `a` collects only while `a` is still to be decided; of a decided
        // `a` the relation is `b`'s lower bound and nothing of `a`'s.
        if self.decision(a).is_none() {
            self.vertex_mut(a).uppers.push(Edge { other: b, site });
        }
        self.union_classes(a, b);
    }

    /// §1.2, S2: `p` is a parameter upper bound of `a`; the two stay of
    /// two lower-bound classes.
    pub fn record_param_upper(&mut self, a: V, p: V, site: Site) {
        self.log(|| Event::ParamUpper { arg: a, upper: p });
        // An upper bound whose head a call offered `a` before its decision
        // is one the decision read (`record_offer`).
        let offered = self
            .own_head(p)
            .is_some_and(|h| self.vertex(a).offered.iter().any(|(_, heads)| heads.iter().any(|(head, _)| head == h)));
        let p = self.find(p);
        if !offered {
            self.assert_reads_no_upper(a, "a parameter upper bound");
        }
        // G2: what is decided does not change. A decided `a` collects no
        // upper bound: the boundary is checked against its decision (B8-2)
        // by the S8 rule of the relation, and nothing is recorded on `a`.
        if self.decision(a).is_none() {
            self.vertex_mut(a).param_uppers.push(Edge { other: p, site });
        }
    }

    /// S1 where `decided` has its decision and `open` has not: `open` is
    /// the same vertex as `decided`. Nothing is recorded on `decided` (G2);
    /// `open` reads it where it is decided, and the two are of one
    /// lower-bound class and one component of the propagation graph.
    pub fn record_same_as(&mut self, open: V, decided: V, site: Site) {
        self.log(|| Event::Same { a: open, b: decided });
        self.assert_undecided(open, "an equivalence with a decided vertex");
        self.flow.unite(self.find(open).0, self.find(decided).0);
        let decided = self.find(decided);
        self.vertex_mut(open).same_as.push(Edge { other: decided, site });
        self.union_classes(open, decided);
    }

    /// B7: the call `token`, not selected yet, has candidates that write
    /// `heads` where `v` stands as an argument — each head with the
    /// candidate that writes it. They are upper bounds of `v` of which the
    /// selected candidate's will be the one: `v` reads them where it is
    /// decided from its upper bounds (S6).
    pub fn record_offer(&mut self, v: V, token: usize, heads: Vec<(Head, Site)>) {
        self.assert_undecided(v, "an offered upper bound");
        self.vertex_mut(v).offered.push((token, heads));
    }

    /// B4: `result` takes the decision of `operand` as a lower head and as
    /// a source of constructor, and gives nothing back.
    pub fn record_as(&mut self, operand: V, result: V) {
        self.log(|| Event::As { operand, result });
        self.flow.edge(operand.0, result.0, Flow { from: operand, child: false, site: self.site(result) });
        let operand = self.find(operand);
        self.assert_undecided(result, "an `as _` operand");
        self.vertex_mut(result).as_operands.push(operand);
        // S3: an operand decided already is a source at once.
        let decided = self.decision(operand).and_then(Decision::head).and_then(Head::ctor).cloned();
        if let Some(ctor) = decided {
            self.add_ctor_source(result, ctor);
        }
        self.pair_as(result);
    }

    /// S1: the two become one vertex and share everything, children at the
    /// same position included.
    pub fn merge(&mut self, a: V, b: V) {
        let mut work = vec![(a, b)];
        while let Some((a, b)) = work.pop() {
            let (given_a, given_b) = (a, b);
            let (a, b) = (self.find(a), self.find(b));
            if a == b {
                continue;
            }
            self.log(|| Event::Same { a: given_a, b: given_b });
            // Neither class is what it was: the handles of both are stale.
            self.generation[a.0 as usize] += 1;
            self.generation[b.0 as usize] += 1;
            self.unions += 1;
            self.flow.unite(a.0, b.0);
            self.union_classes(a, b);
            let from = self.data[b.0 as usize].take().expect("a representative holds its data");
            self.same[b.0 as usize] = a.0;
            let into = self.data[a.0 as usize].as_mut().expect("a representative holds its data");
            // G2: what is decided does not change. Only vertices without a
            // decision are made one; one that has its decision is left as
            // it is, and the other is the same as it (`record_same_as`).
            // A vertex nothing was recorded on is another name of the
            // one it is made one with (`child`), and changes nothing of it.
            let name_only = |v: &Vertex| {
                v.decision.get().is_none()
                    && v.written.is_empty()
                    && v.domains.is_empty()
                    && v.lowers.is_empty()
                    && v.uppers.is_empty()
                    && v.param_uppers.is_empty()
                    && v.as_operands.is_empty()
                    && v.same_as.is_empty()
                    && v.offered.is_empty()
                    && v.children.is_empty()
                    && v.parents.is_empty()
            };
            let decided = match (into.decision.get(), from.decision.get()) {
                (None, None) => None,
                (Some(decision), None) => (!name_only(&from)).then(|| decision.clone()),
                (None, Some(decision)) => (!name_only(into)).then(|| decision.clone()),
                (Some(decision), Some(_)) => Some(decision.clone()),
            };
            if from.kind == Kind::Type {
                into.kind = Kind::Type;
            }
            if let Some(scope) = self.scopes.join(into.scope, from.scope) {
                into.scope = scope;
            }
            into.sites.extend(from.sites);
            into.written.extend(from.written);
            // One order whatever the order of merging, as in `write_head`.
            into.written.sort();
            into.written.dedup();
            into.domains.extend(from.domains);
            into.parents.extend(from.parents);
            into.lowers.extend(from.lowers);
            into.uppers.extend(from.uppers);
            into.param_uppers.extend(from.param_uppers);
            into.as_operands.extend(from.as_operands);
            into.same_as.extend(from.same_as);
            into.offered.extend(from.offered);
            // G2: a merge gives each vertex the relations of the other.
            if let Some(decision) = from.decision.get().cloned() {
                let _ = into.decision.set(decision);
            }
            if let Some(full) = from.full.get().copied() {
                let _ = into.full.set(full);
            }
            if let Some(ctor) = from.ctor.get().cloned() {
                let _ = into.ctor.set(ctor);
            }
            for (position, child) in from.children {
                match into.children.get(&position) {
                    Some(mine) => work.push((*mine, child)),
                    None => {
                        into.children.insert(position, child);
                    }
                }
            }
            if let Some(decision) = decided {
                self.late("another vertex made one with it,", a, decision, true);
            }
            self.check_domain(a);
            self.pair_as(a);
        }
    }

    /// T5: the domain of a vertex is the intersection of the domains
    /// registered on it, and an empty one is rejected at the vertex.
    fn check_domain(&mut self, v: V) {
        let domains = &self.vertex(v).domains;
        let empty = domains
            .iter()
            .enumerate()
            .any(|(i, (d1, _))| domains[..i].iter().any(|(d2, _)| !d1.meets(d2, &self.scopes)));
        if empty {
            self.faults.push(Fault::EmptyDomain(self.find(v)));
        }
    }

    // ---- S4: settling properties ---------------------------------------

    pub fn decide(&mut self, v: V, decision: Decision) {
        self.log(|| Event::Decided { v, decision: decision.clone() });
        self.vertex_mut(v)
            .decision
            .set(decision)
            .expect("G2: a vertex is decided once");
    }

    pub fn settle_full(&mut self, v: V, ok: bool) {
        self.log(|| Event::Full { v, ok });
        self.vertex_mut(v).full.set(ok).expect("G2: a full decision is settled once");
    }

    // ---- reading ------------------------------------------------------

    pub fn decision(&self, v: V) -> Option<&Decision> {
        self.vertex(v).decision.get()
    }

    /// §1.2: whether the vertex is a type vertex — some place it stands
    /// for demands a type. Merged vertices are one vertex (S1), so this is
    /// asked of the whole vertex and not of the name it is reached by.
    pub fn kind(&self, v: V) -> Kind {
        self.vertex(v).kind
    }

    pub fn is_written(&self, v: V) -> bool {
        !self.vertex(v).written.is_empty()
    }

    pub fn written_head(&self, v: V) -> Option<&Head> {
        self.vertex(v).written.first().map(|(head, _)| head)
    }

    /// §1.2: the head the text or a declaration wrote on this vertex
    /// itself. A vertex without one is a vertex without a written head for
    /// a target connection and for the positions a parameter writes,
    /// whatever it has been made one with: S1 shares written heads for
    /// the decision (S6), and does not make text of what is not text.
    pub fn own_head(&self, v: V) -> Option<&Head> {
        self.own[v.0 as usize].0.as_ref()
    }

    /// S1 where the text itself makes two vertices one — a place and the
    /// type written for it: the two are one vertex, and what the text
    /// wrote on either it wrote on both.
    pub fn same_text(&mut self, a: V, b: V) {
        let mut pairs = vec![(a, b)];
        while let Some((a, b)) = pairs.pop() {
            let (mut x, mut y) = (self.own[a.0 as usize].clone(), self.own[b.0 as usize].clone());
            let clash = self.own_clash[a.0 as usize]
                || self.own_clash[b.0 as usize]
                || matches!((&x.0, &y.0), (Some(one), Some(other)) if one != other);
            self.own_clash[a.0 as usize] = clash;
            self.own_clash[b.0 as usize] = clash;
            x.0 = x.0.or(y.0.clone());
            y.0 = y.0.or(x.0.clone());
            for (position, child) in x.1.clone() {
                match y.1.get(&position) {
                    Some(other) if *other != child => pairs.push((child, *other)),
                    Some(_) => {}
                    None => {
                        y.1.insert(position, child);
                    }
                }
            }
            for (position, child) in y.1.clone() {
                x.1.entry(position).or_insert(child);
            }
            self.own[a.0 as usize] = x;
            self.own[b.0 as usize] = y;
        }
        self.merge(a, b);
    }

    /// Whether the text wrote two heads that differ on the vertex itself.
    /// Such a vertex has no one written head to be read (§1.2), and its
    /// decision is a rejection (S6).
    pub fn own_heads_differ(&self, v: V) -> bool {
        self.own_clash[v.0 as usize]
    }

    /// The child the vertex itself was given at a position.
    pub fn own_child(&self, parent: V, position: &Position) -> Option<V> {
        self.own[parent.0 as usize].1.get(position).copied()
    }

    pub fn existing_child(&self, parent: V, position: &Position) -> Option<V> {
        self.vertex(parent).children.get(position).map(|c| self.find(*c))
    }

    /// T5: whether every registered domain, and the kind of the vertex,
    /// admits the head.
    pub fn admits(&self, v: V, head: &Head) -> bool {
        let data = self.vertex(v);
        let kind_ok = match (data.kind, head.ctor()) {
            (Kind::Type, Some(ctor)) => ctor.is_type(),
            _ => true,
        };
        kind_ok && data.domains.iter().all(|(d, _)| d.admits(head, &self.scopes))
    }

    /// T5: the default head of the domain, `!` where nothing is registered.
    pub fn default_head(&self, v: V) -> Option<Head> {
        let data = self.vertex(v);
        let Some((first, _)) = data.domains.first() else {
            return Some(Head::Bottom);
        };
        let default = first.default_head()?;
        data.domains.iter().all(|(d, _)| d.default_head().is_some()).then_some(default)
    }

    /// A reference to the name of `v`. The name itself is read with
    /// `resolve` once the graph is final: merging adds to a vertex's
    /// names, and a name read earlier would depend on the order (G3).
    pub fn site(&self, v: V) -> Site {
        format!("{NAME_OPEN}{}{NAME_CLOSE}", v.0).into()
    }

    /// The name of a vertex: the pieces of text it and the vertices merged
    /// with it came from, joined by `≡`. `naming` holds the vertices whose
    /// names are being written; a vertex named through its own child (a
    /// cycle of child vertices) is written `…` where it comes round.
    fn name(&self, v: V, naming: &mut Vec<V>) -> String {
        let v = self.find(v);
        if naming.contains(&v) {
            return "\u{2026}".into();
        }
        naming.push(v);
        let mut names: Vec<String> =
            self.vertex(v).sites.iter().map(|site| self.resolve_within(site, naming)).collect();
        naming.pop();
        names.sort();
        names.dedup();
        names.join(" \u{2261} ")
    }

    fn resolve_within(&self, text: &str, naming: &mut Vec<V>) -> String {
        let mut out = String::new();
        let mut rest = text;
        while let Some((before, after)) = rest.split_once(NAME_OPEN) {
            let (id, after) = after.split_once(NAME_CLOSE).expect("a name reference is closed");
            let id = id.parse().expect("a name reference holds a vertex");
            out.push_str(before);
            out.push_str(&self.name(V(id), naming));
            rest = after;
        }
        out + rest
    }

    /// `text` with every reference `site` made replaced by the name.
    pub fn resolve(&self, text: &str) -> Site {
        self.resolve_within(text, &mut Vec::new()).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::order::{RefKind, Scalar};

    fn graph() -> (Graph, ScopeId) {
        let mut scopes = Scopes::default();
        let root = scopes.root();
        (Graph::new(scopes), root)
    }

    fn vertex(g: &mut Graph, scope: ScopeId, name: &str) -> V {
        g.new_vertex(Kind::Scheme, scope, name.into())
    }

    #[test]
    fn merged_vertices_share_heads_bounds_and_children() {
        let (mut g, s) = graph();
        let (a, b, low) = (vertex(&mut g, s, "a"), vertex(&mut g, s, "b"), vertex(&mut g, s, "low"));
        g.write_head(a, Head::reference(RefKind::Mut), "a".into());
        g.record_lower(low, b, "low <= b".into());
        let (ka, kb) = (g.child(a, Position::Target), g.child(b, Position::Target));
        g.merge(a, b);
        assert_eq!(g.find(a), g.find(b));
        assert_eq!(g.find(ka), g.find(kb));
        assert!(g.is_written(b));
        assert_eq!(g.vertex(a).lowers.len(), 1);
    }

    #[test]
    fn a_general_lower_bound_shares_the_class_and_a_parameter_upper_bound_does_not() {
        let (mut g, s) = graph();
        let (a, b, p) = (vertex(&mut g, s, "a"), vertex(&mut g, s, "b"), vertex(&mut g, s, "p"));
        g.record_lower(a, b, "a <= b".into());
        g.record_param_upper(a, p, "a under p".into());
        assert_eq!(g.class_of(a), g.class_of(b));
        assert_ne!(g.class_of(a), g.class_of(p));
    }

    #[test]
    fn a_class_has_the_constructor_its_sources_give_once_settled() {
        let (mut g, s) = graph();
        let (a, b, c) = (vertex(&mut g, s, "a"), vertex(&mut g, s, "b"), vertex(&mut g, s, "c"));
        g.write_head(a, Head::scalar(Scalar::U8), "a".into());
        g.record_lower(a, b, "a <= b".into());
        assert_eq!(g.ctor(b), None);
        g.settle_ctor(b);
        assert_eq!(g.ctor(b), Some(&ClassCtor::Has(Ctor::Scalar(Scalar::U8))));
        // A vertex that joins later is settled on its own; `b` keeps its.
        g.write_head(c, Head::scalar(Scalar::Bool), "c".into());
        g.record_lower(c, b, "c <= b".into());
        g.settle_ctor(c);
        assert_eq!(g.ctor(c), Some(&ClassCtor::Conflict));
        assert_eq!(g.ctor(b), Some(&ClassCtor::Has(Ctor::Scalar(Scalar::U8))));
        let alone = vertex(&mut g, s, "alone");
        g.settle_ctor(alone);
        assert_eq!(g.ctor(alone), Some(&ClassCtor::Absent));
    }

    #[test]
    #[should_panic(expected = "G2")]
    fn a_vertex_is_decided_once() {
        let (mut g, s) = graph();
        let a = vertex(&mut g, s, "a");
        g.decide(a, Decision::Head(Head::Bottom, Stage::Default));
        g.decide(a, Decision::Rejected);
    }
    #[test]
    fn a_class_handle_is_good_until_its_class_is_made_one_with_another() {
        let (mut g, scope) = graph();
        let [a, b, c] = ["a", "b", "c"].map(|name| vertex(&mut g, scope, name));
        let (of_a, of_c) = (g.class(a), g.class(c));
        assert_eq!(g.vertex_of(of_a), a);
        g.merge(a, b);
        // `c` is in the class it was in; `a` is not.
        assert!(g.is_current(of_c));
        assert!(!g.is_current(of_a));
        // Taken again, the handles of `a` and `b` are of one class.
        assert_eq!(g.class(a), g.class(b));
        assert_eq!(g.vertex_of(g.class(a)), g.find(b));
    }

    #[test]
    #[should_panic(expected = "a stale class handle")]
    fn a_stale_class_handle_stops_the_solve() {
        let (mut g, scope) = graph();
        let [a, b] = ["a", "b"].map(|name| vertex(&mut g, scope, name));
        let of_a = g.class(a);
        g.merge(a, b);
        g.vertex_of(of_a);
    }

}

//! §1.2 rules, the recording half: the relations each rule adds once its
//! alternative is settled (G4), target connection, structure propagation
//! (S8), the call boundary (B8), and instantiation (P1–P5).

use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

use crate::ast::{Sig, Ty};
use crate::graph::{Decision, Kind, Site, V};
use crate::ir::{BodyId, Op, Shape, Spec, Tv};
use crate::order::{ClosureId, Ctor, Head, Index, Position, RefKind, ScopeId, Variance};
use crate::reject::Cause;
use crate::rules::{CalleeAlt, Eval, FieldAlt, GradeAlt, Rule, TryAlt};
use crate::solve::{Active, Chain, Closure, Instance, Pending, Requirement, Solver};
use crate::trace::Event;

/// The vertices a signature's type parameters stand for in one
/// instantiation (§1.3).
#[derive(Default)]
pub struct TyEnv {
    vars: HashMap<String, V>,
    generics: Vec<String>,
    /// T6-1: the brands the signature declares (after the `;`); a call
    /// creates a new one for each.
    brands: Vec<String>,
}

impl TyEnv {
    fn of(sig: &Sig) -> TyEnv {
        TyEnv { vars: HashMap::new(), generics: sig.generics.clone(), brands: sig.brands.clone() }
    }
}

type Context<'c> = (&'c Chain, &'c Option<Rc<Requirement>>);

impl Solver<'_> {
    // ---- recording relations -------------------------------------------

    fn spawn(&mut self, rule: Rule, context: Context) {
        let (chain, requirement) = context;
        let (named_call, boundary) = (self.in_named_call, self.boundary);
        let id = self.rules.len();
        self.g.log(|| Event::Pending { id, rule: format!("{rule:?}") });
        let pending = Pending { rule, chain: chain.clone(), requirement: requirement.clone(), named_call, boundary };
        self.rules.push(Some(pending));
    }

    /// S2, and the S8 rule that belongs to the relation.
    fn lower(&mut self, a: V, b: V, site: &Site, context: Context) {
        self.g.record_lower(a, b, site.clone());
        let rule = Rule::Propagate { lower: a, upper: b, site: site.clone(), param: false };
        self.spawn(rule, context);
    }

    pub fn param_upper(&mut self, a: V, p: V, site: &Site, context: Context) {
        self.g.record_param_upper(a, p, site.clone());
        let rule = Rule::Propagate { lower: a, upper: p, site: site.clone(), param: true };
        // R1: where no boundary is being worked below, this is one.
        let outer = self.boundary;
        self.boundary = outer.or(Some((a, p)));
        self.spawn(rule, context);
        self.boundary = outer;
    }

    /// §1.2 target connection. It depends on nothing (B8-1), so it is made
    /// where it arises, as the graph stands. P1-1: whether the target is a
    /// type vertex whose head no text wrote, and whether what is passed to
    /// it is a scheme — the argument's written head or, without one, the
    /// constructor the sources of its class give. `conversions` is true at
    /// the root of a call argument (B8-2).
    pub fn connect(&mut self, a: V, p: V, site: &Site, conversions: bool, context: Context) {
        // P1-1 reads whether what is passed is a scheme. Where that is not
        // settled yet — no text wrote a head on it, it has no domain that
        // rules a scheme out (T5), and its class has no constructor — the
        // connection is a rule that reads it (S5-5).
        let open = self.g.written_head(a).is_none() && self.g.vertex(a).domains.is_empty() && self.g.ctor(a).is_none();
        if self.asks(a, p) && open {
            let rule = Rule::Pass { arg: a, param: p, site: site.clone(), conversions };
            return self.spawn(rule, context);
        }
        for n in self.asked_arities(a, p) {
            self.g.write_head(p, Head::of(Ctor::Fn(n)), site.clone());
        }
        self.connect_now(a, p, site, conversions, context);
    }

    /// P1-1: the heads `Fn` that passing `a` to `p` writes on `p` — one
    /// for each number of parameters of the closures `a` holds, where `p`
    /// is a type vertex whose head no text wrote and `a` holds a scheme.
    /// Schemes of two arities leave two written heads, which S6 rejects at
    /// the vertex.
    fn asked_arities(&self, a: V, p: V) -> BTreeSet<usize> {
        if !self.asks(a, p) {
            return BTreeSet::new();
        }
        let first = match self.g.written_head(a) {
            Some(head) => head.closures().and_then(|set| self.arity(set)),
            None => {
                let scheme = crate::graph::ClassCtor::Has(Ctor::Scheme);
                let is_scheme = self.g.ctor(a) == Some(&scheme);
                self.scheme_arities(a).into_iter().next().filter(|_| is_scheme)
            }
        };
        match first {
            Some(n) => self.scheme_arities(a).into_iter().chain([n]).collect(),
            None => BTreeSet::new(),
        }
    }

    /// Whether a connection reads P1-1: its target is a type vertex whose
    /// head no text wrote, and what is passed is no type vertex.
    fn asks(&self, a: V, p: V) -> bool {
        self.g.kind(p) == Kind::Type && self.g.own_head(p).is_none() && self.g.kind(a) != Kind::Type
    }

    /// The two cases of §1.2, read now.
    fn connect_now(&mut self, a: V, p: V, site: &Site, conversions: bool, context: Context) {
        // §1.2: a target whose head the text or a declaration wrote is a
        // parameter upper bound; any other takes a general lower bound.
        if self.g.own_head(p).is_none() {
            return self.lower(a, p, site, context);
        }
        if conversions {
            self.spawn(Rule::Grade { arg: a, param: p, site: site.clone(), root: true }, context);
        } else {
            self.param_upper(a, p, site, context);
        }
    }

    // ---- building vertices ---------------------------------------------

    fn written_vertex(&mut self, head: Head, children: Vec<(Position, V)>, scope: ScopeId, site: &Site) -> V {
        let v = self.g.new_vertex(Kind::Type, scope, site.clone());
        for (position, child) in children {
            self.g.set_child(v, position, child);
        }
        self.g.write_head(v, head.clone(), site.clone());
        self.declared_payloads(v, &head);
        v
    }

    /// A decided type as vertices with written heads.
    fn vertex_of(&mut self, term: &crate::assign::Term, scope: ScopeId, site: &Site) -> V {
        use crate::assign::Term;
        match term {
            Term::Node { ctor, index: Some(index), children } => {
                let children =
                    children.iter().map(|(k, child)| (k.clone(), self.vertex_of(child, scope, site))).collect();
                let head = Head::Of { ctor: ctor.clone(), index: index.clone() };
                self.written_vertex(head, children, scope, site)
            }
            Term::Bottom => self.written_vertex(Head::Bottom, Vec::new(), scope, site),
            Term::Node { index: None, .. } | Term::Any(_) | Term::Var(_) => {
                self.g.new_vertex(Kind::Type, scope, site.clone())
            }
        }
    }

    /// A written type as vertices; a type parameter is one vertex per
    /// instantiation.
    pub fn build_ty(&mut self, ty: &Ty, env: &mut TyEnv, scope: ScopeId, site: &Site) -> V {
        let fresh = |this: &mut Self| this.g.new_vertex(Kind::Type, scope, site.clone());
        if let Ty::Named { name, args, .. } = ty
            && args.is_empty()
        {
            if env.generics.contains(name) {
                if let Some(v) = env.vars.get(name) {
                    return *v;
                }
                let v = fresh(self);
                env.vars.insert(name.clone(), v);
                return v;
            }
            if name.starts_with('\'') {
                return self.written_vertex(Head::of(Ctor::Rigid(name.clone())), Vec::new(), scope, site);
            }
        }
        let Some((head, children)) = self.decls.head_of(ty) else {
            // `_` writes no head (P7). A name that is no declared type
            // writes none either: the text names what no declaration
            // declares, and is rejected where it stands for that name.
            if let Ty::Named { name, .. } = ty {
                self.reject(Cause::Declaration, [site.clone()], [Site::from(name.as_str())]);
            }
            return fresh(self);
        };
        // T3: the payload of a variant is not built with the type; it is
        // made where something comes to it (`child`).
        let lazy = matches!(head.ctor(), Some(Ctor::Enum(..)));
        let mut built = Vec::new();
        for (position, child) in children.iter().filter(|_| !lazy) {
            let child_site: Site = format!("{site}.{position:?}").into();
            built.push((position.clone(), self.build_ty(child, env, scope, &child_site)));
        }
        if let Ty::Named { brands, .. } = ty {
            for (i, brand) in brands.iter().enumerate() {
                // P7: `_` at a brand position is a vertex of its own, with no
                // written head; T5 gives it the domain of its scope when
                // it is placed below the type.
                let at: Site = format!("{site}.{:?}", Position::BrandParam(i)).into();
                if brand == "_" {
                    built.push((Position::BrandParam(i), self.g.new_vertex(Kind::Type, scope, at)));
                    continue;
                }
                // T6-1: a brand the signature declares is, at each call, a
                // new singleton constructor of the call's scope. A type
                // parameter written at the brand position is a vertex
                // without a head, as a type parameter is anywhere: it is
                // not a brand that is made, but a place a brand comes to.
                let v = match env.vars.get(brand) {
                    Some(v) => *v,
                    None if env.brands.contains(brand) => {
                        let id = self.g.scopes.new_brand(scope);
                        self.written_vertex(Head::of(Ctor::Brand(id)), Vec::new(), scope, &at)
                    }
                    None if brand.starts_with('\'') => {
                        self.written_vertex(Head::of(Ctor::Rigid(brand.clone())), Vec::new(), scope, &at)
                    }
                    None => self.g.new_vertex(Kind::Type, scope, at),
                };
                env.vars.insert(brand.clone(), v);
                built.push((Position::BrandParam(i), v));
            }
        }
        self.written_vertex(head, built, scope, site)
    }

    // ---- P2/P3: placing a body in the graph ----------------------------

    fn place(&mut self, spec: &Spec, env: &mut HashMap<Tv, V>, chain: &Chain) {
        if env.contains_key(&spec.tv) {
            return;
        }
        let v = match &spec.shape {
            // Made with the callee's head, where it is a type vertex (`replay`).
            Shape::OfCallee => return,
            Shape::Plain => self.g.new_vertex(spec.kind, spec.scope, spec.site.clone()),
            Shape::Head(head, children) => {
                let v = self.g.new_vertex(spec.kind, spec.scope, spec.site.clone());
                for (position, child) in children {
                    self.g.set_child(v, position.clone(), env[child]);
                }
                self.g.write_head(v, head.clone(), spec.site.clone());
                self.declared_payloads(v, head);
                v
            }
            Shape::Ty(ty) => self.build_ty(ty, &mut TyEnv::default(), spec.scope, &spec.site),
            Shape::Lambda(body) => {
                // P2-2: the part of the lambda's body that is not
                // generalized exists once, beside the lambda expression. It
                // is a placing of the closure too: a call in it is a call
                // from the closure (P5).
                let id = ClosureId(self.closures.len() as u32);
                let v = self.g.new_vertex(spec.kind, spec.scope, spec.site.clone());
                self.closures.push(Closure { body: *body, env: Rc::new(HashMap::new()), vertex: v });
                let own = self.new_placing(id);
                let inner: Chain = Rc::new(chain.iter().cloned().chain([Active { closure: id, id: own }]).collect());
                self.replay(*body, false, env, &inner);
                self.closures[id.0 as usize].env = Rc::new(env.clone());
                self.g.write_head(v, Head::scheme(id), spec.site.clone());
                v
            }
            Shape::ChildOf(parent, position) => self.child(env[parent], position.clone()),
        };
        if let Some(domain) = &spec.domain {
            self.g.register_domain(v, domain.clone(), spec.site.clone());
        }
        env.insert(spec.tv, v);
    }

    /// Places the generalized part of a body, or the part that is not.
    pub fn replay(&mut self, body: BodyId, generalized: bool, env: &mut HashMap<Tv, V>, chain: &Chain) {
        self.placing += 1;
        self.replay_ops(body, generalized, env, chain);
        self.placing -= 1;
        if self.placing > 0 {
            return;
        }
        self.g.settle_sourced();
        // P1-1 says what a vertex is, not what it becomes at one of the
        // connections: the heads all of them write are written before any
        // of them reads whether its target has a written head (§1.2).
        let asking = std::mem::take(&mut self.asking);
        let written: Vec<BTreeSet<usize>> =
            asking.iter().map(|(arg, target, ..)| self.asked_arities(*arg, *target)).collect();
        for ((_, target, site, ..), arities) in asking.iter().zip(written) {
            for n in arities {
                self.g.write_head(*target, Head::of(Ctor::Fn(n)), site.clone());
            }
        }
        for (arg, target, site, conversions, chain) in asking {
            self.connect(arg, target, &site, conversions, (&chain, &None));
        }
    }

    /// A connection the text of a body says: made where it stands, or,
    /// where it reads P1-1, with the others of the body that do (`replay`).
    fn place_connection(&mut self, arg: V, target: V, site: &Site, conversions: bool, chain: &Chain) {
        if self.asks(arg, target) {
            self.asking.push((arg, target, site.clone(), conversions, chain.clone()));
        } else {
            self.connect(arg, target, site, conversions, (chain, &None));
        }
    }

    fn replay_ops(&mut self, body: BodyId, generalized: bool, env: &mut HashMap<Tv, V>, chain: &Chain) {
        let lowered = self.lowered;
        let body = &lowered.bodies[body.0 as usize];
        let context: Context = (chain, &None);
        let part = || body.ops.iter().zip(&body.generalized).filter(|(_, g)| **g == generalized);
        // P1-1: a type vertex without a written head that is used as the
        // callee of an n-argument call is a vertex with the head `Fn`.
        // Whether the callee is a type vertex is what the vertex was made
        // as, whatever the text that names it. A type vertex whose head the
        // text or a declaration wrote is not such a vertex: its call is the
        // call of P1-3, or of nothing callable. Which of the two a vertex
        // is must not turn on which call of it is placed first (G3), so a
        // vertex P1-1 wrote on stays one P1-1 writes on (`fn_by_use`).
        let callee = |this: &mut Self, env: &mut HashMap<Tv, V>, op: &Op| {
            let Op::Callee { tv, arity, children, site } = op else {
                return;
            };
            let v = env[tv];
            if this.g.kind(v) != Kind::Type {
                return;
            }
            let by_use = this.fn_by_use.iter().any(|u| this.g.find(*u) == this.g.find(v));
            if this.g.own_head(v).is_some() && !by_use {
                return;
            }
            if !by_use {
                this.fn_by_use.push(v);
            }
            for (position, child) in children {
                let made = match env.get(child) {
                    Some(made) => *made,
                    None => {
                        let spec = body.ops.iter().find_map(|op| match op {
                            Op::Vertex(spec) if spec.tv == *child => Some(spec),
                            _ => None,
                        });
                        let spec = spec.expect("the child of a callee is a vertex of the body");
                        let made = this.g.new_vertex(spec.kind, spec.scope, spec.site.clone());
                        env.insert(*child, made);
                        made
                    }
                };
                this.g.set_child(v, position.clone(), made);
            }
            this.g.write_head(v, Head::of(Ctor::Fn(*arity)), site.clone());
        };
        // First the vertices and what the text alone says of them — the
        // heads it writes, the types written for patterns (S1) — and then
        // the heads P1-1 writes, so that no order of statements meets a
        // callee without its head, or reads a vertex as having no written
        // head before the text has written it (G3).
        let placeable = |env: &HashMap<Tv, V>, spec: &Spec| match &spec.shape {
            Shape::Plain | Shape::Ty(_) => true,
            Shape::OfCallee => false,
            Shape::Head(_, children) => children.iter().all(|(_, child)| env.contains_key(child)),
            Shape::ChildOf(parent, _) => env.contains_key(parent),
            Shape::Lambda(_) => false,
        };
        let mut early = Vec::new();
        for (op, _) in part() {
            if let Op::Vertex(spec) = op
                && placeable(env, spec)
            {
                self.place(spec, env, chain);
            }
        }
        for (op, _) in part() {
            if let Op::Same { a, b } = op
                && env.contains_key(a)
                && env.contains_key(b)
            {
                self.g.same_text(env[a], env[b]);
                early.push(op as *const Op);
            }
        }
        for (op, _) in part() {
            if let Op::Callee { tv, .. } = op
                && env.contains_key(tv)
            {
                callee(self, env, op);
                early.push(op as *const Op);
            }
        }
        for (op, _) in part() {
            match op {
                Op::Vertex(spec) => self.place(spec, env, chain),
                Op::Callee { .. } | Op::Same { .. } if early.contains(&(op as *const Op)) => {}
                Op::Callee { .. } => callee(self, env, op),
                Op::Same { a, b } => self.g.same_text(env[a], env[b]),
                Op::Connect { arg, target, site, conversions } => {
                    self.place_connection(env[arg], env[target], site, *conversions, chain);
                }
                Op::As { operand, result } => self.g.record_as(env[operand], env[result]),
                Op::Call { name, args, result, site, scope } => {
                    let rule = Rule::Select {
                        name: name.clone(),
                        args: args.iter().map(|a| env[a]).collect(),
                        result: env[result],
                        site: site.clone(),
                        scope: *scope,
                        offered: false,
                    };
                    self.spawn(rule, context);
                }
                Op::Method { name, receiver, value, args, result, site, scope } => {
                    let rule = Rule::Receiver {
                        name: name.clone(),
                        receiver: env[receiver],
                        value: env[value],
                        args: args.iter().map(|a| env[a]).collect(),
                        result: env[result],
                        site: site.clone(),
                        scope: *scope,
                    };
                    self.spawn(rule, context);
                }
                Op::Field { object, field, place, assigns, site, inside } => {
                    let rule = Rule::Field {
                        object: env[object],
                        field: field.clone(),
                        place: env[place],
                        assigns: assigns.iter().map(|(a, s)| (env[a], s.clone())).collect(),
                        site: site.clone(),
                        inside: inside.clone(),
                    };
                    self.spawn(rule, context);
                }
                // P1-3: a callee that is a type vertex with the head `Fn`
                // the text wrote — by its use as a callee (P1-1) or by a
                // written type — is called by the one signature that head
                // is (B8). Nothing is read for it: the connections are the
                // text's own, with the rest of the body's.
                Op::Apply { callee, args, result, site }
                    if self.g.kind(env[callee]) == Kind::Type
                        && !self.g.own_heads_differ(env[callee])
                        && matches!(self.g.own_head(env[callee]).and_then(Head::ctor), Some(Ctor::Fn(n)) if *n == args.len()) =>
                {
                    let callee = env[callee];
                    for (i, arg) in args.iter().enumerate() {
                        let param = self.g.child(callee, Position::Param(i));
                        self.place_connection(env[arg], param, site, true, chain);
                    }
                    let ret = self.g.child(callee, Position::Ret);
                    self.place_connection(ret, env[result], site, true, chain);
                }
                Op::Apply { callee, args, result, site } => {
                    let rule = Rule::Apply {
                        callee: env[callee],
                        args: args.iter().map(|a| env[a]).collect(),
                        result: env[result],
                        site: site.clone(),
                    };
                    self.spawn(rule, context);
                }
                Op::Try { error, ret, site, scope } => {
                    let rule = Rule::Try { error: env[error], ret: env[ret], site: site.clone(), scope: *scope };
                    self.spawn(rule, context);
                }
            }
        }
    }

    /// §1.3: the recursive group of a closure — the closures that reach it
    /// and are reached from it through calls — if it is in one.
    fn recursive_group(&self, closure: ClosureId) -> Option<BTreeSet<ClosureId>> {
        let count = self.closures.len();
        let mut successors = vec![Vec::new(); count];
        for (from, to) in &self.calls {
            successors[from.0 as usize].push(to.0 as usize);
        }
        let group = crate::quotient::components(&successors)
            .into_iter()
            .find(|component| component.contains(&(closure.0 as usize)))?;
        let cyclic = group.len() > 1 || self.calls.contains(&(closure, closure));
        cyclic.then(|| group.into_iter().map(|c| ClosureId(c as u32)).collect())
    }

    /// The placings of the closures of `group` among `within`.
    fn group_placings(&self, group: &BTreeSet<ClosureId>, within: &[usize]) -> Vec<usize> {
        within.iter().copied().filter(|id| group.contains(&self.placings[*id])).collect()
    }

    /// P5: calls between the closures of a recursive group share the
    /// callee's parameter and result vertices. Two instances of a closure
    /// of the group that were both made within one placing of the group
    /// are that one callee: their vertices are merged.
    fn share_within_groups(&mut self) {
        for index in 0..self.instances.len() {
            let instance = self.instances[index].clone();
            let Some(group) = self.recursive_group(instance.closure) else {
                continue;
            };
            let mine = self.group_placings(&group, &instance.within[..instance.within.len() - 1]);
            let earlier = self.instances[..index].iter().find(|other| {
                other.closure == instance.closure && mine.iter().any(|id| other.within.contains(id))
            });
            let Some(earlier) = earlier.cloned() else {
                continue;
            };
            for (a, b) in earlier.params.iter().zip(&instance.params) {
                self.g.merge(*a, *b);
            }
            self.g.merge(earlier.result, instance.result);
        }
    }

    fn new_placing(&mut self, closure: ClosureId) -> usize {
        self.placings.push(closure);
        self.placings.len() - 1
    }

    /// P3: one instance of a closure for one call. P5: a call between
    /// closures of one recursive group shares the callee's instance.
    ///
    /// The group is the strongly connected component of the closures that
    /// reach one another through calls (§1.3), and a call is known when
    /// its callee is decided: each call placed within a closure's body
    /// adds to what is known, and what was instantiated apart before the
    /// group showed is then shared.
    fn call_closure(&mut self, id: ClosureId, args: &[V], result: V, site: &Site, context: Context) {
        let (chain, _) = context;
        let lowered = self.lowered;
        let closure = self.closures[id.0 as usize].clone();
        let body = &lowered.bodies[closure.body.0 as usize];
        // P3, P1-2: each argument is connected to the parameter at its
        // place. A call of another number of arguments connects to no
        // instance: not assignable, at the call (R1).
        if body.params.len() != args.len() {
            self.reject(Cause::NotAssignable, [site.clone()], [body.site.clone()]);
            return;
        }
        if let Some(caller) = chain.last()
            && self.calls.insert((caller.closure, id))
        {
            self.share_within_groups();
        }
        let ids: Vec<usize> = chain.iter().map(|a| a.id).collect();
        let shared = self.recursive_group(id).and_then(|group| {
            let anchors = self.group_placings(&group, &ids);
            let instance =
                self.instances.iter().find(|i| i.closure == id && anchors.iter().any(|a| i.within.contains(a)))?;
            Some((instance.params.clone(), instance.result))
        });
        let (params, body_result) = match shared {
            Some(shared) => shared,
            None => {
                let mut env = (*closure.env).clone();
                let specs = body.ops.iter().filter_map(|op| match op {
                    Op::Vertex(spec) if body.params.contains(&spec.tv) || spec.tv == body.result => Some(spec),
                    _ => None,
                });
                for spec in specs {
                    self.place(spec, &mut env, chain);
                }
                let own = self.new_placing(id);
                let params: Vec<V> = body.params.iter().map(|p| env[p]).collect();
                let within = ids.iter().copied().chain([own]).collect();
                self.instances.push(Instance { closure: id, params: params.clone(), result: env[&body.result], within });
                let active = Active { closure: id, id: own };
                let inner: Chain = Rc::new(chain.iter().cloned().chain([active]).collect());
                self.replay(closure.body, true, &mut env, &inner);
                (params, env[&body.result])
            }
        };
        for (arg, param) in args.iter().zip(&params) {
            self.connect(*arg, *param, site, true, context);
        }
        self.connect(body_result, result, site, true, context);
    }

    // ---- S8 and the boundary check of B8-2 -----------------------------

    /// R1: inside a body, a call that fails on a rigid type parameter is
    /// an unmet requirement at that call.
    ///
    /// P7-1: the candidates for a rigid type are the `where` signatures
    /// alone, and a requirement names it as `T`, `&T` or `&mut T` (P9-1).
    /// So the argument is one of those; a rigid type deeper in an argument
    /// is an ordinary mismatch.
    fn on_rigid(&self, v: V) -> bool {
        let head = |v: V| self.g.decision(v).and_then(|d| d.head()).cloned();
        let rigid = |v: V| matches!(head(v).as_ref().and_then(Head::ctor), Some(Ctor::Rigid(_)));
        let referenced = head(v).as_ref().and_then(Head::ctor) == Some(&Ctor::Ref)
            && self.g.existing_child(v, &Position::Target).is_some_and(rigid);
        rigid(v) || referenced
    }

    /// R1: "not assignable" is rejected at the call boundary, and its
    /// cause is the argument's type and the parameter's — of the boundary,
    /// also where S8 found the mismatch below it.
    fn not_assignable(&mut self, lower: V, upper: V, site: &Site, context: Context) {
        let (argument, parameter) = self.boundary.unwrap_or((lower, upper));
        let types = [self.g.site(argument), self.g.site(parameter)];
        match context.1 {
            Some(requirement) => {
                self.unmet.insert(requirement.clone());
            }
            None if self.in_named_call && self.on_rigid(lower) => {
                self.reject(Cause::Requirement, [site.clone()], types)
            }
            None => self.reject(Cause::NotAssignable, [site.clone()], types),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn propagate(
        &mut self,
        rule: (V, V, bool),
        heads: (Head, Head),
        array: Option<u64>,
        site: &Site,
        context: Context,
    ) {
        let (lower, upper, param) = rule;
        let (a, b) = heads;
        let Head::Of { ctor: c1, index: i1 } = &a else {
            // `!` has no positions; at a boundary it is `(!) -> T` (B1-1).
            return;
        };
        if param {
            // T2-1: only `!` is below `!`.
            let Head::Of { ctor: c2, index: i2 } = &b else {
                return self.not_assignable(lower, upper, site, context);
            };
            if let (Ctor::Scheme, Ctor::Fn(_), Index::Closures(closures)) = (c1, c2, i1) {
                // B1-3, P1-2: each closure once for this `Fn` upper bound.
                let params: Vec<V> = b
                    .positions()
                    .into_iter()
                    .filter(|k| *k != Position::Ret)
                    .map(|k| self.g.child(upper, k))
                    .collect();
                let ret = self.g.child(upper, Position::Ret);
                for closure in closures.clone() {
                    if self.instantiated.insert((closure, self.g.find(upper))) {
                        self.call_closure(closure, &params, ret, site, context);
                    }
                }
                return;
            }
            let exact_or_coerced = c1 == c2
                && match (c1, i1, i2) {
                    // B1-1 `(&mut T) -> &T`.
                    (Ctor::Ref, Index::Ref(x), Index::Ref(y)) => x <= y,
                    // B1-2: a record to a subset of its fields; an `enum`
                    // or a variant `Error` to a superset of its variants; a
                    // scheme to a superset of its closures.
                    (Ctor::Record, Index::Names(x), Index::Names(y)) => y.is_subset(x),
                    (_, Index::Names(x), Index::Names(y)) => x.is_subset(y),
                    (_, Index::Closures(x), Index::Closures(y)) => x.is_subset(y),
                    _ => i1 == i2,
                };
            // B8-2: whether the exact match or the coercion holds is
            // checked here, once both are decided.
            if !exact_or_coerced {
                return self.not_assignable(lower, upper, site, context);
            }
            if let (Some(n), Index::Ref(kind)) = (array, i2) {
                return self.through_slice_signature(lower, upper, n, *kind, site, context);
            }
            let (l, u) = (self.g.find(lower), self.g.find(upper));
            let deref = self.derefs.iter().find(|((a, p), _)| self.g.find(*a) == l && self.g.find(*p) == u);
            if let (Some((_, root)), Index::Ref(kind)) = (deref, i2) {
                return self.through_deref_signature(lower, upper, *kind, *root, site, context);
            }
        }
        // S8: at each position the two heads have in common, by the
        // variance the position has in the upper head (T4) — a target
        // connection of the children, or one vertex of the two.
        let shared: Vec<Position> =
            a.positions().into_iter().filter(|k| b.positions().contains(k)).collect();
        let eager = b.eager_positions();
        for position in shared {
            // T3: a payload nothing has come to on either side is the
            // declared type on both; there is nothing to relate.
            let there = |this: &Self, v: V| this.g.existing_child(v, &position).is_some();
            if !eager.contains(&position) && !there(self, lower) && !there(self, upper) {
                continue;
            }
            let (ak, bk) = (self.child(lower, position.clone()), self.child(upper, position));
            match b.variance() {
                Variance::Covariant => {
                    self.connect(ak, bk, site, false, context)
                }
                Variance::Invariant => self.same_vertex(ak, bk, site),
            }
        }
    }

    /// A call that ended in a rejection gives its expression no type: the
    /// vertex of the expression fails with the call, and nothing more is
    /// reported for it (S4). Left to itself it would be decided from
    /// whatever else reaches it — a default, a bound of another rule.
    pub fn fail_result(&mut self, result: V) {
        if self.g.decision(result).is_some() {
            return;
        }
        let v = self.g.find(result);
        self.g.decide(v, Decision::Rejected);
        *self.settled.entry(crate::solve::Settled::Dec(v)).or_default() += 1;
    }

    /// §1.2, T3: the child vertex of `parent` at a position. The payload
    /// of a variant of a declared `enum` is made here, where something
    /// comes to it, and has the declared type written on it from the
    /// start.
    pub fn child(&mut self, parent: V, position: Position) -> V {
        let there = self.g.existing_child(parent, &position).is_some();
        let child = self.g.child(parent, position);
        if !there {
            let written = self.g.written_head(parent).cloned();
            let head = written.or_else(|| self.g.decision(parent).and_then(Decision::head).cloned());
            if let Some(head) = head {
                self.declared_payloads(parent, &head);
            }
        }
        child
    }

    /// S8 at an invariant position, S1: the two are the same vertex. Where
    /// neither has its decision they are made one. A vertex that has its
    /// decision does not change (G2): the other is the same as it — its
    /// decision will be that head or a rejection — and so are the child
    /// vertices of the two, position by position.
    fn same_vertex(&mut self, a: V, b: V, site: &Site) {
        if self.g.find(a) == self.g.find(b) {
            return;
        }
        let (open, decided, head) = match (self.g.decision(a).cloned(), self.g.decision(b).cloned()) {
            (None, None) => return self.g.merge(a, b),
            (Some(Decision::Head(x, _)), Some(Decision::Head(y, _))) if x == y => {
                let eager = x.eager_positions();
                for position in x.positions() {
                    let there = |this: &Self, v: V| this.g.existing_child(v, &position).is_some();
                    if !eager.contains(&position) && !there(self, a) && !there(self, b) {
                        continue;
                    }
                    let (ak, bk) = (self.child(a, position.clone()), self.child(b, position));
                    self.same_vertex(ak, bk, site);
                }
                return;
            }
            // Two decisions that differ: the one vertex they would be has
            // two heads. `merge` stops the solve on it (G2).
            (Some(_), Some(_)) => return self.g.merge(a, b),
            (None, Some(decision)) => (a, b, decision),
            (Some(decision), None) => (b, a, decision),
        };
        self.g.record_same_as(open, decided, site.clone());
        let Decision::Head(head, _) = head else {
            return;
        };
        let eager = head.eager_positions();
        for position in head.positions() {
            let there = |this: &Self, v: V| this.g.existing_child(v, &position).is_some();
            if !eager.contains(&position) && !there(self, open) && !there(self, decided) {
                continue;
            }
            let (ok, dk) = (self.child(open, position.clone()), self.child(decided, position));
            self.same_vertex(ok, dk, site);
        }
    }

    /// B1-1: `(&[T; n]) -> &[T]` or its `&mut` form, instantiated; the
    /// argument goes to its parameter and its result under the original
    /// upper bound.
    fn through_slice_signature(&mut self, arg: V, upper: V, n: u64, kind: RefKind, site: &Site, context: Context) {
        let scope = self.g.vertex(arg).scope;
        let (param, result) = self.slice_signature(n, kind, scope, site);
        self.param_upper(arg, param, site, context);
        self.param_upper(result, upper, site, context);
    }

    /// B1-1: `(&&T) -> &T`, instantiated for the kind of reference the
    /// parameter writes; the argument goes to its parameter, and its result
    /// is graded against the original upper bound (B8-2) — where it may go
    /// through the signature again.
    fn through_deref_signature(&mut self, arg: V, upper: V, kind: RefKind, root: bool, site: &Site, context: Context) {
        let scope = self.g.vertex(arg).scope;
        let (param, result) = self.deref_signature(kind, scope, site);
        self.param_upper(arg, param, site, context);
        self.spawn(Rule::Grade { arg: result, param: upper, site: site.clone(), root }, context);
    }

    /// An instance of `(&&T) -> &T`: its parameter and its result. To a
    /// shared reference the inner reference is of either kind — the
    /// parameter is `&U` and the result `&` of the target of `U`, which S8
    /// relates to the argument's by the kind `U` is decided to. To `&mut`
    /// both are `&mut`.
    fn deref_signature(&mut self, kind: RefKind, scope: ScopeId, site: &Site) -> (V, V) {
        let reference = |this: &mut Self, target: V| {
            this.written_vertex(Head::reference(kind), vec![(Position::Target, target)], scope, site)
        };
        match kind {
            RefKind::Shared => {
                let inner = self.g.new_vertex(Kind::Type, scope, site.clone());
                let param = reference(self, inner);
                let t = self.g.child(inner, Position::Target);
                (param, reference(self, t))
            }
            RefKind::Mut => {
                let t = self.g.new_vertex(Kind::Type, scope, site.clone());
                let inner = reference(self, t);
                (reference(self, inner), reference(self, t))
            }
        }
    }

    /// An instance of `(&[T; n]) -> &[T]` or of its `&mut` form: its
    /// parameter and its result.
    fn slice_signature(&mut self, n: u64, kind: RefKind, scope: ScopeId, site: &Site) -> (V, V) {
        let t = self.g.new_vertex(Kind::Type, scope, site.clone());
        let array = self.written_vertex(Head::of(Ctor::Array(n)), vec![(Position::Elem, t)], scope, site);
        let slice = self.written_vertex(Head::of(Ctor::Slice), vec![(Position::Elem, t)], scope, site);
        let param = self.written_vertex(Head::reference(kind), vec![(Position::Target, array)], scope, site);
        let result = self.written_vertex(Head::reference(kind), vec![(Position::Target, slice)], scope, site);
        (param, result)
    }

    /// B1-1 before a conversion: the builtin signature instantiated, as
    /// its parameter and result.
    fn coercion_signature(&mut self, arg: V, coercion: crate::assign::Coercion, site: &Site) -> (V, V) {
        let scope = self.g.vertex(arg).scope;
        // B1-2, B1-3: the argument goes under a vertex with the coerced
        // head, whose children S8 and P1-2 relate to the argument's.
        let coerced = |this: &mut Self, head: Head| {
            let children = head
                .positions()
                .into_iter()
                .map(|k| (k, this.g.new_vertex(Kind::Type, scope, site.clone())))
                .collect();
            let v = this.written_vertex(head, children, scope, site);
            (v, v)
        };
        match coercion {
            crate::assign::Coercion::Fn(n) => coerced(self, Head::of(Ctor::Fn(n))),
            crate::assign::Coercion::Index(ctor, index) => coerced(self, Head::Of { ctor, index }),
            crate::assign::Coercion::Shared => {
                let t = self.g.new_vertex(Kind::Type, scope, site.clone());
                let param = self.written_vertex(Head::reference(RefKind::Mut), vec![(Position::Target, t)], scope, site);
                let result =
                    self.written_vertex(Head::reference(RefKind::Shared), vec![(Position::Target, t)], scope, site);
                (param, result)
            }
            crate::assign::Coercion::Slice(n, kind) => {
                let kind = kind.expect("the rule settles only with the kind of reference settled");
                self.slice_signature(n, kind, scope, site)
            }
            crate::assign::Coercion::Deref(kind) => self.deref_signature(kind, scope, site),
        }
    }

    // ---- B8: recording a call ------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn call_signature(&mut self, sig: &Sig, args: &[V], result: V, site: &Site, scope: ScopeId, context: Context) {
        // B7-2: a signature of another number of parameters is assignable
        // from no extension of the arguments. As the one candidate of its
        // name it is the one alternative, and false (R1).
        if sig.params.len() != args.len() {
            self.reject(Cause::NoAlternative, [site.clone()], [sig.text.clone()]);
            return;
        }
        let mut env = TyEnv::of(sig);
        // B8-1, B8-2: each argument to its parameter; B8-3: the result of
        // the signature to the call expression.
        for (i, (arg, ty)) in args.iter().zip(&sig.params).enumerate() {
            let param_site: Site = format!("parameter {i} of {}", sig.name).into();
            let param = self.build_ty(ty, &mut env, scope, &param_site);
            self.connect(*arg, param, site, true, context);
        }
        let ret = self.build_ty(&sig.ret, &mut env, scope, &format!("result of {}", sig.name).into());
        self.connect(ret, result, site, true, context);
        // P10: the requirements of the selected signature.
        for req in &sig.wheres {
            let args = req.params.iter().map(|ty| self.build_ty(ty, &mut env, scope, &req.text)).collect();
            let rule = Rule::Requirement {
                name: req.name.clone(),
                args,
                call: site.clone(),
                req: req.text.clone(),
                scope,
            };
            self.spawn(rule, context);
        }
    }

    /// Records what rule `id` settled on. The rule stops being pending.
    pub fn apply(&mut self, id: usize, eval: Eval) {
        self.g.log(|| Event::Applied { id, outcome: format!("{eval:?}") });
        let Pending { rule, chain, requirement, named_call, boundary } =
            self.rules[id].take().expect("only pending rules are applied");
        *self.settled.entry(crate::solve::Settled::Rule(id)).or_default() += 1;
        // B8: a grade and its conversion are judged at a boundary of their
        // own, the argument against the parameter.
        self.boundary = match &rule {
            Rule::Grade { arg, param, .. } | Rule::Convert { arg, param, .. } => Some((*arg, *param)),
            _ => boundary,
        };
        self.in_named_call = named_call || matches!(rule, Rule::Select { .. } | Rule::Receiver { .. });
        let context: Context = (&chain, &requirement);
        let site = rule.site().clone();
        match (rule, eval) {
            (_, Eval::Blocked | Eval::Open) => unreachable!("an unsettled rule is not applied"),
            // S4: a rule one of whose input properties failed is absorbed: it
            // rejects nothing and records nothing.
            (_, Eval::Absorb) => {}
            (rule, Eval::Reject(cause, because)) => {
                self.rejected_on.extend(rule.vertices());
                if let Some(result) = rule.result() {
                    self.fail_result(result);
                }
                let on_rigid = match &rule {
                    Rule::Convert { arg, .. } => named_call && self.on_rigid(*arg),
                    _ => false,
                };
                match &requirement {
                    // R1: an unmet requirement is rejected at each call
                    // that has it (`reject_unmet`).
                    Some(requirement) => {
                        self.unmet.insert(requirement.clone());
                    }
                    None if on_rigid && matches!(cause, Cause::NoAlternative | Cause::NotAssignable) => {
                        self.reject(Cause::Requirement, [site], because)
                    }
                    None => self.reject(cause, [site], because),
                }
            }
            // B8-2, the ordered alternatives: an exact match or a coercion
            // can hold — the argument goes under the parameter, through the
            // slice signature where B1-1 is that one, and S8 follows — or it
            // cannot, and the conversion of B2 is looked for.
            (Rule::Grade { arg, param, site, root }, Eval::Grade(chosen)) => match chosen.into_inner() {
                GradeAlt::Direct { slices, derefs } => {
                    for (a, p, n) in slices {
                        self.slices.insert((self.g.find(a), self.g.find(p)), n);
                    }
                    for (a, p) in derefs {
                        let at_root = root && self.g.find(a) == self.g.find(arg) && self.g.find(p) == self.g.find(param);
                        self.derefs.insert((self.g.find(a), self.g.find(p)), at_root);
                    }
                    self.param_upper(arg, param, &site, context)
                }
                GradeAlt::Conversion => self.spawn(Rule::Convert { arg, param, site }, context),
            },
            (Rule::Pass { arg, param, site, conversions }, Eval::Pass(scheme)) => {
                if scheme {
                    for n in self.scheme_arities(arg) {
                        self.g.write_head(param, Head::of(Ctor::Fn(n)), site.clone());
                    }
                }
                self.connect_now(arg, param, &site, conversions, context);
            }
            (Rule::Convert { arg, param, site }, Eval::Convert(path)) => {
                // B2: the instances of the signatures on the path, composed:
                // the argument under the first parameter, each result under
                // the next, and the last result under the call's parameter
                // (B2-3). T6-1: a brand the conversion makes belongs to the
                // scope of the call it is applied in — the parameter's.
                let scope = self.g.vertex(param).scope;
                let mut at = arg;
                if let Some(coercion) = path.coercion {
                    let (from, to) = self.coercion_signature(arg, coercion, &site);
                    self.param_upper(at, from, &site, context);
                    at = to;
                }
                for sig in &path.steps {
                    let mut env = TyEnv::of(sig);
                    let from = self.build_ty(&sig.params[0], &mut env, scope, &sig.text);
                    let to = self.build_ty(&sig.ret, &mut env, scope, &sig.text);
                    self.param_upper(at, from, &site, context);
                    at = to;
                }
                self.param_upper(at, param, &site, context);
            }
            (Rule::Propagate { lower, upper, site, param, .. }, Eval::Propagate { lower: a, upper: b, array }) => {
                self.propagate((lower, upper, param), (a, b), array, &site, context);
            }
            // B7: the upper bounds the candidates offer are recorded on
            // the arguments together, and the call goes on to read their
            // decisions.
            (Rule::Select { name, args, result, site, scope, .. }, Eval::Offer(offers)) => {
                let token = self.rules.len();
                for (v, heads) in offers {
                    self.g.record_offer(v, token, heads);
                }
                self.spawn(Rule::Select { name, args, result, site, scope, offered: true }, context);
            }
            (Rule::Select { args, result, site, scope, .. }, Eval::Select(chosen)) => {
                let sig = chosen.into_inner();
                match self.shared_signature(&sig) {
                    // P5: a call resolved to a function of the recursive
                    // group shares its parameter and result vertices.
                    Some((params, _)) if params.len() != args.len() => {
                        self.reject(Cause::NoAlternative, [site.clone()], [sig.text.clone()]);
                    }
                    Some((params, shared_result)) => {
                        for (arg, param) in args.into_iter().zip(params) {
                            self.connect(arg, param, &site, true, context);
                        }
                        self.connect(shared_result, result, &site, true, context);
                    }
                    None => self.call_signature(&sig, &args, result, &site, scope, context),
                }
            }
            (Rule::Receiver { name, receiver, value, args, result, site, scope }, Eval::Receiver(chosen)) => {
                let adjusted = match chosen.into_inner() {
                    None => value,
                    Some(kind) => {
                        let (at, text) = (self.g.vertex(receiver).scope, self.g.site(receiver));
                        let amp = if kind == RefKind::Mut { "&mut " } else { "&" };
                        let v = self.g.new_vertex(Kind::Scheme, at, format!("{amp}({text})").into());
                        self.g.set_child(v, Position::Target, receiver);
                        self.g.write_head(v, Head::reference(kind), site.clone());
                        v
                    }
                };
                // B6: from here the method call is the function call.
                let args = std::iter::once(adjusted).chain(args).collect();
                self.spawn(Rule::Select { name, args, result, site, scope, offered: false }, context);
            }
            (Rule::Field { object, field, place, assigns, site, inside }, Eval::Field(chosen)) => {
                let at = match chosen.into_inner() {
                    FieldAlt::Here(at) => at,
                    // B6: "on choosing it, the same rule is applied to the
                    // child vertex the reference points to".
                    FieldAlt::Deref => {
                        let object = self.g.child(object, Position::Target);
                        self.spawn(Rule::Field { object, field, place, assigns, site, inside }, context);
                        self.in_named_call = false;
                        self.boundary = None;
                        return;
                    }
                };
                let scope = self.g.vertex(at).scope;
                let own_struct = match self.g.ctor(at) {
                    Some(crate::graph::ClassCtor::Has(Ctor::Struct { name, .. })) if inside.as_ref() == Some(name) => {
                        self.decls.structs.get(name)
                    }
                    _ => None,
                };
                let declared = own_struct.and_then(|info| {
                    let (_, ty) = info.fields.iter().find(|(name, _)| *name == field)?;
                    Some((info.params.clone(), ty.clone()))
                });
                if let Some((params, ty)) = declared {
                    // P6-2: inside the struct's own `impl`, the field is the
                    // declared field type over the value's type arguments.
                    let mut env = TyEnv { generics: params.clone(), ..TyEnv::default() };
                    for (i, param) in params.into_iter().enumerate() {
                        env.vars.insert(param, self.g.child(at, Position::TypeParam(i)));
                    }
                    let slot = self.build_ty(&ty, &mut env, scope, &site);
                    self.g.same_text(slot, place);
                } else {
                    let position = Position::Field(field.clone());
                    let any = self.g.new_vertex(Kind::Type, scope, site.clone());
                    let record = Head::names(Ctor::Record, [field]);
                    let upper = self.written_vertex(record, vec![(position.clone(), any)], scope, &site);
                    self.param_upper(at, upper, &site, context);
                    let slot = self.g.child(at, position);
                    self.g.merge(slot, place);
                }
                for (value, assign_site) in assigns {
                    self.connect(value, place, &assign_site, true, context);
                }
            }
            (Rule::Apply { callee, args, result, site }, Eval::Apply(chosen)) => match chosen.into_inner() {
                // P1-3: the call is one of the single signature the head
                // writes (B8), which takes that many arguments and no other.
                CalleeAlt::Signature(n) if n != args.len() => {
                    let callee_site = self.g.site(callee);
                    self.reject(Cause::NotAssignable, [site], [callee_site]);
                }
                CalleeAlt::Signature(_) => {
                    for (i, arg) in args.into_iter().enumerate() {
                        let param = self.g.child(callee, Position::Param(i));
                        self.connect(arg, param, &site, true, context);
                    }
                    let ret = self.g.child(callee, Position::Ret);
                    self.connect(ret, result, &site, true, context);
                }
                CalleeAlt::Written(n) => {
                    // Each call writes the head it asks for and passes its
                    // arguments; calls of two arities leave two written
                    // heads, which S6 rejects at the vertex whichever call
                    // came first.
                    let named: Site = format!("the callee in {site}").into();
                    self.g.write_head(callee, Head::of(Ctor::Fn(n)), named);
                    for (i, arg) in args.into_iter().enumerate() {
                        let param = self.g.child(callee, Position::Param(i));
                        self.connect(arg, param, &site, true, context);
                    }
                    let ret = self.g.child(callee, Position::Ret);
                    self.connect(ret, result, &site, true, context);
                }
                CalleeAlt::Scheme => self.spawn(Rule::Instantiate { callee, args, result, site }, context),
            },
            (Rule::Instantiate { args, result, site, .. }, Eval::Instantiate(closures)) => {
                for closure in closures {
                    self.call_closure(closure, &args, result, &site, context);
                }
            }
            // B5: `Result<a vertex without a head, T>` is passed to the
            // return of the body (B3-2).
            (Rule::Try { error, ret, site, scope }, Eval::Try(chosen)) => {
                let passed = match chosen.into_inner() {
                    // B5-1: the `Error` of the one variant `N(x)`.
                    TryAlt::Named(name) => {
                        let head = Head::names(Ctor::VariantError, [name.clone()]);
                        self.written_vertex(head, vec![(Position::Payload(name), error)], scope, &site)
                    }
                    // B5-2: `x` itself.
                    TryAlt::Variant => error,
                    // B5-3: the unnamed `Error<x>`.
                    TryAlt::Anonymous => {
                        let head = Head::of(Ctor::AnonError);
                        self.written_vertex(head, vec![(Position::Elem, error)], scope, &site)
                    }
                };
                let value = self.g.new_vertex(Kind::Type, scope, site.clone());
                let children =
                    vec![(Position::Payload("Ok".into()), value), (Position::Payload("Err".into()), passed)];
                let arg = self.written_vertex(Head::of(Ctor::Result), children, scope, &site);
                self.connect(arg, ret, &site, true, context);
            }
            (Rule::Requirement { name, call, req, scope, .. }, Eval::Requirement(terms)) => {
                // P10: a requirement is a name and argument types (§1.3);
                // it is checked as one call with arguments of those types,
                // and the same requirement once. The arguments of that call
                // are the decided types, written out: what decided them — a
                // default, an upper bound — is no part of the requirement,
                // and neither is which call has it.
                let text: Site = crate::check::show_requirement(&name, &terms).into();
                let key = Rc::new((name.clone(), terms));
                let checked = self.requirements.entry(key.clone()).or_default();
                checked.stands.push((requirement.clone(), call, req));
                if checked.stands.len() == 1 {
                    let args = key.1.iter().map(|term| self.vertex_of(term, scope, &text)).collect();
                    let result = self.g.new_vertex(Kind::Scheme, scope, text.clone());
                    let rule = Rule::Select { name, args, result, site: text, scope, offered: false };
                    self.spawn(rule, (&chain, &Some(key)));
                }
            }
            (rule, eval) => unreachable!("{rule:?} does not settle on {eval:?}"),
        }
        self.in_named_call = false;
        self.boundary = None;
    }
}

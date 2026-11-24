//! §1.2 rules, the recording half: the relations each rule adds once its
//! alternative is settled (G4), target connection, structure propagation
//! (S8), the call boundary (B8), and instantiation (P1–P5).

use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;

use crate::ast::{Sig, Ty};
use crate::graph::{Kind, Site, V};
use crate::ir::{BodyId, Op, Shape, Spec, Tv};
use crate::order::{ClosureId, Ctor, Head, Index, Position, RefKind, ScopeId, Variance};
use crate::reject::Cause;
use crate::rules::{CalleeAlt, Eval, FieldAlt, GradeAlt, Rule, TryAlt};
use crate::solve::{Active, Chain, Closure, Instance, Node, Pending, Solver};

/// The vertices a signature's type parameters stand for in one
/// instantiation (§1.3).
#[derive(Default)]
pub struct TyEnv {
    vars: HashMap<String, V>,
    generics: Vec<String>,
    /// T6-1: brand parameters that no parameter type mentions; a call
    /// creates a new brand for each.
    fresh_brands: Vec<String>,
}

fn brands_in(ty: &Ty, out: &mut Vec<String>) {
    crate::decl::walk(ty, &mut |t| {
        if let Ty::Named { brands, .. } = t {
            out.extend(brands.iter().cloned());
        }
    });
}

impl TyEnv {
    fn of(sig: &Sig) -> TyEnv {
        let mut in_params = Vec::new();
        sig.params.iter().for_each(|p| brands_in(p, &mut in_params));
        let fresh_brands = sig.brands.iter().filter(|b| !in_params.contains(b)).cloned().collect();
        TyEnv { vars: HashMap::new(), generics: sig.generics.clone(), fresh_brands }
    }
}

type Context<'c> = (&'c Chain, &'c Option<(Site, Site)>);

impl Solver<'_> {
    // ---- recording relations -------------------------------------------

    fn spawn(&mut self, rule: Rule, context: Context) {
        let (chain, requirement) = context;
        let (named_call, boundary) = (self.in_named_call, self.boundary);
        let pending = Pending { rule, chain: chain.clone(), requirement: requirement.clone(), named_call, boundary };
        self.rules.push(Some(pending));
    }

    /// S2, and the S8 rule that belongs to the relation.
    fn lower(&mut self, a: V, b: V, site: &Site, unfolded: bool, context: Context) {
        self.g.record_lower(a, b, site.clone());
        let rule = Rule::Propagate { lower: a, upper: b, site: site.clone(), param: false, unfolded };
        self.spawn(rule, context);
    }

    pub fn param_upper(&mut self, a: V, p: V, site: &Site, unfolded: bool, context: Context) {
        self.g.record_param_upper(a, p, site.clone());
        let rule = Rule::Propagate { lower: a, upper: p, site: site.clone(), param: true, unfolded };
        // R1: where no boundary is being worked below, this is one.
        let outer = self.boundary;
        self.boundary = outer.or(Some((a, p)));
        self.spawn(rule, context);
        self.boundary = outer;
    }

    /// §1.2 target connection: a pending rule (see `Rule::Connect`).
    /// `conversions` is true at the root of a call argument (B8-2), false
    /// where B5 connects.
    pub fn connect(&mut self, a: V, p: V, site: &Site, conversions: bool, context: Context) {
        let rule = Rule::Connect { arg: a, param: p, site: site.clone(), conversions, unfolded: false };
        self.spawn(rule, context);
    }

    /// The two cases of §1.2, read now. `arity`: P1-1 makes the target a
    /// vertex with the head `Fn` first.
    #[allow(clippy::too_many_arguments)]
    fn connect_now(
        &mut self,
        a: V,
        p: V,
        site: &Site,
        conversions: bool,
        unfolded: bool,
        arity: Option<usize>,
        context: Context,
    ) {
        // Each scheme writes the head it asks for: schemes of two
        // arities leave two written heads, which S6 rejects at the vertex
        // whichever came first.
        if let Some(n) = arity {
            let arities = self.scheme_arities(a);
            for n in arities.into_iter().chain([n]) {
                self.g.write_head(p, Head::of(Ctor::Fn(n)), site.clone());
            }
        }
        if !self.g.is_written(p) {
            return self.lower(a, p, site, unfolded, context);
        }
        if conversions {
            self.spawn(Rule::Grade { arg: a, param: p, site: site.clone() }, context);
        } else {
            self.param_upper(a, p, site, unfolded, context);
        }
    }

    // ---- building vertices ---------------------------------------------

    fn written_vertex(&mut self, head: Head, children: Vec<(Position, V)>, scope: ScopeId, site: &Site) -> V {
        let v = self.g.new_vertex(Kind::Type, scope, site.clone());
        self.g.write_head(v, head, site.clone());
        for (position, child) in children {
            self.g.set_child(v, position, child);
        }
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
            if let Ty::Named { name, .. } = ty {
                self.reject(Cause::Declaration, [site.clone()], [Site::from(name.as_str())]);
            }
            return fresh(self);
        };
        let mut built = Vec::new();
        for (position, child) in &children {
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
                let v = match env.vars.get(brand) {
                    Some(v) => *v,
                    None if env.fresh_brands.contains(brand) => {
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
            Shape::Plain => self.g.new_vertex(spec.kind, spec.scope, spec.site.clone()),
            Shape::Head(head, children) => {
                let v = self.g.new_vertex(spec.kind, spec.scope, spec.site.clone());
                self.g.write_head(v, head.clone(), spec.site.clone());
                for (position, child) in children {
                    self.g.set_child(v, position.clone(), env[child]);
                }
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
            Shape::ChildOf(parent, position) => self.g.child(env[parent], position.clone()),
        };
        if let Some(domain) = &spec.domain {
            self.g.register_domain(v, domain.clone(), spec.site.clone());
        }
        env.insert(spec.tv, v);
    }

    /// Places the generalized part of a body, or the part that is not.
    pub fn replay(&mut self, body: BodyId, generalized: bool, env: &mut HashMap<Tv, V>, chain: &Chain) {
        let lowered = self.lowered;
        let body = &lowered.bodies[body.0 as usize];
        let context: Context = (chain, &None);
        let part = || body.ops.iter().zip(&body.generalized).filter(|(_, g)| **g == generalized);
        // P1-1: a type vertex used as the callee of an n-argument call is
        // a vertex with the head `Fn`. Whether the callee is a type vertex
        // is what the vertex was made as, whatever the text that names it.
        let callee = |this: &mut Self, env: &HashMap<Tv, V>, op: &Op| {
            let Op::Callee { tv, arity, children, site } = op else {
                return;
            };
            if this.g.kind(env[tv]) != Kind::Type {
                return;
            }
            this.g.write_head(env[tv], Head::of(Ctor::Fn(*arity)), site.clone());
            for (position, child) in children {
                this.g.set_child(env[tv], position.clone(), env[child]);
            }
        };
        // First the vertices that stand alone and the heads P1-1 writes on
        // them, so that no order of statements meets one without its head.
        let mut written_early = Vec::new();
        for (op, _) in part() {
            match op {
                Op::Vertex(spec) if matches!(spec.shape, Shape::Plain | Shape::Ty(_)) => {
                    self.place(spec, env, chain)
                }
                Op::Callee { tv, .. } if env.contains_key(tv) => {
                    callee(self, env, op);
                    written_early.push(op as *const Op);
                }
                _ => {}
            }
        }
        for (op, _) in part() {
            match op {
                Op::Vertex(spec) => self.place(spec, env, chain),
                Op::Callee { .. } if written_early.contains(&(op as *const Op)) => {}
                Op::Callee { .. } => callee(self, env, op),
                Op::Same { a, b } => self.g.merge(env[a], env[b]),
                Op::Connect { arg, target, site, conversions } => {
                    self.connect(env[arg], env[target], site, *conversions, context);
                }
                Op::As { operand, result } => self.g.record_as(env[operand], env[result]),
                Op::Call { name, args, result, site, scope } => {
                    let rule = Rule::Select {
                        name: name.clone(),
                        args: args.iter().map(|a| env[a]).collect(),
                        result: env[result],
                        site: site.clone(),
                        scope: *scope,
                    };
                    self.spawn(rule, context);
                }
                Op::Method { name, receiver, args, result, site, scope } => {
                    let rule = Rule::Receiver {
                        name: name.clone(),
                        receiver: env[receiver],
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
            Some((call, req)) => self.reject(Cause::Requirement, [call.clone()], [req.clone()]),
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
                    (Ctor::Ref, Index::Ref(x), Index::Ref(y)) => x <= y,
                    (Ctor::Record, Index::Names(x), Index::Names(y)) => y.is_subset(x),
                    (_, Index::Names(x), Index::Names(y)) => x.is_subset(y),
                    _ => i1 == i2,
                };
            if !exact_or_coerced {
                return self.not_assignable(lower, upper, site, context);
            }
            if let (Some(n), Index::Ref(kind)) = (array, i2) {
                return self.through_slice_signature(lower, upper, n, *kind, site, context);
            }
        }
        let shared: Vec<Position> =
            a.positions().into_iter().filter(|k| b.positions().contains(k)).collect();
        for position in shared {
            let (ak, bk) = (self.g.child(lower, position.clone()), self.g.child(upper, position));
            match b.variance() {
                Variance::Covariant => {
                    let rule =
                        Rule::Connect { arg: ak, param: bk, site: site.clone(), conversions: false, unfolded: true };
                    self.spawn(rule, context)
                }
                Variance::Invariant => self.g.merge(ak, bk),
            }
        }
    }

    /// B1-1: `(&[T; n]) -> &[T]` or its `&mut` form, instantiated; the
    /// argument goes to its parameter and its result under the original
    /// upper bound.
    fn through_slice_signature(&mut self, arg: V, upper: V, n: u64, kind: RefKind, site: &Site, context: Context) {
        let scope = self.g.vertex(arg).scope;
        let (param, result) = self.slice_signature(n, kind, scope, site);
        self.param_upper(arg, param, site, false, context);
        self.param_upper(result, upper, site, false, context);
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
        }
    }

    // ---- B8: recording a call ------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn call_signature(&mut self, sig: &Sig, args: &[V], result: V, site: &Site, scope: ScopeId, context: Context) {
        if sig.params.len() != args.len() {
            self.reject(Cause::NoAlternative, [site.clone()], [sig.text.clone()]);
            return;
        }
        let mut env = TyEnv::of(sig);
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
        let Pending { rule, chain, requirement, named_call, boundary } =
            self.rules[id].take().expect("only pending rules are applied");
        *self.settled.entry(Node::Rule(id)).or_default() += 1;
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
            // S4: a rule that failed on an input records nothing, and what
            // it would have given a lower bound has a failed input in
            // turn: it is not decided as if nothing had been passed.
            (rule, Eval::Absorb) => {
                let target = match &rule {
                    Rule::Connect { param, .. } => Some(*param),
                    other => other.result(),
                };
                self.failed.extend(target);
            }
            (rule, Eval::Reject(cause, because)) => {
                let on_rigid = match &rule {
                    Rule::Convert { arg, .. } => named_call && self.on_rigid(*arg),
                    _ => false,
                };
                match &requirement {
                    // R1: an unmet requirement is rejected at the call.
                    Some((call, req)) => self.reject(Cause::Requirement, [call.clone()], [req.clone()]),
                    None if on_rigid && matches!(cause, Cause::NoAlternative | Cause::NotAssignable) => {
                        self.reject(Cause::Requirement, [site], because)
                    }
                    None => self.reject(cause, [site], because),
                }
            }
            (Rule::Grade { arg, param, site }, Eval::Grade(chosen)) => match chosen.into_inner() {
                GradeAlt::Direct(slices) => {
                    for (a, p, n) in slices {
                        self.slices.insert((self.g.find(a), self.g.find(p)), n);
                    }
                    self.param_upper(arg, param, &site, false, context)
                }
                GradeAlt::Conversion => self.spawn(Rule::Convert { arg, param, site }, context),
            },
            (Rule::Connect { arg, param, site, conversions, unfolded }, Eval::Connect(arity)) => {
                self.connect_now(arg, param, &site, conversions, unfolded, arity, context);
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
                    self.param_upper(at, from, &site, false, context);
                    at = to;
                }
                for sig in &path.steps {
                    let mut env = TyEnv::of(sig);
                    let from = self.build_ty(&sig.params[0], &mut env, scope, &sig.text);
                    let to = self.build_ty(&sig.ret, &mut env, scope, &sig.text);
                    self.param_upper(at, from, &site, false, context);
                    at = to;
                }
                self.param_upper(at, param, &site, false, context);
            }
            (Rule::Propagate { lower, upper, site, param, .. }, Eval::Propagate { lower: a, upper: b, array }) => {
                self.propagate((lower, upper, param), (a, b), array, &site, context);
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
            (Rule::Receiver { name, receiver, args, result, site, scope }, Eval::Receiver(chosen)) => {
                let adjusted = match chosen.into_inner() {
                    None => receiver,
                    Some(kind) => {
                        let (at, text) = (self.g.vertex(receiver).scope, self.g.site(receiver));
                        let amp = if kind == RefKind::Mut { "&mut " } else { "&" };
                        let v = self.g.new_vertex(Kind::Scheme, at, format!("{amp}({text})").into());
                        self.g.write_head(v, Head::reference(kind), site.clone());
                        // §1.2: the target of the reference is a child
                        // vertex, and so a type vertex.
                        self.g.demand_type(receiver);
                        self.g.set_child(v, Position::Target, receiver);
                        v
                    }
                };
                // B6: from here the method call is the function call.
                let args = std::iter::once(adjusted).chain(args).collect();
                self.spawn(Rule::Select { name, args, result, site, scope }, context);
            }
            (Rule::Field { field, place, assigns, site, inside, .. }, Eval::Field(chosen)) => {
                let FieldAlt::Here(at) = chosen.into_inner() else {
                    unreachable!("the field rule settles on a vertex");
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
                    self.g.merge(slot, place);
                } else {
                    let position = Position::Field(field.clone());
                    let any = self.g.new_vertex(Kind::Type, scope, site.clone());
                    let record = Head::names(Ctor::Record, [field]);
                    let upper = self.written_vertex(record, vec![(position.clone(), any)], scope, &site);
                    self.param_upper(at, upper, &site, false, context);
                    let slot = self.g.child(at, position);
                    self.g.merge(slot, place);
                }
                for (value, assign_site) in assigns {
                    self.connect(value, place, &assign_site, true, context);
                }
            }
            (Rule::Apply { callee, args, result, site }, Eval::Apply(chosen)) => match chosen.into_inner() {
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
            (Rule::Try { error, ret, site, scope }, Eval::Try(chosen)) => {
                let passed = match chosen.into_inner() {
                    TryAlt::Named(name) => {
                        let head = Head::names(Ctor::VariantError, [name.clone()]);
                        self.written_vertex(head, vec![(Position::Payload(name), error)], scope, &site)
                    }
                    TryAlt::Variant => error,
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
            (Rule::Requirement { name, args, call, req, scope }, Eval::Requirement(terms)) => {
                // P10: a requirement is a name and argument types (§1.3);
                // it is checked as one call with arguments of those types,
                // and the same requirement once.
                // The arguments of that call are the decided types, written
                // out: what decided them — a default, an upper bound — is
                // no part of the requirement.
                let _ = args;
                let args = terms.iter().map(|term| self.vertex_of(term, scope, &req)).collect();
                // R1: where it fails, it is rejected at each call that has it.
                let checked = self
                    .requirements
                    .entry((name.clone(), terms))
                    .or_insert_with(|| crate::solve::Checked {
                        first: call.clone(),
                        req: req.clone(),
                        under: requirement.as_ref().map(|(_, under)| under.clone()),
                        calls: Vec::new(),
                    });
                checked.calls.push(call.clone());
                if checked.calls.len() == 1 {
                    let result = self.g.new_vertex(Kind::Scheme, scope, req.clone());
                    let requirement = Some((call.clone(), req));
                    let rule = Rule::Select { name, args, result, site: call, scope };
                    self.spawn(rule, (&chain, &requirement));
                }
            }
            (rule, eval) => unreachable!("{rule:?} does not settle on {eval:?}"),
        }
        self.in_named_call = false;
        self.boundary = None;
    }
}

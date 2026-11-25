//! §1.2 rules, the reading half: what each pending rule reads (S5-5) and,
//! once that is settled, the alternative it settles on (G4). Nothing here
//! records; `apply` does, and takes the `Chosen` this half built.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;

use crate::assign::{self, Grade, Path, Term};
use crate::ast::{Sig, Ty};
use crate::choice::{self, Choice, Chosen, Truth};
use crate::graph::{ClassCtor, Decision, Kind, Site, V};
use crate::order::{ClosureId, Ctor, Head, Index, Position, RefKind, ScopeId};
use crate::reject::Cause;
use crate::solve::{Reader, Solver};

#[derive(Debug)]
pub enum Rule {
    /// B8-2: the grade of an argument at a parameter with a written head.
    /// `root`: the argument is the root of a call's argument, where a
    /// declared conversion may apply (B2-1); otherwise it is the result of a
    /// builtin signature below one, and what no coercion makes fit is not
    /// assignable.
    Grade { arg: V, param: V, site: Site, root: bool },
    /// B2: the declared conversion of an argument — the last of the
    /// ordered alternatives of B8, itself settled when the conversion
    /// paths are exactly one. It waits for the argument to be fully
    /// decided (B2-2); under S9-2 the paths are judged over what is
    /// settled of the argument.
    Convert { arg: V, param: V, site: Site },
    /// S8, with the check of B8-2 where `param` (a parameter upper bound).
    Propagate { lower: V, upper: V, site: Site, param: bool },
    /// P1-1 at a target connection: a vertex that can hold a scheme is
    /// passed to a type vertex whose head no text wrote. Whether what is
    /// passed is a scheme — and so whether the target is a vertex with the
    /// head `Fn` and a parameter upper bound, or takes a general lower
    /// bound (§1.2) — is read of the constructor of what is passed (S5-5),
    /// once that is settled.
    Pass { arg: V, param: V, site: Site, conversions: bool },
    /// B7. `offered`: the candidates left by constructors and domains have
    /// had what they write at the arguments without a constructor recorded
    /// there as upper bounds (`Eval::Offer`), and the call now reads the
    /// decisions of those arguments.
    Select { name: String, args: Vec<V>, result: V, site: Site, scope: ScopeId, offered: bool },
    /// B6, method call. `value`: the receiver as it is; `receiver`: the
    /// place a reference to it has as its target (`ir::Op::Method`).
    Receiver { name: String, receiver: V, value: V, args: Vec<V>, result: V, site: Site, scope: ScopeId },
    /// B6, field access.
    Field { object: V, field: String, place: V, assigns: Vec<(V, Site)>, site: Site, inside: Option<String> },
    /// P1-3 against P3: what kind of callee a value is.
    Apply { callee: V, args: Vec<V>, result: V, site: Site },
    /// P3: the closures of a decided scheme callee.
    Instantiate { callee: V, args: Vec<V>, result: V, site: Site },
    /// B5.
    Try { error: V, ret: V, site: Site, scope: ScopeId },
    /// P10.
    Requirement { name: String, args: Vec<V>, call: Site, req: Site, scope: ScopeId },
}

impl Rule {
    /// §1.2: a rule with alternatives; S9-2 applies to these.
    pub fn is_conditional(&self) -> bool {
        !matches!(
            self,
            Rule::Propagate { .. }
                | Rule::Instantiate { .. }
                | Rule::Requirement { .. }
        )
    }

    /// The vertex of the call expression, for a rule that is a call not
    /// made yet.
    pub fn result(&self) -> Option<V> {
        match self {
            Rule::Select { result, .. }
            | Rule::Receiver { result, .. }
            | Rule::Apply { result, .. }
            | Rule::Instantiate { result, .. } => Some(*result),
            _ => None,
        }
    }

    /// The vertices the rule stands on, as it was made.
    pub fn vertices(&self) -> Vec<V> {
        match self {
            Rule::Grade { arg, param, .. } | Rule::Convert { arg, param, .. } | Rule::Pass { arg, param, .. } => {
                vec![*arg, *param]
            }
            Rule::Propagate { lower, upper, .. } => vec![*lower, *upper],
            Rule::Select { args, result, .. } => args.iter().copied().chain([*result]).collect(),
            Rule::Receiver { receiver, value, args, result, .. } => {
                args.iter().copied().chain([*receiver, *value, *result]).collect()
            }
            Rule::Field { object, place, assigns, .. } => {
                assigns.iter().map(|(value, _)| *value).chain([*object, *place]).collect()
            }
            Rule::Apply { callee, args, result, .. } | Rule::Instantiate { callee, args, result, .. } => {
                args.iter().copied().chain([*callee, *result]).collect()
            }
            Rule::Try { error, ret, .. } => vec![*error, *ret],
            Rule::Requirement { args, .. } => args.clone(),
        }
    }

    pub fn site(&self) -> &Site {
        match self {
            Rule::Grade { site, .. }
            | Rule::Convert { site, .. }
            | Rule::Propagate { site, .. }
            | Rule::Pass { site, .. }
            | Rule::Select { site, .. }
            | Rule::Receiver { site, .. }
            | Rule::Field { site, .. }
            | Rule::Apply { site, .. }
            | Rule::Instantiate { site, .. }
            | Rule::Try { site, .. } => site,
            Rule::Requirement { call, .. } => call,
        }
    }
}

#[derive(Debug)]
pub enum GradeAlt {
    /// Exact match or coercion can hold; with the references at and below
    /// the boundary that go through a builtin signature (B1-1), argument
    /// and parameter: `slices`, through the slice signature, with the
    /// length of the array; `derefs`, through `(&&T) -> &T`.
    Direct { slices: Vec<(V, V, u64)>, derefs: Vec<(V, V)> },
    Conversion,
}

#[derive(Debug)]
pub enum CalleeAlt {
    /// P1-3: the callee has the head `Fn` of this many parameters.
    Signature(usize),
    Scheme,
    /// P1-1: the callee is a type vertex without a written head, which
    /// is one with the head `Fn` of this many parameters.
    Written(usize),
}

#[derive(Debug)]
pub enum TryAlt {
    Named(String),
    Variant,
    Anonymous,
}

#[derive(Debug)]
pub enum FieldAlt {
    Here(V),
    Deref,
}

/// What reading a rule's inputs gave.
#[derive(Debug)]
pub enum Eval {
    /// An input is not settled (S5).
    Blocked,
    /// S9-2: the settled inputs do not determine an alternative.
    Open,
    /// S4: an input failed; the rule fails without a rejection of its own.
    Absorb,
    Reject(Cause, Vec<Site>),
    Grade(Chosen<GradeAlt>),
    /// Whether what is passed is a scheme.
    Pass(bool),
    Convert(Path),
    Propagate { lower: Head, upper: Head, array: Option<u64> },
    Select(Chosen<Rc<Sig>>),
    /// B7: the candidates are not told apart by constructors and domains,
    /// and some arguments have no constructor: for each such vertex, the
    /// heads the candidates left write there.
    Offer(Vec<(V, Vec<(Head, Site)>)>),
    Receiver(Chosen<Option<RefKind>>),
    Field(Chosen<FieldAlt>),
    Apply(Chosen<CalleeAlt>),
    Instantiate(BTreeSet<ClosureId>),
    Try(Chosen<TryAlt>),
    Requirement(Vec<Term>),
}

/// A candidate, its grade at each argument (`None`: not assignable), and
/// for each argument whether everything read for it was settled.
type Graded = (Rc<Sig>, Option<Vec<Grade>>, Vec<bool>);

/// A three-valued conjunction: false wins, then unknown.
fn both(a: Truth, b: Truth) -> Truth {
    match (a, b) {
        (Truth::False, _) | (_, Truth::False) => Truth::False,
        (Truth::Unknown, _) | (_, Truth::Unknown) => Truth::Unknown,
        _ => Truth::True,
    }
}

impl Solver<'_> {
    pub(crate) fn arity(&self, closures: &BTreeSet<ClosureId>) -> Option<usize> {
        let closure = closures.iter().next()?;
        Some(self.lowered.bodies[self.closures[closure.0 as usize].body.0 as usize].params.len())
    }

    /// The numbers of parameters of the closures a scheme vertex holds:
    /// read off the lambda expressions of its class, or off its decision.
    /// Closures of two arities make two heads `Fn` of the type vertex
    /// they are passed to, which S6 rejects there.
    pub fn scheme_arities(&self, v: V) -> BTreeSet<usize> {
        let written: BTreeSet<usize> = self
            .g
            .class_members(v)
            .into_iter()
            .filter_map(|m| self.g.written_head(m).and_then(Head::closures))
            .flat_map(|set| set.iter().map(|c| self.params_of(*c)))
            .collect();
        if !written.is_empty() {
            return written;
        }
        let closures = self.g.decision(v).and_then(Decision::head).and_then(Head::closures);
        closures.into_iter().flatten().map(|c| self.params_of(*c)).collect()
    }

    fn params_of(&self, closure: ClosureId) -> usize {
        self.lowered.bodies[self.closures[closure.0 as usize].body.0 as usize].params.len()
    }

    /// P1-1 from what is written alone: whether the connection can make
    /// its target a vertex with the head `Fn`.
    pub fn may_monomorphize(&self, arg: V, param: V) -> bool {
        let asks = self.g.kind(param) == Kind::Type && !self.g.is_written(param);
        asks && self.g.kind(arg) == Kind::Scheme && self.may_be_scheme(arg)
    }

    /// P1-1: whether a call of `v` may come to write the head `Fn` on it —
    /// it is a type vertex without a written head, or a vertex of its
    /// lower-bound class is, with which S9-1 may make it one vertex.
    pub fn may_be_written_as_callee(&self, v: V) -> bool {
        self.g.ctor(v).is_none() && !self.g.has_ctor_source(v) && !self.g.is_written(v)
    }

    /// Whether the decision of `v` can still be a set of closures: its
    /// written head is one; or it has none, it is no type vertex (§1.2:
    /// one holds types alone, and stays one), and the constructor of its
    /// class is not settled to another or to none (S2-1).
    pub fn may_be_scheme(&self, v: V) -> bool {
        match self.g.written_head(v) {
            Some(head) => head.closures().is_some(),
            None => {
                self.g.kind(v) == Kind::Scheme
                    && !matches!(self.g.ctor(v), Some(ClassCtor::Has(c)) if *c != Ctor::Scheme)
                    && self.g.ctor(v) != Some(&ClassCtor::Absent)
            }
        }
    }

    /// P5: the parameter and result vertices of a function of the
    /// recursive group being solved, which a call that B7 resolves to it
    /// shares — in the form `f(x, a)` or, after B6, `x.f(a)`. The function
    /// is the candidate with its declaration, not any of its name.
    pub fn shared_signature(&self, sig: &Sig) -> Option<(Vec<V>, V)> {
        let same = |other: &Sig| other.name == sig.name && other.text == sig.text;
        let (_, params, result) =
            self.lowered.signatures.iter().find(|(member, _, _)| self.lowered.shared && same(member))?;
        Some((params.iter().map(|p| self.env[p]).collect(), self.env[result]))
    }

    pub fn candidates(&self, name: &str) -> Vec<Rc<Sig>> {
        let local = self.lowered.local_sigs.iter().filter(|s| s.name == name).cloned();
        self.decls.candidates(name).into_iter().chain(local).collect()
    }

    /// §1.3: the candidates of a call are the signatures visible for its
    /// name — in a body, the `where` signatures of the declaration among
    /// them. P7-1: a declared type parameter is a type constructor of its
    /// own there, which no signature but those writes; B7 does the rest.
    /// With the candidates, whether an argument is of such a type — `T`,
    /// `&T` or `&mut T`, as P9-1 lets a requirement name it: a call that
    /// fails on one is an unmet requirement at that call (R1).
    fn candidates_for(&self, reader: &Reader, name: &str, args: &[V]) -> (Vec<Rc<Sig>>, bool) {
        let declares_rigid =
            self.lowered.signatures.iter().any(|(sig, _, _)| !(sig.generics.is_empty() && sig.brands.is_empty()));
        let rigid = |v: V| matches!(reader.ctor(v), Some(ClassCtor::Has(Ctor::Rigid(_))));
        let names_rigid = |a: &V| {
            rigid(*a)
                || reader.ctor(*a) == Some(ClassCtor::Has(Ctor::Ref))
                    && reader.child(*a, &Position::Target).is_some_and(rigid)
        };
        let on_rigid = declares_rigid && args.iter().any(names_rigid);
        (self.candidates(name), on_rigid)
    }

    /// B1-1, B8-2: the length of the array the grade settled to go through
    /// the slice signature under the parameter reference `upper` — for the
    /// argument reference itself, or for a vertex that has it as a general
    /// lower bound: the type parameter of the slice signature one position
    /// above stands for the elements there (S8), at any depth.
    fn settled_slice(&self, lower: V, upper: V) -> Option<u64> {
        let (lower, upper) = (self.g.find(lower), self.g.find(upper));
        let mut below = vec![lower];
        let mut next = 0;
        while let Some(at) = below.get(next).copied() {
            next += 1;
            for edge in &self.g.vertex(at).lowers {
                let from = self.g.find(edge.other);
                if !below.contains(&from) {
                    below.push(from);
                }
            }
        }
        let settled = |((a, p), n): (&(V, V), &u64)| {
            (self.g.find(*p) == upper && below.contains(&self.g.find(*a))).then_some(*n)
        };
        // Arrays of two lengths under one parameter are no one array.
        let lengths: BTreeSet<u64> = self.slices.iter().filter_map(settled).collect();
        lengths.first().copied().filter(|_| lengths.len() == 1)
    }

    /// The head a signature writes at the root of a type, `None` for a
    /// type parameter and for `_`.
    pub fn sig_head(&self, sig: &Sig, ty: &Ty) -> Option<Head> {
        match ty {
            Ty::Named { name, args, .. } if args.is_empty() && sig.generics.contains(name) => None,
            Ty::Named { name, .. } if name.starts_with('\'') => Some(Head::of(Ctor::Rigid(name.clone()))),
            _ => self.decls.head_of(ty).map(|(head, _)| head),
        }
    }

    /// The decided type below `v` (S4-3 holds for `v`).
    pub fn full_term(&self, v: V) -> Term {
        let Some(head) = self.g.decision(v).and_then(Decision::head) else {
            return Term::Any(Vec::new());
        };
        let children = head
            .positions()
            .into_iter()
            .filter_map(|k| self.g.existing_child(v, &k).map(|c| (k, self.full_term(c))))
            .collect();
        Term::node(head, children)
    }

    /// What is settled of the type below `v`: decided heads, written heads
    /// (which the text settles), constructors as `reader` reads them — the
    /// same reading every conditional rule has under S9-2 — and `Any`
    /// elsewhere.
    ///
    /// The walk ends because types are finite trees: a vertex met again
    /// below itself is `Any` — nothing is settled of a type that is not
    /// finite (S7) — and every other chain of child vertices ends.
    fn settled_term(&self, reader: &Reader, v: V) -> Term {
        self.settled_term_below(reader, v, &mut Vec::new())
    }

    fn settled_term_below(&self, reader: &Reader, v: V, above: &mut Vec<V>) -> Term {
        let v = self.g.find(v);
        if above.contains(&v) {
            return Term::Any(Vec::new());
        }
        let domains = || self.g.vertex(v).domains.iter().map(|(d, _)| d.clone()).collect();
        let mut below = |positions: Vec<Position>| -> BTreeMap<Position, Term> {
            above.push(v);
            let terms = positions
                .into_iter()
                .filter_map(|k| self.g.existing_child(v, &k).map(|c| (k, self.settled_term_below(reader, c, above))))
                .collect();
            above.pop();
            terms
        };
        if let Some(Decision::Head(head, _)) = self.g.decision(v) {
            return Term::node(head, below(head.positions()));
        }
        if let Some(head) = self.g.written_head(v) {
            return Term::node(head, below(head.positions()));
        }
        match reader.ctor(v) {
            Some(ClassCtor::Has(ctor)) => {
                let existing = self.g.vertex(v).children.keys().cloned().collect();
                // A constructor with one index has that index (T1).
                let single = !matches!(ctor, Ctor::Ref | Ctor::Record | Ctor::Enum(..) | Ctor::VariantError | Ctor::Scheme);
                Term::Node { ctor, index: single.then_some(Index::Unit), children: below(existing) }
            }
            _ => Term::Any(domains()),
        }
    }

    /// The written heads below a parameter vertex; one met again below
    /// itself writes no finite type (S7).
    fn written_term(&self, reader: &Reader, p: V) -> Term {
        self.written_term_below(reader, p, &mut Vec::new())
    }

    fn written_term_below(&self, reader: &Reader, p: V, above: &mut Vec<V>) -> Term {
        let Some(head) = reader.written_head(p).filter(|_| !above.contains(&p)) else {
            return Term::Any(Vec::new());
        };
        above.push(p);
        let children = head
            .positions()
            .into_iter()
            .filter_map(|k| self.g.own_child(p, &k).map(|c| (k, self.written_term_below(reader, c, above))))
            .collect();
        above.pop();
        Term::node(head, children)
    }

    /// B7-1: what is settled of an argument at the positions where the
    /// parameter writes a constructor. `absorbed` is set where a class is
    /// in conflict. `with_index` also reads the decisions of the argument
    /// vertices at those positions (B7-3).
    fn arg_term(&self, reader: &Reader, a: V, p: &Term, with_index: bool, absorbed: &mut bool) -> Term {
        self.arg_term_at(reader, a, p, with_index, None, absorbed)
    }

    fn arg_term_at(
        &self,
        reader: &Reader,
        a: V,
        p: &Term,
        with_index: bool,
        above: Option<&Ctor>,
        absorbed: &mut bool,
    ) -> Term {
        // `above`: the constructor of the argument vertex one position up;
        // none at the root.
        let (root, below_ref) = (above.is_none(), above == Some(&Ctor::Ref));
        let Term::Node { ctor: param_ctor, children: param_children, .. } = p else {
            return Term::Any(Vec::new());
        };
        let domains = || self.g.vertex(a).domains.iter().map(|(d, _)| d.clone()).collect();
        let ctor = match reader.ctor(a) {
            None => return Term::Any(domains()),
            // B7-3: the decision of an argument without a constructor —
            // what it came to with the upper bounds the candidates
            // offered it.
            Some(ClassCtor::Absent) if with_index => {
                return match reader.decision(a) {
                    Some(Decision::Head(head, _)) => Term::node(&head, BTreeMap::new()),
                    Some(Decision::Rejected) => {
                        *absorbed = true;
                        Term::Any(Vec::new())
                    }
                    None => Term::Any(domains()),
                };
            }
            Some(ClassCtor::Absent) => return Term::Any(domains()),
            Some(ClassCtor::Conflict) => {
                *absorbed = true;
                return Term::Any(Vec::new());
            }
            Some(ClassCtor::Has(ctor)) => ctor,
        };
        // Below the root the decision says more than the constructor
        // only where a coercion keeps the constructor (B1): a reference,
        // a record, an error of variants, an enum.
        let parts = root || matches!(ctor, Ctor::Ref | Ctor::Record | Ctor::VariantError | Ctor::Enum(..));
        let index: Option<Index> = if with_index && parts {
            match reader.decision(a) {
                Some(Decision::Head(Head::Of { index, .. }, _)) => Some(index),
                Some(Decision::Head(Head::Bottom, _)) => return Term::Bottom,
                Some(Decision::Rejected) => {
                    *absorbed = true;
                    None
                }
                None => None,
            }
        } else {
            None
        };
        let same_shape = ctor == *param_ctor || matches!((&ctor, param_ctor), (Ctor::Array(_), Ctor::Slice));
        let mut children = BTreeMap::new();
        // B1-1 `(&&T) -> &T`: a reference below a reference, against a
        // written constructor that is none. The argument vertex that
        // corresponds to the parameter's position (B7-1) is what this
        // reference refers to.
        if below_ref && ctor == Ctor::Ref && *param_ctor != Ctor::Ref {
            if let Some(inner) = reader.child(a, &Position::Target) {
                let inner = self.arg_term_at(reader, inner, p, with_index, Some(&ctor), absorbed);
                children.insert(Position::Target, inner);
            }
            return Term::Node { ctor, index, children };
        }
        for (position, pk) in param_children.iter().filter(|_| same_shape) {
            if let Some(ak) = reader.child(a, position) {
                // B7-3: the decision is read of the argument vertex at
                // the position where identity and coercion part — a
                // reference below `Option` as one at the root.
                let below = self.arg_term_at(reader, ak, pk, with_index, Some(&ctor), absorbed);
                children.insert(position.clone(), below);
            }
        }
        Term::Node { ctor, index, children }
    }

    /// B7: the heads a candidate's parameter writes where the argument has
    /// no constructor — at the root, or at a position below a constructor
    /// the two share.
    fn offers_at(&self, reader: &Reader, a: V, p: &Term, candidate: &Site, offers: &mut Vec<(V, Vec<(Head, Site)>)>) {
        let (Term::Node { ctor: param_ctor, children, .. }, Some(head)) = (p, p.head()) else {
            return;
        };
        match reader.ctor(a) {
            // A vertex that has its decision takes nothing more (G2): the
            // call reads the decision as it is.
            Some(ClassCtor::Absent) if self.g.decision(a).is_some() => {}
            Some(ClassCtor::Absent) => {
                let v = self.g.find(a);
                let at = match offers.iter().position(|(on, _)| *on == v) {
                    Some(at) => at,
                    None => {
                        offers.push((v, Vec::new()));
                        offers.len() - 1
                    }
                };
                let offer = (head, candidate.clone());
                if !offers[at].1.contains(&offer) {
                    offers[at].1.push(offer);
                }
            }
            Some(ClassCtor::Has(ctor)) if ctor == *param_ctor => {
                for (position, pk) in children {
                    if let Some(ak) = self.g.existing_child(a, position) {
                        self.offers_at(reader, ak, pk, candidate, offers);
                    }
                }
            }
            _ => {}
        }
    }

    /// B8-2: whether exact match or coercion can hold, from the
    /// constructors of the argument at the parameter's written positions.
    /// `above`: the parameter vertices the walk came down through.
    #[allow(clippy::too_many_arguments)]
    fn direct_can_hold(
        &self,
        reader: &Reader,
        a: V,
        p: V,
        below_ref: bool,
        absorbed: &mut bool,
        slices: &mut Vec<(V, V, u64)>,
        derefs: &mut Vec<(V, V)>,
        above: &mut Vec<V>,
    ) -> Truth {
        // A parameter met again below itself writes no finite type to
        // compare with (S7).
        let Some(head) = reader.written_head(p).filter(|_| !above.contains(&p)).cloned() else {
            return Truth::True;
        };
        // The text wrote two heads on the parameter: there is no one
        // written constructor to hold the argument against, and the
        // parameter's decision, which the boundary is checked by (B8-2), is
        // a rejection (S6). The rule is absorbed (S4).
        if self.g.own_heads_differ(p) {
            *absorbed = true;
            return Truth::Unknown;
        }
        let ctor = match reader.ctor(a) {
            None => return Truth::Unknown,
            Some(ClassCtor::Absent) => return Truth::True,
            Some(ClassCtor::Conflict) => {
                *absorbed = true;
                return Truth::Unknown;
            }
            Some(ClassCtor::Has(ctor)) => ctor,
        };
        let Some(param_ctor) = head.ctor() else {
            return Truth::False;
        };
        let coerces = match (&ctor, param_ctor) {
            // B1-1 array to slice below a reference; B1-3.
            (Ctor::Array(_), Ctor::Slice) => below_ref,
            (Ctor::Scheme, Ctor::Fn(_)) => return Truth::True,
            _ => false,
        };
        if ctor != *param_ctor && !coerces {
            return Truth::False;
        }
        let mut truth = Truth::True;
        for position in head.positions() {
            let written = |pk: &V| reader.written_head(*pk).is_some();
            let Some(pk) = self.g.own_child(p, &position).filter(written) else {
                continue;
            };
            let at_child = match reader.child(a, &position) {
                Some(ak) => {
                    // B1-1: an array below this reference, against a
                    // written slice — the reference goes through the
                    // slice signature.
                    let slice = self.g.own_head(pk).and_then(Head::ctor) == Some(&Ctor::Slice);
                    if let (true, true, Some(ClassCtor::Has(Ctor::Array(n)))) = (ctor == Ctor::Ref, slice, reader.ctor(ak)) {
                        slices.push((self.g.find(a), self.g.find(p), n));
                    }
                    // B1-1 `(&&T) -> &T`: a reference below this reference,
                    // against a written constructor that is none — the
                    // reference goes through the signature, and what its
                    // result holds is graded at the boundary that makes.
                    let written_ref = self.g.own_head(pk).and_then(Head::ctor) == Some(&Ctor::Ref);
                    if ctor == Ctor::Ref && !written_ref && reader.ctor(ak) == Some(ClassCtor::Has(Ctor::Ref)) {
                        derefs.push((self.g.find(a), self.g.find(p)));
                        continue;
                    }
                    above.push(p);
                    let truth =
                        self.direct_can_hold(reader, ak, pk, ctor == Ctor::Ref, absorbed, slices, derefs, above);
                    above.pop();
                    truth
                }
                None => Truth::Unknown,
            };
            truth = both(truth, at_child);
        }
        truth
    }

    fn select(&self, reader: &Reader, name: &str, args: &[V], offered: bool) -> Eval {
        let (candidates, on_rigid) = self.candidates_for(reader, name, args);
        if reader.strict && reader.is_blocked() {
            return Eval::Blocked;
        }
        // R1: a call on a rigid type parameter that no candidate takes
        // fails for want of a `where` signature (P7-1).
        match self.select_among(reader, candidates, args, offered) {
            Eval::Reject(Cause::NoAlternative, because) if on_rigid => Eval::Reject(Cause::Requirement, because),
            eval => eval,
        }
    }

    fn select_among(&self, reader: &Reader, candidates: Vec<Rc<Sig>>, args: &[V], offered: bool) -> Eval {
        let texts = |sigs: &[Rc<Sig>]| sigs.iter().map(|s| s.text.clone()).collect::<Vec<Site>>();
        if let [only] = &candidates[..] {
            // B8: a single candidate is the one, with no condition to read.
            let Choice::Chosen(chosen) = choice::unordered([(only.clone(), Truth::True)]) else {
                unreachable!("one true alternative is chosen");
            };
            return Eval::Select(chosen);
        }
        let mut absorbed = false;
        let graded = |with_index: bool, absorbed: &mut bool| -> Vec<Graded> {
            candidates
                .iter()
                .map(|sig| {
                    let unsettled = || reader.blocked.borrow().len() + reader.missing.borrow().len();
                    let mut settled = Vec::new();
                    let mut vars = HashMap::new();
                    let grades: Option<Vec<Grade>> = if sig.params.len() != args.len() {
                        None
                    } else {
                        // Every argument is read, also past one that is not
                        // assignable: a failed input must be seen (S4).
                        let each: Vec<Option<Grade>> = sig
                            .params
                            .iter()
                            .zip(args)
                            .map(|(ty, a)| {
                                let before = unsettled();
                                let p = assign::term_of(self.decls, ty, &sig.generics, &mut vars);
                                let a = self.arg_term(reader, *a, &p, with_index, absorbed);
                                settled.push(unsettled() == before);
                                assign::grade(&a, &p, &self.conversions)
                            })
                            .collect();
                        each.into_iter().collect()
                    };
                    (sig.clone(), grades, settled)
                })
                .collect()
        };
        // B7-1: each candidate reads the constructors and the domains of
        // the argument at the positions its parameters write; B7-2: it is
        // true where some extension of them is assignable.
        let by_ctor = graded(false, &mut absorbed);
        if absorbed {
            return Eval::Absorb;
        }
        if reader.strict && reader.is_blocked() {
            return Eval::Blocked;
        }
        let truth = |grades: &Option<Vec<Grade>>, settled: &[bool]| match grades {
            None => Truth::False,
            Some(_) if settled.contains(&false) => Truth::Unknown,
            Some(_) => Truth::True,
        };
        let alternatives = by_ctor.iter().map(|(sig, grades, settled)| (sig.clone(), truth(grades, settled)));
        let live = match choice::unordered(alternatives) {
            Choice::Chosen(chosen) => return Eval::Select(chosen),
            Choice::Open => {
                // S9-2: one candidate may still be strictly above every
                // other that is not false, on the arguments settled: a
                // direct match there against a conversion, and nowhere
                // below.
                let coarse = |g: &Grade| u8::from(*g != Grade::Conversion);
                let live: Vec<&Graded> = by_ctor.iter().filter(|(_, grades, _)| grades.is_some()).collect();
                let above = |a: &&Graded, b: &&Graded| {
                    let (Some(ga), Some(gb)) = (&a.1, &b.1) else {
                        return false;
                    };
                    let pairs = || ga.iter().zip(gb).zip(a.2.iter().zip(&b.2));
                    pairs().all(|((x, y), _)| coarse(x) >= coarse(y))
                        && pairs().any(|((x, y), (sx, sy))| *sx && *sy && coarse(x) > coarse(y))
                };
                return match choice::dominant(live, above) {
                    Ok(chosen) => Eval::Select(chosen.map(|graded| graded.0.clone())),
                    Err(_) => Eval::Open,
                };
            }
            // R1: every candidate is false — all of them are the cause.
            Choice::NoneTrue => return Eval::Reject(Cause::NoAlternative, texts(&candidates)),
            Choice::Several(live) => live,
        };
        // B7-3: first by constructor alone (a conversion against the rest),
        // then, where that ties, by the decisions (exact against coercion).
        let rank = |table: &[Graded], coarse: bool| {
            let table: Vec<(Rc<Sig>, Vec<Grade>)> = table
                .iter()
                .filter_map(|(sig, grades, _)| Some((sig.clone(), grades.clone()?)))
                .collect();
            move |sig: &Rc<Sig>| -> Vec<Grade> {
                let row = table.iter().find(|(s, _)| Rc::ptr_eq(s, sig)).map(|(_, g)| g.clone());
                let coarsen = |g: Grade| if coarse && g == Grade::Exact { Grade::Coercion } else { g };
                row.unwrap_or_default().into_iter().map(coarsen).collect()
            }
        };
        let live = match choice::best(live, rank(&by_ctor, true)) {
            Ok(chosen) => return Eval::Select(chosen),
            Err(live) => live,
        };
        // The candidates left are told apart by nothing settled. An
        // argument without a constructor takes what they write at its
        // place as upper bounds, all at once, and is decided with them;
        // the call then reads that decision.
        if !offered {
            let mut offers: Vec<(V, Vec<(Head, Site)>)> = Vec::new();
            for sig in live.iter().filter(|sig| sig.params.len() == args.len()) {
                let mut vars = HashMap::new();
                for (ty, a) in sig.params.iter().zip(args) {
                    let p = assign::term_of(self.decls, ty, &sig.generics, &mut vars);
                    self.offers_at(reader, *a, &p, &sig.text, &mut offers);
                }
            }
            if !offers.is_empty() {
                return Eval::Offer(offers);
            }
        }
        let by_decision = graded(true, &mut absorbed);
        if absorbed {
            return Eval::Absorb;
        }
        if reader.is_blocked() {
            return if reader.strict { Eval::Blocked } else { Eval::Open };
        }
        // With the decisions read, a candidate may have turned false.
        let still = |sig: &Rc<Sig>| {
            by_decision.iter().any(|(s, grades, _)| Rc::ptr_eq(s, sig) && grades.is_some())
        };
        let all = texts(&live);
        let live = match choice::unordered(live.into_iter().map(|sig| (sig.clone(), Truth::of(still(&sig))))) {
            Choice::Chosen(chosen) => return Eval::Select(chosen),
            Choice::Several(live) => live,
            Choice::NoneTrue | Choice::Open => return Eval::Reject(Cause::NoAlternative, all),
        };
        match choice::best(live, rank(&by_decision, false)) {
            Ok(chosen) => Eval::Select(chosen),
            Err(live) => Eval::Reject(Cause::NoAlternative, texts(&live)),
        }
    }

    /// Reads the inputs of rule `id` and settles on its alternative.
    pub fn evaluate(&self, id: usize, reader: &Reader) -> Eval {
        let pending = self.rules[id].as_ref().expect("only pending rules are evaluated");
        let unsettled = || if reader.strict { Eval::Blocked } else { Eval::Open };
        match &pending.rule {
            Rule::Grade { arg, param, root, .. } => {
                let mut absorbed = false;
                let (mut slices, mut derefs) = (Vec::new(), Vec::new());
                let direct = self.direct_can_hold(
                    reader,
                    *arg,
                    *param,
                    false,
                    &mut absorbed,
                    &mut slices,
                    &mut derefs,
                    &mut Vec::new(),
                );
                if absorbed {
                    return Eval::Absorb;
                }
                if reader.strict && reader.is_blocked() {
                    return Eval::Blocked;
                }
                // B8-2 judges on the settled constructors alone: what they
                // do not refute can hold.
                let (direct, conversion) = match direct {
                    Truth::False => (Truth::False, Truth::True),
                    _ => (Truth::True, Truth::False),
                };
                let alternatives = [(GradeAlt::Direct { slices, derefs }, direct), (GradeAlt::Conversion, conversion)];
                match choice::ordered(alternatives) {
                    // B2-1: a declared conversion applies at the root of a
                    // call's argument and nowhere below.
                    Choice::Chosen(chosen) if !root && matches!(chosen.get(), GradeAlt::Conversion) => {
                        Eval::Reject(Cause::NotAssignable, vec![self.g.site(*arg), self.g.site(*param)])
                    }
                    Choice::Chosen(chosen) => Eval::Grade(chosen),
                    _ => unsettled(),
                }
            }
            Rule::Convert { arg, param, .. } => {
                let full = reader.full(*arg);
                let a = match full {
                    Some(false) => return Eval::Absorb,
                    Some(true) => self.full_term(*arg),
                    None if reader.strict => return Eval::Blocked,
                    // S9-2: the paths some extension of the settled part
                    // of the argument has.
                    None => self.settled_term(reader, *arg),
                };
                let p = self.written_term(reader, *param);
                let arity = self
                    .g
                    .decision(*arg)
                    .and_then(Decision::head)
                    .and_then(Head::closures)
                    .and_then(|set| set.iter().next())
                    .map(|c| self.lowered.bodies[self.closures[c.0 as usize].body.0 as usize].params.len());
                let mut paths = assign::conversion_paths(&a, &p, &self.conversions, arity);
                let types = [self.g.site(*arg), self.g.site(*param)];
                // The slice signature is instantiated for the argument's
                // kind of reference, which must be settled.
                let kind_open = |path: &Path| matches!(path.coercion, Some(assign::Coercion::Slice(_, None)));
                match paths.len() {
                    1 if kind_open(&paths[0]) => unsettled(),
                    1 => Eval::Convert(paths.remove(0)),
                    0 => Eval::Reject(Cause::NotAssignable, types.to_vec()),
                    // More may be settled later, and fewer paths left.
                    _ if full.is_none() && !a.is_ground() => Eval::Open,
                    _ => {
                        let steps = paths.iter().flat_map(|p| p.steps.iter().map(|s| s.text.clone()));
                        Eval::Reject(Cause::NotAssignable, steps.chain(types).collect())
                    }
                }
            }
            Rule::Propagate { lower, upper, param, .. } => {
                let (a, b) = (reader.decision(*lower), reader.decision(*upper));
                let (Some(a), Some(b)) = (a, b) else {
                    return Eval::Blocked;
                };
                let (Decision::Head(a, _), Decision::Head(b, _)) = (a, b) else {
                    return Eval::Absorb;
                };
                // B1-1: whether the reference goes through the slice
                // signature was settled with the grade of the boundary
                // (B8-2). S8 reads the two decisions and nothing else.
                let array = param.then(|| self.settled_slice(*lower, *upper)).flatten();
                Eval::Propagate { lower: a, upper: b, array }
            }
            Rule::Pass { arg, .. } => match reader.ctor(*arg) {
                // S9-2: the class has no source, and none can come to it
                // but through the rules of the component — this one, which
                // brings none: what is passed is no scheme.
                None if !reader.strict => Eval::Pass(false),
                None => unsettled(),
                Some(ClassCtor::Conflict) => Eval::Absorb,
                Some(ctor) => Eval::Pass(ctor == ClassCtor::Has(Ctor::Scheme)),
            },
            Rule::Select { name, args, offered, .. } => self.select(reader, name, args, *offered),
            // B6, the column of the receiver: the heads of the first
            // parameters of the candidates.
            Rule::Receiver { name, receiver, .. } => {
                let candidates = self.candidates_for(reader, name, &[*receiver]).0;
                let firsts: Vec<Option<Head>> = candidates
                    .iter()
                    .filter_map(|s| s.params.first().map(|first| self.sig_head(s, first)))
                    .collect();
                let as_is = match reader.ctor(*receiver) {
                    None => return unsettled(),
                    Some(ClassCtor::Conflict) => return Eval::Absorb,
                    // "`x` as it is", with a constructor: it is the first
                    // parameter's. A first parameter that writes no
                    // constructor — a type parameter, `_` — has none for
                    // `x` to differ from.
                    Some(ClassCtor::Has(c)) => {
                        firsts.iter().any(|h| h.as_ref().is_none_or(|h| h.ctor() == Some(&c)))
                    }
                    // "`x` as it is", without one: the first parameter is
                    // no reference.
                    Some(ClassCtor::Absent) => {
                        firsts.iter().any(|h| h.as_ref().and_then(Head::ctor) != Some(&Ctor::Ref))
                    }
                };
                // The other alternatives, in their order: the reference
                // added is exactly the head of the first parameter.
                let adds = |kind: RefKind| Truth::of(firsts.contains(&Some(Head::reference(kind))));
                let alternatives = [
                    (None, Truth::of(as_is)),
                    (Some(RefKind::Mut), adds(RefKind::Mut)),
                    (Some(RefKind::Shared), adds(RefKind::Shared)),
                ];
                match choice::ordered(alternatives) {
                    Choice::Chosen(chosen) => Eval::Receiver(chosen),
                    // No alternative is true: rejected at the call, for
                    // every alternative (R1).
                    _ => Eval::Reject(
                        Cause::NoAlternative,
                        candidates.iter().map(|s| s.text.clone()).collect(),
                    ),
                }
            }
            // B6, the column of the field: `x` as it is where its
            // constructor is no reference, or it has none; `*x` where it
            // is one, and then the same of the target.
            // B6, the column of the field, for one vertex: `x` as it is
            // where its constructor is no reference, `*x` where it is one.
            // The rule of the vertex below is another rule (`apply`).
            Rule::Field { object, .. } => {
                let is_ref = match reader.ctor(*object) {
                    None => return unsettled(),
                    Some(ClassCtor::Conflict) => return Eval::Absorb,
                    Some(ctor) => ctor == ClassCtor::Has(Ctor::Ref),
                };
                let alternatives =
                    [(FieldAlt::Here(*object), Truth::of(!is_ref)), (FieldAlt::Deref, Truth::of(is_ref))];
                let Choice::Chosen(chosen) = choice::ordered(alternatives) else {
                    unreachable!("one of the two conditions holds");
                };
                Eval::Field(chosen)
            }
            Rule::Apply { callee, args, .. } => {
                let open_type = |v: V| self.g.kind(v) == Kind::Type && reader.written_head(v).is_none();
                let ctor = match reader.ctor(*callee) {
                    // S3-3, under S9: no rule but the calls themselves can
                    // still give the class a constructor.
                    None if !reader.strict && open_type(*callee) => ClassCtor::Absent,
                    None => return unsettled(),
                    Some(ClassCtor::Conflict) => return Eval::Absorb,
                    Some(ctor) => ctor,
                };
                let arity = match &ctor {
                    ClassCtor::Has(Ctor::Fn(n)) => Some(*n),
                    _ => None,
                };
                let signature = arity.map(|n| (CalleeAlt::Signature(n), Truth::True));
                let scheme = (CalleeAlt::Scheme, Truth::of(ctor == ClassCtor::Has(Ctor::Scheme)));
                let written = (ctor == ClassCtor::Absent && open_type(*callee))
                    .then_some((CalleeAlt::Written(args.len()), Truth::True));
                let alternatives = signature.into_iter().chain(written).chain([scheme]);
                match choice::ordered(alternatives) {
                    Choice::Chosen(chosen) => Eval::Apply(chosen),
                    // P1-3 and P3 name the callees there are: a vertex
                    // with the head `Fn`, and a scheme. A value of another
                    // constructor, or of none where P1-1 gives it no head,
                    // is neither: rejected at the call (R1).
                    _ => Eval::Reject(Cause::NoAlternative, vec![self.g.site(*callee)]),
                }
            }
            Rule::Instantiate { callee, .. } => match reader.decision(*callee) {
                None => Eval::Blocked,
                Some(decision) => match decision.head().and_then(Head::closures) {
                    Some(closures) => Eval::Instantiate(closures.clone()),
                    None => Eval::Absorb,
                },
            },
            Rule::Try { error, .. } => {
                let ctor = match reader.ctor(*error) {
                    None => return unsettled(),
                    Some(ClassCtor::Conflict) => return Eval::Absorb,
                    // B5-4.
                    Some(ClassCtor::Absent) => {
                        return Eval::Reject(Cause::NoAlternative, vec![self.g.site(*error)]);
                    }
                    Some(ClassCtor::Has(ctor)) => ctor,
                };
                // B5-1: a named type `N` — an `enum`, a `struct`, an
                // external type.
                let named = match &ctor {
                    Ctor::Enum(name, _) | Ctor::Struct { name, .. } | Ctor::Extern { name, .. } => {
                        Some((TryAlt::Named(name.clone()), Truth::True))
                    }
                    _ => None,
                };
                // B5-2: a variant `Error`; B5-3: every other constructor
                // is a type without a name.
                let variant = ctor == Ctor::VariantError;
                let alternatives = named
                    .into_iter()
                    .chain([(TryAlt::Variant, Truth::of(variant)), (TryAlt::Anonymous, Truth::True)]);
                let Choice::Chosen(chosen) = choice::ordered(alternatives) else {
                    unreachable!("the last alternative is true");
                };
                Eval::Try(chosen)
            }
            // P10: the requirement is over the decided type arguments.
            Rule::Requirement { args, .. } => {
                let full: Vec<Option<bool>> = args.iter().map(|a| reader.full(*a)).collect();
                if full.contains(&None) {
                    return Eval::Blocked;
                }
                if full.contains(&Some(false)) {
                    return Eval::Absorb;
                }
                Eval::Requirement(args.iter().map(|a| self.full_term(*a)).collect())
            }
        }
    }
}

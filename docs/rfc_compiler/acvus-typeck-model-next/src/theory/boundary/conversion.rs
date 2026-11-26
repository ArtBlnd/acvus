//! Dimension 3 partial-term assignability (`B1`, `B7-2`, `B7-3`) and declared
//! conversion path resolution (`B2`, `S9-2`).

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::{BrandId, Name};
use crate::primitive::domain::{DomainConstraint, DomainState, VertexKind};
use crate::primitive::scope::Scopes;
use crate::primitive::ty::{Constructor, Head, Mutability, PartKey, Type, Variance};
use crate::store::id::Arena;
use crate::theory::boundary::coercion::ConversionGrade;
use crate::theory::core::{
    ConstraintGraph, ConstructorState, DecisionStage, TaskId, VertexDecision, VertexId,
};
use crate::theory::poly::decl::{ConversionDecl, ConversionId};

/// Existentially-open partial type term (`B7-2`, `B2`, `S9-2`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum PType {
    /// Unsettled subterm constrained only by registered domains (`T5`).
    Any(Vec<DomainConstraint>),
    /// Polymorphic signature type variable.
    Var(u32),
    /// Bottom head `!` (`T2-1`).
    Never,
    /// Constructor node; `head` is `None` when only a multi-index constructor is settled.
    Node {
        ctor: Constructor,
        head: Option<Head>,
        children: BTreeMap<PartKey, PType>,
        stage2: bool,
    },
}

/// Optional 1-step leading coercion (`B1`) preceding a declared conversion path (`B2-2`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum LeadingCoercion {
    /// `B1-1`: `(&mut T) -> &T`.
    Shared,
    /// `B1-1`: `(&[T; len]) -> &[T]` or `(&mut [T; len]) -> &mut [T]`.
    Slice {
        len: usize,
        mutability: Option<Mutability>,
    },
    /// `B1-2`: Single-constructor index coercion to `Head` (`Object`, `Enum`, `VariantError`).
    Index(Head),
    /// `B1-3`: Polymorphic function scheme to `Fn` of `arity` parameters.
    Fn(usize),
}

/// A simple sequence of declared conversions after at most one leading coercion (`B2-2`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ConversionPath {
    pub leading: Option<LeadingCoercion>,
    pub steps: Vec<ConversionId>,
    pub output: PType,
}

impl PType {
    pub fn node(head: &Head, children: BTreeMap<PartKey, PType>, stage2: bool) -> Self {
        match head {
            Head::Never => Self::Never,
            other => Self::Node {
                ctor: other.constructor().expect("non-Never head has constructor"),
                head: Some(other.clone()),
                children,
                stage2,
            },
        }
    }

    pub fn is_ground(&self) -> bool {
        match self {
            Self::Never => true,
            Self::Any(_) | Self::Var(_) => false,
            Self::Node { head, children, .. } => {
                head.is_some() && children.values().all(Self::is_ground)
            }
        }
    }

    fn opened(&self) -> Self {
        match self {
            Self::Var(_) => Self::Any(Vec::new()),
            Self::Node {
                ctor,
                head,
                children,
                stage2,
            } => Self::Node {
                ctor: ctor.clone(),
                head: head.clone(),
                children: children.iter().map(|(k, v)| (k.clone(), v.opened())).collect(),
                stage2: *stage2,
            },
            other => other.clone(),
        }
    }

    fn shift(&self, offset: u32) -> Self {
        match self {
            Self::Var(n) => Self::Var(n + offset),
            Self::Node {
                ctor,
                head,
                children,
                stage2,
            } => Self::Node {
                ctor: ctor.clone(),
                head: head.clone(),
                children: children
                    .iter()
                    .map(|(k, v)| (k.clone(), v.shift(offset)))
                    .collect(),
                stage2: *stage2,
            },
            other => other.clone(),
        }
    }

    fn max_var(&self) -> u32 {
        match self {
            Self::Var(n) => n + 1,
            Self::Node { children, .. } => children.values().map(Self::max_var).max().unwrap_or(0),
            _ => 0,
        }
    }

    fn depth(&self) -> usize {
        match self {
            Self::Node { children, .. } => 1 + children.values().map(Self::depth).max().unwrap_or(0),
            Self::Never => 1,
            Self::Any(_) | Self::Var(_) => 0,
        }
    }
}

fn unique_head_of_ctor(ctor: &Constructor, enums: &BTreeMap<Name, crate::theory::poly::decl::EnumDecl>) -> Option<Head> {
    let _ = enums;
    match ctor {
        Constructor::Ref
        | Constructor::Object
        | Constructor::Enum(_)
        | Constructor::VariantError
        | Constructor::Scheme => None,
        Constructor::Tuple(n) => Some(Head::Tuple(*n)),
        Constructor::Array(n) => Some(Head::Array(*n)),
        Constructor::Slice => Some(Head::Slice),
        Constructor::Option => Some(Head::Option),
        Constructor::Result => Some(Head::Result),
        Constructor::AnonError => Some(Head::AnonError),
        Constructor::Fn(n) => Some(Head::Fn(*n)),
        Constructor::Struct(n, a) => Some(Head::Struct(n.clone(), *a)),
        Constructor::Extern {
            name,
            arity,
            branded,
        } => Some(Head::Extern {
            name: name.clone(),
            arity: *arity,
            branded: *branded,
        }),
        Constructor::Brand(b) => Some(Head::Brand(*b)),
        Constructor::Rigid(id, n) => Some(Head::Rigid(*id, n.clone())),
        Constructor::Scalar(s) => Some(Head::Scalar(*s)),
        Constructor::String => Some(Head::String),
        Constructor::Str => Some(Head::Str),
        Constructor::Unit => Some(Head::Unit),
    }
}

/// Converts a signature [`Type`] into a [`PType`], mapping `type_params` to `Var`s
/// and `brand_params` (`<; B>`) to distinct synthetic brands (`T6-1`).
pub fn ptype_from_sig_type(
    ty: &Type,
    type_params: &BTreeSet<Name>,
    brand_params: &BTreeSet<Name>,
    vars: &mut BTreeMap<Name, u32>,
    brand_ids: &mut BTreeMap<Name, BrandId>,
    next_fresh: &mut u32,
) -> PType {
    match ty {
        Type::Param(name) if type_params.contains(name) => {
            let id = *vars.entry(name.clone()).or_insert_with(|| {
                let v = *next_fresh;
                *next_fresh += 1;
                v
            });
            PType::Var(id)
        }
        Type::Param(name) if brand_params.contains(name) => {
            let bid = *brand_ids.entry(name.clone()).or_insert_with(|| {
                let v = *next_fresh as usize;
                *next_fresh += 1;
                Arena::<BrandId, ()>::id_at(1_000_000 + v)
            });
            PType::node(&Head::Brand(bid), BTreeMap::new(), false)
        }
        Type::Infer => {
            let v = *next_fresh;
            *next_fresh += 1;
            PType::Var(v)
        }
        _ => {
            let Some(head) = ty.head() else {
                let v = *next_fresh;
                *next_fresh += 1;
                return PType::Var(v);
            };
            let mut children = BTreeMap::new();
            for key in head.parts() {
                if let Some(child) = ty.child(&key) {
                    children.insert(
                        key,
                        ptype_from_sig_type(
                            child,
                            type_params,
                            brand_params,
                            vars,
                            brand_ids,
                            next_fresh,
                        ),
                    );
                }
            }
            PType::node(&head, children, false)
        }
    }
}

/// Extracts the settled [`PType`] of a vertex (`Complete` or partial under `S9-2`).
pub fn settled_ptype_of_vertex(
    graph: &ConstraintGraph,
    v_raw: VertexId,
    in_scc: Option<&BTreeSet<TaskId>>,
    absorbed: &mut bool,
) -> PType {
    settled_ptype_below(graph, v_raw, in_scc, &mut Vec::new(), absorbed)
}

fn settled_ptype_below(
    graph: &ConstraintGraph,
    v_raw: VertexId,
    in_scc: Option<&BTreeSet<TaskId>>,
    above: &mut Vec<VertexId>,
    absorbed: &mut bool,
) -> PType {
    let v = graph.find_vertex(v_raw);
    if above.contains(&v) {
        return PType::Any(Vec::new());
    }
    let dec_t = graph.scheduler.find(graph.vertices.get(v).decision_task);
    let dec_settled =
        graph.scheduler.is_done(dec_t) && in_scc.is_none_or(|s| !s.contains(&dec_t));
    if dec_settled {
        match graph.vertices.get(v).decision {
            VertexDecision::Decided { ref head, stage } => {
                let head = head.clone();
                above.push(v);
                let children = head
                    .parts()
                    .into_iter()
                    .filter_map(|k| {
                        let &c = graph.vertices.get(v).children.get(&k)?;
                        Some((k, settled_ptype_below(graph, c, in_scc, above, absorbed)))
                    })
                    .collect();
                above.pop();
                return PType::node(&head, children, stage == DecisionStage::Stage2Upper);
            }
            VertexDecision::Failed => {
                *absorbed = true;
                return PType::Any(Vec::new());
            }
            VertexDecision::Undecided => {}
        }
    }
    if graph.vertices.get(v).written_heads.len() >= 2 {
        *absorbed = true;
        return PType::Any(Vec::new());
    }
    if graph.vertices.get(v).written_heads.len() == 1 {
        let head = graph.vertices.get(v).written_heads.keys().next().unwrap().clone();
        above.push(v);
        let children = head
            .parts()
            .into_iter()
            .filter_map(|k| {
                let &c = graph.vertices.get(v).children.get(&k)?;
                Some((k, settled_ptype_below(graph, c, in_scc, above, absorbed)))
            })
            .collect();
        above.pop();
        return PType::node(&head, children, false);
    }
    match graph.ctor_for_rule(v, in_scc) {
        ConstructorState::Some(ctor) => {
            let head = unique_head_of_ctor(&ctor, &BTreeMap::new());
            above.push(v);
            let children = graph
                .vertices
                .get(v)
                .children
                .iter()
                .map(|(k, &c)| (k.clone(), settled_ptype_below(graph, c, in_scc, above, absorbed)))
                .collect();
            above.pop();
            return PType::Node {
                ctor,
                head,
                children,
                stage2: false,
            };
        }
        ConstructorState::Failed | ConstructorState::Conflict => {
            *absorbed = true;
            return PType::Any(Vec::new());
        }
        ConstructorState::Undecided | ConstructorState::None => {}
    }
    let doms = graph
        .vertices
        .get(v)
        .domain
        .entries
        .iter()
        .map(|(d, _)| d.clone())
        .collect();
    PType::Any(doms)
}

/// Extracts the argument [`PType`] at written constructor positions of `param` (`B7-1`, `B7-3`).
pub fn arg_ptype_for_param(
    graph: &mut ConstraintGraph,
    arg_raw: VertexId,
    param: &PType,
    with_decisions: bool,
    in_scc: Option<&BTreeSet<TaskId>>,
    unsettled_deps: &mut Vec<TaskId>,
    absorbed: &mut bool,
) -> PType {
    arg_ptype_at(
        graph,
        arg_raw,
        param,
        with_decisions,
        true,
        in_scc,
        unsettled_deps,
        absorbed,
    )
}

#[allow(clippy::too_many_arguments)]
fn arg_ptype_at(
    graph: &mut ConstraintGraph,
    arg_raw: VertexId,
    param: &PType,
    with_decisions: bool,
    is_root: bool,
    in_scc: Option<&BTreeSet<TaskId>>,
    unsettled_deps: &mut Vec<TaskId>,
    absorbed: &mut bool,
) -> PType {
    let PType::Node {
        ctor: ref param_ctor,
        children: ref param_children,
        ..
    } = *param
    else {
        return PType::Any(Vec::new());
    };

    let arg = graph.find_vertex(arg_raw);
    if graph.vertices.get(arg).domain.is_empty(&graph.scopes) {
        *absorbed = true;
        return PType::Any(Vec::new());
    }
    let doms = || {
        graph
            .vertices
            .get(arg)
            .domain
            .entries
            .iter()
            .map(|(d, _)| d.clone())
            .collect()
    };

    let ctor = match graph.ctor_for_rule(arg, in_scc) {
        ConstructorState::Undecided => {
            let lc = graph.find_lower_class(arg);
            unsettled_deps.push(graph.lower_classes.get(lc).constructor_task);
            return PType::Any(doms());
        }
        ConstructorState::None => return PType::Any(doms()),
        ConstructorState::Conflict | ConstructorState::Failed => {
            *absorbed = true;
            return PType::Any(Vec::new());
        }
        ConstructorState::Some(c) => c,
    };

    if !graph
        .vertices
        .get(arg)
        .domain
        .admits_constructor(&ctor, &graph.scopes)
    {
        *absorbed = true;
        return PType::Any(Vec::new());
    }

    let index_relevant = is_root
        || matches!(
            ctor,
            Constructor::Ref
                | Constructor::Object
                | Constructor::VariantError
                | Constructor::Enum(_)
                | Constructor::Scheme
        );

    let mut stage2 = false;
    let head = if with_decisions && index_relevant {
        let dec_t = graph.scheduler.find(graph.vertices.get(arg).decision_task);
        let dec_settled =
            graph.scheduler.is_done(dec_t) && in_scc.is_none_or(|s| !s.contains(&dec_t));
        if dec_settled {
            match graph.vertices.get(arg).decision.clone() {
                VertexDecision::Decided {
                    head: Head::Never,
                    stage,
                } => {
                    let _ = stage;
                    return PType::Never;
                }
                VertexDecision::Decided { head, stage } => {
                    stage2 = stage == DecisionStage::Stage2Upper;
                    Some(head)
                }
                VertexDecision::Failed => {
                    *absorbed = true;
                    None
                }
                VertexDecision::Undecided => None,
            }
        } else {
            unsettled_deps.push(dec_t);
            unique_head_of_ctor(&ctor, &BTreeMap::new())
        }
    } else {
        unique_head_of_ctor(&ctor, &BTreeMap::new())
    };

    let same_shape =
        ctor == *param_ctor || matches!((&ctor, param_ctor), (Constructor::Array(_), Constructor::Slice));
    let mut children = BTreeMap::new();
    if same_shape {
        let orig = graph.vertices.get(arg).primary_origin;
        for (pos, pk) in param_children {
            let ak = graph.ensure_child(arg, pos.clone(), orig);
            children.insert(
                pos.clone(),
                arg_ptype_at(
                    graph,
                    ak,
                    pk,
                    with_decisions,
                    false,
                    in_scc,
                    unsettled_deps,
                    absorbed,
                ),
            );
        }
    }

    PType::Node {
        ctor,
        head,
        children,
        stage2,
    }
}

fn domains_admit_head(domains: &[DomainConstraint], head: &Head, kind: VertexKind) -> bool {
    let scopes = Scopes::new();
    let mut state = DomainState::new(kind);
    for d in domains {
        if !matches!(d, DomainConstraint::BrandScope(_)) {
            state
                .entries
                .push((d.clone(), Arena::<crate::primitive::OriginId, ()>::id_at(0)));
        }
    }
    state.admits_head(head, &scopes)
}

fn domains_admit_ctor(domains: &[DomainConstraint], ctor: &Constructor, kind: VertexKind) -> bool {
    let scopes = Scopes::new();
    let mut state = DomainState::new(kind);
    for d in domains {
        if !matches!(d, DomainConstraint::BrandScope(_)) {
            state
                .entries
                .push((d.clone(), Arena::<crate::primitive::OriginId, ()>::id_at(0)));
        }
    }
    state.admits_constructor(ctor, &scopes)
}

fn head_index_grade(ha: &Head, hp: &Head) -> Option<ConversionGrade> {
    if ha == hp {
        return Some(ConversionGrade::Exact);
    }
    let coerces = match (ha, hp) {
        (Head::Ref(Mutability::Exclusive), Head::Ref(Mutability::Shared)) => true,
        (Head::Enum(na, va), Head::Enum(nb, vb)) => na == nb && va.is_subset(vb),
        (Head::VariantError(va), Head::VariantError(vb)) => va.is_subset(vb),
        (Head::Object(fa), Head::Object(fb)) => fb.is_subset(fa),
        (Head::Scheme(ca), Head::Scheme(cb)) => ca.is_subset(cb),
        _ => false,
    };
    coerces.then_some(ConversionGrade::Coercion)
}

/// Highest direct assignability grade (`Exact` or `Coercion`, without `B2`) of
/// some extension of `arg` into `param` (`B1`, `B7-2`, `B7-3`).
pub fn direct_grade(arg: &PType, param: &PType, exact: bool) -> Option<ConversionGrade> {
    match (arg, param) {
        (PType::Node { ctor: Constructor::Scheme, .. }, PType::Var(_)) => None,
        (_, PType::Var(_) | PType::Any(_)) | (PType::Var(_), _) => Some(ConversionGrade::Exact),
        (PType::Any(doms), PType::Never) => {
            domains_admit_head(doms, &Head::Never, VertexKind::SchemeVertex)
                .then_some(ConversionGrade::Exact)
        }
        (PType::Any(doms), PType::Node { ctor, head, .. }) => {
            let exact_ok = match head {
                Some(hp) => domains_admit_head(doms, hp, VertexKind::SchemeVertex),
                None => domains_admit_ctor(doms, ctor, VertexKind::SchemeVertex),
            };
            if exact_ok {
                return Some(ConversionGrade::Exact);
            }
            if !exact && domains_admit_head(doms, &Head::Never, VertexKind::SchemeVertex) {
                return Some(ConversionGrade::Coercion);
            }
            None
        }
        (PType::Never, PType::Never) => Some(ConversionGrade::Exact),
        (PType::Never, _) => (!exact).then_some(ConversionGrade::Coercion),
        (_, PType::Never) => None,
        (
            PType::Node {
                ctor: c1,
                head: h1,
                children: k1,
                stage2,
            },
            PType::Node {
                ctor: c2,
                head: h2,
                children: k2,
                ..
            },
        ) => {
            let exact = exact || *stage2;
            if matches!((c1, c2), (Constructor::Scheme, Constructor::Fn(_))) {
                return (!exact).then_some(ConversionGrade::Coercion);
            }
            if c1 != c2 {
                return None;
            }
            let at_head = match (h1, h2) {
                (Some(ha), Some(hp)) => head_index_grade(ha, hp)?,
                _ => ConversionGrade::Exact,
            };
            if exact && at_head != ConversionGrade::Exact {
                return None;
            }
            let hp_ref = h2.as_ref();
            let mut grade = at_head;
            for (pos, pk) in k2 {
                let Some(ak) = k1.get(pos) else {
                    continue;
                };
                let below_exact = exact
                    || hp_ref.is_some_and(|hp| hp.variance(pos) == Variance::Invariant);
                if *c1 == Constructor::Ref
                    && let (
                        PType::Node {
                            ctor: Constructor::Array(_),
                            children: ka_arr,
                            ..
                        },
                        PType::Node {
                            ctor: Constructor::Slice,
                            children: kp_sl,
                            ..
                        },
                    ) = (ak, pk)
                {
                    if exact {
                        return None;
                    }
                    if let (Some(ea), Some(ep)) =
                        (ka_arr.get(&PartKey::Elem), kp_sl.get(&PartKey::Elem))
                    {
                        direct_grade(ea, ep, below_exact)?;
                    }
                    grade = grade.min(ConversionGrade::Coercion);
                    continue;
                }
                let cg = direct_grade(ak, pk, below_exact)?;
                grade = grade.min(cg);
            }
            Some(grade)
        }
    }
}

/// Best achievable grade (`Exact > Coercion > Conversion`) from some extension
/// of `arg` to `param` (`B7-2`, `B7-3`).
pub fn best_partial_grade(
    conversions: &Arena<ConversionId, ConversionDecl>,
    arg: &PType,
    param: &PType,
) -> Option<ConversionGrade> {
    direct_grade(arg, param, false).or_else(|| {
        (!find_conversion_paths(conversions, arg, param, None).is_empty())
            .then_some(ConversionGrade::Conversion)
    })
}

type Subst = BTreeMap<u32, PType>;

fn resolve_ptype(t: &PType, subst: &Subst) -> PType {
    match t {
        PType::Var(n) => subst.get(n).map_or_else(|| t.clone(), |v| resolve_ptype(v, subst)),
        PType::Node {
            ctor,
            head,
            children,
            stage2,
        } => PType::Node {
            ctor: ctor.clone(),
            head: head.clone(),
            children: children
                .iter()
                .map(|(k, v)| (k.clone(), resolve_ptype(v, subst)))
                .collect(),
            stage2: *stage2,
        },
        other => other.clone(),
    }
}

fn occurs_var(var: u32, term: &PType) -> bool {
    match term {
        PType::Var(n) => *n == var,
        PType::Node { children, .. } => children.values().any(|c| occurs_var(var, c)),
        PType::Any(_) | PType::Never => false,
    }
}

fn unify_ptype(a: &PType, b: &PType, subst: &mut Subst) -> bool {
    let (a, b) = (resolve_ptype(a, subst), resolve_ptype(b, subst));
    match (&a, &b) {
        (PType::Var(x), PType::Var(y)) if x == y => true,
        (PType::Var(x), other) | (other, PType::Var(x)) => {
            if matches!(other, PType::Node { ctor: Constructor::Scheme, .. })
                || occurs_var(*x, other)
            {
                return false;
            }
            subst.insert(*x, other.clone());
            true
        }
        (PType::Any(doms), other) | (other, PType::Any(doms)) => match other {
            PType::Never => domains_admit_head(doms, &Head::Never, VertexKind::TypeVertex),
            PType::Node { ctor, head, .. } => match head {
                Some(h) => domains_admit_head(doms, h, VertexKind::TypeVertex),
                None => domains_admit_ctor(doms, ctor, VertexKind::TypeVertex),
            },
            PType::Any(_) | PType::Var(_) => true,
        },
        (PType::Never, PType::Never) => true,
        (
            PType::Node {
                ctor: c1,
                head: h1,
                children: k1,
                ..
            },
            PType::Node {
                ctor: c2,
                head: h2,
                children: k2,
                ..
            },
        ) => {
            c1 == c2
                && h1.as_ref().zip(h2.as_ref()).is_none_or(|(x, y)| x == y)
                && k1
                    .iter()
                    .all(|(k, t1)| k2.get(k).is_none_or(|t2| unify_ptype(t1, t2, subst)))
        }
        _ => false,
    }
}

fn compile_conversion_terms(
    conversions: &Arena<ConversionId, ConversionDecl>,
) -> Vec<(ConversionId, PType, PType)> {
    conversions
        .iter()
        .map(|(cid, c)| {
            let tp_set: BTreeSet<Name> = c.type_params.iter().cloned().collect();
            let mut vars = BTreeMap::new();
            let mut brands = BTreeMap::new();
            let mut next_fresh = 0u32;
            let p = ptype_from_sig_type(
                &c.param,
                &tp_set,
                &c.brand_params,
                &mut vars,
                &mut brands,
                &mut next_fresh,
            );
            let r = ptype_from_sig_type(
                &c.result,
                &tp_set,
                &c.brand_params,
                &mut vars,
                &mut brands,
                &mut next_fresh,
            );
            (cid, p, r)
        })
        .collect()
}

fn root_leading_coercions(
    arg: &PType,
    compiled: &[(ConversionId, PType, PType)],
    scheme_arity: Option<usize>,
) -> Vec<(LeadingCoercion, PType)> {
    let PType::Node {
        ctor,
        head,
        children,
        stage2,
    } = arg
    else {
        return Vec::new();
    };
    if *stage2 {
        return Vec::new();
    }
    let mut out = Vec::new();
    if *ctor == Constructor::Ref {
        if *head != Some(Head::Ref(Mutability::Shared)) {
            out.push((
                LeadingCoercion::Shared,
                PType::Node {
                    ctor: Constructor::Ref,
                    head: Some(Head::Ref(Mutability::Shared)),
                    children: children.clone(),
                    stage2: false,
                },
            ));
        }
        if let Some(PType::Node {
            ctor: Constructor::Array(len),
            children: arr_kids,
            ..
        }) = children.get(&PartKey::Target)
        {
            let slice_node = PType::Node {
                ctor: Constructor::Slice,
                head: Some(Head::Slice),
                children: arr_kids.clone(),
                stage2: false,
            };
            let mutability = match head {
                Some(Head::Ref(m)) => Some(*m),
                _ => None,
            };
            out.push((
                LeadingCoercion::Slice {
                    len: *len,
                    mutability,
                },
                PType::Node {
                    ctor: Constructor::Ref,
                    head: head.clone(),
                    children: BTreeMap::from([(PartKey::Target, slice_node)]),
                    stage2: false,
                },
            ));
        }
    }

    for (_, conv_param, _) in compiled {
        let PType::Node {
            ctor: to_ctor,
            head: Some(to_head),
            ..
        } = conv_param
        else {
            continue;
        };
        let coerced = match (ctor, to_ctor) {
            (Constructor::Scheme, Constructor::Fn(n))
                if scheme_arity.is_none_or(|a| a == *n) =>
            {
                Some((
                    LeadingCoercion::Fn(*n),
                    PType::Node {
                        ctor: Constructor::Fn(*n),
                        head: Some(Head::Fn(*n)),
                        children: BTreeMap::new(),
                        stage2: false,
                    },
                ))
            }
            (Constructor::Object | Constructor::Enum(_) | Constructor::VariantError, _)
                if ctor == to_ctor =>
            {
                let coerces = head.as_ref().is_none_or(|from_h| {
                    head_index_grade(from_h, to_head) == Some(ConversionGrade::Coercion)
                });
                if coerces {
                    let allowed_parts: BTreeSet<PartKey> = to_head.parts().into_iter().collect();
                    let kept_children = children
                        .iter()
                        .filter(|(k, _)| allowed_parts.contains(*k))
                        .map(|(k, v)| (k.clone(), v.clone()))
                        .collect();
                    Some((
                        LeadingCoercion::Index(to_head.clone()),
                        PType::Node {
                            ctor: ctor.clone(),
                            head: Some(to_head.clone()),
                            children: kept_children,
                            stage2: false,
                        },
                    ))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(pair) = coerced
            && !out.iter().any(|(prev_c, _)| *prev_c == pair.0)
        {
            out.push(pair);
        }
    }
    out
}

/// Finds all simple conversion paths from some extension of `arg` to `param`
/// after at most one leading coercion (`B2-2`).
pub fn find_conversion_paths(
    conversions: &Arena<ConversionId, ConversionDecl>,
    arg: &PType,
    param: &PType,
    scheme_arity: Option<usize>,
) -> Vec<ConversionPath> {
    if matches!(arg, PType::Node { stage2: true, .. }) {
        return Vec::new();
    }
    let compiled = compile_conversion_terms(conversions);
    let mut found = Vec::new();
    let starts = std::iter::once((None, arg.clone())).chain(
        root_leading_coercions(arg, &compiled, scheme_arity)
            .into_iter()
            .map(|(c, t)| (Some(c), t)),
    );
    for (leading, start) in starts {
        let mut next_var = start.max_var().max(param.max_var());
        let mut seen = vec![start.clone()];
        walk_conversions(
            &start,
            param,
            &compiled,
            &leading,
            &mut Vec::new(),
            &mut seen,
            &mut next_var,
            &mut found,
        );
    }
    found
}

#[allow(clippy::too_many_arguments)]
fn walk_conversions(
    at: &PType,
    goal: &PType,
    compiled: &[(ConversionId, PType, PType)],
    leading: &Option<LeadingCoercion>,
    steps: &mut Vec<ConversionId>,
    seen: &mut Vec<PType>,
    next_var: &mut u32,
    found: &mut Vec<ConversionPath>,
) {
    if matches!(at, PType::Any(_) | PType::Var(_)) {
        return;
    }
    for (cid, c_param, c_ret) in compiled {
        let offset = *next_var;
        *next_var += c_param.max_var().max(c_ret.max_var());
        let mut subst = Subst::new();
        if !unify_ptype(at, &c_param.shift(offset), &mut subst) {
            continue;
        }
        let result = resolve_ptype(&c_ret.shift(offset), &subst).opened();
        if seen.contains(&result) {
            continue;
        }
        steps.push(*cid);
        seen.push(result.clone());
        if direct_grade(&result, goal, true).is_some() {
            found.push(ConversionPath {
                leading: leading.clone(),
                steps: steps.clone(),
                output: result.clone(),
            });
        }
        if matches!(result, PType::Node { .. }) {
            walk_conversions(
                &result,
                goal,
                compiled,
                leading,
                steps,
                seen,
                next_var,
                found,
            );
        }
        seen.pop();
        steps.pop();
    }
}

/// Removes conversions that lie on a type-depth-increasing recursive chain (`B2`).
pub fn filter_non_deepening_conversions(conversions: &mut Arena<ConversionId, ConversionDecl>) {
    let compiled = compile_conversion_terms(conversions);
    if compiled.is_empty() {
        return;
    }

    fn round(
        at: &PType,
        chain: &[usize],
        compiled: &[(ConversionId, PType, PType)],
        next_var: &mut u32,
    ) -> Option<PType> {
        chain.iter().try_fold(at.clone(), |curr, &idx| {
            let (_, cp, cr) = &compiled[idx];
            let offset = *next_var;
            *next_var += cp.max_var().max(cr.max_var());
            let mut subst = Subst::new();
            unify_ptype(&curr, &cp.shift(offset), &mut subst)
                .then(|| resolve_ptype(&cr.shift(offset), &subst))
        })
    }

    fn follow(
        at: &PType,
        start: usize,
        compiled: &[(ConversionId, PType, PType)],
        used: &mut Vec<usize>,
        next_var: &mut u32,
        bad: &mut BTreeSet<usize>,
    ) {
        let origin_p = &compiled[start].1;
        let again = origin_p.shift(*next_var);
        *next_var += origin_p.max_var();
        if unify_ptype(at, &again, &mut Subst::new()) {
            if round(at, used, compiled, next_var).is_some_and(|next| next.depth() > at.depth()) {
                bad.extend(used.iter().copied());
            }
            return;
        }
        for (i, (_, cp, cr)) in compiled.iter().enumerate() {
            if used.contains(&i) {
                continue;
            }
            let offset = *next_var;
            *next_var += cp.max_var().max(cr.max_var());
            let mut subst = Subst::new();
            if !unify_ptype(at, &cp.shift(offset), &mut subst) {
                continue;
            }
            used.push(i);
            let next_at = resolve_ptype(&cr.shift(offset), &subst);
            follow(&next_at, start, compiled, used, next_var, bad);
            used.pop();
        }
    }

    let mut bad = BTreeSet::new();
    for (start, (_, cp, cr)) in compiled.iter().enumerate() {
        let mut next_var = cp.max_var().max(cr.max_var());
        follow(cr, start, &compiled, &mut vec![start], &mut next_var, &mut bad);
    }
    if !bad.is_empty() {
        let retained: Vec<ConversionDecl> = conversions
            .iter()
            .enumerate()
            .filter(|(i, _)| !bad.contains(i))
            .map(|(_, (_, decl))| decl.clone())
            .collect();
        *conversions = Arena::new();
        for decl in retained {
            conversions.push(decl);
        }
    }
}

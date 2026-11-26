//! Pure Dimension 2 constraint graph, dual quotients (`S1`, `S2`, `S3`),
//! monotone properties (`S4`), dependency wiring (`S5`), and occurs check (`S7`).

use std::collections::{BTreeMap, BTreeSet};

use crate::primitive::domain::{DomainConstraint, DomainState, VertexKind};
use crate::primitive::refusal::{Refusal, RefusalKind};
use crate::primitive::scope::Scopes;
use crate::primitive::ty::{Constructor, Head, Mutability, PartKey, Type, Variance, VariantOf};
use crate::primitive::{Name, OriginId, ScopeId};
use crate::store::id::{Arena, define_id};
use crate::store::occurs::{EdgeKind, OccNodeId, OccursGraph};
use crate::store::scheduler::DepScheduler;
use crate::store::union_find::{DisjointSet, Merge};

/// Orthogonal effect bitmask for pending-rule dependency wiring (`S5-1`, `S5-3`).
pub mod eff {
    /// Rule can record a lower bound on the vertex (`S5-1(a)`, `S5-1(c)`).
    pub const LOWER: u8 = 1;
    /// Rule can record an upper bound on the vertex (`S5-1(c)`).
    pub const UPPER: u8 = 2;
    /// Rule can record a vertex equivalence or write a head/kind (`S5-1(a)`).
    pub const MERGE: u8 = 4;
    /// Rule can record a general lower bound or vertex equivalence (`S5-3`).
    pub const CLASS: u8 = 8;
    /// All four effect channels.
    pub const ANY: u8 = LOWER | UPPER | MERGE | CLASS;
}

define_id! {
    /// Handle to a vertex in [`ConstraintGraph`] (`§1.2`).
    pub VertexId,
    /// Handle to a lower-bound equivalence class $\llbracket v \rrbracket$ (`S3`).
    pub LowerClassId,
    /// Handle to a Dimension 2 propagation rule (`S8`, `B4`).
    pub CoreRuleId,
    /// Handle to an external rule owned by Dimension 3 or Dimension 4.
    pub ExtRuleId,
    /// Handle to a schedulable node in [`DepScheduler`].
    pub TaskId,
}

/// Which stage of `S6` decided a vertex's head.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum DecisionStage {
    Written,
    Stage1Lower,
    Stage2Upper,
    Stage3Default,
}

/// Monotone `결정(M)` property (`S4-2`, `S6`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum VertexDecision {
    Undecided,
    Decided { head: Head, stage: DecisionStage },
    Failed,
}

/// Monotone `생성자(M)` property on $\llbracket M \rrbracket$ (`S3`, `S4-1`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ConstructorState {
    Undecided,
    Some(Constructor),
    None,
    Conflict,
    Failed,
}

/// Monotone `완전 결정(M)` property (`S4-3`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CompleteState {
    Incomplete,
    Complete,
    Failed,
}

/// Classification of a [`TaskId`] in [`ConstraintGraph`] (`S4`, `S5`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TaskKind {
    Constructor(LowerClassId),
    Decision(VertexId),
    Complete(VertexId),
    CoreRule(CoreRuleId),
    ExtRule(ExtRuleId),
}

/// Dimension 2 propagation rule kind (`S8`, `B4`).
#[derive(Clone, Copy, Debug)]
pub enum CoreRuleKind {
    /// Structural propagation `S8` between `lower` and `upper`.
    StructuralProp {
        lower: VertexId,
        upper: VertexId,
        is_param_upper: bool,
        origin: OriginId,
    },
    /// One-way `as _` separation from `operand` ($I_k$) to `target` ($O_k$) (`B4`, `S3`).
    AsUnderscoreProp {
        operand: VertexId,
        target: VertexId,
        origin: OriginId,
    },
}

#[derive(Clone, Debug)]
pub struct CoreRuleEntry {
    pub kind: CoreRuleKind,
    pub task: TaskId,
    pub done: bool,
}

/// Guard specification for rule registration (`S5-1`, `S5-3`).
#[derive(Clone, Copy, Default, Debug)]
pub struct GuardSpec<'a> {
    /// Vertices that can receive a general lower bound, written head, or
    /// vertex equivalence from this rule (`S5-1(a)`, `S5-3`).
    pub lower_self: &'a [VertexId],
    /// Vertices whose `결정` (but not their already-read `생성자`) must wait
    /// because this rule may unite them after reading their constructor.
    pub decision_self: &'a [VertexId],
    /// Vertices whose proper descendants (`Part+`) can receive a general lower
    /// bound or vertex equivalence from this rule.
    pub lower_subtree: &'a [VertexId],
    /// Vertices that can receive an upper bound from this rule (`S5-1(c)`).
    pub upper_self: &'a [VertexId],
    /// Vertices whose proper descendants (`Part+`) can receive an upper bound
    /// from this rule (`S5-1(c)`).
    pub upper_subtree: &'a [VertexId],
    /// Additional lower-bound classes whose `생성자` waits on this rule (`S5-3`).
    pub lower_classes: &'a [LowerClassId],
}

/// Structured trace event emitted during solving.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TraceEvent {
    MergeVertices {
        kept: VertexId,
        absorbed: VertexId,
    },
    ConstructorDecided {
        lower_class: LowerClassId,
        state: ConstructorState,
    },
    HeadDecided {
        vertex: VertexId,
        head: Head,
        stage: DecisionStage,
    },
    RuleApplied {
        summary: String,
    },
    Refused(Refusal),
}

/// Payload of a lower-bound equivalence class $\llbracket M \rrbracket$ (`S3`, `S4`).
#[derive(Clone, Debug)]
pub struct LowerClassData {
    pub sources: BTreeMap<Constructor, BTreeSet<OriginId>>,
    pub members: Vec<VertexId>,
    pub as_underscore_inputs: Vec<(VertexId, OriginId)>,
    pub failed: bool,
    pub constructor_task: TaskId,
    pub primary_origin: OriginId,
}

impl Merge for LowerClassData {
    fn merge(&mut self, other: Self) {
        for (ctor, origins) in other.sources {
            self.sources.entry(ctor).or_default().extend(origins);
        }
        self.members.extend(other.members);
        self.as_underscore_inputs.extend(other.as_underscore_inputs);
        self.failed |= other.failed;
        self.primary_origin = self.primary_origin.min(other.primary_origin);
    }
}

/// Syntactic head and child vertices written directly on a raw `VertexId` (`§1.2`).
#[derive(Clone, Default, Debug)]
pub struct OwnSyntax {
    pub head: Option<Head>,
    pub children: BTreeMap<PartKey, VertexId>,
    pub clash: bool,
}

/// Payload of a vertex equivalence class (`S1`, `S4`, `S5`, `S6`).
#[derive(Clone, Debug)]
pub struct VertexData {
    pub scope: ScopeId,
    pub domain: DomainState,
    pub written_heads: BTreeMap<Head, BTreeSet<OriginId>>,
    pub has_explicit_head: bool,
    pub primary_origin: OriginId,
    pub occ_node: OccNodeId,
    pub lower_class: LowerClassId,
    pub children: BTreeMap<PartKey, VertexId>,
    pub parents: Vec<(VertexId, PartKey, OriginId)>,
    pub general_lowers: Vec<(VertexId, OriginId)>,
    pub general_uppers: Vec<(VertexId, OriginId)>,
    pub as_underscore_lowers: Vec<(VertexId, OriginId)>,
    pub param_uppers: Vec<(VertexId, OriginId)>,
    pub settled_ctor: ConstructorState,
    pub decision: VertexDecision,
    pub complete: CompleteState,
    pub upper_phase_activated: bool,
    pub self_lower_guards: Vec<TaskId>,
    pub subtree_lower_guards: Vec<TaskId>,
    pub self_upper_guards: Vec<TaskId>,
    pub subtree_upper_guards: Vec<TaskId>,
    pub callee_apply_guards: Vec<TaskId>,
    pub decision_task: TaskId,
    pub complete_task: Option<TaskId>,
}

/// Pure Dimension 2 constraint graph over vertices, lower-bound classes,
/// incremental occurs check, and single-edge dependency tasks.
#[derive(Clone, Debug)]
pub struct ConstraintGraph {
    pub scopes: Scopes,
    pub enum_variants: BTreeMap<Name, BTreeMap<Name, Type>>,
    pub vertices: DisjointSet<VertexId, VertexData>,
    pub own_syntax: Arena<VertexId, OwnSyntax>,
    pub lower_classes: DisjointSet<LowerClassId, LowerClassData>,
    pub occurs: OccursGraph<OriginId>,
    pub occ_to_vertex: Arena<OccNodeId, VertexId>,
    pub scheduler: DepScheduler<TaskId>,
    pub task_kinds: Arena<TaskId, TaskKind>,
    pub core_rules: Arena<CoreRuleId, CoreRuleEntry>,
    pub refusals: Vec<Refusal>,
    pub trace: Vec<TraceEvent>,
    /// Lower-bound classes that gained a constructor source since last batch settle (`S3-1`, `S3-2`, `G2`, `G3`).
    pub newly_sourced_lcs: Vec<LowerClassId>,
    /// Log of `(kept, absorbed)` lower-bound class merges since last drain (`S2-1`).
    pub lower_merges: Vec<(LowerClassId, LowerClassId)>,
    /// Array-to-slice reference pairs `(arg_ref, param_ref, len)` settled by `B8-2`.
    pub settled_slices: Vec<(VertexId, VertexId, usize)>,
    /// Stage-2 parameter-upper propagation edges `(upper, arg)` already added to `occurs` (`S7`).
    pub established_upper_flows: BTreeSet<(OccNodeId, OccNodeId)>,
}

impl Default for ConstraintGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl ConstraintGraph {
    pub fn new() -> Self {
        Self {
            scopes: Scopes::new(),
            enum_variants: BTreeMap::new(),
            vertices: DisjointSet::new(),
            own_syntax: Arena::new(),
            lower_classes: DisjointSet::new(),
            occurs: OccursGraph::new(),
            occ_to_vertex: Arena::new(),
            scheduler: DepScheduler::new(),
            task_kinds: Arena::new(),
            core_rules: Arena::new(),
            refusals: Vec::new(),
            trace: Vec::new(),
            newly_sourced_lcs: Vec::new(),
            lower_merges: Vec::new(),
            settled_slices: Vec::new(),
            established_upper_flows: BTreeSet::new(),
        }
    }

    pub(crate) fn alloc_task(&mut self, kind: TaskKind) -> TaskId {
        let task = self.scheduler.add_task();
        let kind_id = self.task_kinds.push(kind);
        debug_assert_eq!(task, kind_id);
        task
    }

    /// Creates a fresh vertex in `scope` with classification `kind` and site `origin`.
    pub fn new_vertex(
        &mut self,
        scope: ScopeId,
        kind: VertexKind,
        origin: OriginId,
    ) -> VertexId {
        let next_vid = Arena::<VertexId, ()>::id_at(self.vertices.len());
        let next_lid = Arena::<LowerClassId, ()>::id_at(self.lower_classes.len());

        let constructor_task = self.alloc_task(TaskKind::Constructor(next_lid));
        let decision_task = self.alloc_task(TaskKind::Decision(next_vid));

        let lower_class = self.lower_classes.push(LowerClassData {
            sources: BTreeMap::new(),
            members: vec![next_vid],
            as_underscore_inputs: Vec::new(),
            failed: false,
            constructor_task,
            primary_origin: origin,
        });
        debug_assert_eq!(lower_class, next_lid);

        let occ_node = self.occurs.add_node();
        let occ_vid = self.occ_to_vertex.push(next_vid);
        debug_assert_eq!(occ_node, occ_vid);

        let vid = self.vertices.push(VertexData {
            scope,
            domain: DomainState::new(kind),
            written_heads: BTreeMap::new(),
            has_explicit_head: false,
            primary_origin: origin,
            occ_node,
            lower_class,
            children: BTreeMap::new(),
            parents: Vec::new(),
            general_lowers: Vec::new(),
            general_uppers: Vec::new(),
            as_underscore_lowers: Vec::new(),
            param_uppers: Vec::new(),
            settled_ctor: ConstructorState::Undecided,
            decision: VertexDecision::Undecided,
            complete: CompleteState::Incomplete,
            upper_phase_activated: false,
            self_lower_guards: Vec::new(),
            subtree_lower_guards: Vec::new(),
            self_upper_guards: Vec::new(),
            subtree_upper_guards: Vec::new(),
            callee_apply_guards: Vec::new(),
            decision_task,
            complete_task: None,
        });
        let own_vid = self.own_syntax.push(OwnSyntax::default());
        debug_assert_eq!(vid, next_vid);
        debug_assert_eq!(own_vid, vid);
        vid
    }

    /// Lazily allocates and wires the `Complete(v)` task (`S4-3`, `S5-4`).
    pub fn ensure_complete_task(&mut self, v_raw: VertexId) -> TaskId {
        let v = self.find_vertex(v_raw);
        if let Some(existing) = self.vertices.get(v).complete_task {
            return self.scheduler.find(existing);
        }
        let comp_task = self.alloc_task(TaskKind::Complete(v));
        let dec_task = self.vertices.get(v).decision_task;
        self.vertices.get_mut(v).complete_task = Some(comp_task);
        self.scheduler.add_dep(comp_task, dec_task);

        match self.vertices.get(v).decision.clone() {
            VertexDecision::Undecided => {}
            VertexDecision::Failed => {
                self.vertices.get_mut(v).complete = CompleteState::Failed;
                self.scheduler.mark_done(comp_task);
            }
            VertexDecision::Decided { head, .. } => {
                let orig = self.vertices.get(v).primary_origin;
                for key in head.parts() {
                    let child = self
                        .vertices
                        .get(v)
                        .children
                        .get(&key)
                        .copied()
                        .unwrap_or_else(|| self.ensure_child(v, key, orig));
                    let child_comp = self.ensure_complete_task(child);
                    self.scheduler.add_dep(comp_task, child_comp);
                }
            }
        }
        comp_task
    }

    pub fn find_vertex(&self, v: VertexId) -> VertexId {
        self.vertices.find(v)
    }

    /// Syntactic head written directly on `v_raw` itself (`§1.2`).
    pub fn own_head(&self, v_raw: VertexId) -> Option<&Head> {
        self.own_syntax.get(v_raw).head.as_ref()
    }

    /// Whether two distinct heads were written directly on `v_raw` itself (`§1.2`, `S6`).
    pub fn own_clash(&self, v_raw: VertexId) -> bool {
        self.own_syntax.get(v_raw).clash
    }

    /// Child vertex directly attached to `parent_raw` at `key` (`§1.2`).
    pub fn own_child(&self, parent_raw: VertexId, key: &PartKey) -> Option<VertexId> {
        self.own_syntax.get(parent_raw).children.get(key).copied()
    }

    pub fn find_lower_class(&self, v: VertexId) -> LowerClassId {
        let lc = self.vertices.get(v).lower_class;
        self.lower_classes.find(lc)
    }

    /// Settles `state` once onto every unsettled member of `lc_raw` (`S3`, `G2`).
    pub fn give_class_constructor(&mut self, lc_raw: LowerClassId, state: ConstructorState) {
        let lc = self.lower_classes.find(lc_raw);
        let task = self.lower_classes.get(lc).constructor_task;
        self.scheduler.clear_deps(task);
        self.scheduler.mark_done(task);
        let members = self.lower_classes.get(lc).members.clone();
        let mut any_settled = false;
        for m_raw in members {
            let m = self.find_vertex(m_raw);
            if self.vertices.get(m).settled_ctor == ConstructorState::Undecided {
                self.vertices.get_mut(m).settled_ctor = state.clone();
                any_settled = true;
            }
        }
        if any_settled {
            self.trace.push(TraceEvent::ConstructorDecided {
                lower_class: lc,
                state,
            });
        }
    }

    /// Settles `생성자` on all lower-bound classes that gained a constructor source (`S3-1`, `S3-2`, `S5-3`, `G2`).
    pub fn settle_sourced_constructors(&mut self) {
        let pending = std::mem::take(&mut self.newly_sourced_lcs);
        let mut seen = BTreeSet::new();
        for lc_raw in pending {
            let lc = self.lower_classes.find(lc_raw);
            if !seen.insert(lc) {
                continue;
            }
            let state = match self.lower_classes.get(lc).sources.len() {
                0 if self.lower_classes.get(lc).failed => ConstructorState::Failed,
                0 => continue,
                1 => ConstructorState::Some(
                    self.lower_classes.get(lc).sources.keys().next().unwrap().clone(),
                ),
                _ => ConstructorState::Conflict,
            };
            self.give_class_constructor(lc, state);
        }
    }

    /// Returns the write-once `생성자(v)` property of `v` (`S3`, `G2`).
    pub fn constructor_of(&self, v_raw: VertexId) -> ConstructorState {
        let v = self.find_vertex(v_raw);
        self.vertices.get(v).settled_ctor.clone()
    }

    /// Reads `생성자(v)` settled strictly outside `in_scc` (`S9-2`).
    pub fn ctor_for_rule(
        &self,
        v_raw: VertexId,
        in_scc: Option<&BTreeSet<TaskId>>,
    ) -> ConstructorState {
        let v = self.find_vertex(v_raw);
        let settled = self.vertices.get(v).settled_ctor.clone();
        if settled != ConstructorState::Undecided {
            return settled;
        }
        let lc = self.find_lower_class(v);
        let ctor_task = self
            .scheduler
            .find(self.lower_classes.get(lc).constructor_task);
        if in_scc.is_some_and(|s| s.contains(&ctor_task)) {
            ConstructorState::Undecided
        } else {
            settled
        }
    }

    /// Looks up the unique array length settled by `B8-2` for `(lower, upper)`.
    pub fn settled_slice_len(&self, lower_raw: VertexId, upper_raw: VertexId) -> Option<usize> {
        let lower = self.find_vertex(lower_raw);
        let upper = self.find_vertex(upper_raw);
        let mut below = vec![lower];
        let mut idx = 0;
        while let Some(&curr) = below.get(idx) {
            idx += 1;
            for &(lv_raw, _) in &self.vertices.get(curr).general_lowers {
                let lv = self.find_vertex(lv_raw);
                if !below.contains(&lv) {
                    below.push(lv);
                }
            }
        }
        let lengths: BTreeSet<usize> = self
            .settled_slices
            .iter()
            .filter_map(|&(a, p, len)| {
                (self.find_vertex(p) == upper && below.contains(&self.find_vertex(a)))
                    .then_some(len)
            })
            .collect();
        (lengths.len() == 1).then(|| *lengths.iter().next().unwrap())
    }

    /// Narrows `v` to a `TypeVertex` (`§1.2`), upgrading any pending `CalleeApply`
    /// guards on `v` now that `P1-1` can write `Head::Fn` onto it (`S5-1(a)`).
    pub fn demand_type_vertex(&mut self, v_raw: VertexId) {
        let v = self.find_vertex(v_raw);
        let was_scheme = self.vertices.get(v).domain.kind == VertexKind::SchemeVertex;
        self.vertices.get_mut(v).domain.kind = VertexKind::TypeVertex;
        if was_scheme && !self.vertices.get(v).has_explicit_head {
            let mut guards = std::mem::take(&mut self.vertices.get_mut(v).callee_apply_guards);
            self.prune_open_tasks(&mut guards);
            self.vertices.get_mut(v).callee_apply_guards = guards.clone();
            for g in guards {
                self.mark_effect(v, eff::MERGE | eff::CLASS, g);
            }
        }
    }

    pub fn add_domain(&mut self, v: VertexId, constraint: DomainConstraint, origin: OriginId) {
        let root = self.find_vertex(v);
        self.vertices.get_mut(root).domain.add(constraint, origin);
        if let VertexDecision::Decided { ref head, .. } = self.vertices.get(root).decision.clone()
            && !self.vertices.get(root).domain.admits_head(head, &self.scopes)
        {
            let mut causes = self.vertices.get(root).domain.origins();
            causes.insert(self.vertices.get(root).primary_origin);
            for origins in self.vertices.get(root).written_heads.values() {
                causes.extend(origins.iter().copied());
            }
            self.emit_refusal(Refusal {
                kind: RefusalKind::DomainViolation,
                site: self.vertices.get(root).primary_origin,
                causes,
                detail: format!("decided head `{head}` violates newly added domain (T5, T6)"),
            });
            self.mark_vertex_failed(root);
        }
    }

    /// Directly writes syntactic/declared `head` onto `v_raw` (`§1.2`, `T3`, `S3`).
    pub fn write_head(&mut self, v_raw: VertexId, head: Head, origin: OriginId) {
        self.write_head_with_explicit(v_raw, head, origin, true);
    }

    /// Writes `head` onto `v_raw`, recording `explicit` (`false` only for `P1-1` `Fn` heads).
    pub fn write_head_with_explicit(
        &mut self,
        v_raw: VertexId,
        head: Head,
        origin: OriginId,
        explicit: bool,
    ) {
        let root = self.find_vertex(v_raw);
        debug_assert!(
            !matches!(
                self.vertices.get(root).decision,
                VertexDecision::Decided { .. }
            ),
            "head `{head}` written onto already-decided vertex {root:?}"
        );
        {
            let own = self.own_syntax.get_mut(v_raw);
            match &own.head {
                None => own.head = Some(head.clone()),
                Some(existing) if *existing != head => own.clash = true,
                Some(_) => {}
            }
        }
        let vdata = self.vertices.get_mut(root);
        vdata.has_explicit_head |= explicit;
        vdata
            .written_heads
            .entry(head.clone())
            .or_default()
            .insert(origin);
        self.deactivate_upper_phase(root);
        if let Some(ctor) = head.constructor() {
            let lc = self.find_lower_class(root);
            self.add_constructor_source(lc, ctor, origin);
        }
        for key in head.parts() {
            let _ = self.ensure_child(v_raw, key, origin);
        }
        if let Head::Enum(ref ename, _) = head {
            self.apply_declared_enum_payloads(v_raw, ename, origin);
        }
    }

    /// Materializes declared variant payload types onto any unwritten payload
    /// children of an `enum` vertex (`T3`).
    pub(crate) fn apply_declared_enum_payloads(
        &mut self,
        v_raw: VertexId,
        ename: &Name,
        origin: OriginId,
    ) {
        let Some(variants) = self.enum_variants.get(ename).cloned() else {
            return;
        };
        let v = self.find_vertex(v_raw);
        let scope = self.vertices.get(v).scope;
        for (vname, pty) in variants {
            let key = PartKey::Payload(VariantOf::Enum(ename.clone()), vname);
            let child_opt = self
                .own_child(v_raw, &key)
                .or_else(|| self.vertices.get(v).children.get(&key).copied());
            let Some(child_raw) = child_opt else {
                continue;
            };
            let child = self.find_vertex(child_raw);
            if self.vertices.get(child).written_heads.is_empty()
                && matches!(self.vertices.get(child).decision, VertexDecision::Undecided)
            {
                let mut tp_map = BTreeMap::new();
                let empty_brands = BTreeSet::new();
                let mut unused_infers = Vec::new();
                let decl_v = self.instantiate_type(
                    &pty,
                    scope,
                    origin,
                    &mut tp_map,
                    &empty_brands,
                    &mut unused_infers,
                );
                self.same_text(child_raw, decl_v, origin);
            }
        }
    }

    /// Records a constructor source on `lc` (`S3-1`, `S3-2`, `S5-3`).
    pub fn add_constructor_source(
        &mut self,
        lc: LowerClassId,
        ctor: Constructor,
        origin: OriginId,
    ) {
        let lc = self.lower_classes.find(lc);
        self.lower_classes
            .get_mut(lc)
            .sources
            .entry(ctor)
            .or_default()
            .insert(origin);
        let task = self.lower_classes.get(lc).constructor_task;
        self.scheduler.clear_deps(task);
        self.scheduler.mark_done(task);
        self.newly_sourced_lcs.push(lc);
    }

    pub(crate) fn prune_open_tasks(&self, list: &mut Vec<TaskId>) {
        list.retain(|&t| !self.scheduler.is_done(t));
        list.sort();
        list.dedup();
    }

    /// Rebuilds `Decision(v)` onto strictly its Stage-1 dependencies (`parents`,
    /// `general_lowers`, `as_underscore_lowers`, `self_lower_guards`) (`S5-1`, `S6`).
    pub(crate) fn rebuild_stage1_deps(&mut self, v_raw: VertexId) {
        let v = self.find_vertex(v_raw);
        if !matches!(self.vertices.get(v).decision, VertexDecision::Undecided) {
            return;
        }
        self.vertices.get_mut(v).upper_phase_activated = false;
        let dec = self.vertices.get(v).decision_task;
        self.scheduler.clear_deps(dec);

        let parents: Vec<VertexId> = self
            .vertices
            .get(v)
            .parents
            .iter()
            .map(|&(p, _, _)| self.find_vertex(p))
            .filter(|&p| p != v)
            .collect();
        let lowers: Vec<VertexId> = self
            .vertices
            .get(v)
            .general_lowers
            .iter()
            .chain(&self.vertices.get(v).as_underscore_lowers)
            .map(|&(lv, _)| self.find_vertex(lv))
            .filter(|&lv| lv != v)
            .collect();
        let mut slg = std::mem::take(&mut self.vertices.get_mut(v).self_lower_guards);
        self.prune_open_tasks(&mut slg);
        self.vertices.get_mut(v).self_lower_guards = slg.clone();

        for p in parents {
            let p_dec = self.vertices.get(p).decision_task;
            self.scheduler.add_dep(dec, p_dec);
        }
        for lv in lowers {
            let l_dec = self.vertices.get(lv).decision_task;
            self.scheduler.add_dep(dec, l_dec);
        }
        for g in slg {
            self.scheduler.add_dep(dec, g);
        }
    }

    /// Deactivates Stage-2 upper waiting on `v` if active (`S6`: Stage-1 vertices do not depend on uppers).
    pub(crate) fn deactivate_upper_phase(&mut self, v_raw: VertexId) {
        let v = self.find_vertex(v_raw);
        if self.vertices.get(v).upper_phase_activated {
            self.rebuild_stage1_deps(v);
        }
    }

    /// Wires `rule_task` onto `v_raw` according to orthogonal `eff` flags (`S5-1`, `S5-3`).
    pub fn mark_effect(&mut self, v_raw: VertexId, flags: u8, rule_task: TaskId) {
        if flags == 0 || self.scheduler.is_done(rule_task) {
            return;
        }
        let v = self.find_vertex(v_raw);
        let undecided = !matches!(self.vertices.get(v).decision, VertexDecision::Decided { .. });
        if flags & (eff::LOWER | eff::MERGE) != 0 && undecided {
            self.deactivate_upper_phase(v);
            let dec = self.vertices.get(v).decision_task;
            self.scheduler.add_dep(dec, rule_task);
            self.vertices.get_mut(v).self_lower_guards.push(rule_task);
            self.vertices.add_weight(v, 1);
        }
        if flags & eff::UPPER != 0 {
            self.vertices.get_mut(v).self_upper_guards.push(rule_task);
            self.vertices.add_weight(v, 1);
            if self.vertices.get(v).upper_phase_activated && undecided {
                let dec = self.vertices.get(v).decision_task;
                self.scheduler.add_dep(dec, rule_task);
            }
        }
        if flags & eff::CLASS != 0 {
            let lc = self.find_lower_class(v);
            if self.lower_classes.get(lc).sources.is_empty() {
                let lc_task = self.scheduler.find(self.lower_classes.get(lc).constructor_task);
                let rule_canon = self.scheduler.find(rule_task);
                if lc_task != rule_canon && !self.scheduler.is_done(lc_task) {
                    self.scheduler.add_dep(lc_task, rule_canon);
                }
            }
        }
    }

    /// Marks `root_raw` with `root_flags` and all proper descendants (`Part+`) with `eff::ANY`.
    pub fn reach_effect(&mut self, root_raw: VertexId, root_flags: u8, rule_task: TaskId) {
        if self.scheduler.is_done(rule_task) {
            return;
        }
        self.mark_effect(root_raw, root_flags, rule_task);
        self.guard_subtree_lower(root_raw, rule_task);
        self.guard_subtree_upper(root_raw, rule_task);
    }

    pub fn guard_vertex_lower(
        &mut self,
        v_raw: VertexId,
        rule_task: TaskId,
        guard_ctor: bool,
    ) {
        let flags = if guard_ctor {
            eff::LOWER | eff::CLASS
        } else {
            eff::MERGE
        };
        self.mark_effect(v_raw, flags, rule_task);
    }

    pub fn guard_lower_class(&mut self, lc_raw: LowerClassId, rule_task: TaskId) {
        if self.scheduler.is_done(rule_task) {
            return;
        }
        let lc = self.lower_classes.find(lc_raw);
        if self.lower_classes.get(lc).sources.is_empty() {
            let lc_task = self.scheduler.find(self.lower_classes.get(lc).constructor_task);
            let rule_canon = self.scheduler.find(rule_task);
            if lc_task != rule_canon {
                self.scheduler.add_dep(lc_task, rule_canon);
            }
        }
    }

    pub fn guard_subtree_lower(&mut self, root_raw: VertexId, rule_task: TaskId) {
        if self.scheduler.is_done(rule_task) {
            return;
        }
        let root = self.find_vertex(root_raw);
        self.vertices
            .get_mut(root)
            .subtree_lower_guards
            .push(rule_task);
        self.vertices.add_weight(root, 1);

        let mut visited = BTreeSet::from([root]);
        let mut stack: Vec<VertexId> = self
            .vertices
            .get(root)
            .children
            .values()
            .map(|&c| self.find_vertex(c))
            .collect();
        while let Some(d) = stack.pop() {
            if !visited.insert(d) {
                continue;
            }
            self.mark_effect(d, eff::LOWER | eff::CLASS, rule_task);
            self.vertices
                .get_mut(d)
                .subtree_lower_guards
                .push(rule_task);
            self.vertices.add_weight(d, 1);
            let kids: Vec<VertexId> = self
                .vertices
                .get(d)
                .children
                .values()
                .map(|&c| self.find_vertex(c))
                .collect();
            stack.extend(kids);
        }
    }

    pub fn guard_vertex_upper(&mut self, v_raw: VertexId, rule_task: TaskId) {
        self.mark_effect(v_raw, eff::UPPER, rule_task);
    }

    pub fn guard_subtree_upper(&mut self, root_raw: VertexId, rule_task: TaskId) {
        if self.scheduler.is_done(rule_task) {
            return;
        }
        let root = self.find_vertex(root_raw);
        self.vertices
            .get_mut(root)
            .subtree_upper_guards
            .push(rule_task);
        self.vertices.add_weight(root, 1);

        let mut visited = BTreeSet::from([root]);
        let mut stack: Vec<VertexId> = self
            .vertices
            .get(root)
            .children
            .values()
            .map(|&c| self.find_vertex(c))
            .collect();
        while let Some(d) = stack.pop() {
            if !visited.insert(d) {
                continue;
            }
            self.mark_effect(d, eff::UPPER, rule_task);
            self.vertices
                .get_mut(d)
                .subtree_upper_guards
                .push(rule_task);
            self.vertices.add_weight(d, 1);
            let kids: Vec<VertexId> = self
                .vertices
                .get(d)
                .children
                .values()
                .map(|&c| self.find_vertex(c))
                .collect();
            stack.extend(kids);
        }
    }

    /// Guards `v` and all of its descendants on every effect channel (`eff::ANY`).
    pub fn guard_full_tree(&mut self, v_raw: VertexId, rule_task: TaskId) {
        self.reach_effect(v_raw, eff::ANY, rule_task);
    }

    /// Returns or creates the child `TypeVertex` of `parent_raw` at `key` (`§1.2`, `S5-2`, `S7`, `T6-1`).
    pub fn ensure_child(
        &mut self,
        parent_raw: VertexId,
        key: PartKey,
        origin: OriginId,
    ) -> VertexId {
        if let Some(own) = self.own_child(parent_raw, &key) {
            return own;
        }
        let parent = self.find_vertex(parent_raw);
        let parent_scope = self.vertices.get(parent).scope;
        let child = self.new_vertex(parent_scope, VertexKind::TypeVertex, origin);
        if let Some(&existing) = self.vertices.get(parent).children.get(&key) {
            self.own_syntax.get_mut(parent_raw).children.insert(key, child);
            self.unite_vertices(existing, child, origin);
        } else {
            self.link_parent_child(parent_raw, key, child, origin);
        }
        child
    }

    pub fn link_parent_child(
        &mut self,
        parent_raw: VertexId,
        key: PartKey,
        child_raw: VertexId,
        origin: OriginId,
    ) {
        if let Some(&prev_own) = self.own_syntax.get(parent_raw).children.get(&key) {
            if prev_own != child_raw {
                self.same_text(prev_own, child_raw, origin);
            }
        } else {
            self.own_syntax
                .get_mut(parent_raw)
                .children
                .insert(key.clone(), child_raw);
        }
        let parent = self.find_vertex(parent_raw);
        let child = self.find_vertex(child_raw);
        self.demand_type_vertex(child);
        if key == PartKey::Brand {
            let parent_scope = self.vertices.get(parent).scope;
            self.add_domain(child, DomainConstraint::BrandScope(parent_scope), origin);
        }
        if let Some(&existing_raw) = self.vertices.get(parent).children.get(&key) {
            let existing = self.find_vertex(existing_raw);
            if existing != child {
                self.unite_vertices(existing, child, origin);
            }
            return;
        }

        self.vertices.get_mut(parent).children.insert(key.clone(), child);
        self.vertices
            .get_mut(child)
            .parents
            .push((parent, key, origin));
        self.vertices.add_weight(parent, 1);
        self.vertices.add_weight(child, 1);

        let parent_dec = self.vertices.get(parent).decision_task;
        let child_dec = self.vertices.get(child).decision_task;
        self.scheduler.add_dep(child_dec, parent_dec);

        let mut p_slg = std::mem::take(&mut self.vertices.get_mut(parent).subtree_lower_guards);
        self.prune_open_tasks(&mut p_slg);
        self.vertices.get_mut(parent).subtree_lower_guards = p_slg.clone();

        let mut p_sug = std::mem::take(&mut self.vertices.get_mut(parent).subtree_upper_guards);
        self.prune_open_tasks(&mut p_sug);
        self.vertices.get_mut(parent).subtree_upper_guards = p_sug.clone();

        for g in p_slg {
            self.guard_vertex_lower(child, g, true);
            self.guard_subtree_lower(child, g);
        }
        for g in p_sug {
            self.guard_vertex_upper(child, g);
            self.guard_subtree_upper(child, g);
        }

        let occ_child = self.vertices.get(child).occ_node;
        let occ_parent = self.vertices.get(parent).occ_node;
        if self
            .occurs
            .add_edge(occ_child, occ_parent, EdgeKind::Positive, origin)
        {
            self.sync_occurs_knot(child);
        }
    }

    fn wire_rule_guards(
        &mut self,
        rule_task: TaskId,
        read_tasks: &[TaskId],
        guards: GuardSpec<'_>,
    ) {
        for &dep in read_tasks {
            self.scheduler.add_dep(rule_task, dep);
        }
        for &v_raw in guards.lower_self {
            self.guard_vertex_lower(v_raw, rule_task, true);
        }
        for &v_raw in guards.decision_self {
            self.guard_vertex_lower(v_raw, rule_task, false);
        }
        for &v_raw in guards.lower_subtree {
            self.guard_subtree_lower(v_raw, rule_task);
        }
        for &v_raw in guards.upper_self {
            self.guard_vertex_upper(v_raw, rule_task);
        }
        for &v_raw in guards.upper_subtree {
            self.guard_subtree_upper(v_raw, rule_task);
        }
        for &lc_raw in guards.lower_classes {
            self.guard_lower_class(lc_raw, rule_task);
        }
    }

    pub(crate) fn add_core_rule(
        &mut self,
        kind: CoreRuleKind,
        read_tasks: &[TaskId],
        guards: GuardSpec<'_>,
    ) -> CoreRuleId {
        let next_rid = Arena::<CoreRuleId, ()>::id_at(self.core_rules.len());
        let rule_task = self.alloc_task(TaskKind::CoreRule(next_rid));
        self.wire_rule_guards(rule_task, read_tasks, guards);
        let rid = self.core_rules.push(CoreRuleEntry {
            kind,
            task: rule_task,
            done: false,
        });
        debug_assert_eq!(rid, next_rid);
        rid
    }

    /// Allocates and wires a scheduler task for an external Dimension 3/4 rule (`S5`).
    pub fn add_ext_rule_task(
        &mut self,
        ext_id: ExtRuleId,
        read_tasks: &[TaskId],
        guards: GuardSpec<'_>,
    ) -> TaskId {
        let rule_task = self.alloc_task(TaskKind::ExtRule(ext_id));
        self.wire_rule_guards(rule_task, read_tasks, guards);
        rule_task
    }

    /// Records general lower bound `lower_raw <=_lower upper_raw` (`S2`, `S7`, `S8`).
    pub fn record_general_lower(
        &mut self,
        lower_raw: VertexId,
        upper_raw: VertexId,
        origin: OriginId,
    ) {
        let lower = self.find_vertex(lower_raw);
        let upper = self.find_vertex(upper_raw);
        if lower == upper {
            return;
        }

        let lc_lower = self.find_lower_class(lower);
        let lc_upper = self.find_lower_class(upper);
        self.unite_lower_classes(lc_lower, lc_upper);

        self.vertices
            .get_mut(upper)
            .general_lowers
            .push((lower, origin));
        self.vertices
            .get_mut(lower)
            .general_uppers
            .push((upper, origin));
        self.vertices.add_weight(upper, 1);
        self.vertices.add_weight(lower, 1);

        self.deactivate_upper_phase(upper);
        let lower_dec = self.vertices.get(lower).decision_task;
        let upper_dec = self.vertices.get(upper).decision_task;
        self.scheduler.add_dep(upper_dec, lower_dec);
        if self.vertices.get(lower).upper_phase_activated {
            self.scheduler.add_dep(lower_dec, upper_dec);
        }

        let occ_lower = self.vertices.get(lower).occ_node;
        let occ_upper = self.vertices.get(upper).occ_node;
        if self
            .occurs
            .add_edge(occ_lower, occ_upper, EdgeKind::Zero, origin)
        {
            self.sync_occurs_knot(upper);
        }

        let _ = self.add_structural_prop_rule(lower_raw, upper_raw, false, origin);
    }

    /// Records parameter upper bound `param_upper_raw` on `arg_raw` (`§1.2`, `S7`, `S8`).
    pub fn record_param_upper(
        &mut self,
        arg_raw: VertexId,
        param_upper_raw: VertexId,
        origin: OriginId,
    ) -> Option<(CoreRuleId, TaskId)> {
        let arg = self.find_vertex(arg_raw);
        let param_upper = self.find_vertex(param_upper_raw);
        if arg == param_upper {
            return None;
        }

        self.vertices
            .get_mut(arg)
            .param_uppers
            .push((param_upper, origin));
        self.vertices.add_weight(arg, 1);

        if self.vertices.get(arg).upper_phase_activated {
            let arg_dec = self.vertices.get(arg).decision_task;
            let pu_dec = self.vertices.get(param_upper).decision_task;
            self.scheduler.add_dep(arg_dec, pu_dec);
            let _ = self.record_stage2_upper_flow(param_upper, arg, origin);
        }

        Some(self.add_structural_prop_rule(arg_raw, param_upper_raw, true, origin))
    }

    fn known_head_of_endpoint(&self, v_raw: VertexId) -> Option<(Head, bool)> {
        if !self.own_clash(v_raw)
            && let Some(h) = self.own_head(v_raw)
        {
            return Some((h.clone(), true));
        }
        let v = self.find_vertex(v_raw);
        let vd = self.vertices.get(v);
        if vd.written_heads.len() == 1 {
            return vd.written_heads.keys().next().cloned().map(|h| (h, false));
        }
        match vd.decision {
            VertexDecision::Decided { ref head, .. } => Some((head.clone(), false)),
            _ => None,
        }
    }

    fn subtree_can_equate_or_general_lower(&self, root_raw: VertexId) -> bool {
        let mut visited = BTreeSet::new();
        let mut stack = vec![root_raw];
        while let Some(v_raw) = stack.pop() {
            if !visited.insert(v_raw) {
                continue;
            }
            let Some(h) = self.own_head(v_raw) else {
                return true;
            };
            if self.own_clash(v_raw) {
                return true;
            }
            for k in h.parts() {
                if h.variance(&k) == Variance::Invariant {
                    return true;
                }
                let Some(c_raw) = self.own_child(v_raw, &k) else {
                    return true;
                };
                stack.push(c_raw);
            }
        }
        false
    }

    fn add_structural_prop_rule(
        &mut self,
        lower_raw: VertexId,
        upper_raw: VertexId,
        is_param_upper: bool,
        origin: OriginId,
    ) -> (CoreRuleId, TaskId) {
        let lower = self.find_vertex(lower_raw);
        let upper = self.find_vertex(upper_raw);
        let lower_dec = self.vertices.get(lower).decision_task;
        let upper_dec = self.vertices.get(upper).decision_task;

        let rid = self.add_core_rule(
            CoreRuleKind::StructuralProp {
                lower: lower_raw,
                upper: upper_raw,
                is_param_upper,
                origin,
            },
            &[lower_dec, upper_dec],
            GuardSpec::default(),
        );
        let task = self.core_rules.get(rid).task;
        self.wire_structural_prop_root(lower_raw, upper_raw, is_param_upper, task);
        (rid, task)
    }

    /// Variance-guided `S5-1`/`S5-3` effect wiring for `S8` (`T1`, `T2`, `T4`, `S2-2`, `S8`).
    fn wire_structural_prop_root(
        &mut self,
        lower_raw: VertexId,
        upper_raw: VertexId,
        is_param_upper: bool,
        task: TaskId,
    ) {
        let known = self.known_head_of_endpoint(upper_raw).or_else(|| {
            if is_param_upper {
                return None;
            }
            let (lh, _) = self.known_head_of_endpoint(lower_raw)?;
            (lh != Head::Ref(Mutability::Exclusive)).then_some((lh, false))
        });

        let Some((head, is_own_u)) = known else {
            self.guard_subtree_lower(lower_raw, task);
            self.guard_subtree_upper(lower_raw, task);
            self.guard_subtree_lower(upper_raw, task);
            self.guard_subtree_upper(upper_raw, task);
            return;
        };
        if head == Head::Never {
            return;
        }
        let mut above = if is_own_u {
            vec![upper_raw]
        } else {
            Vec::new()
        };
        self.wire_below_bound(
            &head,
            Some(lower_raw),
            Some((upper_raw, is_own_u)),
            &mut above,
            task,
        );
    }

    fn wire_below_bound(
        &mut self,
        head: &Head,
        l_opt: Option<VertexId>,
        u_opt: Option<(VertexId, bool)>,
        above: &mut Vec<VertexId>,
        task: TaskId,
    ) {
        let l_root = l_opt.map(|l| self.find_vertex(l));
        let u_root = u_opt.map(|(u, _)| self.find_vertex(u));

        for key in head.parts() {
            let lk_opt = l_root.and_then(|l| self.vertices.get(l).children.get(&key).copied());
            let own_uk_opt = u_opt
                .filter(|&(_, is_own)| is_own)
                .and_then(|(u_raw, _)| self.own_child(u_raw, &key));
            let uk_opt = own_uk_opt
                .or_else(|| u_root.and_then(|u| self.vertices.get(u).children.get(&key).copied()));

            match head.variance(&key) {
                Variance::Invariant => {
                    match (lk_opt, l_root) {
                        (Some(lk), _) => self.guard_full_tree(lk, task),
                        (None, Some(l)) => {
                            self.guard_subtree_lower(l, task);
                            self.guard_subtree_upper(l, task);
                        }
                        (None, None) => {}
                    }
                    match (uk_opt, u_root) {
                        (Some(uk), _) => self.guard_full_tree(uk, task),
                        (None, Some(u)) => {
                            self.guard_subtree_lower(u, task);
                            self.guard_subtree_upper(u, task);
                        }
                        (None, None) => {}
                    }
                }
                Variance::Covariant => {
                    if let Some(own_uk) = own_uk_opt
                        && !self.own_clash(own_uk)
                        && !above.contains(&own_uk)
                        && let Some(sub_head) = self.own_head(own_uk).cloned()
                    {
                        match (lk_opt, l_root) {
                            (Some(lk), _) => self.mark_effect(lk, eff::UPPER, task),
                            (None, Some(l)) => {
                                self.guard_subtree_upper(l, task);
                                if self.subtree_can_equate_or_general_lower(own_uk) {
                                    self.guard_subtree_lower(l, task);
                                }
                            }
                            (None, None) => {}
                        }
                        if sub_head != Head::Never {
                            above.push(own_uk);
                            self.wire_below_bound(
                                &sub_head,
                                lk_opt,
                                Some((own_uk, true)),
                                above,
                                task,
                            );
                            above.pop();
                        }
                    } else {
                        match (lk_opt, l_root) {
                            (Some(lk), _) => {
                                self.reach_effect(lk, eff::UPPER | eff::CLASS, task);
                            }
                            (None, Some(l)) => {
                                self.guard_subtree_upper(l, task);
                                self.guard_subtree_lower(l, task);
                            }
                            (None, None) => {}
                        }
                        match (uk_opt, u_root) {
                            (Some(uk), _) => {
                                self.reach_effect(
                                    uk,
                                    eff::LOWER | eff::CLASS | eff::MERGE,
                                    task,
                                );
                            }
                            (None, Some(u)) => {
                                self.guard_subtree_lower(u, task);
                                self.guard_subtree_upper(u, task);
                            }
                            (None, None) => {}
                        }
                    }
                }
            }
        }
    }

    /// Records `as _` one-way separation from `operand_raw` ($I_k$) to `target_raw` ($O_k$) (`B4`, `S3`, `S5`, `S7`).
    pub fn record_as_underscore(
        &mut self,
        operand_raw: VertexId,
        target_raw: VertexId,
        origin: OriginId,
    ) {
        let operand = self.find_vertex(operand_raw);
        let target = self.find_vertex(target_raw);
        if operand == target {
            return;
        }

        self.vertices
            .get_mut(target)
            .as_underscore_lowers
            .push((operand, origin));
        self.vertices.add_weight(target, 1);

        self.deactivate_upper_phase(target);
        let op_dec = self.vertices.get(operand).decision_task;
        let tgt_dec = self.vertices.get(target).decision_task;
        self.scheduler.add_dep(tgt_dec, op_dec);
        let tgt_lc = self.find_lower_class(target);
        self.lower_classes
            .get_mut(tgt_lc)
            .as_underscore_inputs
            .push((operand, origin));
        if self.lower_classes.get(tgt_lc).sources.is_empty() {
            let lc_task = self.lower_classes.get(tgt_lc).constructor_task;
            self.scheduler.add_dep(lc_task, op_dec);
        }

        let occ_op = self.vertices.get(operand).occ_node;
        let occ_tgt = self.vertices.get(target).occ_node;
        if self.occurs.add_edge(occ_op, occ_tgt, EdgeKind::Zero, origin) {
            self.sync_occurs_knot(target);
        }

        self.add_core_rule(
            CoreRuleKind::AsUnderscoreProp {
                operand: operand_raw,
                target: target_raw,
                origin,
            },
            &[op_dec],
            GuardSpec {
                lower_subtree: &[target],
                lower_classes: &[tgt_lc],
                ..GuardSpec::default()
            },
        );
    }

    /// Pure Dimension 2 monomorphic `대상 연결(source, target)` (`§1.2`).
    pub fn mono_target_connect(
        &mut self,
        source_raw: VertexId,
        target_raw: VertexId,
        origin: OriginId,
    ) -> Option<CoreRuleId> {
        let source = self.find_vertex(source_raw);
        let target = self.find_vertex(target_raw);
        if source == target {
            return None;
        }
        if self.own_head(target_raw).is_some() {
            self.record_param_upper(source, target, origin)
                .map(|(cid, _)| cid)
        } else {
            self.record_general_lower(source, target, origin);
            None
        }
    }

    pub fn emit_refusal(&mut self, refusal: Refusal) {
        if !self.refusals.contains(&refusal) {
            self.trace.push(TraceEvent::Refused(refusal.clone()));
            self.refusals.push(refusal);
        }
    }

    /// Marks an undecided call-expression vertex failed when its call fails (`S4`, `§8`).
    pub fn fail_call_result(&mut self, result_raw: VertexId) {
        let root = self.find_vertex(result_raw);
        if matches!(self.vertices.get(root).decision, VertexDecision::Undecided) {
            self.mark_vertex_failed(root);
        }
    }

    pub fn mark_vertex_failed(&mut self, v: VertexId) {
        let root = self.find_vertex(v);
        let (dec, comp, lc) = {
            let d = self.vertices.get_mut(root);
            d.decision = VertexDecision::Failed;
            d.complete = CompleteState::Failed;
            (d.decision_task, d.complete_task, d.lower_class)
        };
        self.scheduler.mark_done(dec);
        if let Some(ct) = comp {
            self.scheduler.mark_done(ct);
        }
        let lc = self.lower_classes.find(lc);
        let lc_task = self.lower_classes.get(lc).constructor_task;
        if self.lower_classes.get(lc).sources.is_empty() && !self.scheduler.is_done(lc_task) {
            self.lower_classes.get_mut(lc).failed = true;
            self.give_class_constructor(lc, ConstructorState::Failed);
        }
    }

    /// Returns whether `v_raw` lies in an `S7` occurs-check knot.
    pub fn is_in_knot(&self, v_raw: VertexId) -> bool {
        let v = self.find_vertex(v_raw);
        self.occurs.is_failed(self.vertices.get(v).occ_node)
    }

    /// Returns all canonical root vertices belonging to `v_raw`'s `S7` knot.
    pub fn knot_vertices(&self, v_raw: VertexId) -> BTreeSet<VertexId> {
        let v = self.find_vertex(v_raw);
        let Some(occ_members) = self.occurs.knot_members(self.vertices.get(v).occ_node) else {
            return BTreeSet::new();
        };
        occ_members
            .iter()
            .map(|&occ| self.find_vertex(*self.occ_to_vertex.get(occ)))
            .collect()
    }

    /// Records Stage-2 parameter-upper propagation edge `(param_upper -> arg)` in `occurs` (`S7`).
    /// Returns `true` if `arg` newly entered or expanded an `S7` knot.
    pub fn record_stage2_upper_flow(
        &mut self,
        param_upper_raw: VertexId,
        arg_raw: VertexId,
        origin: OriginId,
    ) -> bool {
        let pu = self.find_vertex(param_upper_raw);
        let arg = self.find_vertex(arg_raw);
        if pu == arg {
            return false;
        }
        let occ_pu = self.vertices.get(pu).occ_node;
        let occ_arg = self.vertices.get(arg).occ_node;
        if !self.established_upper_flows.insert((occ_pu, occ_arg)) {
            return false;
        }
        let prev_len = self
            .occurs
            .knot_members(occ_arg)
            .map_or(0, <[OccNodeId]>::len);
        if self.occurs.add_edge(occ_pu, occ_arg, EdgeKind::Zero, origin) {
            self.sync_occurs_knot(arg);
        }
        self.occurs
            .knot_members(occ_arg)
            .map_or(0, <[OccNodeId]>::len)
            > prev_len
    }

    /// Unites the `decision_task`s of all undecided vertices in `v_raw`'s `S7` knot.
    pub fn sync_occurs_knot(&mut self, v_raw: VertexId) {
        let full_knot = self.knot_vertices(v_raw);
        if full_knot.is_empty() {
            return;
        }
        let mut canon_dec: Option<TaskId> = None;
        for &v in &full_knot {
            if matches!(self.vertices.get(v).decision, VertexDecision::Undecided) {
                let vt = self.vertices.get(v).decision_task;
                canon_dec = Some(match canon_dec {
                    None => self.scheduler.find(vt),
                    Some(prev) => {
                        self.scheduler.merge_tasks(prev, vt);
                        self.scheduler.find(prev)
                    }
                });
            }
        }
        if let Some(cd) = canon_dec {
            for &v in &full_knot {
                let vd = self.vertices.get_mut(v);
                if matches!(vd.decision, VertexDecision::Undecided) {
                    vd.decision_task = cd;
                }
            }
        }
    }
}

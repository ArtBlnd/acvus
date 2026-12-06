//! Connected components of the `bound` relation (the quotient graph of phases)
//! and `part` waiting sets for rule S2.
//!
//! By §4.5 and §6.8 of the solver definition, `bound` lives strictly inside a
//! phase while `gather`, `settle`, and `part` connect phases. Taking the
//! quotient graph over the equivalence closure of `bound` collapses each
//! `bound`-connected component ("줄(위아래의 bound 전부)") into a single phase
//! vertex.
//!
//! Rule S2 states that a variable `p` that is a `part` of `v` is solved only
//! after every variable in `v`'s `bound`-connected component is decided. This
//! module maintains those components, by the name of the component each id
//! is of, alongside each component's `undecided_count` and set of raw `part`
//! ids waiting on it. A component is of undecided classes: one some classes
//! of which are decided is split into the components the rest are
//! ([`BoundComponents::split`]).

use std::collections::HashSet;
use std::mem;

use crate::graph::ClassId;

/// State of one live `bound`-connected component.
struct ComponentState {
    /// Number of live undecided equivalence classes currently in this
    /// component. Once this reaches `0`, the component is completely decided
    /// and `waiting_parts` is empty.
    undecided_count: usize,
    /// Raw part `ClassId`s waiting for this component to reach
    /// `undecided_count == 0`.
    waiting_parts: HashSet<ClassId>,
    /// The raw ids of the classes of this component, each found to its class
    /// when read.
    members: Vec<ClassId>,
    /// Number of undecided classes of this component that wait for something
    /// from outside it. The component is decided once this is `0`.
    blocked: usize,
    /// Lazy deduplication flag for `Worklist::ready_components`.
    queued: bool,
}

/// The `bound`-connected components, with per-component undecided counts and
/// S2 `part` waiting sets.
///
/// # Invariant
///
/// For every live equivalence class `X`, the solver's
/// `X.pending_part_components` equals the number of pairs `(C, p)` where `C` is
/// a live component with `C.undecided_count > 0`, `p ∈ C.waiting_parts`, and
/// `graph.find(p) == X`.
#[derive(Default)]
pub(super) struct BoundComponents {
    /// The canonical name of the component each id is of, by the id's
    /// index.
    of: Vec<ClassId>,
    /// State stored at each canonical component representative; `None` once
    /// merged away.
    states: Vec<Option<ComponentState>>,
}

impl BoundComponents {
    /// Registers a freshly allocated undecided variable `id` as its own
    /// singleton `bound`-connected component with `undecided_count == 1`.
    pub(super) fn add(&mut self, id: ClassId) {
        debug_assert_eq!(
            self.of.len(),
            id.index(),
            "component ids must mirror ClassId allocation order"
        );
        self.of.push(id);
        self.states.push(Some(ComponentState {
            undecided_count: 1,
            waiting_parts: HashSet::new(),
            members: vec![id],
            blocked: 0,
            queued: false,
        }));
    }

    /// Returns the canonical representative of `id`'s `bound`-connected
    /// component.
    pub(super) fn find(&mut self, id: ClassId) -> ClassId {
        self.of[id.index()]
    }

    /// Merges the `bound`-connected components of `a` and `b`.
    ///
    /// Returns raw part `ClassId`s that were waiting on *both* components and
    /// were deduplicated into a single wait; the caller must decrement
    /// `pending_part_components` once for each returned id.
    #[must_use]
    pub(super) fn union(&mut self, a: ClassId, b: ClassId) -> Vec<ClassId> {
        let (a, b) = (self.find(a), self.find(b));
        if a == b {
            return Vec::new();
        }
        let len_a = self.state(a).members.len();
        let len_b = self.state(b).members.len();
        let (into, from) = if len_a >= len_b { (a, b) } else { (b, a) };

        let moved = self.states[from.index()]
            .take()
            .expect("canonical component has state");
        for member in &moved.members {
            self.of[member.index()] = into;
        }

        let kept = self.state_mut(into);
        kept.undecided_count += moved.undecided_count;
        kept.blocked += moved.blocked;
        kept.members.extend(moved.members);
        kept.queued = false;
        let mut deduplicated = Vec::new();
        for part in moved.waiting_parts {
            if !kept.waiting_parts.insert(part) {
                deduplicated.push(part);
            }
        }
        deduplicated
    }

    /// Replaces `component`, some classes of which are decided, by the
    /// components of those that are not: each of `groups` is the raw ids of
    /// the undecided classes that are `bound`-connected by way of undecided
    /// classes, with how many classes they are, and `decided` the raw ids of
    /// the decided ones. Each group is a component that nothing waits on and
    /// none of whose classes is counted blocked.
    ///
    /// Returns the raw part ids that waited on `component`; the caller must
    /// decrement `pending_part_components` once for each, and register anew
    /// what waits on each group.
    #[must_use]
    pub(super) fn split(
        &mut self,
        component: ClassId,
        groups: Vec<(usize, Vec<ClassId>)>,
        decided: Vec<ClassId>,
    ) -> HashSet<ClassId> {
        let old = self.states[component.index()]
            .take()
            .expect("canonical component has state");
        let finished = (0, decided);
        for (undecided_count, members) in groups.into_iter().chain([finished]) {
            let Some(&name) = members.first() else {
                continue;
            };
            for member in &members {
                self.of[member.index()] = name;
            }
            self.states[name.index()] = Some(ComponentState {
                undecided_count,
                waiting_parts: HashSet::new(),
                members,
                blocked: 0,
                queued: false,
            });
        }
        old.waiting_parts
    }

    /// Registers `part` as waiting on `owner`'s `bound`-connected component.
    ///
    /// Returns `true` iff `owner`'s component still has undecided classes and
    /// `part` was newly added to its waiting set (meaning the caller must
    /// increment `pending_part_components` on `part`'s class).
    #[must_use]
    pub(super) fn add_waiting_part(&mut self, owner: ClassId, part: ClassId) -> bool {
        let comp = self.find(owner);
        let state = self.state_mut(comp);
        if state.undecided_count == 0 {
            return false;
        }
        state.waiting_parts.insert(part)
    }

    /// Decrements `undecided_count` for `id`'s component (when a class in the
    /// component is decided or two undecided classes in the component merge).
    ///
    /// If `undecided_count` reaches `0`, drains and returns all waiting raw
    /// part `ClassId`s so the caller can decrement their
    /// `pending_part_components` and wake newly ready classes.
    #[must_use]
    pub(super) fn dec_undecided(&mut self, id: ClassId) -> Vec<ClassId> {
        let comp = self.find(id);
        let state = self.state_mut(comp);
        debug_assert!(
            state.undecided_count > 0,
            "cannot decrement undecided_count below 0"
        );
        state.undecided_count -= 1;
        if state.undecided_count == 0 {
            mem::take(&mut state.waiting_parts).into_iter().collect()
        } else {
            Vec::new()
        }
    }

    /// The raw ids of the classes of `id`'s component.
    pub(super) fn members(&mut self, id: ClassId) -> Vec<ClassId> {
        let comp = self.find(id);
        self.state(comp).members.clone()
    }

    /// Counts one more or one fewer of `id`'s component's classes as waiting
    /// for something from outside it.
    pub(super) fn count_blocked(&mut self, id: ClassId, blocked: bool) {
        let comp = self.find(id);
        let state = self.state_mut(comp);
        if blocked {
            state.blocked += 1;
        } else {
            debug_assert!(state.blocked > 0);
            state.blocked -= 1;
        }
    }

    /// Takes away `count` of `id`'s component's blocked classes.
    pub(super) fn uncount_blocked(&mut self, id: ClassId, count: usize) {
        let comp = self.find(id);
        let state = self.state_mut(comp);
        debug_assert!(state.blocked >= count);
        state.blocked -= count;
    }

    /// Whether `id`'s component has undecided classes and none of them waits
    /// for anything from outside it.
    pub(super) fn is_ready(&mut self, id: ClassId) -> bool {
        let comp = self.find(id);
        let state = self.state(comp);
        state.undecided_count > 0 && state.blocked == 0
    }

    /// Marks `id`'s component queued; `false` where it was already.
    #[must_use]
    pub(super) fn mark_queued(&mut self, id: ClassId) -> bool {
        let comp = self.find(id);
        !mem::replace(&mut self.state_mut(comp).queued, true)
    }

    /// Unmarks `id`'s component queued; `false` where it was not.
    #[must_use]
    pub(super) fn take_queued(&mut self, id: ClassId) -> bool {
        let comp = self.find(id);
        mem::replace(&mut self.state_mut(comp).queued, false)
    }

    /// Returns the blocked count of `comp`, a canonical component name.
    pub(super) fn blocked(&self, comp: ClassId) -> usize {
        self.state(comp).blocked
    }

    /// Returns the `undecided_count` of `comp`, a canonical component name.
    pub(super) fn undecided_count(&self, comp: ClassId) -> usize {
        self.state(comp).undecided_count
    }

    /// Returns the raw waiting part ids of `comp`, a canonical component name.
    pub(super) fn waiting_parts(&self, comp: ClassId) -> &HashSet<ClassId> {
        &self.state(comp).waiting_parts
    }

    /// Whether `id` is currently a canonical component name.
    pub(super) fn is_canonical(&self, id: ClassId) -> bool {
        self.states.get(id.index()).is_some_and(Option::is_some)
    }

    fn state(&self, comp: ClassId) -> &ComponentState {
        self.states[comp.index()]
            .as_ref()
            .expect("component must be accessed by its canonical name")
    }

    fn state_mut(&mut self, comp: ClassId) -> &mut ComponentState {
        self.states[comp.index()]
            .as_mut()
            .expect("component must be accessed by its canonical name")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;

    fn make_ids<const N: usize>() -> (BoundComponents, [ClassId; N]) {
        let mut graph = Graph::default();
        let mut components = BoundComponents::default();
        let ids = [(); N].map(|()| {
            let id = graph.add();
            components.add(id);
            id
        });
        (components, ids)
    }

    #[test]
    fn part_is_released_only_when_entire_bound_component_finishes() {
        let (mut components, [a, b, p]) = make_ids();
        assert!(components.union(a, b).is_empty());
        assert!(components.add_waiting_part(a, p));
        // Duplicate registration for the same component is idempotent.
        assert!(!components.add_waiting_part(b, p));

        assert!(components.dec_undecided(a).is_empty());
        assert_eq!(components.dec_undecided(b), vec![p]);
        // Once finished, new part registrations do not wait.
        assert!(!components.add_waiting_part(a, p));
    }

    #[test]
    fn merging_components_deduplicates_shared_waiting_parts() {
        let (mut components, [a, b, p, q]) = make_ids();
        assert!(components.add_waiting_part(a, p));
        assert!(components.add_waiting_part(b, p));
        assert!(components.add_waiting_part(b, q));

        let dedup = components.union(a, b);
        assert_eq!(dedup, vec![p]);

        assert!(components.dec_undecided(a).is_empty());
        let released: HashSet<ClassId> = components.dec_undecided(b).into_iter().collect();
        assert_eq!(released, HashSet::from([p, q]));
    }
}

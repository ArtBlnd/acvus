//! Components: the classes that are decided as one step.
//!
//! Two classes are of one component where one is `bound` below the other,
//! or one is a part of what is placed below the other: a part is decided
//! with what it is a part of. `gather` and `settle` connect components.
//!
//! This module maintains the components with a union-find table alongside
//! each component's `undecided_count`.

use std::mem;

use ena::unify::{InPlaceUnificationTable, UnifyKey};

use crate::graph::ClassId;

/// Union-find key for a `bound`-connected component, matching [`ClassId`]
/// allocation order.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ComponentKey(u32);

impl ComponentKey {
    fn of(id: ClassId) -> Self {
        Self(u32::try_from(id.index()).expect("class id index fits in u32"))
    }
}

impl UnifyKey for ComponentKey {
    type Value = ();

    fn index(&self) -> u32 {
        self.0
    }

    fn from_index(index: u32) -> Self {
        Self(index)
    }

    fn tag() -> &'static str {
        "BoundComponent"
    }
}

/// State of one live `bound`-connected component.
struct ComponentState {
    /// Number of live undecided equivalence classes currently in this
    /// component. Once this reaches `0`, the component is completely decided.
    undecided_count: usize,
    /// The raw ids of the classes of this component, each found to its class
    /// when read.
    members: Vec<ClassId>,
    /// Number of undecided classes of this component that wait for something
    /// from outside it. The component is decided once this is `0`.
    blocked: usize,
    /// Lazy deduplication flag for `Worklist::ready_components`.
    queued: bool,
}

/// Union-find over components with per-component undecided counts.
#[derive(Default)]
pub(super) struct BoundComponents {
    table: InPlaceUnificationTable<ComponentKey>,
    /// Canonical component representative name stored at each `ena` root.
    names: Vec<ClassId>,
    /// State stored at each canonical component representative; `None` once
    /// merged away.
    states: Vec<Option<ComponentState>>,
}

impl BoundComponents {
    /// Registers a freshly allocated undecided variable `id` as its own
    /// singleton `bound`-connected component with `undecided_count == 1`.
    pub(super) fn add(&mut self, id: ClassId) {
        let key = self.table.new_key(());
        debug_assert_eq!(
            key.0 as usize,
            id.index(),
            "component ids must mirror ClassId allocation order"
        );
        self.names.push(id);
        self.states.push(Some(ComponentState {
            undecided_count: 1,
            members: vec![id],
            blocked: 0,
            queued: false,
        }));
    }

    /// Returns the canonical representative of `id`'s `bound`-connected
    /// component.
    pub(super) fn find(&mut self, id: ClassId) -> ClassId {
        let root = self.table.find(ComponentKey::of(id));
        self.names[root.0 as usize]
    }

    /// Merges the components of `a` and `b`.
    pub(super) fn union(&mut self, a: ClassId, b: ClassId) {
        let (a, b) = (self.find(a), self.find(b));
        if a == b {
            return;
        }
        let len_a = self.state(a).members.len();
        let len_b = self.state(b).members.len();
        let (into, from) = if len_a >= len_b { (a, b) } else { (b, a) };

        let moved = self.states[from.index()]
            .take()
            .expect("canonical component has state");
        self.table
            .union(ComponentKey::of(into), ComponentKey::of(from));
        let root = self.table.find(ComponentKey::of(into));
        self.names[root.0 as usize] = into;

        let kept = self.state_mut(into);
        kept.undecided_count += moved.undecided_count;
        kept.blocked += moved.blocked;
        kept.members.extend(moved.members);
        kept.queued = false;
    }

    /// Decrements `undecided_count` for `id`'s component (when a class in the
    /// component is decided or two undecided classes in the component merge).
    pub(super) fn dec_undecided(&mut self, id: ClassId) {
        let comp = self.find(id);
        let state = self.state_mut(comp);
        debug_assert!(
            state.undecided_count > 0,
            "cannot decrement undecided_count below 0"
        );
        state.undecided_count -= 1;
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

//! Incremental single-edge dependency scheduler & minimal strongly connected
//! component extractor (`G2`, `S4`, `S5`, `S9`).
//!
//! Tasks wait on other tasks via single directed edges (`waiter -> dep`).
//! Every task is strictly monotone (`Open -> Done`, never `Done -> Open`),
//! guaranteeing that completed dependencies never reopen behind active search
//! paths and that root scanning completes in $O((T + E)\alpha(T))$ time.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::mem;

use super::id::{Arena, Id};

/// A minimal ready strongly connected component of open tasks whose external
/// dependencies are all already completed.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ReadyScc<T> {
    pub members: Vec<T>,
    pub has_cycle: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum TaskState {
    Open,
    Done,
}

#[derive(Clone, Debug)]
struct RootTask<T> {
    state: TaskState,
    blocked: bool,
    deps: Vec<T>,
    unfollowed: Vec<T>,
    has_self_loop: bool,
    at: Option<usize>,
}

enum Slot<T> {
    Root(RootTask<T>),
    Link(Cell<T>),
}

impl<T> Clone for Slot<T>
where
    T: Copy,
{
    fn clone(&self) -> Self {
        match self {
            Self::Root(rt) => Self::Root(rt.clone()),
            Self::Link(c) => Self::Link(Cell::new(c.get())),
        }
    }
}

impl<T> std::fmt::Debug for Slot<T>
where
    T: Copy + std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Root(rt) => f.debug_tuple("Root").field(rt).finish(),
            Self::Link(c) => f.debug_tuple("Link").field(&c.get()).finish(),
        }
    }
}

/// Incremental path-based dependency scheduler with strict one-shot completion.
pub struct DepScheduler<T> {
    slots: Arena<T, Slot<T>>,
    path: Vec<T>,
    bounds: Vec<usize>,
    unfinished: BTreeSet<usize>,
    revisit: Vec<T>,
    blocked_tasks: Vec<T>,
    scan_cursor: usize,
    open_count: usize,
}

impl<T> Clone for DepScheduler<T>
where
    T: Copy,
{
    fn clone(&self) -> Self {
        Self {
            slots: self.slots.clone(),
            path: self.path.clone(),
            bounds: self.bounds.clone(),
            unfinished: self.unfinished.clone(),
            revisit: self.revisit.clone(),
            blocked_tasks: self.blocked_tasks.clone(),
            scan_cursor: self.scan_cursor,
            open_count: self.open_count,
        }
    }
}

impl<T> std::fmt::Debug for DepScheduler<T>
where
    T: Copy + std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DepScheduler")
            .field("slots", &self.slots)
            .field("path", &self.path)
            .field("bounds", &self.bounds)
            .field("unfinished", &self.unfinished)
            .field("revisit", &self.revisit)
            .field("blocked_tasks", &self.blocked_tasks)
            .field("scan_cursor", &self.scan_cursor)
            .field("open_count", &self.open_count)
            .finish()
    }
}

impl<T> Default for DepScheduler<T> {
    fn default() -> Self {
        Self {
            slots: Arena::default(),
            path: Vec::new(),
            bounds: Vec::new(),
            unfinished: BTreeSet::new(),
            revisit: Vec::new(),
            blocked_tasks: Vec::new(),
            scan_cursor: 0,
            open_count: 0,
        }
    }
}

impl<T> DepScheduler<T>
where
    T: Id + std::fmt::Debug,
{
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open_count(&self) -> usize {
        self.open_count
    }

    /// Canonical root representative of `task` with path compression.
    pub fn find(&self, task: T) -> T {
        let mut cur = task;
        while let Slot::Link(parent) = self.slots.get(cur) {
            cur = parent.get();
        }
        let root = cur;
        let mut walk = task;
        while let Slot::Link(parent) = self.slots.get(walk) {
            let next = parent.get();
            parent.set(root);
            walk = next;
        }
        root
    }

    pub fn is_done(&self, task: T) -> bool {
        let root = self.find(task);
        self.root(root).state == TaskState::Done
    }

    /// Allocates a new open task.
    pub fn add_task(&mut self) -> T {
        self.open_count += 1;
        self.slots.push(Slot::Root(RootTask {
            state: TaskState::Open,
            blocked: false,
            deps: Vec::new(),
            unfollowed: Vec::new(),
            has_self_loop: false,
            at: None,
        }))
    }

    /// Records that `waiter` depends on `dep` (`dep` must complete before
    /// `waiter`). Ignored if `waiter` or `dep` is already done.
    pub fn add_dep(&mut self, waiter: T, dep: T) {
        let waiter = self.find(waiter);
        let dep = self.find(dep);
        if self.root(waiter).state == TaskState::Done {
            return;
        }
        if waiter == dep {
            self.root_mut(waiter).has_self_loop = true;
            return;
        }
        if self.root(dep).state == TaskState::Done {
            return;
        }
        let slot = self.root_mut(waiter);
        slot.deps.push(dep);
        slot.unfollowed.push(dep);
        if let Some(pos) = slot.at {
            self.unfinished.insert(pos);
        }
    }

    /// Merges two open tasks `kept` and `absorbed` when their equivalence
    /// classes unite (`S1`, `S2-1`, `S9-1`). Mutual dependencies between `kept`
    /// and `absorbed` collapse without creating a self-loop.
    pub fn merge_tasks(&mut self, kept: T, absorbed: T) {
        let kept = self.find(kept);
        let absorbed = self.find(absorbed);
        if kept == absorbed {
            return;
        }

        let Slot::Root(abs_root) = mem::replace(
            self.slots.get_mut(absorbed),
            Slot::Link(Cell::new(kept)),
        ) else {
            unreachable!("absorbed must be a root");
        };

        let kept_state = self.root(kept).state;
        match (kept_state, abs_root.state) {
            (TaskState::Open, TaskState::Open) => {
                self.open_count -= 1;
                let kept_at = self.root(kept).at;
                let merged_at = match (kept_at, abs_root.at) {
                    (Some(a), Some(b)) => {
                        let (lo, hi) = (a.min(b), a.max(b));
                        self.unfinished.remove(&hi);
                        self.bounds.retain(|&bound| bound <= lo || bound > hi);
                        self.path[lo] = kept;
                        Some(lo)
                    }
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => {
                        self.path[b] = kept;
                        Some(b)
                    }
                    (None, None) => None,
                };
                let extra_deps: Vec<T> = abs_root
                    .deps
                    .into_iter()
                    .map(|d| self.find(d))
                    .filter(|d| *d != kept && self.root(*d).state == TaskState::Open)
                    .collect();
                let extra_unfollowed: Vec<T> = abs_root
                    .unfollowed
                    .into_iter()
                    .map(|d| self.find(d))
                    .filter(|d| *d != kept && self.root(*d).state == TaskState::Open)
                    .collect();

                let k_slot = self.root_mut(kept);
                k_slot.deps.extend(extra_deps);
                k_slot.unfollowed.extend(extra_unfollowed);
                k_slot.has_self_loop |= abs_root.has_self_loop;
                k_slot.blocked |= abs_root.blocked;
                let now_blocked = k_slot.blocked;
                k_slot.at = merged_at;
                if now_blocked {
                    self.blocked_tasks.push(kept);
                }
                if let Some(pos) = merged_at {
                    if !self.root(kept).unfollowed.is_empty() {
                        self.unfinished.insert(pos);
                    }
                } else if !now_blocked {
                    self.revisit.push(kept);
                }
            }
            (TaskState::Done, TaskState::Open) => {
                self.open_count -= 1;
                if let Some(pos) = abs_root.at {
                    self.unfinished.remove(&pos);
                }
            }
            (TaskState::Open, TaskState::Done) => {
                self.open_count -= 1;
                let k_slot = self.root_mut(kept);
                k_slot.state = TaskState::Done;
                k_slot.unfollowed.clear();
                if let Some(pos) = k_slot.at {
                    self.unfinished.remove(&pos);
                }
            }
            (TaskState::Done, TaskState::Done) => {}
        }
    }

    /// Marks `task` completed (`G2` one-shot decision).
    pub fn mark_done(&mut self, task: T) {
        let root = self.find(task);
        let slot = self.root_mut(root);
        if slot.state == TaskState::Open {
            slot.state = TaskState::Done;
            slot.blocked = false;
            slot.unfollowed.clear();
            if let Some(pos) = slot.at {
                self.unfinished.remove(&pos);
            }
            self.open_count -= 1;
        }
    }

    /// Clears all open dependencies of `task` (`S5-3`: once a lower-bound class
    /// acquires a constructor source, its constructor property waits on nothing).
    pub fn clear_deps(&mut self, task: T) {
        let root = self.find(task);
        if self.root(root).state != TaskState::Open {
            return;
        }
        let was_on_path = self.root(root).at.is_some();
        {
            let slot = self.root_mut(root);
            slot.deps.clear();
            slot.unfollowed.clear();
            slot.has_self_loop = false;
            slot.blocked = false;
        }
        if was_on_path {
            let drained = mem::take(&mut self.path);
            for &raw in &drained {
                let m = self.find(raw);
                self.root_mut(m).at = None;
            }
            self.bounds.clear();
            self.unfinished.clear();
            self.requeue_open(&drained);
        } else {
            self.revisit.push(root);
        }
    }

    /// Temporarily sets aside a ready cyclic strongly connected component (and any
    /// active search ancestors leading to it) so all ready singletons and `S9-1`
    /// merges execute first (`S9`, `G3`).
    pub fn defer_scc(&mut self, members: &[T]) {
        for &raw in members {
            let r = self.find(raw);
            let slot = self.root_mut(r);
            if slot.state == TaskState::Open && !slot.blocked {
                slot.blocked = true;
                self.blocked_tasks.push(r);
            }
        }
        if !self.path.is_empty() {
            let drained = mem::take(&mut self.path);
            for raw in drained {
                let m = self.find(raw);
                let m_slot = self.root_mut(m);
                m_slot.at = None;
                if m_slot.state == TaskState::Open && !m_slot.blocked {
                    m_slot.blocked = true;
                    self.blocked_tasks.push(m);
                }
            }
            self.bounds.clear();
            self.unfinished.clear();
        }
    }

    /// Restores all deferred tasks to active scanning (`S9-2`, `S9-3`).
    pub fn unblock_all(&mut self) {
        if self.blocked_tasks.is_empty() {
            return;
        }
        let blocked = mem::take(&mut self.blocked_tasks);
        for &raw in &blocked {
            let r = self.find(raw);
            self.root_mut(r).blocked = false;
        }
        self.requeue_open(&blocked);
    }

    /// Returns the deduplicated open dependencies of `task`.
    pub fn open_deps_of(&self, task: T) -> Vec<T> {
        let root = self.find(task);
        let slot = self.root(root);
        let mut out: Vec<T> = slot
            .deps
            .iter()
            .map(|dep| self.find(*dep))
            .filter(|dep| *dep != root && self.root(*dep).state == TaskState::Open)
            .collect();
        if slot.has_self_loop && slot.state == TaskState::Open {
            out.push(root);
        }
        out.sort();
        out.dedup();
        out
    }

    /// Requeues any members of a popped strongly connected component that remain
    /// open after deferral or partial resolution (`S5-1(c)`, `S9-2`).
    pub fn requeue_open(&mut self, remaining_open: &[T]) {
        let mut open_roots = BTreeSet::new();
        for &task in remaining_open {
            let root = self.find(task);
            if self.root(root).state == TaskState::Open {
                open_roots.insert(root);
            }
        }
        for &root in &open_roots {
            let refreshed: Vec<T> = self
                .root(root)
                .deps
                .iter()
                .map(|dep| self.find(*dep))
                .filter(|dep| *dep != root && self.root(*dep).state == TaskState::Open)
                .collect();
            let slot = self.root_mut(root);
            slot.deps = refreshed.clone();
            slot.unfollowed = refreshed;
            self.revisit.push(root);
        }
        if !open_roots.is_empty()
            && let Some(&parent_raw) = self.path.last()
        {
            let parent = self.find(parent_raw);
            let parent_pos = self.path.len() - 1;
            if self.root(parent).state == TaskState::Open {
                let slot = self.root_mut(parent);
                for &root in &open_roots {
                    if root != parent {
                        slot.unfollowed.push(root);
                    }
                }
                if !slot.unfollowed.is_empty() {
                    self.unfinished.insert(parent_pos);
                }
            }
        }
    }

    /// Extracts the next ready strongly connected component of open tasks, or
    /// `None` when every task is completed.
    pub fn next_ready_scc(&mut self) -> Option<ReadyScc<T>> {
        if self.open_count == 0 {
            self.path.clear();
            self.bounds.clear();
            self.unfinished.clear();
            self.revisit.clear();
            self.blocked_tasks.clear();
            return None;
        }

        loop {
            while let Some(&top_raw) = self.path.last() {
                let top = self.find(top_raw);
                let top_pos = self.path.len() - 1;
                let duplicate_below = self.root(top).at.is_some_and(|at| at < top_pos);
                if self.root(top).state == TaskState::Done || duplicate_below {
                    self.path.pop();
                    if !duplicate_below {
                        self.root_mut(top).at = None;
                    }
                    self.unfinished.remove(&top_pos);
                    while self.bounds.last().is_some_and(|&b| b > self.path.len()) {
                        self.bounds.pop();
                    }
                    if self.bounds.last().copied() == Some(self.path.len()) {
                        self.bounds.pop();
                    }
                } else {
                    self.path[top_pos] = top;
                    break;
                }
            }

            let Some(bound) = self.bounds.last().copied() else {
                let start = self.find_next_root()?;
                self.push_on_path(start);
                continue;
            };

            let Some(pos) = self.unfinished.range(bound..).next_back().copied() else {
                let raw_members: Vec<T> = self.path.drain(bound..).collect();
                self.bounds.pop();
                let mut members_set = BTreeSet::new();
                for raw in raw_members {
                    let member = self.find(raw);
                    self.root_mut(member).at = None;
                    if self.root(member).state == TaskState::Open {
                        members_set.insert(member);
                    }
                }
                if members_set.is_empty() {
                    continue;
                }
                let members: Vec<T> = members_set.into_iter().collect();
                let has_cycle =
                    members.len() >= 2 || self.root(members[0]).has_self_loop;
                debug_assert!(self.verify_ready_scc(&members));
                return Some(ReadyScc { members, has_cycle });
            };

            let curr = self.find(self.path[pos]);
            if self.root(curr).state == TaskState::Done || self.root(curr).at != Some(pos) {
                self.unfinished.remove(&pos);
                continue;
            }
            let Some(dep_raw) = self.root_mut(curr).unfollowed.pop() else {
                self.unfinished.remove(&pos);
                continue;
            };
            let dep = self.find(dep_raw);
            if dep == curr {
                continue;
            }
            let dep_slot = self.root(dep);
            if dep_slot.state == TaskState::Open && dep_slot.blocked {
                // Every node currently on `self.path` reaches `curr` and hence
                // reaches the deferred open SCC `dep`, so none of `self.path`
                // can form a ready SCC until deferred tasks are unblocked.
                let drained = mem::take(&mut self.path);
                for raw in drained {
                    let m = self.find(raw);
                    let m_slot = self.root_mut(m);
                    m_slot.at = None;
                    if m_slot.state == TaskState::Open && !m_slot.blocked {
                        m_slot.blocked = true;
                        self.blocked_tasks.push(m);
                    }
                }
                self.bounds.clear();
                self.unfinished.clear();
                continue;
            }
            match (dep_slot.state, dep_slot.at) {
                (TaskState::Done, _) => {}
                (TaskState::Open, Some(back_pos)) => {
                    while self.bounds.last().is_some_and(|&b| b > back_pos) {
                        self.bounds.pop();
                    }
                }
                (TaskState::Open, None) => {
                    self.push_on_path(dep);
                }
            }
        }
    }

    fn find_next_root(&mut self) -> Option<T> {
        while let Some(raw) = self.revisit.pop() {
            let candidate = self.find(raw);
            let slot = self.root(candidate);
            if slot.state == TaskState::Open && !slot.blocked && slot.at.is_none() {
                return Some(candidate);
            }
        }
        let total = self.slots.len();
        while self.scan_cursor < total {
            let raw = Arena::<T, Slot<T>>::id_at(self.scan_cursor);
            self.scan_cursor += 1;
            let candidate = self.find(raw);
            let slot = self.root(candidate);
            if slot.state == TaskState::Open && !slot.blocked && slot.at.is_none() {
                return Some(candidate);
            }
        }
        None
    }

    fn push_on_path(&mut self, task: T) {
        let root = self.find(task);
        let pos = self.path.len();
        self.path.push(root);
        self.bounds.push(pos);
        let slot = self.root_mut(root);
        slot.at = Some(pos);
        if !slot.unfollowed.is_empty() {
            self.unfinished.insert(pos);
        }
    }

    fn root(&self, root: T) -> &RootTask<T> {
        let Slot::Root(r) = self.slots.get(root) else {
            unreachable!("{root:?} is not a root task");
        };
        r
    }

    fn root_mut(&mut self, root: T) -> &mut RootTask<T> {
        let Slot::Root(r) = self.slots.get_mut(root) else {
            unreachable!("{root:?} is not a root task");
        };
        r
    }

    fn verify_ready_scc(&self, members: &[T]) -> bool {
        let set: BTreeSet<T> = members.iter().copied().collect();
        for &m in members {
            if self.root(m).state != TaskState::Open {
                return false;
            }
            for &dep_raw in &self.root(m).deps {
                let dep = self.find(dep_raw);
                if dep != m && self.root(dep).state == TaskState::Open && !set.contains(&dep) {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::id::define_id;

    define_id!(TaskId);

    #[test]
    fn resolves_dag_merges_and_partial_scc_breaking_cleanly() {
        let mut sched = DepScheduler::<TaskId>::new();
        let a = sched.add_task();
        let b = sched.add_task();
        let rule = sched.add_task();
        let outer = sched.add_task();
        let done_leaf = sched.add_task();

        sched.add_dep(outer, a);
        sched.add_dep(a, b);
        sched.add_dep(b, rule);
        sched.add_dep(rule, a);
        sched.add_dep(a, done_leaf);

        let first = sched.next_ready_scc().unwrap();
        assert_eq!(first.members, vec![done_leaf]);
        sched.mark_done(done_leaf);

        let second = sched.next_ready_scc().unwrap();
        assert_eq!(second.members, vec![a, b, rule]);
        assert!(second.has_cycle);

        let fresh = sched.add_task();
        sched.add_dep(b, fresh);
        sched.mark_done(rule);
        sched.requeue_open(&[a, b]);

        let third = sched.next_ready_scc().unwrap();
        assert_eq!(third.members, vec![fresh]);
        sched.mark_done(fresh);

        sched.add_dep(b, a);
        let fourth = sched.next_ready_scc().unwrap();
        assert_eq!(fourth.members, vec![a, b]);
        assert!(fourth.has_cycle);
        sched.merge_tasks(a, b);
        sched.requeue_open(&[a]);

        let fifth = sched.next_ready_scc().unwrap();
        assert_eq!(fifth.members, vec![a]);
        assert!(!fifth.has_cycle);
        sched.mark_done(a);

        let sixth = sched.next_ready_scc().unwrap();
        assert_eq!(sixth.members, vec![outer]);
        sched.mark_done(outer);

        assert_eq!(sched.next_ready_scc(), None);
    }
}

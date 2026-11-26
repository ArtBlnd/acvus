//! For every node, the set of kinds that are pending at it, kept up to date
//! as holds are placed and released.
//!
//! # Terms
//!
//! - A *kind* is a number in `0..16`. A *kind set* is a set of kinds.
//! - A *node* is a key of type `N` that this structure issued.
//! - A *hold* is a key of type `H` that this structure issued, placed on one
//!   node with one kind set. A hold is *live* from when it is placed until it
//!   is released; it is released at most once.
//! - A *table* gives a kind set for every kind. The *image* of a kind set
//!   under a table is the union of what the table gives for its kinds.
//! - A *step* goes from one node, the node *above*, to another node, the
//!   node *below*, and carries a table. Steps are only added.
//! - A node can be *absorbed* into another node. From then on the two are
//!   one node: every hold placed on either is placed on that one node, and
//!   every step from or to either is a step from or to that one node.
//! - The *pending set* of every node is defined for all nodes at once: the
//!   pending sets are the kind sets, smallest by inclusion, such that the
//!   pending set of a node contains the kind set of every live hold placed
//!   on it, and contains, for every step to it, the image under the table of
//!   that step of the pending set of the node above. A kind is *pending* at
//!   a node when it is in the pending set of that node.
//!
//! # Operations
//!
//! - `fresh` issues a new node, with no hold on it and no step from or to it.
//! - `hold` places a new hold. `release` releases a hold.
//! - `step` adds a step.
//! - `absorb` absorbs one node into another.
//! - `of` gives the pending set of a node.
//! - `named` gives the key under which what is kept for a node is kept.
//! - `watch` starts noting what becomes pending, and `watched` stops and
//!   gives what was noted.
//! - `steps` lists the steps.
//! - `holds` lists the live holds.
//!
//! # What the caller keeps true
//!
//! No sequence of steps leads from a node back to itself, where nodes that
//! were absorbed into one another count as one node. This structure does not
//! check it. Where it fails, `of` gives a kind set that contains the pending
//! set and may be larger.
//!
//! # What holds
//!
//! 1. `of(node)` is the pending set of `node`.
//! 2. `fresh` and `release` add no kind to the pending set of any node.
//!    `hold`, `step` and `absorb` remove no kind from the pending set of any
//!    node; for `absorb`, the pending set of the one node the two have become
//!    is compared with the pending set each of the two had.
//! 3. `release` reports each pair of a node and a kind such that the kind was
//!    pending at the node before the release and is not after it, each pair
//!    exactly once, and reports nothing else. The node of a pair is given as
//!    a node that was not absorbed into another.
//! 4. `steps` yields every step that was added exactly once, with the node
//!    above it, the node below it and its table, and yields nothing else.
//!    Each of the two nodes is given as a node that was not absorbed into
//!    another.
//! 5. `holds` yields every live hold exactly once, with its key, the node it
//!    is placed on and its kind set, and yields no hold that was released.
//!    The node is given as a node that was not absorbed into another.
//! 6. Two keys name one node exactly when `named` gives the same key for
//!    both. `named` of a key changes only when `absorb` absorbs the node it
//!    names, and is then the key `absorb` was told to keep.
//! 7. Between a `watch` and the `watched` after it, every operation notes
//!    each pair of a node and a kind such that the kind was not pending at
//!    the node before the operation and is after it, each pair once per
//!    operation, and notes nothing else. For `absorb`, the pairs noted are
//!    the one node the two have become with each kind that was pending at
//!    exactly one of the two. The node of a pair is given as a node that was
//!    not absorbed into another. Outside a `watch` nothing is noted.
//! 8. Nodes and holds are each issued in sequence: the first has the key of
//!    index 0, the next the key of index 1, and so on.
//!
//! # How it is held
//!
//! For every node and every kind this structure keeps a count: the number of
//! live holds on the node whose kind set has the kind, plus the number of
//! pairs of a step to the node and a kind pending at the node above whose
//! table entry has the kind. A kind is pending at a node exactly when its
//! count there is not zero. An operation changes the counts it must, and
//! where a count leaves or reaches zero it changes the counts of the nodes
//! one step below, and so on. Statements 1 to 3 are checked by a test that
//! applies random operations to this structure and to a list of the holds
//! and steps, computes the pending sets from the list by the definition, and
//! compares after each operation.
//!
//! # Panics
//!
//! A hold is released twice; a step goes from a node to itself; a node is
//! absorbed into itself; `watch` is called while noting, or `watched` while
//! not.

use acvus_utils::{LocalFactory, LocalIdOps, LocalVec};

/// A set of kinds.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Kinds(u16);

impl Kinds {
    /// How many kinds there are.
    pub const COUNT: usize = 16;

    pub const NONE: Kinds = Kinds(0);

    /// The set that holds `kind` alone.
    ///
    /// # Panics
    /// `kind` is not below `COUNT`.
    pub const fn only(kind: usize) -> Kinds {
        assert!(kind < Self::COUNT, "a kind is a number below 16");
        Kinds(1 << kind)
    }

    #[must_use]
    pub const fn with(self, other: Kinds) -> Kinds {
        Kinds(self.0 | other.0)
    }

    /// The kinds of `self` that are not in `other`.
    #[must_use]
    pub fn without(self, other: Kinds) -> Kinds {
        Kinds(self.0 & !other.0)
    }

    pub fn has(self, kind: usize) -> bool {
        kind < Self::COUNT && self.0 & (1 << kind) != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The kinds of the set, in increasing order.
    pub fn each(self) -> impl Iterator<Item = usize> {
        (0..Self::COUNT).filter(move |&kind| self.has(kind))
    }
}

/// A kind set for every kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Table([Kinds; Kinds::COUNT]);

impl Table {
    /// The table that gives `gives(kind)` for every kind.
    pub fn new<F>(gives: F) -> Table
    where
        F: FnMut(usize) -> Kinds,
    {
        Table(std::array::from_fn(gives))
    }

    /// What the table gives for `kind`.
    pub fn gives(&self, kind: usize) -> Kinds {
        self.0[kind]
    }

    /// The union of what the table gives for the kinds of `kinds`.
    pub fn image(&self, kinds: Kinds) -> Kinds {
        kinds
            .each()
            .map(|kind| self.gives(kind))
            .fold(Kinds::NONE, Kinds::with)
    }
}

struct Step<N> {
    below: N,
    table: Table,
}

/// One entry for every triple of a step of `steps`, a kind of `above`, and a
/// kind the table of the step gives for it: the node below the step and the
/// kind given. A count is kept per such triple, so a kind given for two
/// kinds of `above` is listed twice.
fn given<N>(steps: &[Step<N>], above: Kinds) -> Vec<(N, usize)>
where
    N: Copy,
{
    steps
        .iter()
        .flat_map(|step| {
            above.each().flat_map(move |kind| {
                step.table
                    .gives(kind)
                    .each()
                    .map(move |given| (step.below, given))
            })
        })
        .collect()
}

struct Node<N> {
    /// The node this one was absorbed into. Counts and steps are kept only
    /// at a node that was not absorbed.
    absorbed_into: Option<N>,
    counts: [u32; Kinds::COUNT],
    /// The steps from this node.
    steps: Vec<Step<N>>,
}

struct Hold<N> {
    node: N,
    kinds: Kinds,
    live: bool,
}

pub struct Pending<N, H>
where
    N: LocalIdOps,
    H: LocalIdOps,
{
    nodes: LocalVec<N, Node<N>>,
    holds: LocalVec<H, Hold<N>>,
    /// What became pending since `watch`; absent outside a watch.
    noted: Option<Vec<(N, usize)>>,
}

impl<N, H> Default for Pending<N, H>
where
    N: LocalIdOps,
    H: LocalIdOps,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<N, H> Pending<N, H>
where
    N: LocalIdOps,
    H: LocalIdOps,
{
    pub fn new() -> Self {
        Self {
            nodes: LocalFactory::new().build_vec(|| unreachable!("no node was issued")),
            holds: LocalFactory::new().build_vec(|| unreachable!("no hold was issued")),
            noted: None,
        }
    }

    /// Issues a new node. Its pending set is empty.
    pub fn fresh(&mut self) -> N {
        self.nodes.push(Node {
            absorbed_into: None,
            counts: [0; Kinds::COUNT],
            steps: Vec::new(),
        })
    }

    /// The node that `node` and everything it was absorbed into have become.
    fn current(&self, node: N) -> N {
        let mut at = node;
        while let Some(into) = self.nodes[at].absorbed_into {
            at = into;
        }
        at
    }

    /// The key under which what is kept for the node `node` names is kept.
    pub fn named(&self, node: N) -> N {
        self.current(node)
    }

    fn pending_at(&self, current: N) -> Kinds {
        let counts = &self.nodes[current].counts;
        (0..Kinds::COUNT)
            .filter(|&kind| counts[kind] != 0)
            .map(Kinds::only)
            .fold(Kinds::NONE, Kinds::with)
    }

    /// The pending set of `node`.
    pub fn of(&self, node: N) -> Kinds {
        self.pending_at(self.current(node))
    }

    /// Starts noting what becomes pending.
    ///
    /// # Panics
    /// It is noting already.
    pub fn watch(&mut self) {
        assert!(self.noted.is_none(), "one watch is open at a time");
        self.noted = Some(Vec::new());
    }

    /// Stops noting, and gives each pair of a node and a kind that became
    /// pending there since `watch`.
    ///
    /// # Panics
    /// It is not noting.
    pub fn watched(&mut self) -> Vec<(N, usize)> {
        self.noted.take().expect("a watch that ends was begun")
    }

    /// Every live hold: its key, the node it is placed on, and its kind set.
    pub fn holds(&self) -> impl Iterator<Item = (H, N, Kinds)> + '_ {
        // Keys are issued in sequence, so a new factory issues the same keys
        // in the same order.
        let mut keys = LocalFactory::<H>::new();
        self.holds.iter().filter_map(move |hold| {
            let key = keys.next();
            hold.live
                .then(|| (key, self.current(hold.node), hold.kinds))
        })
    }

    /// Every step: the node above it, the node below it, and its table.
    pub fn steps(&self) -> impl Iterator<Item = (N, N, Table)> + '_ {
        // Keys are issued in sequence, so a new factory issues the same keys
        // in the same order.
        let mut keys = LocalFactory::<N>::new();
        self.nodes.iter().flat_map(move |node| {
            let above = keys.next();
            node.steps
                .iter()
                .map(move |step| (above, self.current(step.below), step.table))
        })
    }

    /// Adds one to each count in `work`; where a count leaves zero, the kind
    /// has become pending there, and what the steps below give for it is
    /// added to the work.
    fn raise(&mut self, mut work: Vec<(N, usize)>) {
        while let Some((node, kind)) = work.pop() {
            let node = self.current(node);
            let count = &mut self.nodes[node].counts[kind];
            *count += 1;
            if *count != 1 {
                continue;
            }
            if let Some(noted) = &mut self.noted {
                noted.push((node, kind));
            }
            for step in &self.nodes[node].steps {
                work.extend(
                    step.table
                        .gives(kind)
                        .each()
                        .map(|given| (step.below, given)),
                );
            }
        }
    }

    /// Takes one from each count in `work`; where a count reaches zero, the
    /// kind is no longer pending there, the pair is reported, and what the
    /// steps below gave for it is added to the work.
    fn lower(&mut self, mut work: Vec<(N, usize)>, no_longer: &mut Vec<(N, usize)>) {
        while let Some((node, kind)) = work.pop() {
            let node = self.current(node);
            let count = &mut self.nodes[node].counts[kind];
            *count = count
                .checked_sub(1)
                .expect("a count taken from was added to before");
            if *count != 0 {
                continue;
            }
            no_longer.push((node, kind));
            for step in &self.nodes[node].steps {
                work.extend(
                    step.table
                        .gives(kind)
                        .each()
                        .map(|given| (step.below, given)),
                );
            }
        }
    }

    /// Places a live hold on `node` with `kinds`.
    pub fn hold(&mut self, node: N, kinds: Kinds) -> H {
        let hold = self.holds.push(Hold {
            node,
            kinds,
            live: true,
        });
        self.raise(kinds.each().map(|kind| (node, kind)).collect());
        hold
    }

    /// Releases `hold`, and appends to `no_longer` each pair of a node and a
    /// kind that was pending there and is not any more.
    ///
    /// # Panics
    /// `hold` was released before.
    pub fn release(&mut self, hold: H, no_longer: &mut Vec<(N, usize)>) {
        let held = &mut self.holds[hold];
        assert!(held.live, "a hold is released at most once");
        held.live = false;
        let (node, kinds) = (held.node, held.kinds);
        self.lower(kinds.each().map(|kind| (node, kind)).collect(), no_longer);
    }

    /// Adds a step from `above` to `below` that carries `table`.
    ///
    /// # Panics
    /// The two are one node.
    pub fn step(&mut self, above: N, below: N, table: Table) {
        let (above, below) = (self.current(above), self.current(below));
        assert!(above != below, "a step goes between two nodes");
        let step = Step { below, table };
        let work = given(std::slice::from_ref(&step), self.pending_at(above));
        self.nodes[above].steps.push(step);
        self.raise(work);
    }

    /// Absorbs `absorbed` into `kept`.
    ///
    /// # Panics
    /// The two are one node.
    pub fn absorb(&mut self, kept: N, absorbed: N) {
        let (kept, absorbed) = (self.current(kept), self.current(absorbed));
        assert!(kept != absorbed, "a node is absorbed into another node");
        let (kept_pending, absorbed_pending) = (self.pending_at(kept), self.pending_at(absorbed));
        let kept_steps = std::mem::take(&mut self.nodes[kept].steps);
        let absorbed_steps = std::mem::take(&mut self.nodes[absorbed].steps);
        // A step from either node is now a step from the one node, whose
        // pending set is the union: it newly gives what its table gives for
        // the kinds only the other node had.
        let mut work = given(&kept_steps, absorbed_pending.without(kept_pending));
        work.extend(given(
            &absorbed_steps,
            kept_pending.without(absorbed_pending),
        ));

        if let Some(noted) = &mut self.noted {
            let one_only = kept_pending
                .without(absorbed_pending)
                .with(absorbed_pending.without(kept_pending));
            noted.extend(one_only.each().map(|kind| (kept, kind)));
        }
        let moved = self.nodes[absorbed].counts;
        for (count, moved) in self.nodes[kept].counts.iter_mut().zip(moved) {
            *count += moved;
        }
        self.nodes[absorbed].counts = [0; Kinds::COUNT];
        self.nodes[absorbed].absorbed_into = Some(kept);
        self.nodes[kept].steps = kept_steps;
        self.nodes[kept].steps.extend(absorbed_steps);
        self.raise(work);
    }
}

#[cfg(test)]
mod tests {
    use super::{Kinds, Pending, Table};
    use crate::sample::Sample;
    use acvus_utils::LocalIdOps;

    acvus_utils::declare_local_id!(Node);
    acvus_utils::declare_local_id!(Hold);

    /// The kinds the tests use. Fewer kinds make more of them meet.
    const USED: usize = 4;

    fn some_kinds(sample: &mut Sample) -> Kinds {
        (0..USED)
            .filter(|_| sample.one_in(3))
            .map(Kinds::only)
            .fold(Kinds::NONE, Kinds::with)
    }

    /// The holds, steps and absorptions as plain lists, from which the
    /// pending sets are computed by their definition.
    #[derive(Default)]
    struct Lists {
        absorbed_into: Vec<Option<usize>>,
        holds: Vec<(usize, Kinds, bool)>,
        steps: Vec<(usize, usize, Table)>,
    }

    impl Lists {
        fn current(&self, node: usize) -> usize {
            let mut at = node;
            while let Some(into) = self.absorbed_into[at] {
                at = into;
            }
            at
        }

        /// The pending set of every node, by index. Starts from the live
        /// holds and adds what the steps give until nothing is added.
        fn pending(&self) -> Vec<Kinds> {
            let mut sets = vec![Kinds::NONE; self.absorbed_into.len()];
            for &(node, kinds, live) in &self.holds {
                if live {
                    let node = self.current(node);
                    sets[node] = sets[node].with(kinds);
                }
            }
            loop {
                let mut added = false;
                for (above, below, table) in &self.steps {
                    let (above, below) = (self.current(*above), self.current(*below));
                    let given = table.image(sets[above]);
                    if !given.without(sets[below]).is_empty() {
                        sets[below] = sets[below].with(given);
                        added = true;
                    }
                }
                if !added {
                    break;
                }
            }
            (0..sets.len())
                .map(|node| sets[self.current(node)])
                .collect()
        }

        /// Whether steps lead from `from` to `to`; a node leads to itself.
        fn leads(&self, from: usize, to: usize) -> bool {
            let (from, to) = (self.current(from), self.current(to));
            let mut seen = vec![false; self.absorbed_into.len()];
            let mut work = vec![from];
            while let Some(node) = work.pop() {
                if node == to {
                    return true;
                }
                if std::mem::replace(&mut seen[node], true) {
                    continue;
                }
                work.extend(
                    self.steps
                        .iter()
                        .filter(|step| self.current(step.0) == node)
                        .map(|step| self.current(step.1)),
                );
            }
            false
        }
    }

    fn contains(outer: Kinds, inner: Kinds) -> bool {
        inner.without(outer).is_empty()
    }

    #[test]
    fn pending_sets_are_those_of_the_definition_after_every_operation() {
        for seed in 0..400 {
            let mut sample = Sample::new(seed);
            let mut pending = Pending::<Node, Hold>::new();
            let mut lists = Lists::default();
            let mut nodes: Vec<Node> = Vec::new();
            let mut holds: Vec<Hold> = Vec::new();
            let mut watching = false;
            for _ in 0..80 {
                // An operation that was skipped leaves its watch open.
                if std::mem::replace(&mut watching, sample.one_in(2)) {
                    pending.watched();
                }
                if watching {
                    pending.watch();
                }
                let before = lists.pending();
                let choice = sample.below(10);
                // Whether the operation may only add kinds, or only remove them.
                let adds = if nodes.is_empty() || choice == 0 {
                    nodes.push(pending.fresh());
                    lists.absorbed_into.push(None);
                    continue;
                } else if choice <= 3 {
                    let (node, kinds) = (sample.below(nodes.len()), some_kinds(&mut sample));
                    holds.push(pending.hold(nodes[node], kinds));
                    lists.holds.push((node, kinds, true));
                    true
                } else if choice <= 6 {
                    let live: Vec<usize> = (0..holds.len())
                        .filter(|&hold| lists.holds[hold].2)
                        .collect();
                    if live.is_empty() {
                        continue;
                    }
                    let hold = live[sample.below(live.len())];
                    let mut reported = Vec::new();
                    pending.release(holds[hold], &mut reported);
                    lists.holds[hold].2 = false;
                    let after = lists.pending();
                    let mut expected: Vec<(usize, usize)> = (0..nodes.len())
                        .filter(|&node| lists.current(node) == node)
                        .flat_map(|node| {
                            before[node]
                                .without(after[node])
                                .each()
                                .map(move |kind| (node, kind))
                        })
                        .collect();
                    let mut reported: Vec<(usize, usize)> = reported
                        .into_iter()
                        .map(|(node, kind): (Node, usize)| (node.to_raw(), kind))
                        .collect();
                    expected.sort_unstable();
                    reported.sort_unstable();
                    assert_eq!(reported, expected, "seed {seed}");
                    false
                } else if choice <= 8 {
                    let (above, below) = (sample.below(nodes.len()), sample.below(nodes.len()));
                    if lists.leads(below, above) {
                        continue;
                    }
                    let gives: Vec<Kinds> = (0..USED).map(|_| some_kinds(&mut sample)).collect();
                    let table = Table::new(|kind| gives.get(kind).copied().unwrap_or(Kinds::NONE));
                    pending.step(nodes[above], nodes[below], table);
                    lists.steps.push((above, below, table));
                    true
                } else {
                    let (kept, absorbed) = (sample.below(nodes.len()), sample.below(nodes.len()));
                    if lists.leads(kept, absorbed) || lists.leads(absorbed, kept) {
                        continue;
                    }
                    pending.absorb(nodes[kept], nodes[absorbed]);
                    let (kept, absorbed) = (lists.current(kept), lists.current(absorbed));
                    lists.absorbed_into[absorbed] = Some(kept);
                    true
                };
                let mut live: Vec<(usize, usize, Kinds)> = pending
                    .holds()
                    .map(|(hold, node, kinds): (Hold, Node, Kinds)| {
                        (hold.to_raw(), node.to_raw(), kinds)
                    })
                    .collect();
                live.sort_by_key(|&(hold, node, _)| (hold, node));
                let expected: Vec<(usize, usize, Kinds)> = lists
                    .holds
                    .iter()
                    .enumerate()
                    .filter(|(_, held)| held.2)
                    .map(|(hold, &(node, kinds, _))| (hold, lists.current(node), kinds))
                    .collect();
                assert_eq!(live, expected, "seed {seed}");
                let listed = |mut steps: Vec<(usize, usize, Table)>| {
                    steps.sort_by_key(|&(above, below, table)| {
                        (
                            above,
                            below,
                            (0..USED)
                                .map(|kind| table.gives(kind).0)
                                .collect::<Vec<_>>(),
                        )
                    });
                    steps
                };
                let expected = lists
                    .steps
                    .iter()
                    .map(|&(above, below, table)| {
                        (lists.current(above), lists.current(below), table)
                    })
                    .collect();
                let given = pending
                    .steps()
                    .map(|(above, below, table): (Node, Node, Table)| {
                        (above.to_raw(), below.to_raw(), table)
                    })
                    .collect();
                assert_eq!(listed(given), listed(expected), "seed {seed}");
                let after = lists.pending();
                if std::mem::take(&mut watching) {
                    // What became pending at a node that is not absorbed, for
                    // any of the keys that name it now.
                    let mut expected: Vec<(usize, usize)> = (0..nodes.len())
                        .filter(|&node| lists.current(node) == node)
                        .flat_map(|node| {
                            let gained = (0..nodes.len())
                                .filter(|&key| lists.current(key) == node)
                                .map(|key| after[node].without(before[key]))
                                .fold(Kinds::NONE, Kinds::with);
                            gained
                                .each()
                                .map(move |kind| (node, kind))
                                .collect::<Vec<_>>()
                        })
                        .collect();
                    let mut noted: Vec<(usize, usize)> = pending
                        .watched()
                        .into_iter()
                        .map(|(node, kind): (Node, usize)| (node.to_raw(), kind))
                        .collect();
                    expected.sort_unstable();
                    noted.sort_unstable();
                    assert_eq!(noted, expected, "seed {seed}");
                }
                for (at, &node) in nodes.iter().enumerate() {
                    assert_eq!(
                        pending.named(node).to_raw(),
                        lists.current(at),
                        "seed {seed}"
                    );
                    assert_eq!(pending.of(node), after[at], "seed {seed}");
                    let (grew, shrank) = (
                        contains(after[at], before[at]),
                        contains(before[at], after[at]),
                    );
                    assert!(if adds { grew } else { shrank }, "seed {seed}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "a hold is released at most once")]
    fn a_hold_is_not_released_twice() {
        let mut pending = Pending::<Node, Hold>::new();
        let node = pending.fresh();
        let hold = pending.hold(node, Kinds::only(0));
        pending.release(hold, &mut Vec::new());
        pending.release(hold, &mut Vec::new());
    }

    #[test]
    fn a_kind_goes_down_a_step_as_the_table_of_the_step_says() {
        let mut pending = Pending::<Node, Hold>::new();
        let (above, below) = (pending.fresh(), pending.fresh());
        // Kind 0 above gives kinds 1 and 2 below; no other kind gives any.
        let table = Table::new(|kind| {
            if kind == 0 {
                Kinds::only(1).with(Kinds::only(2))
            } else {
                Kinds::NONE
            }
        });
        pending.step(above, below, table);
        assert_eq!(pending.of(below), Kinds::NONE);
        let hold = pending.hold(above, Kinds::only(0).with(Kinds::only(3)));
        assert_eq!(pending.of(below), Kinds::only(1).with(Kinds::only(2)));
        let mut no_longer = Vec::new();
        pending.release(hold, &mut no_longer);
        assert_eq!(pending.of(below), Kinds::NONE);
        assert_eq!(
            no_longer.len(),
            4,
            "kinds 0 and 3 above, kinds 1 and 2 below"
        );
    }
}

//! The shared constructor of vertices that must have one constructor.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value.
//! - A *constructor* is what the domain gives for a value.
//! - Every vertex has a *shared constructor*. It is *unknown* until it
//!   becomes *known*, and it becomes known at most once. A known shared
//!   constructor is one constructor; or *absent*: the vertex is known to share
//!   a constructor with nothing that has one; or *failed*: it is absent, and
//!   something that could have given it a constructor failed. A shared
//!   constructor that is absent or failed is *closed*.
//! - Two vertices *share one cell* when their shared constructors are kept as
//!   one: both are unknown, or both are known and the same, now and after
//!   every later operation.
//! - A *waiter* waits for the shared constructor of a vertex from when it is
//!   registered, while that shared constructor is unknown, until it becomes
//!   known.
//!
//! # Operations
//!
//! - `share_constructor` is told that two vertices must have one constructor, with the
//!   *origin* of what says so.
//! - `class_members` lists the vertices that share one cell with a vertex, and
//!   `class_of` gives the key their cell is kept under.
//! - `close_class` makes the shared constructor of a vertex, which is unknown,
//!   known to be absent or to have failed, as it is told. It does not
//!   decide which, nor that it is either: the caller does.
//!
//! # What holds
//!
//! After `share_constructor` of two vertices, exactly one of the following is true.
//!
//! 1. The two share one cell. If the shared constructor of one of them was
//!    known and the other's was not, the other's is now known and is the
//!    same, and every waiter that waited for it was put, once, among those
//!    woken.
//! 2. The shared constructors of both were known before and are the same
//!    constructor. Nothing changed.
//! 3. The shared constructors of both were known before and are two different
//!    constructors. Nothing changed, and a refusal that names those two
//!    constructors was put, once, with the origin, among the refusals to be
//!    taken.
//!
//! `share_constructor` answers `Clash` in the third case and `One` in the other two.
//! `share_constructor` never changes a shared constructor that is known.
//!
//! `class_members` of a vertex yields every vertex that shares one cell with
//! it, that vertex among them, each exactly once, and yields no other.
//! `class_of` gives the same key for two vertices exactly when they share one
//! cell.
//!
//! After `close_class` of a vertex, the shared constructor of every vertex that
//! shares one cell with it is known to be what `close_class` was told, and every
//! waiter that waited for it was put, once, among those woken. Nothing else
//! changed.
//!
//! # How it is held
//!
//! The vertices that share one cell form a chain. The vertex under whose
//! key the cell is kept has the first and the last of the chain, and every
//! vertex has the one after it. When two cells become one, the chain of
//! the one is joined to the end of the chain of the other.
//!
//! # Panics
//!
//! `close_class` is given a vertex whose shared constructor is known.
//!
//! `share_constructor` panics when the shared constructor of either vertex is closed. It was
//! made known as absent because nothing could say any more that the vertex
//! must share a constructor with another; `share_constructor` being told so shows that to
//! have been wrong.

use crate::domain::Domain;
use crate::graph::store::{Cause, Shared, Store, Vertex};
use acvus_utils::{LocalFactory, LocalVec};

/// For every vertex, its place in the chain of the vertices it shares
/// one cell with.
pub struct Sharers {
    /// The vertex after this one in its chain.
    next: LocalVec<Vertex, Option<Vertex>>,
    /// The first and the last of the chain, kept at the vertex under whose
    /// key the cell is kept.
    ends: LocalVec<Vertex, (Vertex, Vertex)>,
}

impl Sharers {
    pub(super) fn new() -> Self {
        Self {
            next: LocalFactory::new().build_vec(|| unreachable!("no vertex was made")),
            ends: LocalFactory::new().build_vec(|| unreachable!("no vertex was made")),
        }
    }

    /// Issues the key of a new vertex, alone in its chain.
    pub(super) fn fresh(&mut self) -> Vertex {
        let vertex = self.next.push(None);
        let ends = self.ends.push((vertex, vertex));
        assert!(ends == vertex, "a vertex has one key in its chain");
        vertex
    }

    /// Joins the chain kept at `absorbed` to the end of the chain kept at
    /// `kept`.
    fn join(&mut self, kept: Vertex, absorbed: Vertex) {
        let (first, last) = self.ends[absorbed];
        let (_, kept_last) = self.ends[kept];
        self.next[kept_last] = Some(first);
        self.ends[kept].1 = last;
    }
}

/// What a shared constructor is closed as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Closed {
    Absent,
    Failed,
}

/// Whether two vertices told to have one constructor can.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sharing {
    One,
    Clash,
}

impl<D> Store<D>
where
    D: Domain,
{
    /// Records that `left` and `right` must have one constructor, as `origin`
    /// says.
    ///
    /// # Panics
    /// The shared constructor of `left` or of `right` is known to be absent.
    pub fn share_constructor(&mut self, left: Vertex, right: Vertex, origin: D::Origin) -> Sharing {
        if self.shared.named(left) == self.shared.named(right) {
            return Sharing::One;
        }
        let known = |shared: Option<&Shared<D::Constructor>>| match shared {
            Some(Shared::Has(constructor)) => Some(constructor.clone()),
            Some(Shared::Absent | Shared::Failed) => {
                panic!("a vertex whose shared constructor is closed shares a constructor with none")
            }
            None => None,
        };
        let (of_left, of_right) = (known(self.shared.get(left)), known(self.shared.get(right)));
        if let (Some(of_left), Some(of_right)) = (of_left, of_right) {
            if of_left == of_right {
                return Sharing::One;
            }
            self.meet_refusal(vec![origin], Cause::Clash(of_left, of_right));
            return Sharing::Clash;
        }
        // The cell of the two is kept, from now on, under the key the cell of
        // `left` was kept under.
        let (kept, absorbed) = (self.shared.named(left), self.shared.named(right));
        let woken = self.shared.join(left, right);
        self.sharers.join(kept, absorbed);
        self.woken.extend(woken);
        Sharing::One
    }

    /// The key the cell of `vertex` is kept under.
    pub fn class_of(&self, vertex: Vertex) -> Vertex {
        self.shared.named(vertex)
    }

    /// Makes the unknown shared constructor of `vertex` known to be absent,
    /// or to have failed, as `closed` says.
    ///
    /// # Panics
    /// The shared constructor of `vertex` is known.
    pub fn close_class(&mut self, vertex: Vertex, closed: Closed) {
        assert!(
            self.shared.get(vertex).is_none(),
            "only an unknown shared constructor is closed"
        );
        let shared = match closed {
            Closed::Absent => Shared::Absent,
            Closed::Failed => Shared::Failed,
        };
        let woken = self.shared.set(vertex, shared);
        self.woken.extend(woken);
    }

    /// The vertices that share one cell with `vertex`.
    pub fn class_members(&self, vertex: Vertex) -> impl Iterator<Item = Vertex> + '_ {
        let (first, _) = self.sharers.ends[self.shared.named(vertex)];
        std::iter::successors(Some(first), |&at| self.sharers.next[at])
    }
}

#[cfg(test)]
mod tests {
    use crate::domain::Values;
    use crate::graph::store::{RelationId, Shared, Store, Vertex, Waiter};
    use crate::graph::toy::{Constructor, Mode, Toy, Value};
    use crate::sample::Sample;
    use acvus_utils::LocalIdOps;

    const VALUES: [Value; 6] = [
        Value::Unit,
        Value::Number,
        Value::Pair,
        Value::Boxed,
        Value::Reference(Mode::Exclusive),
        Value::Reference(Mode::Shared),
    ];

    /// One cell as the list sees it: its constructor once known, and how many
    /// wait for it.
    #[derive(Default)]
    struct Class {
        constructor: Option<Constructor>,
        waiting: usize,
    }

    #[test]
    fn shared_constructors_are_those_of_a_list_of_classes_after_every_operation() {
        for seed in 0..300 {
            let mut sample = Sample::new(seed);
            let toy = Toy;
            let mut store = Store::<Toy>::new();
            let mut vertices: Vec<Vertex> = Vec::new();
            let mut class_of: Vec<usize> = Vec::new();
            let mut classes: Vec<Class> = Vec::new();
            let mut clashes: Vec<u32> = Vec::new();
            for step in 0..60u32 {
                let choice = sample.below(10);
                if vertices.is_empty() || choice <= 2 {
                    vertices.push(store.add_vertex(0));
                    class_of.push(classes.len());
                    classes.push(Class::default());
                } else if choice <= 4 {
                    let value = VALUES[sample.below(VALUES.len())];
                    vertices.push(store.add_valued_vertex(&toy, value, Vec::new()));
                    class_of.push(classes.len());
                    classes.push(Class {
                        constructor: Some(toy.constructor(&value)),
                        waiting: 0,
                    });
                } else if choice == 5 {
                    // A waiter is registered where the shared constructor is unknown.
                    let at = sample.below(vertices.len());
                    let waiter = Waiter::Relation(RelationId::from_raw(0));
                    if store.shared.wait(vertices[at], waiter).is_none() {
                        classes[class_of[at]].waiting += 1;
                    }
                } else {
                    let (left, right) =
                        (sample.below(vertices.len()), sample.below(vertices.len()));
                    store.share_constructor(vertices[left], vertices[right], step);
                    let (into, from) = (class_of[left], class_of[right]);
                    let mut woken = 0;
                    if into != from {
                        match (classes[into].constructor, classes[from].constructor) {
                            (Some(one), Some(other)) => {
                                if one != other {
                                    clashes.push(step);
                                }
                            }
                            (one, other) => {
                                woken = match (one, other) {
                                    (Some(_), None) => classes[from].waiting,
                                    (None, Some(_)) => classes[into].waiting,
                                    _ => 0,
                                };
                                let moved = std::mem::take(&mut classes[from]);
                                classes[into].constructor = one.or(other);
                                classes[into].waiting = if classes[into].constructor.is_some() {
                                    0
                                } else {
                                    classes[into].waiting + moved.waiting
                                };
                                for class in &mut class_of {
                                    if *class == from {
                                        *class = into;
                                    }
                                }
                            }
                        }
                    }
                    assert_eq!(store.take_woken().len(), woken, "seed {seed}");
                }
                for (at, &vertex) in vertices.iter().enumerate() {
                    let mut listed: Vec<usize> =
                        store.class_members(vertex).map(Vertex::to_raw).collect();
                    listed.sort_unstable();
                    let together: Vec<usize> = (0..vertices.len())
                        .filter(|&other| class_of[other] == class_of[at])
                        .collect();
                    assert_eq!(listed, together, "seed {seed}");
                    let expected = classes[class_of[at]].constructor.map(Shared::Has);
                    assert_eq!(
                        store.shared_constructor(vertex),
                        expected.as_ref(),
                        "seed {seed}"
                    );
                }
                let told: Vec<u32> = store.refusals.iter().map(|met| met.origins[0]).collect();
                assert_eq!(told, clashes, "seed {seed}");
            }
        }
    }

    #[test]
    #[should_panic(
        expected = "a vertex whose shared constructor is closed shares a constructor with none"
    )]
    fn a_vertex_known_to_share_with_none_is_not_made_to_share() {
        let mut store = Store::<Toy>::new();
        let (absent, other) = (store.add_vertex(0), store.add_vertex(0));
        store.shared.set(absent, Shared::Absent);
        store.share_constructor(absent, other, 0);
    }

    #[test]
    #[should_panic(expected = "only an unknown shared constructor is closed")]
    fn a_known_shared_constructor_is_not_made_absent() {
        let mut store = Store::<Toy>::new();
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        store.close_class(number, super::Closed::Absent);
    }

    #[test]
    #[should_panic(
        expected = "a vertex whose shared constructor is closed shares a constructor with none"
    )]
    fn a_vertex_whose_shared_constructor_failed_is_not_made_to_share() {
        let mut store = Store::<Toy>::new();
        let (failed, other) = (store.add_vertex(0), store.add_vertex(0));
        store.close_class(failed, super::Closed::Failed);
        assert_eq!(store.shared_constructor(failed), Some(&Shared::Failed));
        store.share_constructor(failed, other, 0);
    }
}

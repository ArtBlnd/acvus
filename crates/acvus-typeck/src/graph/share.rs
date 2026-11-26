//! The shared constructor of vertices that were told to have one
//! constructor.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value.
//! - A *constructor* is what the domain gives for a value.
//! - Every vertex has a *shared constructor*. It is *unknown* until it
//!   becomes *known*, and it becomes known at most once. A known shared
//!   constructor is one constructor, or *absent*: the vertex is known to
//!   share a constructor with nothing that has one.
//! - Two vertices *share one cell* when their shared constructors are kept as
//!   one: both are unknown, or both are known and the same, now and after
//!   every later operation.
//! - A *waiter* waits for the shared constructor of a vertex from when it is
//!   registered, while that shared constructor is unknown, until it becomes
//!   known.
//!
//! # Operations
//!
//! - `share_constructor` is told that two vertices are to have one
//!   constructor.
//! - `class_members` lists the vertices that share one cell with a vertex,
//!   and `class_of` gives the key their cell is kept under.
//! - `close_class` makes the shared constructor of a vertex, which is
//!   unknown, known to be absent. It does not decide that it is: the caller
//!   does.
//!
//! # What holds
//!
//! `share_constructor` cannot fail, and never changes a shared constructor
//! that is known. After it, exactly one of the following is true.
//!
//! 1. The shared constructors of both were known before, to be the same
//!    constructor or two different ones. Nothing changed.
//! 2. Otherwise the two share one cell. If the shared constructor of one of
//!    them was known and the other's was not, the other's is now known and
//!    is the same, and every waiter that waited for it was put, once, among
//!    those woken.
//!
//! So two vertices that were told to have one constructor can be known to
//! have two. This module does not say that anything is wrong with that:
//! whether the values the vertices take can stand together is asked of the
//! domain where they are decided.
//!
//! `class_members` of a vertex yields every vertex that shares one cell with
//! it, that vertex among them, each exactly once, and yields no other.
//! `class_of` gives the same key for two vertices exactly when they share
//! one cell.
//!
//! After `close_class` of a vertex, the shared constructor of every vertex
//! that shares one cell with it is known to be absent, and every waiter that
//! waited for it was put, once, among those woken. Nothing else changed.
//!
//! # How it is held
//!
//! The vertices are kept a second time in blocks, one block for the
//! vertices that share one cell. A block is open, with those who wait for
//! its shared constructor, while that is unknown, and is closed with it.
//! Being told that two vertices are to have one constructor merges their
//! blocks, unless both are closed.
//!
//! # Panics
//!
//! `close_class` is given a vertex whose shared constructor is known.
//!
//! `share_constructor` panics when the shared constructor of either vertex
//! is absent. It was made known as absent because nothing could say any
//! more that the vertex is to share a constructor with another;
//! `share_constructor` being told so shows that to have been wrong.

use crate::domain::Domain;
use crate::graph::store::{Shared, Store, Vertex};
use crate::structure::blocks::State;

impl<D> Store<D>
where
    D: Domain,
{
    /// Records that `left` and `right` were told to have one constructor.
    /// Where the shared constructors of both are known already, nothing
    /// changes, whether they are the same or not.
    ///
    /// # Panics
    /// The shared constructor of `left` or of `right` is known to be absent.
    pub fn share_constructor(&mut self, left: Vertex, right: Vertex) {
        if self.classes.named(left) == self.classes.named(right) {
            return;
        }
        match (self.classes.get(left), self.classes.get(right)) {
            (State::Closed(Shared::Has(_)), State::Closed(Shared::Has(_))) => return,
            (State::Closed(Shared::Absent), _) | (_, State::Closed(Shared::Absent)) => {
                panic!("a vertex whose shared constructor is absent shares a constructor with none")
            }
            (State::Open(_), _) | (_, State::Open(_)) => {}
        }
        let merged = self.classes.merge(left, right, |mut kept, other| {
            kept.extend(other);
            kept
        });
        // Where one of the two was known, those who waited for the other's
        // have their answer.
        let released = merged.and_then(|merged| merged.released);
        self.woken.extend(released.into_iter().flatten());
    }

    /// The key the class of `vertex` is kept under.
    pub fn class_of(&self, vertex: Vertex) -> Vertex {
        self.classes.named(vertex)
    }

    /// Makes the unknown shared constructor of `vertex` known to be absent.
    ///
    /// # Panics
    /// The shared constructor of `vertex` is known.
    pub fn close_class(&mut self, vertex: Vertex) {
        assert!(
            self.shared_constructor(vertex).is_none(),
            "only an unknown shared constructor is closed"
        );
        let woken = self.classes.close(vertex, Shared::Absent);
        self.woken.extend(woken);
    }

    /// The vertices that share one cell with `vertex`.
    pub fn class_members(&self, vertex: Vertex) -> impl Iterator<Item = Vertex> + '_ {
        self.classes.members(vertex)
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
            for _ in 0..60 {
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
                    if let Some(waiting) = store.classes.payload_mut(vertices[at]) {
                        waiting.push(waiter);
                        classes[class_of[at]].waiting += 1;
                    }
                } else {
                    let (left, right) =
                        (sample.below(vertices.len()), sample.below(vertices.len()));
                    store.share_constructor(vertices[left], vertices[right]);
                    let (into, from) = (class_of[left], class_of[right]);
                    let mut woken = 0;
                    if into != from {
                        match (classes[into].constructor, classes[from].constructor) {
                            // Two known shared constructors, the same or not:
                            // nothing changes.
                            (Some(_), Some(_)) => {}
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
            }
        }
    }

    #[test]
    #[should_panic(
        expected = "a vertex whose shared constructor is absent shares a constructor with none"
    )]
    fn a_vertex_known_to_share_with_none_is_not_made_to_share() {
        let mut store = Store::<Toy>::new();
        let (absent, other) = (store.add_vertex(0), store.add_vertex(0));
        store.close_class(absent);
        store.share_constructor(absent, other);
    }

    #[test]
    #[should_panic(expected = "only an unknown shared constructor is closed")]
    fn a_known_shared_constructor_is_not_made_absent() {
        let mut store = Store::<Toy>::new();
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        store.close_class(number);
    }
}

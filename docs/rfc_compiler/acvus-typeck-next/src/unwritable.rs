//! Programs the primitives refuse to compile.
//!
//! Each block below is a doctest that must fail to compile, with the error
//! code it must fail with where the compiler gives one. The heading says
//! which sentence of the definition the refusal keeps.
//!
//! # A relation between nodes of two stores (§8.6)
//!
//! The body of a `fn` and a call of it share no node. A node carries the
//! store it belongs to in its type.
//!
//! ```compile_fail,E0521
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::with_text;
//!
//! with_text::<Sample, _, _>(|mut body| {
//!     let result = body.fresh();
//!     with_text::<Sample, _, _>(|mut call| {
//!         let argument = call.fresh();
//!         call.lower(result, argument, "call");
//!     });
//! });
//! ```
//!
//! # A node that leaves its store (§8.6)
//!
//! ```compile_fail
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::with_text;
//!
//! let escaped = with_text::<Sample, _, _>(|mut text| text.fresh());
//! ```
//!
//! # Recording a relation after the text (§4)
//!
//! After the text, a relation is recorded by a choice that is chosen, by
//! the decision of a node, or by an instance. The text is used up when the
//! store is made, and the store has no operation that records.
//!
//! ```compile_fail,E0382
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::with_text;
//!
//! with_text::<Sample, _, _>(|mut text| {
//!     let (lower, upper) = (text.fresh(), text.fresh());
//!     let store = text.solve();
//!     text.lower(lower, upper, "late");
//! });
//! ```
//!
//! ```compile_fail,E0599
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::with_text;
//!
//! with_text::<Sample, _, _>(|mut text| {
//!     let (lower, upper) = (text.fresh(), text.fresh());
//!     let mut store = text.solve();
//!     store.lower(lower, upper, "late");
//! });
//! ```
//!
//! # Taking a relation back (§2)
//!
//! ```compile_fail,E0599
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::with_text;
//!
//! with_text::<Sample, _, _>(|mut text| {
//!     let (lower, upper) = (text.fresh(), text.fresh());
//!     text.lower(lower, upper, "let");
//!     text.forget(lower, upper);
//! });
//! ```
//!
//! # Reading the head of a node without evidence that it is decided (§5.3)
//!
//! The store has no such read. A head is read from a [`Decided`], and a
//! [`Decided`] cannot be made outside the store.
//!
//! [`Decided`]: crate::store::Decided
//!
//! ```compile_fail,E0599
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::with_text;
//!
//! with_text::<Sample, _, _>(|mut text| {
//!     let node = text.fresh();
//!     let _ = text.solve().head(node);
//! });
//! ```
//!
//! ```compile_fail,E0451
//! use acvus_typeck_next::order::{Borrow, Head};
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::{with_text, Decided};
//!
//! with_text::<Sample, _, _>(|mut text| {
//!     let node = text.fresh();
//!     let _ = Decided::<Sample> { node, head: Head::Reference(Borrow::Mut) };
//! });
//! ```
//!
//! # Deciding a node to a head of the caller's choosing (§1.3, §5.1)
//!
//! A decision is the value of a function of what is recorded at the node.
//! [`Store::decide`] is given the node and where the decision is from, and
//! what the decision records on parts; it is not given a head.
//!
//! [`Store::decide`]: crate::store::Store::decide
//!
//! ```compile_fail,E0061
//! use acvus_typeck_next::order::Head;
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::with_text;
//!
//! with_text::<Sample, _, _>(|mut text| {
//!     let node = text.fresh();
//!     let mut store = text.solve();
//!     let _ = store.decide(node, Head::Point("u8"), "now", |_, _, _| {});
//! });
//! ```
//!
//! # Joining rests of two constructors, or two heads (§3)
//!
//! ```compile_fail,E0308
//! use acvus_typeck_next::order::{Borrow, Members, Semilattice};
//!
//! let _ = Borrow::Mut.join(Members::from_iter(["field"]));
//! ```
//!
//! ```compile_fail,E0599
//! use acvus_typeck_next::order::{Borrow, Head};
//! use acvus_typeck_next::sample::Sample;
//!
//! let (one, other) = (Head::<Sample>::Reference(Borrow::Mut), Head::<Sample>::Point("u8"));
//! let _ = one.join(other);
//! ```
//!
//! # Combining the heads of upper bounds (§5.1)
//!
//! Upper bounds are not joined, and there is no other operation on two
//! rests.
//!
//! ```compile_fail,E0599
//! use acvus_typeck_next::order::Borrow;
//!
//! let _ = Borrow::Mut.meet(Borrow::Shared);
//! ```
//!
//! # Reading the rest where only the constructor is named (§6)
//!
//! A condition that names a constructor is given a constructor. Whether a
//! reference is `&mut` is not in it.
//!
//! ```compile_fail,E0532
//! use acvus_typeck_next::order::Constructor;
//! use acvus_typeck_next::recording::{Condition, Named, Witness};
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::{with_text, InStore};
//!
//! with_text::<Sample, _, _>(|mut text| {
//!     let x = text.fresh();
//!     let _ = Condition::<InStore, Sample>::new([Named::Constructor(x)], |[witness]| {
//!         matches!(witness, Witness::Constructor(Some(Constructor::Reference(borrow))))
//!     });
//! });
//! ```
//!
//! # A condition that reads what it does not name (§1.2, §5.3)
//!
//! A condition has a value when what it names is decided. It is given one
//! value for each thing it names.
//!
//! ```compile_fail,E0527
//! use acvus_typeck_next::recording::{Condition, Named};
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::{with_text, InStore};
//!
//! with_text::<Sample, _, _>(|mut text| {
//!     let x = text.fresh();
//!     let _ = Condition::<InStore, Sample>::new([Named::Constructor(x)], |[named, unnamed]| {
//!         named == unnamed
//!     });
//! });
//! ```
//!
//! # A condition that looks into the store (§5.7)
//!
//! The value of a condition is from the values of what it names, and from
//! no other inference. A condition is `'static`, so it holds neither the
//! store nor a node of it.
//!
//! ```compile_fail,E0521
//! use acvus_typeck_next::recording::Condition;
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::{with_text, InStore};
//!
//! with_text::<Sample, _, _>(|mut text| {
//!     let node = text.fresh();
//!     let _ = Condition::<InStore, Sample>::new([], move |[]| node == node);
//! });
//! ```
//!
//! # Giving a constructor to a node declared only to be bounded (§1.3, §6.1)
//!
//! What can give a component a constructor is what can record a lower
//! bound relation or "the same node" on a node of it, and a reading of "no
//! constructor" waits for those. A call records an upper bound on an
//! argument that has no constructor. So a node declared only to be bounded
//! cannot be made a lower bound, nor the same node as another.
//!
//! ```compile_fail,E0277
//! use acvus_typeck_next::recording::Records;
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::InStore;
//!
//! let _ = Records::<InStore, Sample, 1, 0, 0>::new([], |[], targets, recording| {
//!     let [argument] = targets.bounded;
//!     let result = recording.fresh();
//!     recording.lower(result, argument);
//! });
//! ```
//!
//! ```compile_fail,E0277
//! use acvus_typeck_next::recording::Records;
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::InStore;
//!
//! let _ = Records::<InStore, Sample, 1, 0, 0>::new([], |[], targets, recording| {
//!     let [argument] = targets.bounded;
//!     let declared = recording.fresh();
//!     recording.same(argument, declared);
//! });
//! ```
//!
//! # Writing a head at a node the recording did not make (§1.3, §4)
//!
//! After the text a head is written at a new node. A node there already is
//! given a constructor by a relation to it, not by a head written on it.
//!
//! ```compile_fail,E0308
//! use acvus_typeck_next::order::Head;
//! use acvus_typeck_next::recording::Records;
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::InStore;
//!
//! let _ = Records::<InStore, Sample, 0, 1, 0>::new([], |[], targets, recording| {
//!     let [result] = targets.given;
//!     recording.written(result, Head::Point("u8"));
//! });
//! ```
//!
//! # Recording on the parts of the operand of an `as` (§10)
//!
//! The bounds of the result do not reach the operand. The decision of the
//! result reads the operand's parts; it is not given them to write on.
//!
//! ```compile_fail,E0277
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::with_text;
//!
//! with_text::<Sample, _, _>(|mut text| {
//!     let result = text.fresh();
//!     let mut store = text.solve();
//!     let _ = store.decide(result, "result", |_, related, recording| {
//!         for operand in related.operands {
//!             recording.lower(operand.part("T"), related.own.part("T"));
//!         }
//!     });
//! });
//! ```
//!
//! # A choice of the same call that may give what the call did not declare (§6.1)
//!
//! A call is one unit. A choice an alternative records declares, as what it
//! may give a constructor, places its alternative was given for that.
//!
//! ```compile_fail,E0308
//! use acvus_typeck_next::recording::{Choice, Records, Mode};
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::InStore;
//!
//! let _ = Records::<InStore, Sample, 1, 0, 0>::new([], |[], targets, recording| {
//!     let [argument] = targets.bounded;
//!     recording.choice(Choice {
//!         origin: "next",
//!         mode: Mode::Ordered,
//!         bounded: [],
//!         given: [argument],
//!         owners: [],
//!         alternatives: Vec::new(),
//!     });
//! });
//! ```
//!
//! # A place used outside the recording it was given to (§5.3)
//!
//! What an alternative may record on is what its choice declared. A place
//! belongs to one recording and cannot be kept for another.
//!
//! ```compile_fail,E0521
//! use std::cell::RefCell;
//! use std::rc::Rc;
//!
//! use acvus_typeck_next::recording::Records;
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::InStore;
//!
//! let kept = Rc::new(RefCell::new(None));
//! let _ = Records::<InStore, Sample, 0, 1, 0>::new([], move |[], targets, _| {
//!     *kept.borrow_mut() = Some(targets.given);
//! });
//! ```
//!
//! # Naming a target the choice did not declare (§5.3)
//!
//! ```compile_fail,E0527
//! use acvus_typeck_next::recording::Records;
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::InStore;
//!
//! let _ = Records::<InStore, Sample, 1, 0, 0>::new([], |[], targets, _| {
//!     let [declared, undeclared] = targets.bounded;
//! });
//! ```
//!
//! # An instance without the nodes its scheme captures (§7)
//!
//! ```compile_fail,E0308
//! use acvus_typeck_next::recording::Scheme;
//! use acvus_typeck_next::sample::Sample;
//! use acvus_typeck_next::store::with_text;
//!
//! let remember: Scheme<Sample, 0, 1, 0, 0> = Scheme::new(|_, _| []);
//! with_text::<Sample, _, _>(|mut text| {
//!     let [] = text.instantiate(&remember, [], [], [], "call");
//! });
//! ```
//!
//! # Solving a template (§7)
//!
//! A template has no decision. Its generalized nodes are places of its own
//! recording, and do not leave it.
//!
//! ```compile_fail,E0521
//! use acvus_typeck_next::recording::Scheme;
//! use acvus_typeck_next::sample::Sample;
//!
//! let mut parameter = None;
//! let _: Scheme<Sample, 0, 0, 0, 0> = Scheme::new(|_, recording| {
//!     parameter = Some(recording.fresh());
//!     []
//! });
//! ```
//!
//! # What holds by an argument and is checked when run
//!
//! One property is kept by an argument over the whole crate and not by a
//! type: that the bounds a node was decided from do not grow afterwards
//! (§5.3). The argument is this.
//!
//! - A recording writes only on places it was given for that, and on nodes
//!   it makes. The types above keep this.
//! - A node is decided only when no choice not yet decided names it, owns a
//!   node it is a part of, or may give such a node a lower bound; when the
//!   nodes it is a part of, and the nodes those are lower bounds of, are
//!   decided; and when its own lower bounds are decided.
//! - The decision of a node writes on its own parts and on the parts of its
//!   lower bounds, which by the line above are not decided before it.
//!
//! So after a node is decided, nothing that is left was given it. The store
//! asserts this when a relation is recorded. The tests of this crate do not
//! reach the assertion through the public interface; that is where the
//! argument has been tried, not a proof of it.

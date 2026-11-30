//! What the type system is asked for until it is made, and what each class
//! has of it.

use std::collections::HashSet;
use std::mem;

use super::per_class::PerClass;
use crate::graph::{ClassId, Merged};

/// Which request.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct RequestId(usize);

impl RequestId {
    /// Where what is kept for each request keeps what it has for this one.
    pub(super) fn index(self) -> usize {
        self.0
    }
}

/// What a request is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// The instance a class is of what is below it.
    Instance,
    /// The signature of a class.
    Signature,
}

/// Which of two classes that are made one had a class below it.
#[derive(Clone, Copy)]
pub(super) struct HadBelow {
    pub(super) into: bool,
    pub(super) from: bool,
}

/// Something that is being made, as it is handed to the type system and
/// handed back.
pub(super) enum Making<I, S> {
    /// An instance, as far as it has been made, and the ids that were added
    /// for it.
    Instance { so_far: I, holes: Vec<ClassId> },
    /// A signature, as far as it has been made.
    Signature(S),
}

enum State<I, S> {
    /// It is to be asked for again.
    Pending(Making<I, S>),
    /// It was taken to be asked for, and is neither handed back nor made
    /// yet: the type system has it, or what it answered is being applied.
    Asked(Kind),
    /// An instance that has said all there is of what is below its class
    /// now. It is kept as it is, and is asked again when that changes.
    Settled(Making<I, S>),
    /// A signature that is made, and is not asked for again.
    Made,
}

impl<I, S> State<I, S> {
    /// What it is still being made as, if it is.
    fn making(&self) -> Option<Kind> {
        match self {
            Self::Pending(Making::Instance { .. }) => Some(Kind::Instance),
            Self::Pending(Making::Signature(_)) => Some(Kind::Signature),
            Self::Asked(kind) => Some(*kind),
            Self::Settled(_) | Self::Made => None,
        }
    }
}

struct Request<I, S> {
    /// An id of the class it is of.
    class: ClassId,
    state: State<I, S>,
}

/// What one class has of requests.
struct OfClass<S> {
    /// The instances of the class that are still being made.
    instantiating: HashSet<RequestId>,
    /// The instances of the class that are settled.
    settled: HashSet<RequestId>,
    /// The signatures of the class that are still being made.
    generalizing: HashSet<RequestId>,
    /// The signatures of the class that are made. None is ever changed.
    signatures: Vec<S>,
}

impl<S> Default for OfClass<S> {
    fn default() -> Self {
        Self {
            instantiating: HashSet::new(),
            settled: HashSet::new(),
            generalizing: HashSet::new(),
            signatures: Vec::new(),
        }
    }
}

impl<S> OfClass<S> {
    /// The requests of the class for `kind` that are still being made.
    fn making(&mut self, kind: Kind) -> &mut HashSet<RequestId> {
        match kind {
            Kind::Instance => &mut self.instantiating,
            Kind::Signature => &mut self.generalizing,
        }
    }
}

/// Every request, and what each class has of them.
///
/// A request is for the instance a class is, or for its signature, as `I`
/// and `S`. It is still being made until it is made: pending, or asked. What
/// it has come to is kept with it whatever becomes of its class, and two
/// classes that are made one have what both had.
///
/// An instance is of the id it was begun with, as whoever made the id gave
/// it, and is never gone: when it has said all there is of what is below its
/// class it is settled, and is being made again when that changes. A
/// signature begins as its default, and is made once.
///
/// Of a class, two things are asked: which requests of it are still being
/// made, and which signatures it has. Each is kept as it is asked for, so
/// neither is found by going through requests that are made: a request that
/// is made is among those of no class, and a signature that is made is kept
/// with its class and not with its request.
///
/// So, of every class, whatever is done here: the requests kept as still
/// being made are those of it whose state says so, and it has one signature
/// for each request for one that was made of it. A request begins, and is
/// made, where its state and what its class has are changed together:
/// nothing else writes either.
pub(super) struct Requests<I, S> {
    all: Vec<Request<I, S>>,
    classes: PerClass<OfClass<S>>,
}

impl<I, S> Default for Requests<I, S> {
    fn default() -> Self {
        Self {
            all: Vec::new(),
            classes: PerClass::default(),
        }
    }
}

impl<I, S> Requests<I, S> {
    /// `id`, the id after the last that was added to the graph, is a class
    /// of its own, with no request.
    pub(super) fn add(&mut self, id: ClassId) {
        self.classes.add(id, OfClass::default());
    }

    /// Whether `id` names a class.
    pub(super) fn is_class(&self, id: ClassId) -> bool {
        self.classes.is_class(id)
    }

    /// Begins the instance of `class`, a name, as `instance`: it is pending.
    pub(super) fn begin_instance(&mut self, class: ClassId, instance: I) -> RequestId {
        let (so_far, holes) = (instance, Vec::new());
        self.begin(class, Making::Instance { so_far, holes })
    }

    /// Begins a request for the signature of `class`, a name, which is
    /// pending and has come to nothing: the default of a signature.
    pub(super) fn begin_signature(&mut self, class: ClassId) -> RequestId
    where
        S: Default,
    {
        self.begin(class, Making::Signature(S::default()))
    }

    fn begin(&mut self, class: ClassId, making: Making<I, S>) -> RequestId {
        let request = RequestId(self.all.len());
        let state = State::Pending(making);
        let kind = state.making().expect("what is pending is being made");
        self.classes.of_mut(class).making(kind).insert(request);
        self.all.push(Request { class, state });
        request
    }

    /// An id of the class `request` is of.
    pub(super) fn class(&self, request: RequestId) -> ClassId {
        self.all[request.0].class
    }

    /// What `request` is to be asked for again, if it is pending.
    pub(super) fn pending(&self, request: RequestId) -> Option<Kind> {
        match &self.all[request.0].state {
            State::Pending(Making::Instance { .. }) => Some(Kind::Instance),
            State::Pending(Making::Signature(_)) => Some(Kind::Signature),
            State::Asked(_) | State::Settled(_) | State::Made => None,
        }
    }

    /// Takes what `request`, which is pending, has come to, to be asked
    /// for. It is asked until it is handed back or made.
    pub(super) fn take(&mut self, request: RequestId) -> Making<I, S> {
        let state = &mut self.all[request.0].state;
        let kind = state.making().expect("what is made is not asked for");
        let State::Pending(making) = mem::replace(state, State::Asked(kind)) else {
            unreachable!("what is asked is not asked for again until it is handed back");
        };
        making
    }

    /// `request`, which is asked, is not made, and is pending with what it
    /// has come to.
    pub(super) fn hand_back(&mut self, request: RequestId, making: Making<I, S>) {
        let state = &mut self.all[request.0].state;
        debug_assert!(matches!(state, State::Asked(_)), "it was taken");
        *state = State::Pending(making);
    }

    /// `id` was added for the instance `request`, which is pending, is for.
    pub(super) fn add_hole(&mut self, request: RequestId, id: ClassId) {
        let State::Pending(Making::Instance { holes, .. }) = &mut self.all[request.0].state else {
            unreachable!("only an instance that is not made asks for ids");
        };
        holes.push(id);
    }

    /// The instance `request`, which is asked, is for has said all there is
    /// of what is below `class`, the name of its class, now: it is settled
    /// as `making`.
    ///
    /// # Panics
    /// `request` is not an instance of `class` that is still being made.
    pub(super) fn instance_settled(
        &mut self,
        request: RequestId,
        class: ClassId,
        making: Making<I, S>,
    ) {
        let state = &mut self.all[request.0].state;
        debug_assert!(
            matches!(state, State::Asked(Kind::Instance)),
            "it was taken"
        );
        debug_assert!(matches!(making, Making::Instance { .. }), "an instance");
        *state = State::Settled(making);
        let of = self.classes.of_mut(class);
        let was_being_made = of.instantiating.remove(&request);
        assert!(
            was_being_made,
            "{request:?} is settled as what it is of {class:?}"
        );
        of.settled.insert(request);
    }

    /// What is below `class`, a name, has changed: the instances of it that
    /// are settled are being made again, each as it was. Returns them.
    ///
    /// It costs the instances of the class that are settled.
    pub(super) fn reopen(&mut self, class: ClassId) -> Vec<RequestId> {
        let of = self.classes.of_mut(class);
        let reopened: Vec<RequestId> = of.settled.drain().collect();
        of.instantiating.extend(reopened.iter().copied());
        for request in &reopened {
            let state = &mut self.all[request.0].state;
            let State::Settled(making) = mem::replace(state, State::Asked(Kind::Instance)) else {
                unreachable!("what is kept as settled is settled");
            };
            *state = State::Pending(making);
        }
        reopened
    }

    /// The instances of `class`, a name, each as far as it has come: those
    /// that are pending and those that are settled. None is asked while this
    /// is asked for.
    pub(super) fn instances_of(&self, class: ClassId) -> impl Iterator<Item = &I> + '_ {
        let of = self.classes.of(class);
        let requests = of.instantiating.iter().chain(&of.settled);
        requests.filter_map(|request| match &self.all[request.0].state {
            State::Pending(Making::Instance { so_far, .. })
            | State::Settled(Making::Instance { so_far, .. }) => Some(so_far),
            _ => None,
        })
    }

    /// The signature `request`, which is asked, is for is made: `class`,
    /// the name of its class, has `signature` from here on.
    ///
    /// # Panics
    /// `request` is not a signature of `class` that is still being made.
    pub(super) fn signature_made(&mut self, request: RequestId, class: ClassId, signature: S) {
        let state = &mut self.all[request.0].state;
        debug_assert!(
            matches!(state, State::Asked(Kind::Signature)),
            "it was taken"
        );
        *state = State::Made;
        let of = self.classes.of_mut(class);
        let was_being_made = of.generalizing.remove(&request);
        assert!(
            was_being_made,
            "{request:?} is made as what it is of {class:?}"
        );
        of.signatures.push(signature);
    }

    /// Whether an instance of `class`, a name, is still being made.
    pub(super) fn is_instantiating(&self, class: ClassId) -> bool {
        !self.classes.of(class).instantiating.is_empty()
    }

    /// Whether `class`, a name, has an instance: an id of it was made with
    /// one.
    pub(super) fn has_instance(&self, class: ClassId) -> bool {
        let of = self.classes.of(class);
        !of.instantiating.is_empty() || !of.settled.is_empty()
    }

    /// Whether a signature of `class`, a name, is still being made.
    pub(super) fn is_generalizing(&self, class: ClassId) -> bool {
        !self.classes.of(class).generalizing.is_empty()
    }

    /// The requests of `class`, a name, that are pending and for `kind`.
    /// It goes through the requests of the class for `kind` that are still
    /// being made, and through no other.
    pub(super) fn pending_of(
        &self,
        class: ClassId,
        kind: Kind,
    ) -> impl Iterator<Item = RequestId> + '_ {
        let of = self.classes.of(class);
        let making = match kind {
            Kind::Instance => &of.instantiating,
            Kind::Signature => &of.generalizing,
        };
        let making = making.iter().copied();
        making.filter(|request| self.pending(*request).is_some())
    }

    /// Whether `class`, a name, has a signature.
    pub(super) fn has_signature(&self, class: ClassId) -> bool {
        !self.classes.of(class).signatures.is_empty()
    }

    /// The signatures `class`, a name, has.
    pub(super) fn signatures(&self, class: ClassId) -> &[S] {
        &self.classes.of(class).signatures
    }

    /// What the instance `request` is for has come to, if it is pending.
    pub(super) fn so_far(&self, request: RequestId) -> Option<&I> {
        match &self.all[request.0].state {
            State::Pending(Making::Instance { so_far, .. }) => Some(so_far),
            _ => None,
        }
    }

    /// `from` is merged into `into`: the one class has what both had. The
    /// instances of either that are settled are being made again where the
    /// other had classes below it, as `had_below` says: those are below
    /// their class now. Returns them.
    ///
    /// It costs the less that the two had, of each of the four, and the
    /// instances that are being made again.
    pub(super) fn merge(&mut self, merged: Merged, had_below: HadBelow) -> Vec<RequestId> {
        let Merged { into, from } = merged;
        let mut reopened = Vec::new();
        if had_below.from {
            reopened.extend(self.reopen(into));
        }
        if had_below.into {
            reopened.extend(self.reopen(from));
        }
        let (kept, mut moved) = self.classes.merge(merged);
        // The larger of each two is the one that is added to.
        for kind in [Kind::Instance, Kind::Signature] {
            let (kept, moved) = (kept.making(kind), moved.making(kind));
            if kept.len() < moved.len() {
                mem::swap(kept, moved);
            }
            kept.extend(moved.drain());
        }
        if kept.settled.len() < moved.settled.len() {
            mem::swap(&mut kept.settled, &mut moved.settled);
        }
        kept.settled.extend(moved.settled.drain());
        if kept.signatures.len() < moved.signatures.len() {
            mem::swap(&mut kept.signatures, &mut moved.signatures);
        }
        kept.signatures.extend(moved.signatures);
        reopened
    }

    /// Whether what each class has is what the states of the requests say:
    /// every request that is still being made is kept as that with the class
    /// it is of, nothing else is kept as that, and there are as many
    /// signatures as requests for one that are made. `names` are the names
    /// of the classes, and `find` says the name of the class an id is in.
    pub(super) fn is_coherent<F>(&self, names: &[ClassId], mut find: F) -> bool
    where
        F: FnMut(ClassId) -> ClassId,
    {
        let (mut being_made, mut settled, mut signed) = (0, 0, 0);
        let is_each_kept = self.all.iter().enumerate().all(|(index, request)| {
            let of = self.classes.of(find(request.class));
            match request.state {
                State::Settled(_) => {
                    settled += 1;
                    of.settled.contains(&RequestId(index))
                }
                State::Pending(Making::Instance { .. }) | State::Asked(Kind::Instance) => {
                    being_made += 1;
                    of.instantiating.contains(&RequestId(index))
                }
                State::Pending(Making::Signature(_)) | State::Asked(Kind::Signature) => {
                    being_made += 1;
                    of.generalizing.contains(&RequestId(index))
                }
                State::Made => {
                    signed += 1;
                    true
                }
            }
        });
        let of_classes = || names.iter().map(|name| self.classes.of(*name));
        let kept = of_classes().map(|of| of.instantiating.len() + of.generalizing.len());
        let kept_settled = of_classes().map(|of| of.settled.len());
        let signatures = of_classes().map(|of| of.signatures.len());
        is_each_kept
            && kept.sum::<usize>() == being_made
            && kept_settled.sum::<usize>() == settled
            && signatures.sum::<usize>() == signed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;

    /// Requests of a few classes, each of one id, none with a request.
    fn classes<const N: usize>() -> (Graph, Requests<u8, u8>, [ClassId; N]) {
        let (mut graph, mut requests) = (Graph::default(), Requests::default());
        let ids = [(); N].map(|()| {
            let id = graph.add();
            requests.add(id);
            id
        });
        (graph, requests, ids)
    }

    /// The requests of `class` that are pending and for `kind`.
    fn pending(requests: &Requests<u8, u8>, class: ClassId, kind: Kind) -> HashSet<RequestId> {
        requests.pending_of(class, kind).collect()
    }

    /// What `request`, an instance that was taken, came to, to settle it as.
    fn as_it_is(so_far: u8) -> Making<u8, u8> {
        Making::Instance {
            so_far,
            holes: Vec::new(),
        }
    }

    #[test]
    fn a_class_has_its_requests_from_when_each_begins_until_it_is_made() {
        let (mut graph, mut requests, [class]) = classes();
        let instance = requests.begin_instance(class, 0);
        let signature = requests.begin_signature(class);
        assert!(requests.is_instantiating(class) && requests.is_generalizing(class));
        assert_eq!(
            pending(&requests, class, Kind::Instance),
            HashSet::from([instance])
        );
        assert_eq!(
            pending(&requests, class, Kind::Signature),
            HashSet::from([signature])
        );
        assert!(!requests.has_signature(class));
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));

        requests.take(instance);
        requests.instance_settled(instance, class, as_it_is(3));
        requests.take(signature);
        requests.signature_made(signature, class, 7);

        assert!(!requests.is_instantiating(class) && !requests.is_generalizing(class));
        assert!(requests.has_signature(class));
        assert_eq!(requests.signatures(class), [7]);
        assert_eq!(
            [instance, signature].map(|made| requests.pending(made)),
            [None; 2]
        );
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));
    }

    /// However many instances of a class are settled, what is gone through
    /// to find those that are pending is the one that is.
    #[test]
    fn instances_that_are_settled_are_not_among_those_being_made() {
        let (mut graph, mut requests, [class]) = classes();
        for _ in 0..100 {
            let settled = requests.begin_instance(class, 0);
            requests.take(settled);
            requests.instance_settled(settled, class, as_it_is(0));
        }
        let pending = requests.begin_instance(class, 0);

        let of = requests.classes.of(class);
        assert_eq!(of.instantiating, HashSet::from([pending]));
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));
    }

    #[test]
    fn what_a_request_has_come_to_is_handed_over_and_back() {
        let (_, mut requests, [class, hole]) = classes();
        let instance = requests.begin_instance(class, 0);
        assert_eq!(requests.so_far(instance), Some(&0));

        let Making::Instance { holes, .. } = requests.take(instance) else {
            panic!("it began as an instance");
        };
        requests.hand_back(instance, Making::Instance { so_far: 3, holes });
        requests.add_hole(instance, hole);

        assert_eq!(requests.so_far(instance), Some(&3));
        let Making::Instance { so_far, holes } = requests.take(instance) else {
            panic!("it is still an instance");
        };
        assert_eq!((so_far, holes), (3, vec![hole]));
    }

    /// One that was taken is not handed back yet: nothing asks for it
    /// again, and its class is still being instantiated.
    #[test]
    fn a_request_that_is_asked_is_still_being_made_and_is_not_pending() {
        let (mut graph, mut requests, [class]) = classes();
        let instance = requests.begin_instance(class, 0);

        requests.take(instance);

        assert_eq!(requests.pending(instance), None);
        assert!(pending(&requests, class, Kind::Instance).is_empty());
        assert_eq!(requests.so_far(instance), None);
        assert!(requests.is_instantiating(class));
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));
    }

    #[test]
    fn the_class_made_of_two_has_the_requests_and_the_signatures_of_both() {
        for is_first_kept in [true, false] {
            let (mut graph, mut requests, [a, b]) = classes();
            let of_a = requests.begin_instance(a, 0);
            let of_b = [
                requests.begin_instance(b, 0),
                requests.begin_signature(b),
                requests.begin_signature(b),
            ];
            requests.take(of_b[1]);
            requests.signature_made(of_b[1], b, 7);

            // Of two classes with no bounds, the one named first is kept.
            let (into, from) = if is_first_kept { (a, b) } else { (b, a) };
            let (merged, ()) = graph.union(into, from, |_, _| ()).expect("two classes");
            let neither = HadBelow {
                into: false,
                from: false,
            };
            assert!(requests.merge(merged, neither).is_empty());

            let instances = HashSet::from([of_a, of_b[0]]);
            assert_eq!(pending(&requests, into, Kind::Instance), instances);
            assert_eq!(
                pending(&requests, into, Kind::Signature),
                HashSet::from([of_b[2]])
            );
            assert_eq!(requests.signatures(into), [7]);
            assert!(!requests.is_class(from));
            assert!(requests.is_coherent(&[into], |id| graph.find(id)));
        }
    }

    /// What is below a class that is made of two is what was below either:
    /// an instance that is settled is being made again where the other of
    /// the two had classes below it, and is left as it is where it had not.
    #[test]
    fn a_settled_instance_is_being_made_again_where_the_other_class_had_classes_below() {
        let cases = [(true, true), (true, false), (false, true), (false, false)];
        for (into_had_below, from_had_below) in cases {
            let (mut graph, mut requests, [into, from]) = classes();
            let [of_into, of_from] = [into, from].map(|class| {
                let instance = requests.begin_instance(class, 0);
                requests.take(instance);
                requests.instance_settled(instance, class, as_it_is(4));
                instance
            });

            let (merged, ()) = graph.union(into, from, |_, _| ()).expect("two classes");
            let had_below = HadBelow {
                into: into_had_below,
                from: from_had_below,
            };
            let reopened: HashSet<RequestId> =
                requests.merge(merged, had_below).into_iter().collect();

            let expected = [(of_into, from_had_below), (of_from, into_had_below)];
            let expected = expected.into_iter().filter(|(_, is_reopened)| *is_reopened);
            let expected: HashSet<RequestId> = expected.map(|(instance, _)| instance).collect();
            assert_eq!(reopened, expected);
            assert_eq!(pending(&requests, into, Kind::Instance), expected);
            for instance in [of_into, of_from] {
                let so_far = requests.so_far(instance);
                assert_eq!(so_far, expected.contains(&instance).then_some(&4));
            }
            assert_eq!(requests.instances_of(into).count(), 2);
            assert!(requests.is_coherent(&[into], |id| graph.find(id)));
        }
    }

    #[test]
    #[should_panic(expected = "is settled as what it is of")]
    fn an_instance_is_settled_as_of_the_class_it_is_of() {
        let (_, mut requests, [class, other]) = classes();
        let instance = requests.begin_instance(class, 0);
        requests.take(instance);

        requests.instance_settled(instance, other, as_it_is(0));
    }

    /// An instance that is settled is kept as it was handed back, and is
    /// pending again, as that, when what is below its class changes.
    #[test]
    fn an_instance_that_is_settled_is_being_made_again_as_it_was() {
        let (mut graph, mut requests, [class]) = classes();
        let instance = requests.begin_instance(class, 1);
        requests.take(instance);
        requests.instance_settled(instance, class, as_it_is(5));
        assert!(!requests.is_instantiating(class));
        assert_eq!(requests.pending(instance), None);
        assert_eq!(requests.instances_of(class).collect::<Vec<_>>(), [&5]);
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));

        assert_eq!(requests.reopen(class), [instance]);

        assert!(requests.is_instantiating(class));
        assert_eq!(requests.so_far(instance), Some(&5));
        assert!(requests.reopen(class).is_empty());
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));
    }
}

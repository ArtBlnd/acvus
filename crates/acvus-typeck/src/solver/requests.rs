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

/// What a request is for, with what there is of it before it is made.
pub(super) enum Making<I> {
    /// An instance, as it is handed to the type system and handed back: as
    /// far as it has been made, and the ids that were added for it.
    Instance { so_far: I, holes: Vec<ClassId> },
    /// A signature. It is made whole: there is nothing of it before.
    Signature,
}

enum State<I> {
    /// It is to be asked for: an instance again, or a signature.
    Pending(Making<I>),
    /// It was taken to be asked for, and is neither handed back nor made
    /// yet: the type system has it, or what it answered is being applied.
    Asked(Kind),
    /// It is made, and is not asked for again.
    Made(Kind),
}

impl<I> State<I> {
    /// What it is still being made as, if it is.
    fn making(&self) -> Option<Kind> {
        match self {
            Self::Pending(Making::Instance { .. }) => Some(Kind::Instance),
            Self::Pending(Making::Signature) => Some(Kind::Signature),
            Self::Asked(kind) => Some(*kind),
            Self::Made(_) => None,
        }
    }
}

struct Request<I> {
    /// An id of the class it is of.
    class: ClassId,
    state: State<I>,
}

/// What one class has of requests.
struct OfClass<I, S> {
    /// The instances of the class that are still being made.
    instantiating: HashSet<RequestId>,
    /// The signatures of the class that are still being made.
    generalizing: HashSet<RequestId>,
    /// The signatures of the class that are made. None is ever changed.
    signatures: Vec<S>,
    /// The instances of the class that are made, each as it was handed
    /// back. They are kept until what is below the class changes.
    instances: Vec<Making<I>>,
}

impl<I, S> Default for OfClass<I, S> {
    fn default() -> Self {
        Self {
            instantiating: HashSet::new(),
            generalizing: HashSet::new(),
            signatures: Vec::new(),
            instances: Vec::new(),
        }
    }
}

impl<I, S> OfClass<I, S> {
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
/// and `S`. It is still being made until it is made: pending, or asked. An
/// instance is kept with its request as far as it has come, whatever becomes
/// of its class; a signature is asked for once, and is made then. Two
/// classes that are made one have what both had.
///
/// Of a class, three things are asked: which requests of it are still being
/// made, which signatures it has, and which of its instances are made. Each
/// is kept as it is asked for, so none is found by going through requests
/// that are made: a request that is made is among those of no class, and
/// what it made is kept with its class and not with it. A signature is kept
/// for good. An instance is kept as it was handed back, until what is below
/// the class changes: a request then begins as it.
///
/// So, of every class, whatever is done here: the requests kept as still
/// being made are those of it whose state says so; it has one signature for
/// each request for one that was made of it; and it has one instance for
/// each request for one that was made of it, less those a request has begun
/// as since. A request begins, and is made, where its state and what its
/// class has are changed together: nothing else writes either.
pub(super) struct Requests<I, S> {
    all: Vec<Request<I>>,
    classes: PerClass<OfClass<I, S>>,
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

    /// Begins a request of `class`, a name, which is pending as `beginning`:
    /// an instance as the class was given it or as it was made, or a
    /// signature.
    pub(super) fn begin(&mut self, class: ClassId, beginning: Making<I>) -> RequestId {
        let request = RequestId(self.all.len());
        let state = State::Pending(beginning);
        let kind = state.making().expect("a request does not begin made");
        self.classes.of_mut(class).making(kind).insert(request);
        self.all.push(Request { class, state });
        request
    }

    /// An id of the class `request` is of.
    pub(super) fn class(&self, request: RequestId) -> ClassId {
        self.all[request.0].class
    }

    /// What `request` is to be asked for, if it is pending.
    pub(super) fn pending(&self, request: RequestId) -> Option<Kind> {
        match &self.all[request.0].state {
            State::Pending(Making::Instance { .. }) => Some(Kind::Instance),
            State::Pending(Making::Signature) => Some(Kind::Signature),
            State::Asked(_) | State::Made(_) => None,
        }
    }

    /// Takes what there is of `request`, which is pending, to be asked for.
    /// It is asked until it is made, or, an instance, handed back.
    pub(super) fn take(&mut self, request: RequestId) -> Making<I> {
        let state = &mut self.all[request.0].state;
        let kind = state.making().expect("what is made is not asked for");
        let State::Pending(making) = mem::replace(state, State::Asked(kind)) else {
            unreachable!("what is asked is not asked for again until it is handed back");
        };
        making
    }

    /// The instance `request`, which is asked, is for is not made, and is
    /// pending as `instance`, which it handed back.
    pub(super) fn hand_back(&mut self, request: RequestId, instance: Making<I>) {
        let state = &mut self.all[request.0].state;
        debug_assert!(
            matches!(state, State::Asked(Kind::Instance)),
            "it was taken"
        );
        *state = State::Pending(instance);
    }

    /// `id` was added for the instance `request`, which is pending, is for.
    pub(super) fn add_hole(&mut self, request: RequestId, id: ClassId) {
        let State::Pending(Making::Instance { holes, .. }) = &mut self.all[request.0].state else {
            unreachable!("only an instance that is not made asks for ids");
        };
        holes.push(id);
    }

    /// The instance `request`, which is asked, is for is made: `class`, the
    /// name of its class, has `instance`, as it was handed back.
    ///
    /// # Panics
    /// `request` is not an instance of `class` that is still being made.
    pub(super) fn instance_made(
        &mut self,
        request: RequestId,
        class: ClassId,
        instance: Making<I>,
    ) {
        self.made(request, class, Kind::Instance);
        self.classes.of_mut(class).instances.push(instance);
    }

    /// Takes the instances `class`, a name, has, which are made: what is
    /// below the class has changed, and a request is to begin as each.
    pub(super) fn take_instances(&mut self, class: ClassId) -> Vec<Making<I>> {
        mem::take(&mut self.classes.of_mut(class).instances)
    }

    /// The signature `request`, which is asked, is for is made: `class`,
    /// the name of its class, has `signature` from here on.
    ///
    /// # Panics
    /// `request` is not a signature of `class` that is still being made.
    pub(super) fn signature_made(&mut self, request: RequestId, class: ClassId, signature: S) {
        self.made(request, class, Kind::Signature);
        self.classes.of_mut(class).signatures.push(signature);
    }

    fn made(&mut self, request: RequestId, class: ClassId, kind: Kind) {
        let state = &mut self.all[request.0].state;
        debug_assert!(matches!(state, State::Asked(_)), "it was taken");
        *state = State::Made(kind);
        let was_being_made = self.classes.of_mut(class).making(kind).remove(&request);
        assert!(
            was_being_made,
            "{request:?} is made as what it is of {class:?}"
        );
    }

    /// Whether an instance of `class`, a name, is still being made.
    pub(super) fn is_instantiating(&self, class: ClassId) -> bool {
        !self.classes.of(class).instantiating.is_empty()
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

    /// The instances of `class`, a name, that are made, each as it was
    /// handed back.
    pub(super) fn instances(&self, class: ClassId) -> impl Iterator<Item = &I> + '_ {
        let made = self.classes.of(class).instances.iter();
        made.filter_map(|instance| match instance {
            Making::Instance { so_far, .. } => Some(so_far),
            Making::Signature => None,
        })
    }

    /// `from` is merged into `into`: the one class has what both had. It
    /// costs the less that the two had, of each of the four.
    pub(super) fn merge(&mut self, merged: Merged) {
        let (kept, mut moved) = self.classes.merge(merged);
        // The larger of each two is the one that is added to.
        for kind in [Kind::Instance, Kind::Signature] {
            let (kept, moved) = (kept.making(kind), moved.making(kind));
            if kept.len() < moved.len() {
                mem::swap(kept, moved);
            }
            kept.extend(moved.drain());
        }
        if kept.signatures.len() < moved.signatures.len() {
            mem::swap(&mut kept.signatures, &mut moved.signatures);
        }
        kept.signatures.extend(moved.signatures);
        if kept.instances.len() < moved.instances.len() {
            mem::swap(&mut kept.instances, &mut moved.instances);
        }
        kept.instances.extend(moved.instances);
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
        let (mut being_made, mut signed) = (0, 0);
        let is_each_kept = self.all.iter().enumerate().all(|(index, request)| {
            let of = self.classes.of(find(request.class));
            match request.state {
                State::Pending(Making::Instance { .. }) | State::Asked(Kind::Instance) => {
                    being_made += 1;
                    of.instantiating.contains(&RequestId(index))
                }
                State::Pending(Making::Signature) | State::Asked(Kind::Signature) => {
                    being_made += 1;
                    of.generalizing.contains(&RequestId(index))
                }
                State::Made(Kind::Signature) => {
                    signed += 1;
                    true
                }
                State::Made(Kind::Instance) => true,
            }
        });
        let of_classes = || names.iter().map(|name| self.classes.of(*name));
        let kept = of_classes().map(|of| of.instantiating.len() + of.generalizing.len());
        let signatures = of_classes().map(|of| of.signatures.len());
        is_each_kept && kept.sum::<usize>() == being_made && signatures.sum::<usize>() == signed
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

    /// An instance that is `so_far`, with no id added for it.
    fn instance(so_far: u8) -> Making<u8> {
        let holes = Vec::new();
        Making::Instance { so_far, holes }
    }

    /// A signature, of which there is nothing before it is made.
    fn signature() -> Making<u8> {
        Making::Signature
    }

    /// What the instance `request` is for has come to, if it is pending.
    fn so_far(requests: &Requests<u8, u8>, request: RequestId) -> Option<&u8> {
        match &requests.all[request.0].state {
            State::Pending(Making::Instance { so_far, .. }) => Some(so_far),
            _ => None,
        }
    }

    /// The requests of `class` that are pending and for `kind`.
    fn pending(requests: &Requests<u8, u8>, class: ClassId, kind: Kind) -> HashSet<RequestId> {
        requests.pending_of(class, kind).collect()
    }

    #[test]
    fn a_class_has_its_requests_from_when_each_begins_until_it_is_made() {
        let (mut graph, mut requests, [class]) = classes();
        let instance = requests.begin(class, instance(0));
        let signature = requests.begin(class, signature());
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
        requests.instance_made(instance, class, self::instance(0));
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

    /// However many requests of a class are made, what is gone through to
    /// find those that are pending is the one that is.
    #[test]
    fn requests_that_are_made_are_not_among_those_of_their_class() {
        let (mut graph, mut requests, [class]) = classes();
        for _ in 0..100 {
            let made = requests.begin(class, instance(0));
            requests.take(made);
            requests.instance_made(made, class, instance(0));
        }
        let pending = requests.begin(class, instance(0));

        let of = requests.classes.of(class);
        assert_eq!(of.instantiating, HashSet::from([pending]));
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));
    }

    #[test]
    fn what_a_request_has_come_to_is_handed_over_and_back() {
        let (_, mut requests, [class, hole]) = classes();
        let instance = requests.begin(class, instance(0));
        assert_eq!(so_far(&requests, instance), Some(&0));

        let Making::Instance { holes, .. } = requests.take(instance) else {
            panic!("it began as an instance");
        };
        requests.hand_back(instance, Making::Instance { so_far: 3, holes });
        requests.add_hole(instance, hole);

        assert_eq!(so_far(&requests, instance), Some(&3));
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
        let instance = requests.begin(class, instance(0));

        requests.take(instance);

        assert_eq!(requests.pending(instance), None);
        assert!(pending(&requests, class, Kind::Instance).is_empty());
        assert_eq!(so_far(&requests, instance), None);
        assert!(requests.is_instantiating(class));
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));
    }

    #[test]
    fn the_class_made_of_two_has_the_requests_and_the_signatures_of_both() {
        for is_first_kept in [true, false] {
            let (mut graph, mut requests, [a, b]) = classes();
            let of_a = requests.begin(a, instance(0));
            let of_b = [instance(0), signature(), signature()]
                .map(|beginning| requests.begin(b, beginning));
            requests.take(of_b[1]);
            requests.signature_made(of_b[1], b, 7);

            // Of two classes with no bounds, the one named first is kept.
            let (into, from) = if is_first_kept { (a, b) } else { (b, a) };
            let (merged, ()) = graph.union(into, from, |_, _| ()).expect("two classes");
            requests.merge(merged);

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

    #[test]
    #[should_panic(expected = "is made as what it is of")]
    fn a_request_is_made_as_of_the_class_it_is_of() {
        let (_, mut requests, [class, other]) = classes();
        let instance = requests.begin(class, instance(0));
        requests.take(instance);

        requests.instance_made(instance, other, self::instance(0));
    }

    /// An instance that is made is kept with its class, as it was handed
    /// back, until it is taken for a request to begin as: with the class
    /// that its class is made one with, too.
    #[test]
    fn a_class_has_its_instances_that_are_made_as_they_were_handed_back() {
        let (mut graph, mut requests, [class, other]) = classes();
        let first = requests.begin(class, instance(1));
        assert_eq!(so_far(&requests, first), Some(&1));
        assert!(requests.take_instances(class).is_empty());

        requests.take(first);
        requests.instance_made(first, class, instance(5));
        let (merged, ()) = graph.union(other, class, |_, _| ()).expect("two classes");
        requests.merge(merged);
        assert!(!requests.is_instantiating(merged.into));

        let made = requests.take_instances(merged.into);
        let [made] = <[_; 1]>::try_from(made)
            .ok()
            .expect("the one that was made");
        let second = requests.begin(merged.into, made);
        assert_eq!(so_far(&requests, second), Some(&5));
        assert_eq!(requests.pending(first), None);
        assert!(requests.take_instances(merged.into).is_empty());
        assert!(requests.is_coherent(&[merged.into], |id| graph.find(id)));
    }
}

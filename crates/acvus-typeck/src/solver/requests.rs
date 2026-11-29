//! What the type system is asked for until it is made, and how much of it
//! each class still has to be made.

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
    /// An instance that is made.
    Instance,
    /// A signature that is made. It is never changed.
    Signature(S),
}

impl<I, S> State<I, S> {
    /// What it is still being made as, if it is.
    fn making(&self) -> Option<Kind> {
        match self {
            Self::Pending(Making::Instance { .. }) | Self::Asked(Kind::Instance) => {
                Some(Kind::Instance)
            }
            Self::Pending(Making::Signature(_)) | Self::Asked(Kind::Signature) => {
                Some(Kind::Signature)
            }
            Self::Instance | Self::Signature(_) => None,
        }
    }
}

struct Request<I, S> {
    /// An id of the class it is of.
    class: ClassId,
    state: State<I, S>,
}

/// The requests of one class.
#[derive(Default)]
struct OfClass {
    requests: Vec<RequestId>,
    /// How many of them are instances still being made, and signatures
    /// still being made.
    instantiating: usize,
    generalizing: usize,
}

/// Every request, and for each class the requests that are of it.
///
/// A request is for the instance a class is, or for its signature, as `I`
/// and `S`. It is still being made until it is made: pending, or asked. What
/// it has come to is kept with it whatever becomes of its class, and two
/// classes that are made one have the requests of both.
///
/// Of every class, whatever is done here: `instantiating` is how many of
/// its requests are instances still being made, and `generalizing` how many
/// are signatures still being made. A request begins, and is made, where its
/// state and the number are changed together: nothing else writes either.
pub(super) struct Requests<I, S> {
    all: Vec<Request<I, S>>,
    classes: PerClass<OfClass>,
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

    /// Begins a request of `class`, a name, for `kind`, which is pending
    /// and has come to nothing: the default of what it is made as.
    pub(super) fn begin(&mut self, class: ClassId, kind: Kind) -> RequestId
    where
        I: Default,
        S: Default,
    {
        let request = RequestId(self.all.len());
        let of = self.classes.of_mut(class);
        of.requests.push(request);
        let making = match kind {
            Kind::Instance => {
                of.instantiating += 1;
                let (so_far, holes) = (I::default(), Vec::new());
                Making::Instance { so_far, holes }
            }
            Kind::Signature => {
                of.generalizing += 1;
                Making::Signature(S::default())
            }
        };
        let state = State::Pending(making);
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
            State::Asked(_) | State::Instance | State::Signature(_) => None,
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

    /// The instance `request`, which is asked, is for is made. `class` is
    /// the name of its class.
    pub(super) fn instance_made(&mut self, request: RequestId, class: ClassId) {
        let state = &mut self.all[request.0].state;
        debug_assert!(
            matches!(state, State::Asked(Kind::Instance)),
            "it was taken"
        );
        *state = State::Instance;
        self.classes.of_mut(class).instantiating -= 1;
    }

    /// The signature `request`, which is asked, is for is made: it is
    /// `signature` from here on. `class` is the name of its class.
    pub(super) fn signature_made(&mut self, request: RequestId, class: ClassId, signature: S) {
        let state = &mut self.all[request.0].state;
        debug_assert!(
            matches!(state, State::Asked(Kind::Signature)),
            "it was taken"
        );
        *state = State::Signature(signature);
        self.classes.of_mut(class).generalizing -= 1;
    }

    /// Whether an instance of `class`, a name, is still being made.
    pub(super) fn is_instantiating(&self, class: ClassId) -> bool {
        self.classes.of(class).instantiating > 0
    }

    /// Whether a signature of `class`, a name, is still being made.
    pub(super) fn is_generalizing(&self, class: ClassId) -> bool {
        self.classes.of(class).generalizing > 0
    }

    /// The requests of `class`, a name, that are pending and for `kind`.
    /// It goes through every request of the class.
    pub(super) fn pending_of(
        &self,
        class: ClassId,
        kind: Kind,
    ) -> impl Iterator<Item = RequestId> + '_ {
        let requests = self.classes.of(class).requests.iter().copied();
        requests.filter(move |request| self.pending(*request) == Some(kind))
    }

    /// The signatures of `class`, a name, that are made. It goes through
    /// every request of the class.
    pub(super) fn signatures(&self, class: ClassId) -> impl Iterator<Item = &S> {
        let requests = self.classes.of(class).requests.iter();
        requests.filter_map(|request| match &self.all[request.0].state {
            State::Signature(signature) => Some(signature),
            State::Pending(_) | State::Asked(_) | State::Instance => None,
        })
    }

    /// What the instance `request` is for has come to, if it is pending.
    pub(super) fn so_far(&self, request: RequestId) -> Option<&I> {
        match &self.all[request.0].state {
            State::Pending(Making::Instance { so_far, .. }) => Some(so_far),
            _ => None,
        }
    }

    /// `from` is merged into `into`: the one class has the requests of both.
    pub(super) fn merge(&mut self, merged: Merged) {
        let (kept, mut moved) = self.classes.merge(merged);
        kept.instantiating += moved.instantiating;
        kept.generalizing += moved.generalizing;
        // The longer of the two lists is the one that is added to.
        if kept.requests.len() < moved.requests.len() {
            mem::swap(&mut kept.requests, &mut moved.requests);
        }
        kept.requests.extend(moved.requests);
    }

    /// Whether the numbers kept of each class are those of its requests, and
    /// every request is among those of the class it is of, once. `names`
    /// are the names of the classes, and `find` says the name of the class
    /// an id is in.
    pub(super) fn is_coherent<F>(&self, names: &[ClassId], mut find: F) -> bool
    where
        F: FnMut(ClassId) -> ClassId,
    {
        let mut listed = 0;
        let are_counted = names.iter().all(|name| {
            let of = self.classes.of(*name);
            listed += of.requests.len();
            let state = |request: &RequestId| &self.all[request.0].state;
            let count = |kind| {
                let requests = of.requests.iter();
                requests
                    .filter(|request| state(request).making() == Some(kind))
                    .count()
            };
            count(Kind::Instance) == of.instantiating
                && count(Kind::Signature) == of.generalizing
                && of
                    .requests
                    .iter()
                    .all(|request| find(self.all[request.0].class) == *name)
        });
        are_counted && listed == self.all.len()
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

    #[test]
    fn a_class_counts_its_requests_from_when_each_begins_until_it_is_made() {
        let (mut graph, mut requests, [class]) = classes();
        let instance = requests.begin(class, Kind::Instance);
        let signature = requests.begin(class, Kind::Signature);
        assert!(requests.is_instantiating(class) && requests.is_generalizing(class));
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));

        requests.take(instance);
        requests.instance_made(instance, class);
        requests.take(signature);
        requests.signature_made(signature, class, 7);

        assert!(!requests.is_instantiating(class) && !requests.is_generalizing(class));
        assert_eq!(requests.signatures(class).collect::<Vec<_>>(), [&7]);
        assert_eq!(
            [instance, signature].map(|made| requests.pending(made)),
            [None; 2]
        );
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));
    }

    #[test]
    fn what_a_request_has_come_to_is_handed_over_and_back() {
        let (_, mut requests, [class, hole]) = classes();
        let instance = requests.begin(class, Kind::Instance);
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
        let instance = requests.begin(class, Kind::Instance);

        requests.take(instance);

        assert_eq!(requests.pending(instance), None);
        assert_eq!(requests.pending_of(class, Kind::Instance).count(), 0);
        assert_eq!(requests.so_far(instance), None);
        assert!(requests.is_instantiating(class));
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));
    }

    #[test]
    fn the_class_made_of_two_has_the_requests_of_both() {
        let (mut graph, mut requests, [a, b]) = classes();
        let of_a = requests.begin(a, Kind::Instance);
        let of_b = [Kind::Instance, Kind::Signature].map(|kind| requests.begin(b, kind));
        requests.take(of_b[1]);
        requests.signature_made(of_b[1], b, 7);

        let (merged, ()) = graph.union(a, b, |_, _| ()).expect("two classes");
        requests.merge(merged);

        let class = merged.into;
        let mut pending = requests
            .pending_of(class, Kind::Instance)
            .collect::<Vec<_>>();
        pending.retain(|request| *request != of_a && *request != of_b[0]);
        assert!(pending.is_empty());
        assert_eq!(requests.pending_of(class, Kind::Instance).count(), 2);
        assert_eq!(requests.signatures(class).collect::<Vec<_>>(), [&7]);
        assert!(!requests.is_class(merged.from));
        assert!(requests.is_coherent(&[class], |id| graph.find(id)));
    }

    #[test]
    fn a_number_that_is_not_that_of_the_requests_is_not_coherent() {
        let (mut graph, mut requests, [class, other]) = classes();
        let instance = requests.begin(class, Kind::Instance);
        requests.begin(other, Kind::Instance);
        requests.take(instance);
        assert!(requests.is_coherent(&[class, other], |id| graph.find(id)));

        // It is made as of a class it is not of.
        requests.instance_made(instance, other);

        assert!(!requests.is_coherent(&[class, other], |id| graph.find(id)));
    }
}

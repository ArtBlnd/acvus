//! What is done again, and when.

use std::collections::{HashSet, VecDeque};
use std::mem;

use super::per_class::PerClass;
use super::requests::{Kind, RequestId};
use crate::graph::{ClassId, Merged};
use crate::model::Stage;

/// What is done again, and when: the classes that are to be decided, the
/// requests that are to be asked, and what each waits for.
///
/// **A class** that has a value is decided from a queue. One that has none
/// is asked about only at a fixpoint, and is kept aside for it: for the
/// next, once it has changed, and for the last, once it was asked about at
/// one and was not decided. A class that may be on a cycle of lower bounds
/// that has not been looked for is kept aside too. Whatever is kept of a
/// class is kept by its name.
///
/// **A request** that is pending is in one of three places, or in none:
///
/// - on the queue, to come up to be asked;
/// - resting until the next fixpoint;
/// - resting until a fixpoint that is the last.
///
/// It is put on the queue from wherever it is, and made to rest only from
/// none. So it is never in two. One that is in none is put on the queue by
/// whatever it waits for.
///
/// **The readers** of a class are the requests that come up again when it
/// changes: those that read it when they were last asked and were not
/// ready, and those of it that wait for what is below it. They are taken
/// when the class changes, to be put on the queue; and a request is a
/// reader of no class from when it is taken to be asked, so the readers of
/// a class are all pending, and none of them is one for what it read
/// before it was last asked.
///
/// Two things are kept beside what they are found from, and are written
/// where that is: whether a class or a request is on its queue, beside the
/// queue; and the classes a request is a reader of, beside the readers of
/// each class, so that they are found when it is taken.
#[derive(Default)]
pub(super) struct Agenda {
    /// Ids of the classes that are to be decided. An id that was merged
    /// away since it was put here stands for the class it is in.
    to_decide: VecDeque<ClassId>,
    classes: PerClass<OfClass>,
    valueless: HashSet<ClassId>,
    /// The classes without a value that were asked about at a fixpoint, were
    /// not decided, and have not changed since.
    valueless_at_last: HashSet<ClassId>,
    rebounded: HashSet<ClassId>,

    to_ask: VecDeque<RequestId>,
    /// For each request, whether it is on `to_ask`.
    is_to_be_asked: Vec<bool>,
    /// For each request, ids of the classes it was made a reader of since
    /// it was last taken to be asked: each of its classes is among them,
    /// by an id that was its name then.
    reader_of: Vec<Vec<ClassId>>,
    resting_instances: HashSet<RequestId>,
    resting_signatures: HashSet<RequestId>,
    /// The requests that were asked at a fixpoint, were not ready, and rest
    /// until one that is the last.
    last_instances: HashSet<RequestId>,
    last_signatures: HashSet<RequestId>,
}

/// What is kept of one class.
#[derive(Default)]
struct OfClass {
    /// Whether an id of it is on `to_decide` and it has not been taken
    /// since.
    is_to_be_decided: bool,
    readers: HashSet<RequestId>,
}

impl Agenda {
    // Classes.

    /// `id`, the id after the last that was added to the graph, is a class
    /// of its own, which nothing is to be done to.
    pub(super) fn add(&mut self, id: ClassId) {
        self.classes.add(id, OfClass::default());
    }

    /// Whether `id` names a class.
    pub(super) fn is_class(&self, id: ClassId) -> bool {
        self.classes.is_class(id)
    }

    /// `class`, a name, has a value and is to be decided: it is put on the
    /// queue, unless it is there.
    pub(super) fn decide(&mut self, class: ClassId) {
        self.valueless.remove(&class);
        self.valueless_at_last.remove(&class);
        if !mem::replace(&mut self.classes.of_mut(class).is_to_be_decided, true) {
            self.to_decide.push_back(class);
        }
    }

    /// `class`, a name, has no value and has changed: it is asked about at
    /// the next fixpoint.
    pub(super) fn decide_at_fixpoint(&mut self, class: ClassId) {
        self.valueless.insert(class);
        self.valueless_at_last.remove(&class);
    }

    /// `class`, a name, has no value, was asked about at a fixpoint, and was
    /// not decided: it is asked about at one that is the last.
    pub(super) fn decide_at_last(&mut self, class: ClassId) {
        self.valueless_at_last.insert(class);
    }

    /// `class`, a name, has its quotient: it is not asked about at a
    /// fixpoint.
    pub(super) fn decided(&mut self, class: ClassId) {
        self.valueless.remove(&class);
        self.valueless_at_last.remove(&class);
    }

    /// Takes the next class that is to be decided off the queue, by its
    /// name. `find` says the name of the class an id is in.
    pub(super) fn next_class<F>(&mut self, mut find: F) -> Option<ClassId>
    where
        F: FnMut(ClassId) -> ClassId,
    {
        while let Some(id) = self.to_decide.pop_front() {
            let class = find(id);
            // A class that two ids on the queue are in is taken once.
            if mem::take(&mut self.classes.of_mut(class).is_to_be_decided) {
                return Some(class);
            }
        }
        None
    }

    /// The classes without a value that are kept aside for `stage`, a
    /// fixpoint, by their names. They are kept no more.
    pub(super) fn take_valueless(&mut self, stage: Stage) -> HashSet<ClassId> {
        match stage {
            Stage::Infer => unreachable!("a class without a value is asked about at a fixpoint"),
            Stage::Fixpoint => mem::take(&mut self.valueless),
            Stage::AtLastFixpoint => mem::take(&mut self.valueless_at_last),
        }
    }

    /// `class`, a name, may be on a cycle of lower bounds that was not
    /// there when cycles were last looked for: a class was put below it, or
    /// it is what a merge left and has a class below it.
    pub(super) fn rebound(&mut self, class: ClassId) {
        self.rebounded.insert(class);
    }

    /// The classes that may be on a cycle of lower bounds that has not been
    /// looked for, by their names. They are kept no more.
    pub(super) fn take_rebounded(&mut self) -> HashSet<ClassId> {
        mem::take(&mut self.rebounded)
    }

    /// No cycle of lower bounds is left that has not been looked for.
    pub(super) fn forget_rebounded(&mut self) {
        self.rebounded.clear();
    }

    /// `from` is merged into `into`: what was kept of `from` is kept of
    /// `into`. Returns the requests that read either, each once: the class
    /// has changed, and they are its readers no more.
    pub(super) fn merge(&mut self, merged: Merged) -> HashSet<RequestId> {
        let Merged { into, from } = merged;
        let (kept, moved) = self.classes.merge(merged);
        kept.is_to_be_decided |= moved.is_to_be_decided;
        let (mut readers, mut others) = (mem::take(&mut kept.readers), moved.readers);
        // The larger of the two sets is the one that is added to.
        if readers.len() < others.len() {
            mem::swap(&mut readers, &mut others);
        }
        readers.extend(others);
        if self.valueless.remove(&from) {
            self.valueless.insert(into);
        }
        // What two classes are made into has changed: it is asked about at
        // the next fixpoint, which whoever makes them one says.
        self.valueless_at_last.remove(&from);
        if self.rebounded.remove(&from) {
            self.rebounded.insert(into);
        }
        readers
    }

    // Readers.

    /// `request`, which is pending, is to be asked again when `class`, a
    /// name, changes: it is a reader of it.
    pub(super) fn read(&mut self, request: RequestId, class: ClassId) {
        if self.classes.of_mut(class).readers.insert(request) {
            self.reader_of[request.index()].push(class);
        }
    }

    /// `request` is taken to be asked: it is a reader of no class. `find`
    /// says the name of the class an id is in.
    ///
    /// It costs the classes it was made a reader of since it was last
    /// taken.
    pub(super) fn forget_reads<F>(&mut self, request: RequestId, mut find: F)
    where
        F: FnMut(ClassId) -> ClassId,
    {
        for id in mem::take(&mut self.reader_of[request.index()]) {
            self.classes.of_mut(find(id)).readers.remove(&request);
        }
    }

    /// The requests that read `class`, a name: each once.
    pub(super) fn readers(&self, class: ClassId) -> &HashSet<RequestId> {
        &self.classes.of(class).readers
    }

    /// The requests that read `class`, a name: it has changed, and they are
    /// its readers no more.
    pub(super) fn take_readers(&mut self, class: ClassId) -> HashSet<RequestId> {
        mem::take(&mut self.classes.of_mut(class).readers)
    }

    // Requests.

    /// `request`, the request after the last that was begun, is on the
    /// queue to be asked.
    pub(super) fn begin(&mut self, request: RequestId) {
        debug_assert_eq!(request.index(), self.is_to_be_asked.len(), "in turn");
        self.is_to_be_asked.push(true);
        self.reader_of.push(Vec::new());
        self.to_ask.push_back(request);
    }

    /// Puts `request`, which is pending, on the queue to be asked, from
    /// wherever it is, unless it is there.
    pub(super) fn ask(&mut self, request: RequestId) {
        if mem::replace(&mut self.is_to_be_asked[request.index()], true) {
            return;
        }
        self.to_ask.push_back(request);
        for resting in self.resting() {
            resting.remove(&request);
        }
    }

    /// The four sets a request rests in.
    fn resting(&mut self) -> [&mut HashSet<RequestId>; 4] {
        [
            &mut self.resting_instances,
            &mut self.resting_signatures,
            &mut self.last_instances,
            &mut self.last_signatures,
        ]
    }

    /// The set a request for `kind` rests in until `until`, a fixpoint.
    fn resting_until(&mut self, kind: Kind, until: Stage) -> &mut HashSet<RequestId> {
        match (kind, until) {
            (_, Stage::Infer) => unreachable!("a request rests until a fixpoint"),
            (Kind::Instance, Stage::Fixpoint) => &mut self.resting_instances,
            (Kind::Signature, Stage::Fixpoint) => &mut self.resting_signatures,
            (Kind::Instance, Stage::AtLastFixpoint) => &mut self.last_instances,
            (Kind::Signature, Stage::AtLastFixpoint) => &mut self.last_signatures,
        }
    }

    /// Takes the next request that is to be asked off the queue. It is in
    /// no place.
    pub(super) fn next_request(&mut self) -> Option<RequestId> {
        let request = self.to_ask.pop_front()?;
        self.is_to_be_asked[request.index()] = false;
        Some(request)
    }

    /// `request`, which is for `kind` and is in no place, rests until
    /// `until`, a fixpoint.
    pub(super) fn rest(&mut self, request: RequestId, kind: Kind, until: Stage) {
        debug_assert!(self.is_in_no_place(request), "{request:?} is in a place");
        self.resting_until(kind, until).insert(request);
    }

    /// The requests for `kind` that rest until `stage`, a fixpoint. They are
    /// in no place.
    pub(super) fn take_resting(&mut self, kind: Kind, stage: Stage) -> HashSet<RequestId> {
        mem::take(self.resting_until(kind, stage))
    }

    /// Whether `request` is neither on the queue nor resting.
    pub(super) fn is_in_no_place(&self, request: RequestId) -> bool {
        !self.is_to_be_asked[request.index()]
            && !self.resting_instances.contains(&request)
            && !self.resting_signatures.contains(&request)
            && !self.last_instances.contains(&request)
            && !self.last_signatures.contains(&request)
    }

    /// Whether what is said of the queues is so, and a request is in one
    /// place at most:
    ///
    /// - the requests said to be on their queue are those that are on it,
    ///   each once;
    /// - a request that rests is not on the queue, and rests for one thing;
    /// - a class said to be on its queue has an id on it;
    /// - what is kept aside of classes is kept by their names;
    /// - a class that a request is a reader of is among those kept for the
    ///   request.
    ///
    /// `names` are the names of the classes, and `find` says the name of
    /// the class an id is in.
    pub(super) fn is_coherent<F>(&self, names: &[ClassId], mut find: F) -> bool
    where
        F: FnMut(ClassId) -> ClassId,
    {
        let is_kept_for = |request: &RequestId, class: ClassId, find: &mut F| {
            let kept = self.reader_of[request.index()].iter();
            kept.copied().any(|id| find(id) == class)
        };
        let are_readers_kept = names.iter().all(|class| {
            let mut readers = self.readers(*class).iter();
            readers.all(|request| is_kept_for(request, *class, &mut find))
        });

        let asked: HashSet<RequestId> = self.to_ask.iter().copied().collect();
        let said = self.is_to_be_asked.iter().filter(|is| **is).count();
        let is_queue_as_said = asked.len() == self.to_ask.len()
            && asked.len() == said
            && asked
                .iter()
                .all(|request| self.is_to_be_asked[request.index()]);

        let resting = [
            &self.resting_instances,
            &self.resting_signatures,
            &self.last_instances,
            &self.last_signatures,
        ];
        let is_off_queue = |request: &RequestId| !self.is_to_be_asked[request.index()];
        let rests_once =
            |request: &RequestId| resting.iter().filter(|set| set.contains(request)).count() == 1;
        let is_in_one_place = resting
            .iter()
            .flat_map(|set| set.iter())
            .all(|request| is_off_queue(request) && rests_once(request));

        let to_decide: HashSet<ClassId> = self.to_decide.iter().copied().map(find).collect();
        let is_on_queue = |class: &ClassId| {
            !self.classes.of(*class).is_to_be_decided || to_decide.contains(class)
        };
        let aside = self
            .valueless
            .iter()
            .chain(&self.valueless_at_last)
            .chain(&self.rebounded);
        let are_classes_as_said =
            names.iter().all(is_on_queue) && aside.into_iter().all(|id| self.is_class(*id));

        is_queue_as_said && is_in_one_place && are_classes_as_said && are_readers_kept
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Graph;
    use crate::solver::requests::{Making, Requests};

    /// An agenda of a few classes, each of one id, and a few requests of
    /// the first of them, all on the queue.
    fn agenda<const C: usize, const R: usize>() -> (Graph, Agenda, [ClassId; C], [RequestId; R]) {
        let (mut graph, mut agenda) = (Graph::default(), Agenda::default());
        let mut made = Requests::<u8, u8>::default();
        let classes = [(); C].map(|()| {
            let id = graph.add();
            agenda.add(id);
            made.add(id);
            id
        });
        let requests = [(); R].map(|()| {
            let (so_far, holes) = (0, Vec::new());
            let request = made.begin(classes[0], Making::Instance { so_far, holes });
            agenda.begin(request);
            request
        });
        (graph, agenda, classes, requests)
    }

    /// Takes every request off the queue.
    fn asked(agenda: &mut Agenda) -> Vec<RequestId> {
        std::iter::from_fn(|| agenda.next_request()).collect()
    }

    #[test]
    fn a_request_is_asked_once_from_wherever_it_is() {
        let (mut graph, mut agenda, classes, [a, b, c]) = agenda::<1, 3>();
        assert_eq!(asked(&mut agenda), [a, b, c]);

        agenda.rest(a, Kind::Instance, Stage::Fixpoint);
        assert!(agenda.is_in_no_place(b) && !agenda.is_in_no_place(a));
        for request in [b, a, a, c, b] {
            agenda.ask(request);
        }

        assert!(agenda.is_coherent(&classes, |id| graph.find(id)));
        assert!(
            agenda
                .take_resting(Kind::Instance, Stage::Fixpoint)
                .is_empty()
        );
        assert!(
            ![a, b, c]
                .into_iter()
                .any(|request| agenda.is_in_no_place(request))
        );
        assert_eq!(asked(&mut agenda), [b, a, c]);
        assert!(agenda.is_coherent(&classes, |id| graph.find(id)));
    }

    #[test]
    fn what_rests_is_taken_by_what_it_is_for() {
        let (mut graph, mut agenda, classes, [a, b, c]) = agenda::<1, 3>();
        asked(&mut agenda);

        agenda.rest(a, Kind::Instance, Stage::Fixpoint);
        agenda.rest(b, Kind::Signature, Stage::Fixpoint);
        agenda.rest(c, Kind::Instance, Stage::AtLastFixpoint);

        assert!(agenda.is_coherent(&classes, |id| graph.find(id)));
        let fixpoint = Stage::Fixpoint;
        assert_eq!(
            agenda.take_resting(Kind::Signature, fixpoint),
            HashSet::from([b])
        );
        assert_eq!(
            agenda.take_resting(Kind::Instance, fixpoint),
            HashSet::from([a])
        );
        assert!(agenda.take_resting(Kind::Instance, fixpoint).is_empty());
        let last = Stage::AtLastFixpoint;
        assert_eq!(
            agenda.take_resting(Kind::Instance, last),
            HashSet::from([c])
        );
        assert!(agenda.take_resting(Kind::Signature, last).is_empty());
        assert!(
            [a, b, c]
                .into_iter()
                .all(|request| agenda.is_in_no_place(request))
        );
    }

    #[test]
    fn a_class_is_decided_once_by_the_name_it_has_when_it_is_taken() {
        let (mut graph, mut agenda, [a, b, c], []) = agenda::<3, 0>();
        for class in [a, a, b, c] {
            agenda.decide(class);
        }

        let (merged, ()) = graph.union(a, b, |_, _| ()).expect("two classes");
        agenda.merge(merged);

        assert!(agenda.is_coherent(&[merged.into, c], |id| graph.find(id)));
        assert_eq!(agenda.next_class(|id| graph.find(id)), Some(merged.into));
        assert_eq!(agenda.next_class(|id| graph.find(id)), Some(c));
        assert_eq!(agenda.next_class(|id| graph.find(id)), None);
    }

    #[test]
    fn the_class_made_of_two_is_kept_as_either_was_and_its_readers_are_taken() {
        for is_first_kept in [true, false] {
            let (mut graph, mut agenda, [a, b], [x, y]) = agenda::<2, 2>();
            agenda.read(x, a);
            agenda.read(x, b);
            agenda.read(y, b);
            agenda.decide_at_fixpoint(a);
            agenda.rebound(b);

            // Of two classes with no bounds, the one named first is kept.
            let (into, from) = if is_first_kept { (a, b) } else { (b, a) };
            let (merged, ()) = graph.union(into, from, |_, _| ()).expect("two classes");
            assert_eq!(merged.into, into);
            let readers = agenda.merge(merged);

            assert_eq!(readers, HashSet::from([x, y]));
            assert!(agenda.readers(into).is_empty());
            assert!(agenda.is_coherent(&[into], |id| graph.find(id)));
            assert_eq!(
                agenda.take_valueless(Stage::Fixpoint),
                HashSet::from([into])
            );
            assert_eq!(agenda.take_rebounded(), HashSet::from([into]));
        }
    }

    /// `x` reads `a` and `b`, and `y` reads `b`. `x` is taken to be asked,
    /// and `b` is merged into another class before `y` is.
    #[test]
    fn a_request_that_is_taken_to_be_asked_is_a_reader_of_no_class() {
        let (mut graph, mut agenda, [a, b, c], [x, y]) = agenda::<3, 2>();
        for (request, class) in [(x, a), (x, b), (x, b), (y, b)] {
            agenda.read(request, class);
        }
        assert!(agenda.is_coherent(&[a, b, c], |id| graph.find(id)));

        agenda.forget_reads(x, |id| graph.find(id));

        assert!(agenda.readers(a).is_empty());
        assert_eq!(*agenda.readers(b), HashSet::from([y]));

        let (merged, ()) = graph.union(c, b, |_, _| ()).expect("two classes");
        agenda.merge(merged);
        agenda.read(y, c);
        agenda.forget_reads(y, |id| graph.find(id));

        assert!(agenda.readers(c).is_empty());
        assert!(agenda.is_coherent(&[a, c], |id| graph.find(id)));
    }

    #[test]
    fn a_class_that_has_a_value_is_not_asked_about_at_the_fixpoint() {
        let (_, mut agenda, [a, b], []) = agenda::<2, 0>();
        agenda.decide_at_fixpoint(a);
        agenda.decide_at_fixpoint(b);

        agenda.decide(a);
        agenda.decided(b);

        assert!(agenda.take_valueless(Stage::Fixpoint).is_empty());
    }
}

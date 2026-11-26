//! Being stuck: finding what waits for itself, and letting a rule go on with
//! less, or refusing it.
//!
//! # Terms
//!
//! - A *vertex* is a place for one value. It is *undecided*,
//!   or it has *taken a value*, or it was *refused*. An undecided vertex is
//!   *at* a level and *reads* some of the relations it is an end of.
//! - A *class* is the vertices whose shared constructors are kept as one. Its
//!   shared constructor is *unknown* until it is known.
//! - A *rule* is *deferred* until it fires or fails. A deferred rule that
//!   asked a question whose answer was not known *awaits* the decision of a
//!   vertex, or the shared constructor of a class.
//! - An *unresolved item* is one of three: the decision of an undecided vertex;
//!   the shared constructor of a class, while it is unknown; a deferred rule.
//!   Below, an *item* is an unresolved item, and an item is said to be the
//!   vertex, the class or the rule it is of.
//! - One item *waits for* another in these cases, and in no other.
//!   - An undecided vertex waits for the undecided vertex at the other end of a
//!     relation it reads at its level or a lower one and that was not dropped.
//!   - An undecided vertex waits for whatever keeps pending at it a kind it
//!     reads at its level or a lower one.
//!   - A class waits for whatever makes due, at one of its members, a kind
//!     that shares a constructor.
//!   - A rule waits for the undecided vertex whose decision it awaits, or for
//!     the class whose shared constructor it awaits.
//! - What *keeps a kind pending* at a vertex is: a deferred rule whose
//!   role there has the kind; and, where the vertex is a part of a value,
//!   whatever keeps pending at that value a kind for which the table of the
//!   part gives the kind, together with the undecided vertex at the other end
//!   of a relation that waits at that value and brings it such a kind. What
//!   *makes a kind due* is the same.
//! - *Nothing can go on* when no undecided vertex can be decided, no two
//!   vertices are to be made one, no class can be closed, and no deferred
//!   rule has an answer it has not been given.
//! - A *knot* is a set of items each of which waits, directly or through
//!   others, for each of the others, to which no item can be added with
//!   that still true, in which some item waits for a item of the set, and
//!   no item of which waits for a item outside it.
//! - An answer is *withheld* from a rule when the rule is asked what it does
//!   next and told, of a question, that its answer is not known and will
//!   not be before it or a rule of its knot fires or fails.
//!
//! # Operation
//!
//! `resolve_knots` is called when nothing can go on. It deals with every knot there
//! is.
//!
//! # What is done with a knot
//!
//! Every rule of the knot is asked what it does next, with the answers it
//! was given and with every further question it asks answered where the
//! answer is known and withheld where what the answer waits for is in the
//! knot. A rule that asks a question whose answer is unknown and waits for
//! a item outside the knot waits for that item as well: the knots are
//! found again with that, and nothing is done yet.
//!
//! | What the rules of the knot say              | What is done                                                                                                             |
//! |---------------------------------------------|--------------------------------------------------------------------------------------------------------------------------|
//! | some fire, are refused, or meet what failed | each of those fires, is refused with its refusal met, or fails; the rest of the knot is left                             |
//! | all are stuck, or there is no rule          | one refusal is met; every undecided vertex of the knot is refused, every rule fails, and every class is closed as failed |
//!
//! The refusal carries nothing of the domain's. Its origins are those of the
//! relations through which items of the knot wait for items of the knot, and
//! those the stuck rules gave.
//!
//! `resolve_knots` answers whether it changed anything. Where asking a rule made a
//! part that was not there, it stops at once and answers that it did:
//! something can go on.
//!
//! # Why a knot cannot come undone by itself
//!
//! A item stops waiting for another only when that other goes on: a
//! vertex is decided, a class gets its shared constructor, a rule fires or
//! fails. Nothing done elsewhere takes such a wait away. Each item of a
//! knot waits for a item of the knot, so none of them goes on first, and
//! so none ever does, unless a rule of the knot fires or fails without the
//! answer it awaits. That is the only way out, and it is the one tried.
//!
//! # Why an answer that is withheld is withheld truly
//!
//! The answer waits for a item of the knot. By the above that item goes
//! on only after a rule of the knot fires or fails. Since no item of the
//! knot waits for a item outside it, nothing outside changes that.
//!
//! # Why the order does not matter
//!
//! When nothing can go on, what is recorded is the same whatever order was
//! taken to get there. The knots, the answers withheld and what the rules
//! say follow from what is recorded. Two knots share no item and neither
//! waits for the other, so dealing with one changes nothing the other was
//! asked with; and the rules of one knot that go on all do, so none of them
//! is asked again with what another of them recorded.
//!
//! # Why something is always done
//!
//! When nothing can go on, every item waits for some item. There are
//! finitely many, so following waits from any item returns to a item
//! already met: if there is a item, there is a knot. Each call makes a
//! rule fire or fail, or refuses a knot, or adds a wait of a rule for a
//! item it did not wait for; none of those can be done without end.
//!
//! # Panics
//!
//! `resolve_knots` is called while something can go on: an undecided vertex, a class
//! or a deferred rule waits for nothing, a rule is firing, or what a rule
//! awaits is known. Or the domain says a rule is stuck from which no answer
//! was withheld, or has a rule ask a question twice.

use crate::declared::{read_below, some_shares};
use crate::domain::{Answer, Ask, Domain, Record, Step};
use crate::graph::ask::{Found, Probed};
use crate::graph::rule::{Awaited, Stage};
use crate::graph::share::Closed;
use crate::graph::store::{Cause, Life, RelationId, RuleId, Store, Vertex};
use crate::solve::ready::{Levels, relations_read};
use crate::structure::components::{Arrow, Marks, components};
use crate::structure::pending::{Kinds, Table};
use acvus_utils::LocalIdOps;

/// An unresolved item: what can wait and be waited for.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Unresolved {
    /// The decision of this undecided vertex.
    Decision(Vertex),
    /// The shared constructor of the class whose shared constructor is kept
    /// under this vertex.
    Constructor(Vertex),
    /// This deferred rule.
    Rule(RuleId),
}

/// One wait: who waits, for what, and the relation it waits through, if one.
type Wait = (Unresolved, Unresolved, Option<RelationId>);

/// Whether the two kind sets have a kind in common.
fn meet(left: Kinds, right: Kinds) -> bool {
    !left.without(left.without(right)).is_empty()
}

/// The kinds for which `holds`.
fn kinds_where<F>(holds: F) -> Kinds
where
    F: Fn(usize) -> bool,
{
    (0..Kinds::COUNT)
        .filter(|&kind| holds(kind))
        .fold(Kinds::NONE, |kinds, kind| kinds.with(Kinds::only(kind)))
}

/// What keeps kinds pending, laid out by vertex as it was when `resolve_knots`
/// was called.
struct Held {
    vertices: usize,
    /// The deferred rules with a role at the vertex, each with that role.
    roles: Vec<Vec<(RuleId, Kinds)>>,
    /// The relations that wait at the vertex, which has taken a value: the
    /// relation, the kinds it brings to the vertex, and its other end.
    waiting: Vec<Vec<(RelationId, Kinds, Vertex)>>,
    /// The values the vertex is a part of, each with the table of the
    /// part.
    above: Vec<Vec<(Vertex, Table)>>,
}

impl Held {
    fn of<D>(store: &Store<D>) -> Self
    where
        D: Domain,
    {
        let vertices = store.vertex_count();
        let mut held = Held {
            vertices,
            roles: vec![Vec::new(); vertices],
            waiting: vec![Vec::new(); vertices],
            above: vec![Vec::new(); vertices],
        };
        for index in 0..store.rule_count() {
            let rule = RuleId::from_raw(index);
            if store.stage(rule) != Stage::Deferred {
                continue;
            }
            for (operand, role, _) in store.operands(rule) {
                held.roles[store.named(operand).to_raw()].push((rule, role));
            }
        }
        for index in 0..store.relation_count() {
            let relation = RelationId::from_raw(index);
            if !matches!(store.life(relation), Life::Holding(_)) {
                continue;
            }
            let (source, target) = store.ends(relation);
            let (source, target) = (store.named(source), store.named(target));
            let brought = |end| D::brings(store.relation(relation).relation, end);
            let (value, kinds, other) = if store.decision(source).is_some() {
                (source, brought(crate::domain::End::Source), target)
            } else {
                (target, brought(crate::domain::End::Target), source)
            };
            held.waiting[value.to_raw()].push((relation, kinds, other));
        }
        for (above, below, table) in store.steps() {
            held.above[below.to_raw()].push((above, table));
        }
        held
    }

    fn index(&self, item: Unresolved) -> usize {
        match item {
            Unresolved::Decision(vertex) => vertex.to_raw(),
            Unresolved::Constructor(vertex) => self.vertices + vertex.to_raw(),
            Unresolved::Rule(rule) => 2 * self.vertices + rule.to_raw(),
        }
    }

    fn item(&self, index: usize) -> Unresolved {
        if index < self.vertices {
            Unresolved::Decision(Vertex::from_raw(index))
        } else if index < 2 * self.vertices {
            Unresolved::Constructor(Vertex::from_raw(index - self.vertices))
        } else {
            Unresolved::Rule(RuleId::from_raw(index - 2 * self.vertices))
        }
    }

    /// Adds to `found` what keeps a kind of `wanted` pending at `at`, each
    /// with the relation it does so through. The relations that wait at `at` itself
    /// are counted only where `own` says so.
    fn keeps(
        &self,
        at: Vertex,
        wanted: Kinds,
        own: bool,
        found: &mut Vec<(Unresolved, Option<RelationId>)>,
    ) {
        let rules = self.roles[at.to_raw()].iter();
        found.extend(
            rules
                .filter(|&&(_, role)| meet(role, wanted))
                .map(|&(rule, _)| (Unresolved::Rule(rule), None)),
        );
        if own {
            let relations = self.waiting[at.to_raw()].iter();
            found.extend(
                relations
                    .filter(|&&(_, kinds, _)| meet(kinds, wanted))
                    .map(|&(relation, _, other)| (Unresolved::Decision(other), Some(relation))),
            );
        }
        for &(above, table) in &self.above[at.to_raw()] {
            let wanted_above = kinds_where(|kind| meet(table.gives(kind), wanted));
            if !wanted_above.is_empty() {
                self.keeps(above, wanted_above, true, found);
            }
        }
    }
}

/// A question a rule was asked with here: what was found for it, or nothing
/// where the answer was withheld.
type Looked<D> = (
    Ask<<D as crate::domain::Values>::Position>,
    Option<Found<<D as crate::domain::Values>::Constructor>>,
);

/// What the rules of the knot that is the component with this index say.
type OfKnot<D> = (usize, Vec<(RuleId, Said<D>)>);

/// What a rule of a knot says, asked with answers withheld.
enum Said<D>
where
    D: Domain,
{
    Fires(Vec<Record<D>>),
    Refused {
        origins: Vec<D::Origin>,
        refusal: D::Refusal,
    },
    /// A vertex an answer depends on was refused, or a shared constructor it
    /// asked for failed.
    Failed,
    Stuck(Vec<D::Origin>),
    /// It asked a question whose answer waits for this, outside the knot.
    Outside(Awaited),
}

/// The item that what `awaited` stands for is.
fn awaited_item<D>(store: &Store<D>, awaited: Awaited) -> Unresolved
where
    D: Domain,
{
    match awaited {
        Awaited::Decision(vertex) => {
            assert!(
                store.decision(vertex).is_none(),
                "the decision a rule awaits is not known"
            );
            Unresolved::Decision(store.named(vertex))
        }
        Awaited::Constructor(vertex) => {
            assert!(
                store.shared_constructor(vertex).is_none(),
                "the shared constructor a rule awaits is not known"
            );
            Unresolved::Constructor(store.class_of(vertex))
        }
    }
}

/// Asks `rule` what it does next, withholding the answers that wait for
/// what `within` says is in its knot.
fn say<D, F>(store: &mut Store<D>, domain: &D, rule: RuleId, within: F) -> Said<D>
where
    D: Domain,
    F: Fn(&Store<D>, Awaited) -> bool,
{
    let mut looked: Vec<Looked<D>> = Vec::new();
    loop {
        let next = {
            let mut known = store.known_answers(rule);
            known.extend(looked.iter().map(|(ask, found)| {
                let answer = match found {
                    Some(found) => store.as_answer(found),
                    None => Answer::Withheld,
                };
                (ask, answer)
            }));
            domain.poll(store.handed_over(rule), &known)
        };
        match next {
            Step::Ask(ask) => {
                let asked_before = looked.iter().any(|(asked, _)| *asked == ask)
                    || store.answered(rule).iter().any(|(asked, _)| *asked == ask);
                assert!(!asked_before, "a rule asks for a fact once");
                match store.look_up(domain, rule, &ask) {
                    Probed::Found(found) => looked.push((ask, Some(found))),
                    Probed::Failed => return Said::Failed,
                    Probed::Unknown(awaited) if within(store, awaited) => looked.push((ask, None)),
                    Probed::Unknown(awaited) => return Said::Outside(awaited),
                }
            }
            Step::Fire(records) => return Said::Fires(records),
            Step::Refuse { origins, refusal } => return Said::Refused { origins, refusal },
            Step::Stuck { origins } => {
                assert!(
                    looked.iter().any(|(_, found)| found.is_none()),
                    "a rule is stuck only when an answer was withheld"
                );
                return Said::Stuck(origins);
            }
        }
    }
}

/// Deals with every knot. Answers whether it changed anything.
///
/// # Panics
/// Something can go on.
pub fn resolve_knots<D>(store: &mut Store<D>, domain: &D, levels: &Levels) -> bool
where
    D: Domain,
{
    let held = Held::of(store);
    let total = 2 * held.vertices + store.rule_count();
    let mut present = vec![false; total];
    let mut waits: Vec<Wait> = Vec::new();
    let shares = kinds_where(|kind| some_shares::<D>(Kinds::only(kind)));

    for index in 0..held.vertices {
        let vertex = Vertex::from_raw(index);
        if store.named(vertex) == vertex && store.decision(vertex).is_none() {
            let from = Unresolved::Decision(vertex);
            present[held.index(from)] = true;
            let level = levels.at(vertex);
            for read in relations_read(store, vertex, level) {
                let live = store.life(read.relation) != Life::Dropped;
                if live && store.decision(read.other).is_none() {
                    waits.push((from, Unresolved::Decision(read.other), Some(read.relation)));
                }
            }
            let read = kinds_where(|kind| read_below::<D>(Kinds::only(kind), level));
            let mut keeping = Vec::new();
            held.keeps(vertex, read, false, &mut keeping);
            waits.extend(
                keeping
                    .into_iter()
                    .map(|(to, relation)| (from, to, relation)),
            );
        }
        if store.class_of(vertex) == vertex && store.shared_constructor(vertex).is_none() {
            let from = Unresolved::Constructor(vertex);
            present[held.index(from)] = true;
            let mut keeping = Vec::new();
            for member in store.class_members(vertex) {
                held.keeps(store.named(member), shares, false, &mut keeping);
            }
            waits.extend(
                keeping
                    .into_iter()
                    .map(|(to, relation)| (from, to, relation)),
            );
        }
    }
    for index in 0..store.rule_count() {
        let rule = RuleId::from_raw(index);
        match store.stage(rule) {
            Stage::Deferred => {}
            Stage::Firing => panic!("no rule is firing when nothing can go on"),
            Stage::Done | Stage::Failed => continue,
        }
        let from = Unresolved::Rule(rule);
        present[held.index(from)] = true;
        let awaited = store.awaits(rule);
        let awaited = awaited.expect("a deferred rule awaits something when nothing can go on");
        waits.push((from, awaited_item(store, awaited), None));
    }

    let mut waiting = vec![false; total];
    for &(from, to, _) in &waits {
        waiting[held.index(from)] = true;
        assert!(
            present[held.index(to)],
            "what is waited for is an undecided vertex, a class that is not closed, or a deferred rule"
        );
    }
    assert!(
        present
            .iter()
            .zip(&waiting)
            .all(|(&present, &waiting)| !present || waiting),
        "everything waits for something when nothing can go on"
    );

    loop {
        let arrows: Vec<Arrow> = waits
            .iter()
            .map(|&(from, to, _)| Arrow {
                from: held.index(from),
                to: held.index(to),
                marks: Marks::only(0),
            })
            .collect();
        let found = components(total, &arrows);
        let mut component_of = vec![usize::MAX; total];
        for (at, component) in found.iter().enumerate() {
            for &member in &component.members {
                component_of[member] = at;
            }
        }
        let mut waits_outside = vec![false; found.len()];
        for arrow in &arrows {
            if component_of[arrow.from] != component_of[arrow.to] {
                waits_outside[component_of[arrow.from]] = true;
            }
        }

        // What the rules of each knot say.
        let mut said: Vec<OfKnot<D>> = Vec::new();
        let mut found_more = false;
        for (at, component) in found.iter().enumerate() {
            if component.inside.is_none() || waits_outside[at] {
                continue;
            }
            let mut of_knot = Vec::new();
            for &member in &component.members {
                let Unresolved::Rule(rule) = held.item(member) else {
                    continue;
                };
                let within = |store: &Store<D>, awaited: Awaited| {
                    component_of[held.index(awaited_item(store, awaited))] == at
                };
                let says = say(store, domain, rule, within);
                if store.vertex_count() != held.vertices {
                    // Asking made a part: something can go on.
                    return true;
                }
                match says {
                    Said::Outside(awaited) => {
                        waits.push((Unresolved::Rule(rule), awaited_item(store, awaited), None));
                        found_more = true;
                    }
                    says => of_knot.push((rule, says)),
                }
            }
            said.push((at, of_knot));
        }
        if found_more {
            continue;
        }

        let changed = !said.is_empty();
        for (at, of_knot) in said {
            let goes_on = of_knot
                .iter()
                .any(|(_, says)| !matches!(says, Said::Stuck(_)));
            if goes_on {
                for (rule, says) in of_knot {
                    match says {
                        Said::Fires(records) => store.fire_rule(domain, rule, records),
                        Said::Refused { origins, refusal } => {
                            store.meet_refusal(origins, Cause::Domain(refusal));
                            store.fail_rule(rule);
                        }
                        Said::Failed => store.fail_rule(rule),
                        Said::Stuck(_) => {}
                        Said::Outside(_) => {
                            unreachable!("a knot whose rule waits outside is not dealt with")
                        }
                    }
                }
                continue;
            }
            let inside = |item: Unresolved| component_of[held.index(item)] == at;
            let mut through: Vec<RelationId> = waits
                .iter()
                .filter(|&&(from, to, _)| inside(from) && inside(to))
                .filter_map(|&(_, _, relation)| relation)
                .collect();
            through.sort_unstable_by_key(|relation| relation.to_raw());
            through.dedup();
            let mut origins: Vec<D::Origin> = through
                .into_iter()
                .map(|relation| store.relation(relation).origin)
                .collect();
            for (_, says) in of_knot {
                let Said::Stuck(of_rule) = says else {
                    unreachable!("every rule of a knot that is refused is stuck");
                };
                origins.extend(of_rule);
            }
            store.meet_refusal(origins, Cause::Deadlock);
            for &member in &found[at].members {
                match held.item(member) {
                    Unresolved::Decision(vertex) => {
                        store.record_refused(vertex);
                    }
                    Unresolved::Constructor(class) => store.close_class(class, Closed::Failed),
                    Unresolved::Rule(rule) => store.fail_rule(rule),
                }
            }
        }
        return changed;
    }
}

#[cfg(test)]
mod tests {
    use super::resolve_knots;
    use crate::graph::rule::Stage;
    use crate::graph::store::{Cause, Decision, Life, Shared, Store, Vertex, Waiter};
    use crate::graph::toy::{CAST, Cast, Choose, First, Flow, LOWER, Pick, Toy, UPPER, Value};
    use crate::solve::classes::close_classes;
    use crate::solve::judge::judge_and_record_vertex;
    use crate::solve::poll::{Polled, poll_rule};
    use crate::solve::ready::Levels;
    use crate::solve::rings::resolve_rings;
    use crate::structure::pending::Kinds;
    use acvus_utils::LocalIdOps;

    /// Goes on until nothing can go on.
    fn go_on(store: &mut Store<Toy>, levels: &mut Levels) {
        loop {
            let mut changed = false;
            for waiter in store.take_woken() {
                let Waiter::Rule(rule) = waiter else {
                    panic!("only rules are woken");
                };
                let polled = poll_rule(store, &Toy, rule);
                changed |= !matches!(polled, Polled::NotDeferred | Polled::Waiting);
            }
            for relation in store.take_sames() {
                let (left, right) = store.ends(relation);
                let open = store.decision(left).is_none() && store.decision(right).is_none();
                if open && store.life(relation) == Life::Recorded {
                    changed |= store.merge_vertices(left, right).is_some();
                }
            }
            changed |= resolve_rings(store, levels);
            for index in 0..store.vertex_count() {
                let vertex = Vertex::from_raw(index);
                if store.named(vertex) == vertex && store.decision(vertex).is_none() {
                    let before = levels.at(vertex);
                    changed |= judge_and_record_vertex(store, &Toy, levels, vertex);
                    changed |= store.decision(vertex).is_none() && levels.at(vertex) != before;
                }
            }
            changed |= close_classes(store);
            if !changed {
                return;
            }
        }
    }

    /// Goes on, dealing with knots, until there is nothing left to do.
    fn solve(store: &mut Store<Toy>, levels: &mut Levels) {
        loop {
            go_on(store, levels);
            if !resolve_knots(store, &Toy, levels) {
                return;
            }
        }
    }

    fn taken(store: &Store<Toy>, vertex: Vertex) -> Option<Value> {
        match store.decision(vertex)? {
            Decision::Value(entry) => Some(*store.value(entry)),
            Decision::Refused => None,
        }
    }

    #[test]
    fn with_nothing_left_nothing_is_done() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let open = store.add_vertex(0);
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        store.relate(&Toy, number, Flow, open, 0);
        go_on(&mut store, &mut levels);
        assert!(!resolve_knots(&mut store, &Toy, &levels));
        assert_eq!(taken(&store, open), Some(Value::Number));
    }

    #[test]
    fn a_vertex_that_waits_for_itself_is_refused_with_the_relation_it_waits_through() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let vertex = store.add_vertex(0);
        store.relate(&Toy, vertex, Cast, vertex, 4);
        go_on(&mut store, &mut levels);
        assert_eq!(store.decision(vertex), None);
        assert!(resolve_knots(&mut store, &Toy, &levels));
        assert_eq!(store.decision(vertex), Some(Decision::Refused));
        let met = store.take_refusals();
        let [refused] = met.as_slice() else {
            panic!("one refusal is met for the knot");
        };
        assert_eq!(refused.origins, [4]);
        assert_eq!(refused.cause, Cause::Deadlock);
        go_on(&mut store, &mut levels);
        assert!(!resolve_knots(&mut store, &Toy, &levels));
    }

    #[test]
    fn what_waits_for_a_knot_fails_with_it_without_a_refusal_of_its_own() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        // Two vertices that wait for each other, one through a relation that
        // does not make them one; and a third that waits for the first.
        let (first, second, behind) = (
            store.add_vertex(0),
            store.add_vertex(0),
            store.add_vertex(0),
        );
        store.relate(&Toy, first, Cast, second, 1);
        store.relate(&Toy, second, Flow, first, 2);
        store.relate(&Toy, first, Flow, behind, 3);
        solve(&mut store, &mut levels);
        for vertex in [first, second, behind] {
            assert_eq!(store.decision(vertex), Some(Decision::Refused));
        }
        let met = store.take_refusals();
        let [refused] = met.as_slice() else {
            panic!("one refusal is met for the knot");
        };
        assert_eq!(refused.origins, [1, 2]);
        assert_eq!(refused.cause, Cause::Deadlock);
    }

    #[test]
    fn a_rule_and_the_constructor_it_would_give_wait_for_each_other_and_are_refused() {
        // Once with the class kept under the vertex the rule records at,
        // and once with it kept under a third vertex.
        for with_third in [false, true] {
            let mut store = Store::<Toy>::new();
            let mut levels = Levels::new();
            // The rule reads the constructor of what its own result goes into.
            let (read, result) = (store.add_vertex(0), store.add_vertex(0));
            store.relate(&Toy, result, Flow, read, 1);
            if with_third {
                let third = store.add_vertex(0);
                store.relate(&Toy, third, Flow, read, 2);
                assert_eq!(store.class_of(read), third);
            } else {
                assert_eq!(store.class_of(read), result);
            }
            let roles = vec![(read, Kinds::NONE), (result, LOWER.with(CAST))];
            let rule = store.defer_rule(Choose(7), roles);
            solve(&mut store, &mut levels);
            assert_eq!(store.stage(rule), Stage::Failed);
            assert_eq!(store.shared_constructor(read), Some(&Shared::Failed));
            let met = store.take_refusals();
            let [refused] = met.as_slice() else {
                panic!("one refusal is met for the knot");
            };
            // The vertices are behind the knot, not of it: the labelled relations
            // between them are not among the origins.
            assert_eq!(refused.origins, [7]);
            assert_eq!(refused.cause, Cause::Deadlock);
            for vertex in [read, result] {
                assert_eq!(store.decision(vertex), Some(Decision::Refused));
            }
        }
    }

    #[test]
    fn a_vertex_does_not_wait_for_a_rule_that_can_bring_it_only_what_it_does_not_read_yet() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        // The vertex waits for itself. The rule waits for the vertex,
        // and could bring it only what it would read at a later level.
        let (vertex, recorded) = (store.add_vertex(0), store.add_vertex(0));
        store.relate(&Toy, vertex, Cast, vertex, 4);
        let rule = store.defer_rule(First(9), vec![(vertex, UPPER), (recorded, LOWER)]);
        solve(&mut store, &mut levels);
        // The knot is the vertex alone; the rule is behind it and fails
        // with it.
        let met = store.take_refusals();
        let [refused] = met.as_slice() else {
            panic!("one refusal is met for the knot");
        };
        assert_eq!(refused.origins, [4]);
        assert_eq!(refused.cause, Cause::Deadlock);
        assert_eq!(store.stage(rule), Stage::Failed);
        for open in [vertex, recorded] {
            assert_eq!(store.decision(open), Some(Decision::Refused));
        }
    }

    #[test]
    fn a_rule_that_can_go_on_without_the_answer_it_awaits_fires() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (read, result) = (store.add_vertex(0), store.add_vertex(0));
        let number = store.add_valued_vertex(&Toy, Value::Number, Vec::new());
        store.relate(&Toy, result, Flow, read, 1);
        let roles = vec![(read, Kinds::NONE), (result, LOWER), (number, Kinds::NONE)];
        let rule = store.defer_rule(Pick(7), roles);
        go_on(&mut store, &mut levels);
        assert_eq!(store.stage(rule), Stage::Deferred);
        // The third operand is a number: one way is left.
        assert!(resolve_knots(&mut store, &Toy, &levels));
        assert_eq!(store.stage(rule), Stage::Done);
        solve(&mut store, &mut levels);
        assert_eq!(taken(&store, result), Some(Value::Number));
        assert_eq!(taken(&store, read), Some(Value::Number));
        assert!(store.take_refusals().is_empty());
    }

    #[test]
    fn a_rule_that_is_left_no_way_is_refused_and_not_its_knot() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (read, result) = (store.add_vertex(0), store.add_vertex(0));
        let boxed = store.add_valued_vertex(&Toy, Value::Boxed, Vec::new());
        store.relate(&Toy, result, Flow, read, 1);
        let roles = vec![(read, Kinds::NONE), (result, LOWER), (boxed, Kinds::NONE)];
        let rule = store.defer_rule(Pick(7), roles);
        solve(&mut store, &mut levels);
        assert_eq!(store.stage(rule), Stage::Failed);
        let met = store.take_refusals();
        let [refused] = met.as_slice() else {
            panic!("one refusal is met");
        };
        assert_eq!(refused.origins, [7]);
        let refusal = "there is no way to pick".to_string();
        assert_eq!(refused.cause, Cause::Domain(refusal));
    }

    #[test]
    fn a_rule_from_which_both_answers_are_withheld_is_stuck_and_its_knot_refused() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let (read, result) = (store.add_vertex(0), store.add_vertex(0));
        store.relate(&Toy, result, Flow, read, 1);
        let roles = vec![(read, Kinds::NONE), (result, LOWER), (read, Kinds::NONE)];
        let rule = store.defer_rule(Pick(7), roles);
        solve(&mut store, &mut levels);
        assert_eq!(store.stage(rule), Stage::Failed);
        let met = store.take_refusals();
        let [refused] = met.as_slice() else {
            panic!("one refusal is met");
        };
        assert_eq!(refused.origins, [7]);
        assert_eq!(refused.cause, Cause::Deadlock);
    }

    #[test]
    fn a_knot_whose_rule_asks_about_another_knot_waits_for_that_one() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        // The second knot: a rule and the constructor it would give.
        let (other_read, other_result) = (store.add_vertex(0), store.add_vertex(0));
        store.relate(&Toy, other_result, Flow, other_read, 1);
        let roles = vec![(other_read, Kinds::NONE), (other_result, LOWER.with(CAST))];
        let other = store.defer_rule(Choose(8), roles);
        // The first knot: its rule, asked without its first answer, asks
        // for the constructor the second knot would give.
        let (read, result) = (store.add_vertex(0), store.add_vertex(0));
        store.relate(&Toy, result, Flow, read, 2);
        let roles = vec![
            (read, Kinds::NONE),
            (result, LOWER),
            (other_read, Kinds::NONE),
        ];
        let rule = store.defer_rule(Pick(7), roles);
        go_on(&mut store, &mut levels);
        // Only the second knot is dealt with: the first waits for it.
        assert!(resolve_knots(&mut store, &Toy, &levels));
        assert_eq!(store.stage(other), Stage::Failed);
        assert_eq!(store.stage(rule), Stage::Deferred);
        let met = store.take_refusals();
        let [refused] = met.as_slice() else {
            panic!("one refusal is met for the second knot");
        };
        assert_eq!(refused.origins, [8]);
        // The first rule then meets the constructor that failed, and fails
        // with it: no second refusal.
        solve(&mut store, &mut levels);
        assert_eq!(store.stage(rule), Stage::Failed);
        assert!(store.take_refusals().is_empty());
        for vertex in [read, result, other_read, other_result] {
            assert_eq!(store.decision(vertex), Some(Decision::Refused));
        }
    }

    #[test]
    #[should_panic(expected = "everything waits for something when nothing can go on")]
    fn it_is_not_called_while_a_vertex_can_be_decided() {
        let mut store = Store::<Toy>::new();
        let levels = Levels::new();
        store.add_vertex(0);
        resolve_knots(&mut store, &Toy, &levels);
    }

    #[test]
    #[should_panic(expected = "a deferred rule awaits something when nothing can go on")]
    fn it_is_not_called_while_a_rule_is_yet_to_be_asked() {
        let mut store = Store::<Toy>::new();
        let mut levels = Levels::new();
        let vertex = store.add_vertex(0);
        store.relate(&Toy, vertex, Cast, vertex, 0);
        go_on(&mut store, &mut levels);
        store.defer_rule(Choose(7), vec![(vertex, Kinds::NONE)]);
        resolve_knots(&mut store, &Toy, &levels);
    }
}

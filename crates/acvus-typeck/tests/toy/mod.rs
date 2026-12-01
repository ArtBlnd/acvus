//! A small type system to drive the solver with: integers, strings, the unit
//! type, references, vectors and functions; generic functions with bounds;
//! and the conversions of a call.
//!
//! It is no more than the programs that are solved with it need.

use std::collections::HashSet;

use acvus_typeck::{
    ClassId, Decided, Generalized, Held, Instantiated, Node, Read, Same, Solver, Stage, TypeModel,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    U8,
    I32,
    Str,
    Unit,
    /// `&T`.
    Ref,
    /// `&mut T`, which is handed to whatever takes a `&T`.
    RefMut,
    Vec,
    /// A function: its parameters, and last what it returns.
    Fn,
    /// Types that are not one type, or a bound that does not hold.
    Fail,
}

impl Ty {
    fn is_reference(self) -> bool {
        matches!(self, Ty::Ref | Ty::RefMut)
    }
}

/// What a generic parameter is required to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    /// The types that are added: the integers.
    Add,
    /// The one type that is seen as a `u8`: `u8`.
    AsU8,
}

impl Bound {
    /// The types the bound holds of.
    fn holds_of(self) -> &'static [Ty] {
        match self {
            Bound::Add => &[Ty::U8, Ty::I32],
            Bound::AsU8 => &[Ty::U8],
        }
    }
}

/// What is known of something that has no value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    /// Nothing: a hole.
    Any,
    /// It is an integer literal: one of the integer types, and `i32` when
    /// nothing says which.
    Integer,
    /// It is a parameter of the function it is written in, with the bound
    /// it is declared with.
    Parameter(Option<Bound>),
}

/// What a class is instantiated from: the class, and what is required of
/// the parameters its type reaches, where it is a function. At each use, a
/// class of the function that has no type is a class that is at the use.
pub struct Signature {
    pub class: ClassId,
    pub bounds: Vec<(Bound, ClassId)>,
}

/// One use of the signatures below a class, as far as it has been made.
#[derive(Default)]
pub struct Instance {
    /// Each class of the called function's type that has no type, with the
    /// class that it is at this use.
    met: Vec<(ClassId, ClassId)>,
    /// Whether the bounds of the function have been taken, each of what its
    /// parameter is at this use.
    are_bounds_taken: bool,
    /// Whether what the call returns has been said.
    is_return_said: bool,
    /// The arguments that have been handed over.
    handed: Vec<usize>,
    /// The classes below that have been made one with the class, or have
    /// been converted to it.
    flowed: Vec<ClassId>,
    /// The bounds that are still to hold, each of a class of this use.
    bounds: Vec<(Bound, ClassId)>,
}

/// What holds of one class.
pub enum WhereClause {
    /// Nothing but that it is one class.
    Same,
    /// It is this constructor, of these parts.
    Is(Ty, Vec<ClassId>),
}

pub struct Toy;

impl TypeModel for Toy {
    type Domain = Domain;
    type Quotient = Ty;
    type Signature = Signature;
    type Instance = Instance;
    type WhereClause = WhereClause;
    type Context = ();

    /// The ids of a class are one type when everything they are, and what
    /// is said to hold of the class, is one constructor of as many parts;
    /// an integer literal among them is an integer type. A class of nothing
    /// but an integer literal is an `i32` at the fixpoint.
    fn decide<'g, N, R>(
        nodes: N,
        where_clause: Option<WhereClause>,
        _: &mut R,
        stage: Stage,
        (): &mut (),
    ) -> Option<Decided<Ty>>
    where
        N: Iterator<Item = Held<'g, Toy>>,
        R: Read<'g, Toy>,
    {
        let mut is_integer = false;
        let mut found: Option<(Ty, Vec<Vec<ClassId>>)> = None;
        let mut agrees = true;
        let mut take = |ty: Ty, parts: &[ClassId]| match &mut found {
            None => found = Some((ty, parts.iter().map(|part| vec![*part]).collect())),
            Some((other, places)) if *other == ty && places.len() == parts.len() => {
                for (place, part) in places.iter_mut().zip(parts) {
                    place.push(*part);
                }
            }
            Some(_) => agrees = false,
        };
        for Held { node, parts } in nodes {
            match node {
                Node::Value(ty) => take(*ty, parts),
                Node::Domain(Domain::Integer) => is_integer = true,
                Node::Domain(Domain::Any | Domain::Parameter(_)) => {}
            }
        }
        if let Some(WhereClause::Is(ty, parts)) = &where_clause {
            take(*ty, parts);
        }
        let (ty, places) = match found {
            Some(found) => found,
            None if is_integer && stage == Stage::Fixpoint => (Ty::I32, Vec::new()),
            None => return None,
        };
        if !agrees || ty == Ty::Fail || is_integer && !matches!(ty, Ty::U8 | Ty::I32) {
            return Some(Decided {
                quotient: Ty::Fail,
                parts: Vec::new(),
            });
        }
        Some(Decided {
            quotient: ty,
            parts: places.into_iter().filter_map(Same::of).collect(),
        })
    }

    /// A class that classes are below is one of two things.
    ///
    /// **A call.** The class below is a function, and the class is how it is
    /// called: a function of what it is given at each place, returning the
    /// result. No class is made for a use: a class of the function's type
    /// that has no type is, at this use, the class it is met with, so two
    /// uses share nothing and the function is left as it was. What the call
    /// returns is what the function returns there; what it is given at each
    /// place is handed to the parameter there; and each bound is to hold of
    /// what its parameter is there.
    ///
    /// **A flow.** The classes below are values that flow into the class:
    /// an argument, into what a call is given at its place. They are one
    /// type with it, except that a `&mut` and a `&` flow together into a
    /// `&` to the one thing both refer to.
    fn instantiate<'g, S, R>(
        mut instance: Instance,
        signatures: S,
        read: &mut R,
        stage: Stage,
        (): &mut (),
    ) -> Instantiated<Toy>
    where
        S: Iterator<Item = (ClassId, &'g Signature)>,
        R: Read<'g, Toy>,
    {
        let me = read.class();
        let mut where_clauses = Vec::new();
        let mut waits = false;
        let mut flows = Vec::new();
        for (_, signature) in signatures {
            let below = signature.class;
            let Some((Ty::Fn, function)) = quotient(read, below) else {
                flows.push(below);
                continue;
            };

            // The call: what is handed over, and what comes back.
            let Some((Ty::Fn, call)) = quotient(read, me) else {
                waits = true;
                continue;
            };
            let (Some((result, arguments)), Some((returned, parameters))) =
                (call.split_last(), function.split_last())
            else {
                unreachable!("a function returns something");
            };
            if arguments.len() != parameters.len() {
                where_clauses.push((me.into(), WhereClause::Is(Ty::Fail, Vec::new())));
                continue;
            }
            for (place, (argument, parameter)) in arguments.iter().zip(parameters).enumerate() {
                if instance.handed.contains(&place) {
                    continue;
                }
                let Some((taken, given)) = hand_over(read, *argument, *parameter) else {
                    waits = true;
                    continue;
                };
                if is_at(read, &mut instance.met, taken, given, &mut where_clauses) {
                    instance.handed.push(place);
                } else {
                    waits = true;
                }
            }
            if !instance.is_return_said {
                instance.is_return_said = is_at(
                    read,
                    &mut instance.met,
                    *returned,
                    *result,
                    &mut where_clauses,
                );
                waits |= !instance.is_return_said;
            }
            if !instance.are_bounds_taken {
                let mut taken = Vec::with_capacity(signature.bounds.len());
                for (bound, parameter) in &signature.bounds {
                    let class = read.find(*parameter);
                    let met = instance.met.iter().find(|(of, _)| *of == class);
                    taken.extend(met.map(|(_, at_use)| (*bound, *at_use)));
                }
                if taken.len() == signature.bounds.len() {
                    instance.bounds.extend(taken);
                    instance.are_bounds_taken = true;
                } else {
                    waits = true;
                }
            }
        }

        flows.retain(|below| !instance.flowed.contains(below));
        if !flows.is_empty() {
            match flow(read, me, &flows, stage) {
                Flow::Said(said) => {
                    where_clauses.extend(said);
                    instance.flowed.extend(flows);
                }
                Flow::Waits => waits = true,
            }
        }

        // A bound holds of a type or it does not. Of a class that has no
        // value, a bound that holds of one type alone says which it is; of a
        // parameter of the function this is written in, it is not this use's
        // to say: it is kept, and is asked of each use of the function.
        instance
            .bounds
            .retain(|(bound, class)| match quotient(read, *class) {
                Some((ty, _)) => {
                    if !bound.holds_of().contains(&ty) {
                        let failed = WhereClause::Is(Ty::Fail, Vec::new());
                        where_clauses.push(((*class).into(), failed));
                    }
                    false
                }
                None if is_parameter(read, *class) => true,
                None => match bound.holds_of() {
                    [only] => {
                        let is = WhereClause::Is(*only, Vec::new());
                        where_clauses.push(((*class).into(), is));
                        false
                    }
                    _ => true,
                },
            });

        let mut still_asked = instance.bounds.iter();
        let is_one_still_asked = still_asked.any(|(_, class)| !is_parameter(read, *class));
        if waits || is_one_still_asked {
            Instantiated::Pending {
                so_far: instance,
                where_clauses,
            }
        } else {
            Instantiated::Ready {
                so_far: instance,
                where_clauses,
            }
        }
    }

    /// A function is generalized over the parameters its type reaches, with
    /// the bounds they are declared with and the bounds that the uses in its
    /// body keep of them: those are with its instances. Anything else is
    /// only itself.
    fn generalize<'g, I, A, R>(
        _so_far: Signature,
        instances: I,
        _: A,
        read: &mut R,
        _stage: Stage,
        (): &mut (),
    ) -> Generalized<Signature>
    where
        I: Iterator<Item = &'g Instance>,
        A: Iterator<Item = ClassId>,
        R: Read<'g, Toy>,
    {
        let class = read.class();
        let kept: Vec<(Bound, ClassId)> = instances
            .flat_map(|instance| instance.bounds.iter().copied())
            .collect();
        let Some((Ty::Fn, function)) = quotient(read, class) else {
            let bounds = Vec::new();
            return Generalized::Ready(Signature { class, bounds });
        };
        let mut bounds = Vec::new();
        for reached in reach(read, function) {
            let declared = read.nodes(reached).find_map(|held| match held.node {
                Node::Domain(Domain::Parameter(bound)) => Some(*bound),
                _ => None,
            });
            let Some(declared) = declared else {
                continue;
            };
            bounds.extend(declared.map(|bound| (bound, reached)));
            for (bound, of) in &kept {
                if read.find(*of) == reached {
                    bounds.push((*bound, reached));
                }
            }
        }
        Generalized::Ready(Signature { class, bounds })
    }
}

/// Says that `at_use`, a class that is at a use, is what `of`, a class of the
/// function's type, is there. Whether it could be said: it cannot while a
/// part of `of` is a type no class at the use is yet.
///
/// A class of the function that has no type is `at_use` itself, the first
/// time it is met; met again, the two it was met with are one class.
/// Anything else is the type it is: `at_use` is that type, of what its parts
/// are at the use.
fn is_at<'g, R>(
    read: &mut R,
    met: &mut Vec<(ClassId, ClassId)>,
    of: ClassId,
    at_use: ClassId,
    said: &mut Vec<(Same, WhereClause)>,
) -> bool
where
    R: Read<'g, Toy>,
{
    let class = read.find(of);
    let Some((ty, parts)) = quotient(read, class) else {
        match met.iter().find(|(before, _)| *before == class) {
            Some((_, before)) => {
                let same = Same {
                    first: *before,
                    rest: vec![at_use],
                };
                said.push((same, WhereClause::Same));
            }
            None => met.push((class, at_use)),
        }
        return true;
    };
    if let Some((given, given_parts)) = quotient(read, at_use)
        && given == ty
        && given_parts.len() == parts.len()
    {
        let mut is_said = true;
        for (part, given) in parts.iter().zip(given_parts) {
            is_said &= is_at(read, met, *part, *given, said);
        }
        return is_said;
    }
    let mut parts_at_use = Vec::with_capacity(parts.len());
    for part in parts {
        let part = read.find(*part);
        let is_one_everywhere = reach(read, &[part])
            .into_iter()
            .all(|reached| quotient(read, reached).is_some());
        let found = met.iter().find(|(of, _)| *of == part);
        match (is_one_everywhere, found) {
            (true, _) => parts_at_use.push(part),
            (false, Some((_, at_use))) => parts_at_use.push(*at_use),
            (false, None) => return false,
        }
    }
    said.push((at_use.into(), WhereClause::Is(ty, parts_at_use)));
    true
}

/// The quotient of the class of `id`: its constructor and its parts.
fn quotient<'g, R>(read: &mut R, id: ClassId) -> Option<(Ty, &'g [ClassId])>
where
    R: Read<'g, Toy>,
{
    read.quotient(id).map(|(ty, parts)| (*ty, parts))
}

/// Whether the class of `id` is a parameter of the function it is written
/// in.
fn is_parameter<'g, R>(read: &mut R, id: ClassId) -> bool
where
    R: Read<'g, Toy>,
{
    read.nodes(id)
        .any(|held| matches!(held.node, Node::Domain(Domain::Parameter(_))))
}

/// The classes `from` and their parts reach, all the way in: each once, by
/// its name, in the order they are come to.
fn reach<'g, R>(read: &mut R, from: &[ClassId]) -> Vec<ClassId>
where
    R: Read<'g, Toy>,
{
    let mut reached = Vec::new();
    let mut seen = HashSet::new();
    let mut to_go_into: Vec<ClassId> = from.iter().rev().copied().collect();
    while let Some(id) = to_go_into.pop() {
        let class = read.find(id);
        if !seen.insert(class) {
            continue;
        }
        reached.push(class);
        if let Some((_, parts)) = quotient(read, class) {
            to_go_into.extend(parts.iter().rev());
        }
    }
    reached
}

/// What a class is at its head, as far as a conversion looks.
enum Head {
    /// A reference to this.
    Reference(ClassId),
    /// Something that is not a reference.
    Plain,
}

/// The head of the class of `id`, if it is known: it has its value, or it
/// is a parameter, which is no reference.
fn head<'g, R>(read: &mut R, id: ClassId) -> Option<Head>
where
    R: Read<'g, Toy>,
{
    match quotient(read, id) {
        Some((ty, [to])) if ty.is_reference() => Some(Head::Reference(*to)),
        Some(_) => Some(Head::Plain),
        None if is_parameter(read, id) => Some(Head::Plain),
        None => None,
    }
}

/// The class of the function's type and the class at the use that are one
/// type when `argument` is handed to `parameter`; `None` while that cannot be
/// told.
///
/// A parameter that is a `&` to something takes a reference to it, however
/// many references deep where what it refers to is no reference itself; and
/// takes what is no reference by referring to it. Which of the two it is
/// cannot be told while the head of the argument is not known. Any other
/// parameter is the argument.
fn hand_over<'g, R>(
    read: &mut R,
    argument: ClassId,
    parameter: ClassId,
) -> Option<(ClassId, ClassId)>
where
    R: Read<'g, Toy>,
{
    let Some((Ty::Ref, [to])) = quotient(read, parameter) else {
        return Some((parameter, argument));
    };
    let is_plain = matches!(quotient(read, *to), Some((ty, _)) if !ty.is_reference());
    let mut referred = match head(read, argument)? {
        Head::Reference(to) => to,
        Head::Plain => argument,
    };
    while is_plain && let Head::Reference(to) = head(read, referred)? {
        referred = to;
    }
    Some((*to, referred))
}

/// What a flow into a class comes to.
enum Flow {
    /// What holds, of which classes.
    Said(Vec<(Same, WhereClause)>),
    /// It cannot be told yet.
    Waits,
}

/// The classes `below` flow into the class `me`.
///
/// Into a class that is a `&`, a reference flows by referring to the same
/// thing. Into a class that has no value, a `&mut` and a `&` flow together
/// as a `&` to the one thing both refer to.
/// Anything else is one type with the class, or fails to be.
fn flow<'g, R>(read: &mut R, me: ClassId, below: &[ClassId], stage: Stage) -> Flow
where
    R: Read<'g, Toy>,
{
    let all_same = |me: ClassId| {
        let same = Same {
            first: me,
            rest: below.to_vec(),
        };
        Flow::Said(vec![(same, WhereClause::Same)])
    };
    match quotient(read, me) {
        Some((Ty::Ref, [to])) => {
            let mut referred = Vec::new();
            for lower in below {
                match head(read, *lower) {
                    Some(Head::Reference(to)) => referred.push(to),
                    Some(Head::Plain) => return all_same(me),
                    None => return Flow::Waits,
                }
            }
            let same = Same {
                first: *to,
                rest: referred,
            };
            Flow::Said(vec![(same, WhereClause::Same)])
        }
        Some(_) => all_same(me),
        None => {
            let mut heads = Vec::new();
            for lower in below {
                match quotient(read, *lower) {
                    Some(head) => heads.push(head),
                    None if stage == Stage::Infer => return Flow::Waits,
                    None => return all_same(me),
                }
            }
            let are_references = heads.iter().all(|(ty, _)| ty.is_reference());
            let is_shared = heads.iter().any(|(ty, _)| *ty == Ty::Ref);
            let is_unique = heads.iter().any(|(ty, _)| *ty == Ty::RefMut);
            if !(are_references && is_shared && is_unique) {
                return all_same(me);
            }
            let mut referred = heads.iter().flat_map(|(_, parts)| parts.iter().copied());
            let Some(to) = referred.next() else {
                return all_same(me);
            };
            let same = Same {
                first: to,
                rest: referred.collect(),
            };
            Flow::Said(vec![
                (same, WhereClause::Same),
                (me.into(), WhereClause::Is(Ty::Ref, vec![to])),
            ])
        }
    }
}

// Building a graph.

fn attach_signature(solver: &mut Solver<Toy>, id: ClassId) -> ClassId {
    solver.signature(
        id,
        Signature {
            class: id,
            bounds: Vec::new(),
        },
    );
    id
}

pub fn ty(solver: &mut Solver<Toy>, value: Ty, parts: &[ClassId]) -> ClassId {
    let id = solver.value(value, parts.to_vec());
    attach_signature(solver, id)
}

pub fn hole(solver: &mut Solver<Toy>) -> ClassId {
    let id = solver.domain(Domain::Any);
    attach_signature(solver, id)
}

/// A parameter of a function, with the bound it is declared with.
pub fn parameter(solver: &mut Solver<Toy>, bound: Option<Bound>) -> ClassId {
    let id = solver.domain(Domain::Parameter(bound));
    attach_signature(solver, id)
}

pub fn function(solver: &mut Solver<Toy>, parameters: &[ClassId], returned: ClassId) -> ClassId {
    let parts = [parameters, &[returned]].concat();
    let id = solver.value(Ty::Fn, parts);
    attach_signature(solver, id)
}

/// A call of `function` with `arguments`, as a program is lowered: what it
/// returns.
///
/// The call is the function type `function` is used at: a function of what
/// it is given at each place, a class of its own, returning the result.
/// `function` is below it, and each argument is below what the call is given
/// at its place: it flows into it.
pub fn call(solver: &mut Solver<Toy>, function: ClassId, arguments: &[ClassId]) -> ClassId {
    let mut given = Vec::with_capacity(arguments.len());
    for argument in arguments {
        let at_place = hole(solver);
        solver.instance(at_place, Instance::default());
        solver.flow(*argument, at_place);
        given.push(at_place);
    }
    let result = hole(solver);
    let called_as = self::function(solver, &given, result);
    solver.instance(called_as, Instance::default());
    solver.flow(function, called_as);
    result
}

/// Something that every one of `from` flows into.
pub fn above(solver: &mut Solver<Toy>, from: &[ClassId]) -> ClassId {
    let to = hole(solver);
    solver.instance(to, Instance::default());
    for from in from {
        solver.flow(*from, to);
    }
    to
}

// Reading a solved graph.

pub fn value(solver: &mut Solver<Toy>, id: ClassId) -> Option<Ty> {
    solver.quotient(id).map(|(ty, _)| *ty)
}

/// The part of `id` at `place`, whose class has its quotient.
pub fn part(solver: &mut Solver<Toy>, id: ClassId, place: usize) -> ClassId {
    let (_, parts) = solver.quotient(id).expect("the class has its quotient");
    parts[place]
}

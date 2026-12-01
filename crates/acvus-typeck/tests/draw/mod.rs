//! Drawing graphs of the Acvus type system by hand, and reading them.

#![allow(dead_code)]

use acvus_typeck::type_model::{
    Axiom, BrandId, Constructor, Context, Demand, Exact, Generalize, Indexed, Instantiate,
    IntRange, Mapping, Mutability, Refusal, Scalar, ScopeId, TypeDomain, Types,
};
use acvus_typeck::{ClassId, Solver};

pub fn solve(solver: &mut Solver<Types>) {
    solver.solve(&mut Context::default());
}

/// A place of `scope`: something nothing says the type of, held to the scope
/// it is written in.
pub fn place(solver: &mut Solver<Types>, scope: ScopeId) -> ClassId {
    let place = hole(solver);
    let instance = hole(solver);
    solver.instance(
        instance,
        Instantiate::Query {
            demands: vec![Mapping::Scope { place, scope }],
        },
    );
    place
}

/// `!`, where what is written never comes to be a value.
pub fn never(solver: &mut Solver<Types>) -> ClassId {
    solver.value(Constructor::Never.into(), Vec::new())
}

/// A brand, as a type that is made where it is written.
pub fn brand(solver: &mut Solver<Types>, brand: BrandId) -> ClassId {
    solver.value(Exact::Brand(brand).into(), Vec::new())
}

pub fn scalar(solver: &mut Solver<Types>, scalar: Scalar) -> ClassId {
    solver.value(Exact::Scalar(scalar).into(), Vec::new())
}

pub fn reference(solver: &mut Solver<Types>, mutability: Mutability, target: ClassId) -> ClassId {
    solver.value(Indexed::Ref(mutability).into(), vec![target])
}

/// `end` under the references of `stack`, the outermost first: the id of
/// each reference, in that order.
pub fn references(solver: &mut Solver<Types>, stack: &[Mutability], end: ClassId) -> Vec<ClassId> {
    let mut ids = Vec::with_capacity(stack.len());
    let mut class = end;
    for mutability in stack.iter().rev() {
        class = reference(solver, *mutability, class);
        ids.push(class);
    }
    ids.reverse();
    ids
}

/// Something nothing says the type of.
pub fn hole(solver: &mut Solver<Types>) -> ClassId {
    solver.domain(TypeDomain::Any)
}

/// An integer literal without a suffix.
pub fn literal(solver: &mut Solver<Types>) -> ClassId {
    solver.domain(TypeDomain::Integer(IntRange::for_signed(1)))
}

/// A type that is left open for good: a variable of a signature.
pub fn variable(solver: &mut Solver<Types>) -> ClassId {
    solver.domain(TypeDomain::Hole)
}

/// A use: a class of its own whose instance is to make `mapping` of the
/// signatures of `from`. Written in the lambda `within`, it has a signature
/// that says what it came to, and is below the lambda.
fn used(
    solver: &mut Solver<Types>,
    within: Option<ClassId>,
    from: &[ClassId],
    mapping: Mapping,
) -> ClassId {
    let class = hole(solver);
    solver.instance(
        class,
        Instantiate::Query {
            demands: vec![mapping],
        },
    );
    for lower in from {
        solver.flow(*lower, class);
    }
    if let Some(candidate) = within {
        solver.signature(
            class,
            Generalize::Query {
                demands: vec![Demand::Use],
            },
        );
        solver.flow(class, candidate);
    }
    class
}

/// A use that makes `mapping` of the structure of `above`: it is instantiated
/// from a signature that waits for that structure, and is below what it waits
/// for. The lower end is named by `mapping`, and is not put below the use.
fn used_of(
    solver: &mut Solver<Types>,
    within: Option<ClassId>,
    above: &[ClassId],
    mapping: Mapping,
) {
    let waits = hole(solver);
    solver.signature(
        waits,
        Generalize::Query {
            demands: above
                .iter()
                .map(|class| Demand::UntilStructuralEnds(*class))
                .collect(),
        },
    );
    for class in above {
        solver.flow(waits, *class);
    }
    used(solver, within, &[waits], mapping);
}

pub fn identity(solver: &mut Solver<Types>, below: ClassId, above: ClassId) {
    used_of(solver, None, &[above], Mapping::Identity(below));
}

/// An identity written in the lambda `within`.
pub fn identity_in(solver: &mut Solver<Types>, within: ClassId, below: ClassId, above: ClassId) {
    used_of(solver, Some(within), &[above], Mapping::Identity(below));
}

pub fn join(solver: &mut Solver<Types>, below: ClassId, above: &[ClassId]) {
    used_of(solver, None, above, Mapping::Join(below));
}

pub fn adjust(solver: &mut Solver<Types>, below: ClassId, above: ClassId) {
    used_of(solver, None, &[above], Mapping::Adjustment(below));
}

/// Something that is declared and may be applied: a candidate with nothing
/// written in it.
pub fn declared(solver: &mut Solver<Types>, parameters: &[ClassId], result: ClassId) -> ClassId {
    let class = body(solver);
    lambda(solver, class, parameters, result);
    class
}

/// A lambda before anything is said of it. What is written in it is below
/// this class, and its instance is given what that left open.
pub fn body(solver: &mut Solver<Types>) -> ClassId {
    let class = hole(solver);
    solver.instance(
        class,
        Instantiate::Query {
            demands: vec![Mapping::Collect],
        },
    );
    class
}

/// Says what the lambda `class` is: `|parameters| .. result`. It is a
/// candidate, below what it names.
pub fn lambda(solver: &mut Solver<Types>, class: ClassId, parameters: &[ClassId], result: ClassId) {
    let candidate = Demand::Candidate {
        parameters: parameters.to_vec(),
        result,
    };
    solver.signature(
        class,
        Generalize::Query {
            demands: vec![candidate],
        },
    );
    for upper in parameters.iter().chain([&result]) {
        solver.flow(class, *upper);
    }
}

/// One of `candidates` applied to `arguments`, written in the lambda `within`:
/// the class of what it gives. What it gives and what it copies are of the
/// lambda: holes.
pub fn call_in(
    solver: &mut Solver<Types>,
    within: ClassId,
    candidates: &[ClassId],
    arguments: &[ClassId],
) -> ClassId {
    let result = variable(solver);
    let call = Mapping::Call {
        arguments: arguments.to_vec(),
        result,
        copies: TypeDomain::Hole,
    };
    used(solver, Some(within), candidates, call);
    result
}

/// One of `candidates` applied to `arguments`, written in no lambda.
pub fn call(solver: &mut Solver<Types>, candidates: &[ClassId], arguments: &[ClassId]) -> ClassId {
    let result = hole(solver);
    let call = Mapping::Call {
        arguments: arguments.to_vec(),
        result,
        copies: TypeDomain::Any,
    };
    used(solver, None, candidates, call);
    result
}

/// What `id` reads as: `_` where it has no value, and `refused` with what
/// kind of thing did not hold where it is no type.
pub fn read(solver: &mut Solver<Types>, id: ClassId) -> String {
    let Some((value, parts)) = solver.quotient(id) else {
        return "_".into();
    };
    let Some(constructor) = value.constructor() else {
        let kinds: Vec<&str> = value.refusals().iter().map(kind).collect();
        return format!("refused{kinds:?}");
    };
    let name = match constructor.as_reference() {
        Some(Mutability::Shared) => "&".to_string(),
        Some(Mutability::Mut) => "&mut ".to_string(),
        None => format!("{constructor:?}"),
    };
    let parts = parts.to_vec();
    let parts: String = parts.into_iter().map(|part| read(solver, part)).collect();
    format!("{name}{parts}")
}

fn kind(refusal: &Refusal) -> &'static str {
    match refusal {
        Refusal::Mismatch(_) => "Mismatch",
        Refusal::NotAReference(_) => "NotAReference",
        Refusal::NotWanted { .. } => "NotWanted",
        Refusal::Literal { .. } => "Literal",
        Refusal::Literals => "Literals",
        Refusal::NoCandidate => "NoCandidate",
        Refusal::Ambiguous => "Ambiguous",
        Refusal::Escapes { .. } => "Escapes",
    }
}

/// What did not hold of `id`.
pub fn refusals(solver: &mut Solver<Types>, id: ClassId) -> Vec<Refusal> {
    let Some((value, _)) = solver.quotient(id) else {
        return Vec::new();
    };
    value.refusals().to_vec()
}

/// The axioms said of `id` and of what it refers to, reference by reference:
/// each end a step names as its place among `ends`.
pub fn axioms(solver: &mut Solver<Types>, id: ClassId, ends: &[ClassId]) -> Vec<String> {
    let Some((value, parts)) = solver.quotient(id) else {
        return Vec::new();
    };
    let place = |end: &ClassId| {
        let place = ends.iter().position(|named| named == end);
        place.expect("an end that was named")
    };
    let mut said: Vec<String> = value
        .by()
        .iter()
        .map(|step| match step {
            Axiom::Deref(end) => format!("Deref({})", place(end)),
            Axiom::Autoref(end) => format!("Autoref({})", place(end)),
            Axiom::Join(_) => "Join".to_string(),
            Axiom::Meet => "Meet".to_string(),
            Axiom::Adjustment => "Adjustment".to_string(),
            Axiom::DecideByUpper { .. } => "DecideByUpper".to_string(),
            Axiom::Refuse(_) => "Refuse".to_string(),
            Axiom::Default => "Default".to_string(),
            Axiom::Applied { .. } => "Applied".to_string(),
        })
        .collect();
    if value
        .constructor()
        .is_some_and(|constructor| constructor.as_reference().is_some())
    {
        let refers_to = parts[0];
        said.extend(axioms(solver, refers_to, ends));
    }
    said
}

/// What is drawn by name: objects and enums, and how they read.
pub struct Named {
    pub interner: acvus_utils::Interner,
    pub context: Context,
}

impl Named {
    pub fn new() -> Self {
        Self {
            interner: acvus_utils::Interner::new(),
            context: Context::default(),
        }
    }

    /// The set of the names of `parts`, and the parts in the order of the
    /// set.
    fn named(
        &mut self,
        parts: &[(&str, ClassId)],
    ) -> (acvus_typeck::type_model::NameSetId, Vec<ClassId>) {
        let names: Vec<_> = parts
            .iter()
            .map(|(name, class)| (self.interner.intern(name), *class))
            .collect();
        let set = self.context.name_set(names.iter().map(|(name, _)| *name));
        let ordered = self
            .context
            .names(set)
            .iter()
            .map(|name| {
                let (_, class) = names.iter().find(|(own, _)| own == name).expect("its name");
                *class
            })
            .collect();
        (set, ordered)
    }

    /// `{ name: class, .. }`
    pub fn object(&mut self, solver: &mut Solver<Types>, fields: &[(&str, ClassId)]) -> ClassId {
        let (set, parts) = self.named(fields);
        solver.value(Indexed::Object(set).into(), parts)
    }

    /// The enum `name`, as far as it may be one of `variants`.
    pub fn variants(
        &mut self,
        solver: &mut Solver<Types>,
        name: &str,
        variants: &[(&str, ClassId)],
    ) -> ClassId {
        let name = acvus_utils::QualifiedRef::root(self.interner.intern(name));
        let (set, parts) = self.named(variants);
        solver.value(Indexed::Enum(name, set).into(), parts)
    }

    pub fn solve(&mut self, solver: &mut Solver<Types>) {
        solver.solve(&mut self.context);
    }

    /// What `id` reads as, its parts by their names.
    pub fn read(&self, solver: &mut Solver<Types>, id: ClassId) -> String {
        let Some((value, parts)) = solver.quotient(id) else {
            return "_".into();
        };
        let Some(constructor) = value.constructor() else {
            let kinds: Vec<&str> = value.refusals().iter().map(kind).collect();
            return format!("refused{kinds:?}");
        };
        let parts = parts.to_vec();
        let parts: Vec<String> = parts
            .into_iter()
            .map(|part| self.read(solver, part))
            .collect();
        let by_name = |set| {
            let names = self.context.names(set);
            // In the order of the names as they are spelled: the order of a
            // set is the interner's, which says nothing to a reader.
            let mut fields: Vec<String> = names
                .iter()
                .zip(&parts)
                .map(|(name, part)| format!("{}: {part}", self.interner.resolve(*name)))
                .collect();
            fields.sort();
            format!("{{{}}}", fields.join(", "))
        };
        match constructor {
            Constructor::Never => "!".into(),
            Constructor::Indexed(Indexed::Ref(Mutability::Shared)) => format!("&{}", parts[0]),
            Constructor::Indexed(Indexed::Ref(Mutability::Mut)) => format!("&mut {}", parts[0]),
            Constructor::Indexed(Indexed::Object(set)) => by_name(set),
            Constructor::Indexed(Indexed::Enum(name, set)) => {
                format!("{}{}", self.interner.resolve(name.name), by_name(set))
            }
            Constructor::Indexed(Indexed::ErrorVariants(set)) => format!("Error{}", by_name(set)),
            Constructor::Exact(Exact::Scalar(scalar)) => format!("{scalar:?}"),
            Constructor::Exact(exact) if parts.is_empty() => format!("{exact:?}"),
            Constructor::Exact(exact) => format!("{exact:?}<{}>", parts.join(", ")),
        }
    }
}

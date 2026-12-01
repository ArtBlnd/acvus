//! The types of one program: what whoever lowers it draws, and reads.
//!
//! This says nothing of the language. It has one operation for each thing
//! the model has, and each draws that thing as the solver is to have it:
//! which class a signature is of and what it is below, which class an
//! instance is of and what is below it. What an `if`, a method call or a
//! lambda is drawn with is for whoever lowers them to say.
//!
//! Once it is solved, everything is read from the quotient of an id: the type
//! it is and its parts, what was done to an end for it to be of the class,
//! what did not hold, and, at what a call gave, which function was applied
//! and with which classes for its holes.

use acvus_utils::{Astr, QualifiedRef};

use super::{
    Axiom, BrandId, Context, Demand, Exact, Generalize, Indexed, Instantiate, IntRange, Mapping,
    NameSetId, Quotient, ScopeId, TypeDomain, Types,
};
use crate::{ClassId, Solver};

/// The graph of the types of one program, and what its types name.
#[derive(Default)]
pub struct Typing {
    pub(super) solver: Solver<Types>,
    pub(super) context: Context,
}

/// What a call applied, as [`Typing::applied`] reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Applied {
    /// The class of the function that was applied.
    pub function: ClassId,
    /// Each hole of that function, with the class this application has
    /// in its place.
    pub copies: Vec<(ClassId, ClassId)>,
}

impl Typing {
    // -- What has a type from the start -----------------------------------------

    /// A type that is written: `constructor` of `parts`.
    pub fn value<C>(&mut self, constructor: C, parts: Vec<ClassId>) -> ClassId
    where
        C: Into<Quotient>,
    {
        self.solver.value(constructor.into(), parts)
    }

    /// `!`, where what is written never comes to be a value. It adds nothing
    /// to what it is made one class with, and is never where it is made one
    /// with nothing else.
    pub fn never(&mut self) -> ClassId {
        self.solver.domain(TypeDomain::Never)
    }

    /// The object of `fields`.
    pub fn object<I>(&mut self, fields: I) -> ClassId
    where
        I: IntoIterator<Item = (Astr, ClassId)>,
    {
        let (set, parts) = self.named(fields);
        self.value(Indexed::Object(set), parts)
    }

    /// The enum `name`, as far as it may be one of `variants`.
    pub fn variants<I>(&mut self, name: QualifiedRef, variants: I) -> ClassId
    where
        I: IntoIterator<Item = (Astr, ClassId)>,
    {
        let (set, parts) = self.named(variants);
        self.value(Indexed::Enum(name, set), parts)
    }

    /// The error that may be one of `variants`.
    pub fn error_variants<I>(&mut self, variants: I) -> ClassId
    where
        I: IntoIterator<Item = (Astr, ClassId)>,
    {
        let (set, parts) = self.named(variants);
        self.value(Indexed::ErrorVariants(set), parts)
    }

    /// A brand that is made in `scope`: a type of its own.
    pub fn brand(&mut self, scope: ScopeId) -> (ClassId, BrandId) {
        let brand = self.context.fresh_brand(scope);
        (self.value(Exact::Brand(brand), Vec::new()), brand)
    }

    /// The set of the names of `parts`, and the parts in the order of the
    /// set.
    fn named<I>(&mut self, parts: I) -> (NameSetId, Vec<ClassId>)
    where
        I: IntoIterator<Item = (Astr, ClassId)>,
    {
        let parts: Vec<(Astr, ClassId)> = parts.into_iter().collect();
        let set = self.context.name_set(parts.iter().map(|(name, _)| *name));
        let ordered = self
            .context
            .names(set)
            .iter()
            .filter_map(|name| parts.iter().find(|(own, _)| own == name))
            .map(|(_, class)| *class)
            .collect();
        (set, ordered)
    }

    // -- What has no type yet -----------------------------------------------------

    /// A metavariable: a type that is to be found out here, as that of a
    /// place or of what an expression gives. A use that waits for it, and
    /// finds nothing of it once nothing more is to come, is made of it as it
    /// is.
    pub fn variable(&mut self) -> ClassId {
        self.solver.domain(TypeDomain::Any)
    }

    /// An integer literal without a suffix, which may be any of `range`.
    pub fn integer(&mut self, range: IntRange) -> ClassId {
        self.solver.domain(TypeDomain::Integer(range))
    }

    /// A float literal without a suffix.
    pub fn float(&mut self) -> ClassId {
        self.solver.domain(TypeDomain::Float)
    }

    /// A hole: a type the program leaves open, as it writes one. A parameter
    /// without a type, `_`, `T`. Nothing here finds it out. A use that waits
    /// for it is left to whoever applies the function it is of, and each
    /// application has a copy of its own.
    pub fn hole(&mut self) -> ClassId {
        self.solver.domain(TypeDomain::Hole)
    }

    /// Says that `a` and `b` are one class, as they are.
    pub fn same(&mut self, a: ClassId, b: ClassId) {
        self.solver.same(a, b);
    }

    /// A bound: `lower` is below `upper`, as the solver has it.
    pub fn bound(&mut self, lower: ClassId, upper: ClassId) {
        self.solver.flow(lower, upper);
    }

    // -- Scopes -------------------------------------------------------------------

    /// Says that `scope` is directly within `parent`, or within none.
    pub fn scope(&mut self, scope: ScopeId, parent: Option<ScopeId>) {
        self.context.declare_scope(scope, parent);
    }

    /// Holds `place` to `scope`: it comes to hold no brand that is made in a
    /// scope `scope` is not within.
    pub fn within(&mut self, place: ClassId, scope: ScopeId) {
        self.used(None, &[], Mapping::Scope { place, scope });
    }

    // -- A use ----------------------------------------------------------------------
    //
    // A use is a class of its own. Below it is what it is instantiated from,
    // and nothing of any other use. Where it is written in a function, it
    // has a signature that says what it came to, and is below the function:
    // so the function is not made before the use has answered, and is given
    // what the use left open.

    /// `below` is one type with `above`, as it is.
    pub fn identity(&mut self, below: ClassId, above: ClassId) {
        self.used_of(None, &[above], Mapping::Identity(below));
    }

    /// `below` is what `above` meet at.
    pub fn join(&mut self, below: ClassId, above: &[ClassId]) {
        self.used_of(None, above, Mapping::Join(below));
    }

    /// `below` is brought to the type of `above`, by references taken off it
    /// or put on it.
    pub fn adjust(&mut self, below: ClassId, above: ClassId) {
        self.used_of(None, &[above], Mapping::Adjustment(below));
    }

    /// As [`Typing::identity`], written in the function `within`.
    pub fn identity_in(&mut self, within: ClassId, below: ClassId, above: ClassId) {
        self.used_of(Some(within), &[above], Mapping::Identity(below));
    }

    /// As [`Typing::join`], written in the function `within`.
    pub fn join_in(&mut self, within: ClassId, below: ClassId, above: &[ClassId]) {
        self.used_of(Some(within), above, Mapping::Join(below));
    }

    /// As [`Typing::adjust`], written in the function `within`.
    pub fn adjust_in(&mut self, within: ClassId, below: ClassId, above: ClassId) {
        self.used_of(Some(within), &[above], Mapping::Adjustment(below));
    }

    /// A use that makes `mapping` of the structure of `above`: it is
    /// instantiated from a signature that waits for that structure, and is
    /// below what it waits for.
    fn used_of(&mut self, within: Option<ClassId>, above: &[ClassId], mapping: Mapping) {
        let waits = self.variable();
        self.solver.signature(
            waits,
            Generalize::Query {
                demands: above
                    .iter()
                    .map(|class| Demand::UntilStructuralEnds(*class))
                    .collect(),
            },
        );
        for class in above {
            self.solver.flow(waits, *class);
        }
        self.used(within, &[waits], mapping);
    }

    /// A use: a class whose instance is to make `mapping` of the signatures
    /// of `from`, written in the function `within` or in none.
    fn used(&mut self, within: Option<ClassId>, from: &[ClassId], mapping: Mapping) -> ClassId {
        let class = self.variable();
        self.solver.instance(
            class,
            Instantiate::Query {
                demands: vec![mapping],
            },
        );
        for lower in from {
            self.solver.flow(*lower, class);
        }
        if let Some(candidate) = within {
            self.solver.signature(
                class,
                Generalize::Query {
                    demands: vec![Demand::Use],
                },
            );
            self.solver.flow(class, candidate);
        }
        class
    }

    // -- Functions, and their application ----------------------------------------
    //
    // A function is a type like any other: the quotient of its class is `Fn`
    // of its parameters and its result, with what it requires. So it is
    // stored, passed and met as any value is, and a call names the classes it
    // may call: what they are is read when the call is made.

    /// A function with nothing written in it: what is declared with its
    /// types written. One of `parameters` and `result` that is a
    /// [`Typing::hole`] is a hole of it.
    pub fn function(&mut self, parameters: &[ClassId], result: ClassId) -> ClassId {
        let class = self.function_class();
        self.function_of(class, parameters, result);
        class
    }

    /// The class of a function that things are written in. Each of them is
    /// drawn with this class as what it is written in ([`Typing::apply_in`],
    /// [`Typing::require`], [`Typing::identity_in`] and the like), and what
    /// the function is, is said once that is drawn
    /// ([`Typing::function_of`]).
    pub fn function_class(&mut self) -> ClassId {
        self.variable()
    }

    /// Says what the function `class` is: `|parameters| .. result`. It is
    /// that once what is written in it has answered, and it requires what
    /// that left.
    pub fn function_of(&mut self, class: ClassId, parameters: &[ClassId], result: ClassId) {
        self.solver.instance(
            class,
            Instantiate::Query {
                demands: vec![Mapping::Function {
                    parameters: parameters.to_vec(),
                    result,
                }],
            },
        );
    }

    /// One of `callees` applied to `arguments`, written in no function: the
    /// class of what it gives. A callee is any class: a function that is
    /// declared, a lambda, or a value that is one.
    pub fn apply(&mut self, callees: &[ClassId], arguments: &[ClassId]) -> ClassId {
        let result = self.variable();
        let call = Mapping::Call {
            callees: callees.to_vec(),
            arguments: arguments.to_vec(),
            result,
            copies: TypeDomain::Any,
        };
        self.used(None, &[], call);
        result
    }

    /// One of `callees` applied to `arguments`, written in the function
    /// `within`: the class of what it gives. What it gives and what it copies
    /// are of that function, and so are holes. A callee may be a hole of
    /// the function: the call is then what the function requires of it.
    pub fn apply_in(
        &mut self,
        within: ClassId,
        callees: &[ClassId],
        arguments: &[ClassId],
    ) -> ClassId {
        let result = self.hole();
        let call = Mapping::Call {
            callees: callees.to_vec(),
            arguments: arguments.to_vec(),
            result,
            copies: TypeDomain::Hole,
        };
        self.used(Some(within), &[], call);
        result
    }

    /// What the function `within` requires of its holes: that one of
    /// `callees` takes `arguments` and gives `result`. A `where` clause is
    /// this, and so is `T(..) -> ..` of a hole `T`.
    ///
    /// It is not made where it is written, and so says nothing of what the
    /// holes are. It stays with the function, and each application makes
    /// it of its own copies, as it makes any call.
    pub fn require(
        &mut self,
        within: ClassId,
        callees: &[ClassId],
        arguments: &[ClassId],
        result: ClassId,
    ) {
        let required = Mapping::Require {
            callees: callees.to_vec(),
            arguments: arguments.to_vec(),
            result,
        };
        self.used(Some(within), &[], required);
    }

    // -- Solving, and reading -------------------------------------------------------

    /// Solves what is drawn. More may be drawn after, and solved again.
    pub fn solve(&mut self) {
        self.solver.solve(&mut self.context);
    }

    /// The name of the class `id` is of.
    pub fn find(&mut self, id: ClassId) -> ClassId {
        self.solver.find(id)
    }

    /// What `id` is and its parts, if anything says: the type, or what was
    /// refused.
    pub fn quotient(&mut self, id: ClassId) -> Option<(&Quotient, &[ClassId])> {
        self.solver.quotient(id)
    }

    /// What the call that gave `at` applied: none, if it was not chosen.
    ///
    /// Where more than one call gave `at`, as two requirements that give one
    /// hole do, this is the first of them: [`Typing::applied_all`] has
    /// each.
    pub fn applied(&mut self, at: ClassId) -> Option<Applied> {
        self.applied_all(at).into_iter().next()
    }

    /// What each call that gave `at` applied, in the order they were chosen.
    pub fn applied_all(&mut self, at: ClassId) -> Vec<Applied> {
        let Some((value, _)) = self.solver.quotient(at) else {
            return Vec::new();
        };
        value
            .by()
            .iter()
            .filter_map(|step| match step {
                Axiom::Applied {
                    at: of,
                    function,
                    copies,
                } if *of == at => Some(Applied {
                    function: *function,
                    copies: copies.clone(),
                }),
                _ => None,
            })
            .collect()
    }

    /// The class an application has in the place of `id`, which is written in
    /// the function it applied: `id` itself, where it is no hole of that
    /// function, and so is one for every application.
    pub fn in_application(&mut self, applied: &Applied, id: ClassId) -> ClassId {
        let class = self.solver.find(id);
        for (hole, copy) in &applied.copies {
            if self.solver.find(*hole) == class {
                return *copy;
            }
        }
        id
    }

    /// What the constructors and domains of the graph name.
    pub fn context(&self) -> &Context {
        &self.context
    }
}

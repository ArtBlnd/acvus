//! The types of one program: what whoever lowers it draws, and reads.
//!
//! This says nothing of the language. It has one operation for each thing
//! the model has, and each draws that thing as the solver is to have it:
//! which class a signature is of and what it is below, which class an
//! instance is of and what is below it. What an `if` or an assignment is
//! drawn with is for whoever lowers them to say.
//!
//! Once it is solved, everything is read from the quotient of an id: the type
//! it is and its parts, what was done to an end for it to be of the class,
//! and what did not hold.

use acvus_utils::{Astr, QualifiedRef};

use super::{
    BrandId, Context, Demand, Exact, Generalize, Indexed, Instantiate, IntRange, Mapping,
    NameSetId, Quotient, ScopeId, TypeDomain, Types,
};
use crate::{ClassId, Solver};

/// The graph of the types of one program, and what its types name.
#[derive(Default)]
pub struct Typing {
    pub(super) solver: Solver<Types>,
    pub(super) context: Context,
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

    /// A metavariable: a type that is to be found out here. That of a place,
    /// of what an expression gives, of a parameter that is written without a
    /// type, of `_`.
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

    /// A hole: a generic the program writes, `T`. It is not found out here.
    ///
    /// A metavariable that comes to be one class with a hole is found out:
    /// it is that hole.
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
        self.used(&[], Mapping::Scope { place, scope });
    }

    // -- A use ----------------------------------------------------------------------
    //
    // A use is a class of its own. Below it is what it is instantiated from,
    // and nothing of any other use.

    /// `below` is one type with `above`, as it is.
    pub fn identity(&mut self, below: ClassId, above: ClassId) {
        self.used_of(&[above], Mapping::Identity(below));
    }

    /// `below` is what `above` meet at.
    pub fn join(&mut self, below: ClassId, above: &[ClassId]) {
        self.used_of(above, Mapping::Join(below));
    }

    /// `below` is brought to the type of `above`, by references taken off it
    /// or put on it.
    pub fn adjust(&mut self, below: ClassId, above: ClassId) {
        self.used_of(&[above], Mapping::Adjustment(below));
    }

    /// One of `callees` applied to `arguments`: the class of what it gives.
    /// The callees are the candidates of the call, each a function, in the
    /// order of their priority: the first that takes the arguments is
    /// applied.
    pub fn apply(&mut self, callees: &[ClassId], arguments: &[ClassId]) -> ClassId {
        let result = self.variable();
        let call = Mapping::Call {
            arguments: arguments.to_vec(),
            result,
        };
        self.used_of(callees, call);
        result
    }

    /// A use that makes `mapping` of the structure of `above`: it is
    /// instantiated from a signature that waits for that structure, and is
    /// below what it waits for.
    fn used_of(&mut self, above: &[ClassId], mapping: Mapping) {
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
        self.used(&[waits], mapping);
    }

    /// A use: a class whose instance is to make `mapping` of the signatures
    /// of `from`.
    fn used(&mut self, from: &[ClassId], mapping: Mapping) {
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

    /// What the constructors and domains of the graph name.
    pub fn context(&self) -> &Context {
        &self.context
    }
}

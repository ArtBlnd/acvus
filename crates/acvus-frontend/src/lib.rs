//! The front end of Acvus: what is between a unit's syntax (`acvus_ast`) and
//! its MIR module (`acvus_mir`).
//!
//! A unit is drawn as a graph of the type system (`acvus_typeck`): the front
//! end takes its syntax and gives the graph. The solver solves the graph,
//! and the unit is lowered to a MIR module by asking the solved graph:
//! lowering decides nothing that the graph does not answer.
//!
//! Each construct is drawn as what it is:
//!
//! - A place is a variable, and each value that enters it is bound below
//!   it: `let`, `=`; so is each value a body gives, its tail and each
//!   `return`, below its result. Values are joined only where they meet in
//!   one value, as the branches of an `if` do.
//! - A template, a script and a lambda are functions, and what is written in
//!   one is drawn in it.
//! - A call takes its callee's parameters as they are, and casts an argument
//!   only where the callee writes something at its parameter: a bare hole
//!   is one type with whatever it is given.
//! - An operator is a call of the `core` function it names. An arithmetic
//!   one takes its operands as they are; a comparison takes `&T`, and each
//!   operand is adjusted to that, by references put on it or taken off it.
//! - A name from outside the unit is the functions [`Names`] has at it.

mod body;
mod error;
mod names;
mod script;

use std::collections::HashMap;

use acvus_ast::AstId;
use acvus_typeck::ClassId;
use acvus_typeck::type_model::Typing;
use acvus_utils::{Astr, QualifiedRef};

pub use error::Error;
pub use names::Names;
pub use script::draw_script;

/// A unit drawn as a graph of the type system: the graph, the function the
/// unit is, and the class each part of the unit was drawn as. Nothing of it
/// is solved: solve [`Drawn::typing`], then read it.
pub struct Drawn {
    pub typing: Typing,
    /// The function the unit is.
    pub function: ClassId,
    /// What the function gives.
    pub result: ClassId,
    /// The inputs the unit reads, `$name`, in the order they are first read:
    /// the function's parameters, in that order.
    pub inputs: Vec<(Astr, ClassId)>,
    /// The functions a casting chooses among, as this graph has them.
    pub coercions: Coercions,
    /// The class of each expression, by its id.
    pub exprs: HashMap<AstId, ClassId>,
    /// What each call gives, by the id of what makes it: a call, a pipe, or
    /// an operator. [`Typing::applied`] reads there what the call applied.
    pub calls: HashMap<AstId, ClassId>,
    /// The class of each binding, by its binder's id.
    pub bindings: HashMap<AstId, ClassId>,
    /// What the casting at an argument gives, which the call takes in its
    /// place: by the id of what makes the call, and the argument's place.
    pub castings: HashMap<(AstId, usize), ClassId>,
    /// What an operand of a comparison was adjusted to, which its call takes
    /// in the operand's place: by the operator's id, and the operand's place. What was
    /// done to the operand, `Deref` and `Autoref`, is read there.
    pub adjustments: HashMap<(AstId, usize), ClassId>,
    /// The name each class drawn for a function from outside stands at.
    named: HashMap<ClassId, QualifiedRef>,
    pub errors: Vec<Error>,
}

impl Drawn {
    /// The name `class` stands at, where it was drawn for a function from
    /// outside the unit: what [`Typing::export`] is given to carry a call of
    /// it by its name.
    pub fn name_of(&self, class: ClassId) -> Option<QualifiedRef> {
        self.named.get(&class).copied()
    }
}

/// The coercions of the language (types §3), each a function a casting may
/// apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Coercions {
    /// `(T) -> T`: the value as it is.
    pub identity: ClassId,
    /// `(&mut T) -> &T`.
    pub shared: ClassId,
}

impl Coercions {
    pub fn all(self) -> [ClassId; 2] {
        [self.identity, self.shared]
    }
}

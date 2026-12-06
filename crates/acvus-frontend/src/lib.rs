//! The front end of Acvus: what is between a unit's syntax (`acvus_ast`) and
//! its MIR module (`acvus_mir`).
//!
//! A unit is drawn as a program of the type checker (`acvus_typeck`): the
//! front end takes its syntax and gives the drawing. The drawing is solved,
//! and the unit is lowered to a MIR module by reading its types: lowering
//! decides nothing that the types do not answer.
//!
//! Each construct is drawn as what it is, with one relation, a bound:
//!
//! - An expression is a variable. A place is one too, and each value that
//!   enters it is below it: `let`, `=`. The branches of an `if` are below
//!   its value, and a body's tail and each `return` below its result.
//! - A template, a script and a lambda are functions: what is drawn in one
//!   is of it, and it ends as the function from its parameters to its
//!   result.
//! - A call is a variable of its own that the function is below, and that is
//!   a function from what the call takes to what it gives; each argument is
//!   below what the call takes.
//! - An operator is a call of the `core` function it names. An arithmetic
//!   one takes its operands as they are; a comparison takes `&` of what is
//!   below the references of each.
//! - A name from outside the unit is the function [`Names`] has at it, as
//!   its signature, drawn here at each use.

mod body;
mod error;
mod inputs;
pub mod lower;
mod names;
mod script;

use std::collections::HashMap;

use acvus_ast::AstId;
use acvus_typeck::type_system::Acvus;
use acvus_typeck::{Typing, Variable};
use acvus_utils::{Astr, QualifiedRef};

pub use error::Error;
pub use names::Names;
pub use script::draw_script;

/// A unit drawn: the program, not solved, and where each part of the unit
/// is in it. Solve [`Drawn::typing`], and read [`Drawn::unit`] from the
/// types.
pub struct Drawn {
    pub typing: Typing<Acvus>,
    pub unit: Unit,
}

/// Where each part of a unit is in its program.
pub struct Unit {
    /// The function the unit is: what another unit has of it is its
    /// signature.
    pub function: Variable,
    /// What the function gives.
    pub result: Variable,
    /// The inputs the unit reads, `$name`, in the order they are first read:
    /// the function's parameters, in that order.
    pub inputs: Vec<(Astr, Variable)>,
    /// The variable of each expression, by its id.
    pub exprs: HashMap<AstId, Variable>,
    /// Each call, by the id of what makes it: a call, a pipe, or an
    /// operator.
    pub calls: HashMap<AstId, Call>,
    /// The variable of each binding, by its binder's id.
    pub bindings: HashMap<AstId, Variable>,
    /// The name each function drawn from outside was drawn from, by the
    /// variable it is drawn as.
    pub imported: HashMap<Variable, QualifiedRef>,
    /// What each name written in the unit stands for, by the id of what
    /// writes it: a name read, or the name an assignment writes to.
    pub names: HashMap<AstId, Name>,
    /// What each lambda captures, by its id, in the order first read: each
    /// binding or input from outside it that its body names, and how.
    pub captures: HashMap<AstId, Vec<(Name, Capture)>>,
    pub errors: Vec<Error>,
}

/// How a lambda captures a name it reads from outside it (functions §2):
/// by move where it is written `move`, and otherwise by reference, as its
/// body uses the name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Capture {
    Move,
    /// By a shared reference: the body only reads it.
    Shared,
    /// By an exclusive reference: the body writes it, or lends it `&mut`.
    Exclusive,
}

/// What a name written in a unit stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Name {
    /// The binding made by the binder of this id.
    Binding(AstId),
    /// The unit's input `$name`.
    Input(Astr),
    /// The function from outside at this name.
    Outside(QualifiedRef),
}

/// A call, as it is drawn.
///
/// Which function the call applies is read of `callee`: where it is an
/// instance, each generic of its mapping is one the function binds, and
/// what a variable of the function's body is in this call is what each
/// generic in its type is in the mapping.
#[derive(Debug, Clone)]
pub struct Call {
    /// What is called, as it is given: a lambda, a function drawn from
    /// outside ([`Unit::imported`]), or a value that is a function.
    pub function: Variable,
    /// The function as the call takes it: an instance of it where it is of
    /// generics.
    pub callee: Variable,
    /// The use of each argument: what is given, as it goes to the call.
    pub arguments: Vec<Variable>,
    /// Each parameter as the call takes it.
    pub parameters: Vec<Variable>,
    /// What the call gives.
    pub result: Variable,
}

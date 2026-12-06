//! What a unit sees by name from outside it.

use std::collections::HashMap;

use acvus_typeck::Signature;
use acvus_typeck::type_system::Acvus;
use acvus_utils::QualifiedRef;

/// The function that stands at each name a unit may write, as the unit that
/// declares it exports it. A name is written whole, as `core::add`, or by its
/// last segment where a `use` brings it in (programs). A function that is
/// several is one signature, whose generics are within the cases it is.
#[derive(Debug, Clone, Default)]
pub struct Names {
    functions: HashMap<QualifiedRef, Signature<Acvus>>,
}

impl Names {
    /// Puts `function` at `name`, in place of what stood there.
    pub fn add(&mut self, name: QualifiedRef, function: Signature<Acvus>) {
        self.functions.insert(name, function);
    }

    /// The function at `name`, where one stands there.
    pub fn get(&self, name: QualifiedRef) -> Option<&Signature<Acvus>> {
        self.functions.get(&name)
    }

    /// Whether anything stands at `name`.
    pub fn contains(&self, name: QualifiedRef) -> bool {
        self.functions.contains_key(&name)
    }
}

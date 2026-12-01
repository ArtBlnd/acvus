//! What a unit sees by name from outside it.

use std::collections::HashMap;

use acvus_typeck::type_model::Exported;
use acvus_utils::QualifiedRef;

/// The functions that stand at each name a unit may write, as the units that
/// declare them export them. A name is written whole, as `core::add`, or by
/// its last segment where a `use` brings it in (programs).
#[derive(Debug, Clone, Default)]
pub struct Names {
    functions: HashMap<QualifiedRef, Vec<Exported>>,
}

impl Names {
    /// Puts `function` at `name`, beside what stands there already.
    pub fn add(&mut self, name: QualifiedRef, function: Exported) {
        self.functions.entry(name).or_default().push(function);
    }

    /// The functions at `name`: none, where nothing stands there.
    pub fn get(&self, name: QualifiedRef) -> &[Exported] {
        self.functions.get(&name).map_or(&[], Vec::as_slice)
    }

    /// Whether anything stands at `name`.
    pub fn contains(&self, name: QualifiedRef) -> bool {
        self.functions.contains_key(&name)
    }
}
